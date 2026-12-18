"""Hand-written DPO for the direct writer (2026-12-11 plan: SFT -> iterative DPO with Sol-scored pairs).
Policy = MODEL (the SFT-merged model) + fresh LoRA; reference = the same model with the adapter disabled.
Logits only on response positions, one sequence at a time (memory: ~5k-token pairs on a 24 GB card).

usage (box, PYTHONPATH=/root/work/hz): python -m humanize.train.dpo pairs.jsonl out_dir   pairs: {register, input, chosen, rejected}
  merge:    python -m humanize.train.dpo --merge BASE ADAPTER OUT_DIR
  combine:  python -m humanize.train.dpo --combine ADAPTER1 ADAPTER2 OUT_DIR   (one LoRA of rank r1+r2, for vLLM)
env: MODEL, BASE_ADAPTER, INIT_ADAPTER, BETA (0.1), LR (5e-6), EPOCHS (1), RANK (16), ACCUM (16),
     ALPHA (0.2: SFT anchor on chosen, per-token NLL), MAXLEN (5200)
"""

import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..config import MODEL
from .common import cosine_schedule, encode, load_policy, response_logp

if sys.argv[1] == "--merge":
    base, adapter, out = sys.argv[2:5]
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
    print("merged ->", out)
    sys.exit()

if (
    sys.argv[1] == "--combine"
):  # SFT LoRA + DPO LoRA (trained on base+SFT merged) -> one LoRA of rank r1+r2 for vLLM (no merged model on disk)
    from safetensors.torch import load_file, save_file

    a1, a2, out = sys.argv[2:5]
    c1, c2 = (json.load(open(f"{a}/adapter_config.json")) for a in (a1, a2))
    s1, s2 = c1["lora_alpha"] / c1["r"], c2["lora_alpha"] / c2["r"]
    w1, w2 = load_file(f"{a1}/adapter_model.safetensors"), load_file(f"{a2}/adapter_model.safetensors")
    assert set(w1) == set(w2), "adapters cover different modules"
    r = c1["r"] + c2["r"]
    s = s1  # combined scaling; B blocks are rescaled so each part keeps its own effective scale
    w = {}
    for k in w1:
        if "lora_A" in k:
            w[k] = torch.cat([w1[k], w2[k]], 0)
        else:
            w[k] = torch.cat([w1[k] * (s1 / s), w2[k] * (s2 / s)], 1)
    os.makedirs(out, exist_ok=True)
    save_file(w, f"{out}/adapter_model.safetensors")
    json.dump({**c1, "r": r, "lora_alpha": s * r}, open(f"{out}/adapter_config.json", "w"))
    print("combined rank", r, "->", out)
    sys.exit()

BETA, LR, EPOCHS = (
    float(os.environ.get("BETA", 0.1)),
    float(os.environ.get("LR", 5e-6)),
    int(os.environ.get("EPOCHS", 1)),
)
RANK, ACCUM, ALPHA = (
    int(os.environ.get("RANK", 16)),
    int(os.environ.get("ACCUM", 16)),
    float(os.environ.get("ALPHA", 0.2)),
)
MAXLEN = int(os.environ.get("MAXLEN", 5200))
tok = AutoTokenizer.from_pretrained(MODEL)


def seq_logp(model, ids, np_):
    """Sum and token count of log p(response | prompt)."""
    return response_logp(model, ids, np_, "sum"), len(ids) - np_


pairs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
data = []
for p in pairs:
    c, nc = encode(tok, p["register"], p["input"], p["chosen"], MAXLEN)
    r, nr = encode(tok, p["register"], p["input"], p["rejected"], MAXLEN)
    data.append((c, nc, r, nr))

# BASE_ADAPTER: the SFT adapter merged in memory (no merged copy on disk); reference = this merged model.
# INIT_ADAPTER: continue a previous round's adapter; the reference stays the merged model (adapter disabled).
model = load_policy(MODEL, RANK, os.environ.get("BASE_ADAPTER"), os.environ.get("INIT_ADAPTER"))
log = open(f"{out}/log.jsonl", "a")

model.eval()
ref = []
with torch.no_grad(), model.disable_adapter():
    for c, nc, r, nr in data:
        ref.append((seq_logp(model, c, nc)[0].item(), seq_logp(model, r, nr)[0].item()))
print(json.dumps({"ref_done": len(ref)}), file=log, flush=True)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = cosine_schedule(opt, 5, EPOCHS * len(data) // ACCUM)
model.train()
step, t0, run = 0, time.time(), []
for ep in range(EPOCHS):
    order = list(range(len(data)))
    random.Random(ep).shuffle(order)
    for k, j in enumerate(order):
        c, nc, r, nr = data[j]
        pc, lc = seq_logp(model, c, nc)
        pr, _ = seq_logp(model, r, nr)
        z = BETA * ((pc - ref[j][0]) - (pr - ref[j][1]))
        loss = -F.logsigmoid(z) + ALPHA * (-pc / lc)
        (loss / ACCUM).backward()
        run.append((loss.item(), z.item()))
        if (k + 1) % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(sum(a for a, _ in run) / len(run), 4),
                        "margin": round(sum(b for _, b in run) / len(run), 4),
                        "acc": round(sum(b > 0 for _, b in run) / len(run), 3),
                        "s": round(time.time() - t0),
                    }
                ),
                file=log,
                flush=True,
            )
            run = []
    model.save_pretrained(f"{out}/adapter_ep{ep + 1}")
    tok.save_pretrained(f"{out}/adapter_ep{ep + 1}")
print(json.dumps({"done": True, "step": step}), file=log, flush=True)
