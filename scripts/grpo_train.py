"""GRPO step for the direct writer (2026-12-13, user: RL on the SFT student, all samples not just pairs).
Policy = MODEL (+ BASE_ADAPTER merged in memory) + fresh LoRA; reference = same model with the adapter disabled.
The samples were drawn from the reference itself, so old-policy logp = reference logp (exactly on-policy for the first update).
Loss per sample (token level): PPO-clip(ratio, adv) + BETA * k3-KL(policy || ref), summed over response tokens / NORM.

usage (box): venv2/bin/python grpo_train.py rows.jsonl out_dir     rows: {register, input, text, adv}
env: MODEL, BASE_ADAPTER, LR (1e-5), EPOCHS (1), RANK (16), ACCUM (24 samples / optimizer step), BETA (0.04), CLIP (0.2),
     NORM (1000 tokens), MAXLEN (5200)
"""

import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sft_train import PROMPT, REG  # noqa: E402

MODEL = os.environ["MODEL"]
LR, EPOCHS, RANK = float(os.environ.get("LR", 1e-5)), int(os.environ.get("EPOCHS", 1)), int(os.environ.get("RANK", 16))
ACCUM, BETA, CLIP = (
    int(os.environ.get("ACCUM", 24)),
    float(os.environ.get("BETA", 0.04)),
    float(os.environ.get("CLIP", 0.2)),
)
NORM, MAXLEN = float(os.environ.get("NORM", 1000)), int(os.environ.get("MAXLEN", 5200))
tok = AutoTokenizer.from_pretrained(MODEL)


def enc(reg, inp, target):
    msgs = [{"role": "user", "content": PROMPT.format(reg=REG[reg], text=inp)}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ti = tok(target + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return (pi + ti)[:MAXLEN], len(pi)


# 2026-12-16 idea #5 (user approved): SPANS = json {row id: [wrong phrases quoted by Sol's checks]}; tokens overlapping the first
# occurrence of each phrase get advantage adv - SPANW, the rest keep adv. Off when SPANS is unset.
SPANS = json.load(open(os.environ["SPANS"], encoding="utf-8")) if os.environ.get("SPANS") else {}
SPANW = float(os.environ.get("SPANW", 1.0))


def span_mask(target, phrases, n):
    """0/1 per response token (n tokens after truncation): 1 where the token overlaps a flagged phrase."""
    off = tok(target + "<|im_end|>", add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    cut = []
    for q in phrases:
        i = target.find(q)
        if i >= 0:
            cut.append((i, i + len(q)))
    return torch.tensor([float(any(a < e and s < b for s, e in cut)) for a, b in off][:n])


def tok_logp(model, ids, np_):
    """Per-token log p(response token | prefix)."""
    x = torch.tensor([ids], device="cuda")
    h = model.base_model.model.model(input_ids=x, use_cache=False).last_hidden_state[0, np_ - 1 : -1]
    lg = model.base_model.model.lm_head(h).float()
    return -F.cross_entropy(lg, x[0, np_:], reduction="none")


rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
rows = [r for r in rows if abs(r["adv"]) > 1e-6 or SPANS.get(r.get("id"))]  # zero-advantage samples carry no policy gradient
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
data = []
for r in rows:
    ids, np_ = enc(r["register"], r["input"], r["text"])
    a = torch.full((len(ids) - np_,), float(r["adv"]))
    if SPANS.get(r.get("id")):
        a = a - SPANW * span_mask(r["text"], SPANS[r["id"]], len(ids) - np_)
    data.append((ids, np_, a))
if SPANS:
    m = [float((d[2] != rows[i]["adv"]).float().mean()) for i, d in enumerate(data)]
    print(f"span tokens: {sum(m) / len(m):.4f} of response tokens; rows with spans {sum(x > 0 for x in m)}/{len(m)}")

model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
if os.environ.get("BASE_ADAPTER"):
    model = PeftModel.from_pretrained(model, os.environ["BASE_ADAPTER"]).merge_and_unload()
model = model.cuda()
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
if os.environ.get(
    "INIT_ADAPTER"
):  # round >= 2: continue the RL adapter that sampled the rows; KL reference stays the SFT model
    model = PeftModel.from_pretrained(model, os.environ["INIT_ADAPTER"], is_trainable=True)
else:
    model = get_peft_model(
        model,
        LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
log = open(f"{out}/log.jsonl", "a")

model.eval()
ref, old = [], []
with torch.no_grad():
    with model.disable_adapter():
        for ids, np_, _ in data:
            ref.append(tok_logp(model, ids, np_).cpu())
    if os.environ.get("INIT_ADAPTER"):  # old policy = the sampling policy (SFT + current RL adapter)
        for ids, np_, _ in data:
            old.append(tok_logp(model, ids, np_).cpu())
    else:
        old = ref
print(
    json.dumps({"ref_done": len(ref), "samples": len(data), "init": os.environ.get("INIT_ADAPTER")}),
    file=log,
    flush=True,
)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
total = max(1, EPOCHS * len(data) // ACCUM)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, s / 3) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
)
model.train()
step, t0, run = 0, time.time(), []
for ep in range(EPOCHS):
    order = list(range(len(data)))
    random.Random(ep).shuffle(order)
    for k, j in enumerate(order):
        ids, np_, adv = data[j]
        adv = adv.cuda()
        lp = tok_logp(model, ids, np_)
        lr_ = ref[j].cuda()
        ratio = torch.exp(lp - old[j].cuda())
        pg = -torch.min(ratio * adv, torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv)
        d = lr_ - lp
        kl = torch.exp(d) - d - 1
        loss = (pg + BETA * kl).sum() / NORM
        (loss / ACCUM).backward()
        run.append(
            (
                loss.item(),
                kl.mean().item(),
                (ratio.detach() - 1).abs().mean().item(),
                ((ratio.detach() - 1).abs() > CLIP).float().mean().item(),
            )
        )
        if (k + 1) % ACCUM == 0 or k == len(order) - 1:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            n = len(run)
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(sum(x[0] for x in run) / n, 4),
                        "kl": round(sum(x[1] for x in run) / n, 5),
                        "dratio": round(sum(x[2] for x in run) / n, 4),
                        "clipped": round(sum(x[3] for x in run) / n, 4),
                        "gnorm": round(gn, 3),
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
