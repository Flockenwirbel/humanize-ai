"""Qwen3-4B + LoRA human-vs-AI classifier (runs on the GPU box). Input: data/clf/export_<tag>.json from clf_export.py.

Score = logit(human) - logit(ai). Class-balanced sampling. Reports in-domain val AUC and the user tests each epoch;
saves the LoRA adapter + score head and the eval scores.
usage: venv/bin/python clf_lora.py export_essay.json out_dir   (env: MODEL, MAXLEN, EPOCHS, LR, R, ACC)
"""

import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/shared-nvme/humanize/models/Qwen3-4B")
MAXLEN = int(os.environ.get("MAXLEN", "2048"))
EPOCHS = float(os.environ.get("EPOCHS", "2"))
LR = float(os.environ.get("LR", "1e-4"))
R = int(os.environ.get("R", "16"))
ACC = int(os.environ.get("ACC", "8"))  # gradient accumulation (batch 1)
data = json.load(open(sys.argv[1], encoding="utf-8"))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
random.seed(0)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=2, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
).cuda()
model.config.pad_token_id = tok.pad_token_id
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(
    model,
    LoraConfig(
        task_type="SEQ_CLS",
        r=R,
        lora_alpha=2 * R,
        lora_dropout=0.05,
        target_modules="all-linear",
        modules_to_save=["score"],
    ),
)
model.print_trainable_parameters()
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()


def enc(t):
    return tok(t, truncation=True, max_length=MAXLEN, return_tensors="pt").input_ids.cuda()


@torch.no_grad()
def score(texts):
    model.eval()
    s = []
    for t in texts:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=enc(t)).logits[0].float()
        s.append((lg[1] - lg[0]).item())
    model.train()
    return np.array(s)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(
        ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    )


def report(tag):
    vs = score([t for t, _ in data["val"]])
    ys = np.array([y for _, y in data["val"]])
    ids = list(data["eval"])
    sc = dict(zip(ids, score([data["eval"][i] for i in ids])))
    g = lambda r: sc[str(r)]
    pos = [g(r) for r, l, _ in data["judged"] if l == 1]
    pos2 = [g(r) for r, l, orig in data["judged"] if l == 1 and not orig]
    neg = [g(r) for r, l, _ in data["judged"] if l == 0]
    lines = [
        f"[{tag}] val AUC {auc(vs[ys == 1], vs[ys == 0]):.3f} acc {((vs > 0) == ys).mean():.3f}",
        f"  user T/F AUC all {auc(pos, neg):.3f} (T {len(pos)}, F {len(neg)}); AI-only {auc(pos2, neg):.3f} (T {len(pos2)})",
    ]
    for name in ("implicit", "explicit"):
        ps = data[name]
        dec = [(a, b, u) for a, b, u in ps if u]
        ag = sum(np.sign(g(b) - g(a)) == u for a, b, u in dec)
        lines.append(
            f"  {name} pairs {len(ps)}, decisive {len(dec)}: agree {ag} opposite {len(dec) - ag}; "
            f"revision higher {sum(g(b) > g(a) for a, b, _ in ps)}/{len(ps)}"
        )
    print("\n".join(lines), flush=True)
    json.dump(sc, open(f"{out}/eval_scores_{tag}.json", "w"))


hum = [t for t, y in data["train"] if y == 1]
ai = [t for t, y in data["train"] if y == 0]
n = int(EPOCHS * 2 * max(len(hum), len(ai)))  # balanced: each step draws a class at random, then a text
steps = n // ACC
print(f"train human {len(hum)} ai {len(ai)}; {n} samples, {steps} optimizer steps", flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * s / steps))
)
model.train()
t0, run = time.time(), 0.0
order = [(1, random.choice(hum)) if random.random() < 0.5 else (0, random.choice(ai)) for _ in range(n)]
for i, (y, t) in enumerate(order):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(input_ids=enc(t)).logits.float()
    loss = torch.nn.functional.cross_entropy(lg, torch.tensor([y], device="cuda")) / ACC
    loss.backward()
    run += loss.item()
    if (i + 1) % ACC == 0:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        k = (i + 1) // ACC
        if k % 25 == 0:
            print(f"step {k}/{steps} loss {run / 25:.4f} {time.time() - t0:.0f}s", flush=True)
            run = 0.0
        if k % max(1, steps // int(max(1, EPOCHS) * 2)) == 0 and k < steps:
            report(f"step{k}")
report("final")
model.save_pretrained(f"{out}/adapter")
tok.save_pretrained(f"{out}/adapter")
