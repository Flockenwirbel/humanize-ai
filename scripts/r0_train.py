"""R0: Qwen3-4B + LoRA scalar scorer trained so that score(paragraph) > score(its DeepSeek-polished copy) (Bradley-Terry).

Input: export_r0.json from r0_export.py. Runs on the GPU box.
Gate-1 numbers (fixed before any run): text score = mean of paragraph scores, final checkpoint;
  essay AUC on user T/F over AI-written texts, implicit pairs (draft vs revision), explicit comparisons.
Also printed (info only): whole-text score, mid-run checkpoints, val / held-out-family pair accuracy.
usage: venv/bin/python r0_train.py export_r0.json out_dir   (env: MODEL, MAXLEN, EPOCHS, LR, R, ACC)
"""

import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/shared-nvme/humanize/models/Qwen3-4B")
MAXLEN = int(os.environ.get("MAXLEN", "512"))
EPOCHS = float(os.environ.get("EPOCHS", "2"))
LR = float(os.environ.get("LR", "1e-4"))
R = int(os.environ.get("R", "16"))
ACC = int(os.environ.get("ACC", "8"))
data = json.load(open(sys.argv[1], encoding="utf-8"))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)
random.seed(0)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=1, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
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


def s1(t, maxlen=MAXLEN):
    ids = tok(t, truncation=True, max_length=maxlen, return_tensors="pt").input_ids.cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(input_ids=ids).logits[0, 0].float()


@torch.no_grad()
def score(texts, maxlen=MAXLEN):
    model.eval()
    s = [s1(t, maxlen).item() for t in texts]
    model.train()
    return s


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(
        ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    )


def pair_acc(part):
    ps = [p for p in data["pairs"] if p["part"] == part]
    if not ps:
        return float("nan"), 0
    a, b = score([p["orig"] for p in ps]), score([p["pol"] for p in ps])
    return float(np.mean([x > y for x, y in zip(a, b)])), len(ps)


def report(tag):
    va, nv = pair_acc("val")
    ho, nh = pair_acc("holdout")
    lines = [f"[{tag}] pair acc: val {va:.3f} (n {nv}), held-out family {ho:.3f} (n {nh})"]
    ids = list(data["eval"])
    flat = [(i, p) for i in ids for p in data["eval"][i]["paras"]]
    ps = score([p for _, p in flat])
    mean = {i: float(np.mean([s for (j, _), s in zip(flat, ps) if j == i])) for i in ids}
    whole = dict(zip(ids, score([data["eval"][i]["text"] for i in ids], maxlen=2048)))
    for name, sc in (("para-mean (GATE)", mean), ("whole-text", whole)):
        g = lambda r: sc[str(r)]  # noqa: E731
        ess = [(r, l) for r, l, orig in data["judged"] if not orig and data["eval"][str(r)]["reg"] == "essay"]
        a = auc([g(r) for r, l in ess if l == 1], [g(r) for r, l in ess if l == 0])
        allai = [(r, l) for r, l, orig in data["judged"] if not orig]
        a2 = auc([g(r) for r, l in allai if l == 1], [g(r) for r, l in allai if l == 0])
        res = []
        for kind in ("implicit", "explicit"):
            dec = data[kind]
            ag = sum(np.sign(g(b) - g(a)) == u for a, b, u in dec)
            res.append(f"{kind} agree {ag}/{len(dec)} opposite {sum(np.sign(g(b) - g(a)) == -u for a, b, u in dec)}")
        lines.append(
            f"  {name}: essay AI-only T/F AUC {a:.3f} (T {sum(l for _, l in ess)}, F {sum(1 - l for _, l in ess)}); "
            f"all-register {a2:.3f}; " + "; ".join(res)
        )
        json.dump(sc, open(f"{out}/eval_{name.split()[0]}_{tag}.json", "w"))
    print("\n".join(lines), flush=True)


train = [p for p in data["pairs"] if p["part"] == "train"]
n = int(EPOCHS * len(train))
steps = n // ACC
print(f"train pairs {len(train)}; {n} samples, {steps} optimizer steps", flush=True)
report("init")
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * s / steps))
)
model.train()
order = [train[i % len(train)] for i in range(n)]
random.shuffle(order)
t0, run, racc = time.time(), 0.0, 0.0
for i, p in enumerate(order):
    d = s1(p["orig"]) - s1(p["pol"])
    loss = -F.logsigmoid(d) / ACC
    loss.backward()
    run += loss.item() * ACC
    racc += float(d.item() > 0)
    if (i + 1) % ACC == 0:
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        k = (i + 1) // ACC
        if k % 25 == 0:
            print(
                f"step {k}/{steps} loss {run / (25 * ACC):.4f} acc {racc / (25 * ACC):.3f} {time.time() - t0:.0f}s",
                flush=True,
            )
            run = racc = 0.0
        if k == steps // 2:
            report(f"step{k}")
report("final")
model.save_pretrained(f"{out}/adapter")
