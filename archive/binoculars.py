"""Binoculars zero-shot score on the user's tests (runs on the GPU box; no training).

B(s) = log-perplexity of s under the observer (base) / cross-perplexity between performer (instruct) and observer.
Higher B = less machine-like. Text score: whole text (first MAXLEN tokens) and mean over paragraphs.
usage: venv/bin/python binoculars.py export_r0.json   (env: OBSERVER, PERFORMER, MAXLEN)
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OBS = os.environ.get("OBSERVER", "/root/shared-nvme/humanize/models/Qwen3-4B-Base")
PERF = os.environ.get("PERFORMER", "/root/shared-nvme/humanize/models/Qwen3-4B")
MAXLEN = int(os.environ.get("MAXLEN", "1024"))
data = json.load(open(sys.argv[1], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(OBS)
m1 = AutoModelForCausalLM.from_pretrained(OBS, torch_dtype=torch.bfloat16).cuda().eval()
m2 = AutoModelForCausalLM.from_pretrained(PERF, torch_dtype=torch.bfloat16).cuda().eval()


@torch.no_grad()
def bino(t):
    ids = tok(t, truncation=True, max_length=MAXLEN, return_tensors="pt").input_ids.cuda()
    l1 = m1(input_ids=ids).logits[0, :-1].float()
    l2 = m2(input_ids=ids).logits[0, :-1].float()
    y = ids[0, 1:]
    logppl = F.cross_entropy(l1, y).item()
    xppl = (-(F.softmax(l2, -1) * F.log_softmax(l1, -1)).sum(-1)).mean().item()
    return logppl / xppl


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(
        ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    )


ids = list(data["eval"])
whole = {i: bino(data["eval"][i]["text"]) for i in ids}
mean = {i: float(np.mean([bino(p) for p in data["eval"][i]["paras"]])) for i in ids}
ps = [p for p in data["pairs"] if p["part"] in ("val", "holdout")]
acc = np.mean([bino(p["orig"]) > bino(p["pol"]) for p in ps])
print(f"Binoculars: polished-pair acc (orig > polished) {acc:.3f} on {len(ps)} val+holdout pairs")
for name, sc in (("whole-text", whole), ("para-mean", mean)):
    g = lambda r: sc[str(r)]  # noqa: E731
    ess = [(r, l) for r, l, orig in data["judged"] if not orig and data["eval"][str(r)]["reg"] == "essay"]
    a = auc([g(r) for r, l in ess if l == 1], [g(r) for r, l in ess if l == 0])
    res = []
    for kind in ("implicit", "explicit"):
        dec = data[kind]
        res.append(
            f"{kind} agree {sum(np.sign(g(b) - g(a)) == u for a, b, u in dec)}/{len(dec)} "
            f"opposite {sum(np.sign(g(b) - g(a)) == -u for a, b, u in dec)}"
        )
    print(f"  {name}: essay AI-only T/F AUC {a:.3f}; " + "; ".join(res), flush=True)
json.dump({"whole": whole, "mean": mean}, open("binoculars_scores.json", "w"))
