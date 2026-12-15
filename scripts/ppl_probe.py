"""Does the layer-24 probe read Qwen's own surprise? (2026-12-07) On matched pairs (DeepSeek paraphrase vs human
original) compute per text the probe score and Qwen3-4B's mean next-token NLL; report how often human > DeepSeek on each,
the correlation of the two across texts and of their pair differences, and how much of the probe score a linear fit on
NLL explains.
usage (box): venv/bin/python ppl_probe.py train.jsonl run1 ppl.json   (env NPAIRS 200)
"""

import json
import os
import random
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
L, MAXLEN = 24, 1024
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
z = np.load(f"{sys.argv[2]}/probes.npz")
w, b0 = torch.tensor(z[f"w{L}"], device=dev, dtype=torch.float32), float(z[f"b{L}"])


@torch.no_grad()
def run(text):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAXLEN).to(dev)
    out = model(**enc, output_hidden_states=True)
    ids = enc["input_ids"][0]
    lp = torch.log_softmax(out.logits[0, :-1].float(), -1).gather(1, ids[1:, None])[:, 0]
    s = float((out.hidden_states[L][0].float()[1:] @ w).mean()) + b0
    return s, float(-lp.mean())


rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
random.Random(0).shuffle(rows)
rows = rows[: int(os.environ.get("NPAIRS", 200))]
S, P, G = [], [], []
dS, dP = [], []
for x in rows:
    sh, ph = run(x["target"])
    sa, pa = run(x["input"])
    S += [sh, sa]
    P += [ph, pa]
    G += [1, 0]
    dS.append(sh - sa)
    dP.append(ph - pa)
S, P, G, dS, dP = map(np.array, (S, P, G, dS, dP))
r_all = float(np.corrcoef(S, P)[0, 1])
r_pair = float(np.corrcoef(dS, dP)[0, 1])
res = {
    "pairs": len(rows),
    "nll_human": round(float(P[G == 1].mean()), 3),
    "nll_ai": round(float(P[G == 0].mean()), 3),
    "pairs_human_more_surprising": float(np.mean(dP > 0)),
    "pairs_human_higher_probe": float(np.mean(dS > 0)),
    "r_score_nll_all_texts": round(r_all, 3),
    "r2_all": round(r_all**2, 3),
    "r_pair_differences": round(r_pair, 3),
    "r2_pair": round(r_pair**2, 3),
    "nll_only_pair_acc": float(np.mean(dP > 0)),
}
json.dump(res, open(sys.argv[3], "w"), indent=1)
print(json.dumps(res, indent=1))
