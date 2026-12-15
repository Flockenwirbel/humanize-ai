"""Does one DeepSeek sentence change how Qwen reads the unchanged text after it? (2026-12-10, box)
For held-out pairs, every STEP-th aligned group (smell_locate output) of the human text is replaced by DeepSeek's version;
per-token probe contributions of the hybrid are compared with the human text's: local (tokens inside the swapped group),
downstream (identical tokens after it, by distance bins), upstream (before it; must be ~0 under causal attention).
usage (box): venv/bin/python smell_spread.py locate_pairs.json locate_out.json out.json   (env LAYER 18, STEP 3)
"""

import json
import os
import re
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
LAYER, STEP = int(os.environ.get("LAYER", 18)), int(os.environ.get("STEP", 3))
P = json.load(open(sys.argv[1], encoding="utf-8"))
R = json.load(open(sys.argv[2], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
model.layers = model.layers[:LAYER]


def norm(t):
    t = re.sub(r"\*\*|^#+\s*|^>\s*|^[-*]\s+|^\d+[.、]\s*", "", t, flags=re.M)
    t = re.sub(r"([。！？!?…”」）)：:；;，,、])\s*\n+\s*", r"\1", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    return re.sub(r"(?<=[一-鿿，。！？；：“”])\s+|\s+(?=[一-鿿，。！？；：“”])", "", t).strip()


@torch.no_grad()
def hs(text):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=2048, return_offsets_mapping=True)
    off = enc.pop("offset_mapping")[0, 1:, 0].numpy()
    h = model(**enc.to("cuda"), output_hidden_states=True).hidden_states[LAYER][0, 1:].float().cpu().numpy()
    return h, off, enc["input_ids"][0, 1:].cpu().numpy()


def pooled(texts):
    return np.stack([hs(t)[0].mean(0) for t in texts])


tr = P["train"]
X = np.vstack([pooled([norm(p["human"]) for p in tr]), pooled([norm(p["ai"]) for p in tr])])
mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=5000).fit((X - mu) / sd, np.r_[np.ones(len(tr)), np.zeros(len(tr))])
w = clf.coef_[0] / sd
BINS = [0, 20, 50, 100, 200, 400, 10**6]
rec = []
for r in R:
    G = r["groups"]
    th = "".join(g["human"] for g in G)
    h0, off0, ids0 = hs(th)
    c0 = h0 @ w
    pos = np.cumsum([0] + [len(g["human"]) for g in G])
    for k in range(0, len(G), STEP):
        g = G[k]
        if g["sim"] >= 0.98:
            continue
        hyb = th[: pos[k]] + g["ai"] + th[pos[k + 1] :]
        h1, off1, ids1 = hs(hyb)
        c1 = h1 @ w
        shift = len(g["ai"]) - len(g["human"])
        m1 = {int(o): (int(i), float(c)) for o, i, c in zip(off1, ids1, c1)}
        local = float(
            c1[(off1 >= pos[k]) & (off1 < pos[k] + len(g["ai"]))].sum()
            - c0[(off0 >= pos[k]) & (off0 < pos[k + 1])].sum()
        )
        up, down = [], [[] for _ in BINS[:-1]]
        for j, (o, i, c) in enumerate(zip(off0, ids0, c0)):
            o = int(o)
            if o < pos[k] - 2:
                q = m1.get(o)
                if q and q[0] == i:
                    up.append(q[1] - c)
            elif o >= pos[k + 1] + 2:
                q = m1.get(o + shift)
                if q and q[0] == i:
                    d = o - pos[k + 1]
                    b = next(n for n in range(len(BINS) - 1) if BINS[n] <= d < BINS[n + 1])
                    down[b].append(q[1] - c)
        rec.append(
            {
                "sid": r["source_id"],
                "k": k,
                "inject": g["inject"],
                "local": local,
                "n_tok": len(c0),
                "up_sum": float(sum(up)),
                "down_sum": float(sum(sum(x) for x in down)),
                "down_mean_by_bin": [float(np.mean(x)) if x else None for x in down],
                "down_n_by_bin": [len(x) for x in down],
            }
        )
    print(r["source_id"], len(rec), flush=True)
json.dump({"bins": BINS, "rec": rec}, open(sys.argv[3], "w"))
