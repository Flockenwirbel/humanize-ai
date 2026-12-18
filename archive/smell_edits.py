"""Edit-level localisation (2026-12-10, box): within every aligned group of smell_locate.py output, apply each character-diff
edit of DeepSeek's version to the human text ALONE and measure the probe change (same probe recipe as smell_locate.py).
usage (box): venv/bin/python smell_edits.py locate_pairs.json locate_out.json out.json   (env MODEL, LAYER 18, MAXLEN 2048, BS 8, MERGE 2)
MERGE: diff opcodes separated by <= MERGE equal chars are merged into one edit (so a rewritten phrase is one edit).
"""

import difflib
import json
import os
import re
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
LAYER, MAXLEN, BS, MERGE = (
    int(os.environ.get(k, d)) for k, d in (("LAYER", 18), ("MAXLEN", 2048), ("BS", 8), ("MERGE", 2))
)
P = json.load(open(sys.argv[1], encoding="utf-8"))
R = json.load(open(sys.argv[2], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "right"
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
model.layers = model.layers[:LAYER]


def norm(t):
    t = re.sub(r"\*\*|^#+\s*|^>\s*|^[-*]\s+|^\d+[.、]\s*", "", t, flags=re.M)
    t = re.sub(r"([。！？!?…”」）)：:；;，,、])\s*\n+\s*", r"\1", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    return re.sub(r"(?<=[一-鿿，。！？；：“”])\s+|\s+(?=[一-鿿，。！？；：“”])", "", t).strip()


@torch.no_grad()
def states(texts):
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for k in range(0, len(order), BS):
        idx = order[k : k + BS]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN).to(
            "cuda"
        )
        h = model(**enc, output_hidden_states=True).hidden_states[LAYER].float()
        m = enc["attention_mask"].clone()
        m[:, 0] = 0
        mf = m.unsqueeze(-1).float()
        out[idx] = ((h * mf).sum(1) / mf.sum(1)).cpu().numpy()
    return out


tr = P["train"]
Xh, Xa = states([norm(p["human"]) for p in tr]), states([norm(p["ai"]) for p in tr])
X = np.vstack([Xh, Xa])
mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=5000).fit((X - mu) / sd, np.r_[np.ones(len(Xh)), np.zeros(len(Xa))])
w, b = clf.coef_[0] / sd, float(clf.intercept_[0] - (mu / sd) @ clf.coef_[0])


def edits(h, a):
    ops = [o for o in difflib.SequenceMatcher(None, h, a, autojunk=False).get_opcodes()]
    merged = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        if merged and i1 - merged[-1][1] <= MERGE and j1 - merged[-1][3] <= MERGE:
            merged[-1] = (merged[-1][0], i2, merged[-1][2], j2)
        else:
            merged.append((i1, i2, j1, j2))
    return merged


res = []
for r in R:
    G = r["groups"]
    th = "".join(g["human"] for g in G)
    base = float(states([th])[0] @ w + b)
    texts, meta, pos = [], [], 0
    for g in G:
        for i1, i2, j1, j2 in edits(g["human"], g["ai"]):
            texts.append(th[: pos + i1] + g["ai"][j1:j2] + th[pos + i2 :])
            meta.append(
                {
                    "k": g["k"],
                    "h": g["human"][i1:i2],
                    "a": g["ai"][j1:j2],
                    "ctx_h": g["human"][max(0, i1 - 8) : i2 + 8],
                    "ctx_a": g["ai"][max(0, j1 - 8) : j2 + 8],
                }
            )
        pos += len(g["human"])
    sc = states(texts) @ w + b if texts else []
    for m, s in zip(meta, sc):
        m["delta"] = round(float(s - base), 4)
    res.append(
        {
            "source_id": r["source_id"],
            "register": r["register"],
            "base": base,
            "gap": r["s_human"] - r["s_ai"],
            "edits": meta,
        }
    )
    print(
        r["source_id"],
        "edits",
        len(meta),
        "sum",
        round(sum(m["delta"] for m in meta), 2),
        "gap",
        round(r["s_human"] - r["s_ai"], 2),
        flush=True,
    )
json.dump(res, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False)
