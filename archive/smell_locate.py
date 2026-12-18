"""Locate the AI smell with content fixed (2026-12-10, box).

Probe: logistic regression on mean-pooled Qwen3-4B states (LAYER, default 18), human original vs DeepSeek paraphrase of the
same original, trained on the non-eval pairs. Then, for each held-out pair:
  - sentences are aligned monotonically (1-1, 1-2, 2-1, 1-0, 0-1 groups, char similarity);
  - inject: human text with one aligned group replaced by the paraphrase's version -> delta = score(hybrid) - score(human)
  - remove: paraphrase with one group replaced by the human version -> delta = score(hybrid) - score(para)
  - attribution: per-token projection of the full text, summed per group (in-context, not causal)
Score = text logit; the pair gap = score(human) - score(para).
input pairs.json: {"train": [{source_id, human, ai}], "test": [{source_id, register, human, ai}]}
usage (box): venv/bin/python smell_locate.py pairs.json out.json   (env MODEL, LAYER 18, MAXLEN 2048, BS 8)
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
LAYER, MAXLEN, BS = int(os.environ.get("LAYER", 18)), int(os.environ.get("MAXLEN", 2048)), int(os.environ.get("BS", 8))
P = json.load(open(sys.argv[1], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "right"
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
model.layers = model.layers[:LAYER]  # hidden_states[LAYER] only needs the first LAYER blocks


def norm(t):
    t = re.sub(r"\*\*|^#+\s*|^>\s*|^[-*]\s+|^\d+[.、]\s*", "", t, flags=re.M)
    t = re.sub(r"([。！？!?…”」）)：:；;，,、])\s*\n+\s*", r"\1", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    return re.sub(r"(?<=[一-鿿，。！？；：“”])\s+|\s+(?=[一-鿿，。！？；：“”])", "", t).strip()


def sents(t):
    return [s for s in re.findall(r"[^。！？!?…]*[。！？!?…]+[”」』）)]*|[^。！？!?…]+$", t) if s.strip()]


@torch.no_grad()
def states(texts, per_token=False):
    """mean-pooled state per text (first token excluded); with per_token, also token states and char offsets"""
    out, toks = np.zeros((len(texts), model.config.hidden_size), np.float32), [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for k in range(0, len(order), BS):
        idx = order[k : k + BS]
        enc = tok(
            [texts[i] for i in idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAXLEN,
            return_offsets_mapping=per_token,
        )
        offs = enc.pop("offset_mapping", None)
        enc = enc.to("cuda")
        h = model(**enc, output_hidden_states=True).hidden_states[LAYER].float()
        m = enc["attention_mask"].clone()
        m[:, 0] = 0
        mf = m.unsqueeze(-1).float()
        out[idx] = ((h * mf).sum(1) / mf.sum(1)).cpu().numpy()
        if per_token:
            for j, i in enumerate(idx):
                n = int(enc["attention_mask"][j].sum())
                toks[i] = (h[j, 1:n].cpu().numpy(), offs[j, 1:n].numpy())
    return (out, toks) if per_token else out


def align(H, A):
    """monotonic DP over sentence groups; returns [(h_start, h_end, a_start, a_end)]"""
    sim = lambda x, y: difflib.SequenceMatcher(None, x, y, autojunk=False).ratio()  # noqa: E731
    n, m = len(H), len(A)
    best = np.full((n + 1, m + 1), -1e9)
    back = {}
    best[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if best[i, j] <= -1e9:
                continue
            for di, dj in ((1, 1), (1, 2), (2, 1), (1, 0), (0, 1)):
                if i + di > n or j + dj > m:
                    continue
                v = sim("".join(H[i : i + di]), "".join(A[j : j + dj])) if di and dj else -0.3
                if best[i, j] + v > best[i + di, j + dj]:
                    best[i + di, j + dj] = best[i, j] + v
                    back[(i + di, j + dj)] = (i, j)
    g, cur = [], (n, m)
    while cur != (0, 0):
        pi, pj = back[cur]
        g.append((pi, cur[0], pj, cur[1]))
        cur = (pi, pj)
    return g[::-1]


tr = P["train"]
Xh, Xa = states([norm(p["human"]) for p in tr]), states([norm(p["ai"]) for p in tr])
X = np.vstack([Xh, Xa])
mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=5000).fit((X - mu) / sd, np.r_[np.ones(len(Xh)), np.zeros(len(Xa))])
w = clf.coef_[0] / sd
b = float(clf.intercept_[0] - (mu / sd) @ clf.coef_[0])
score = lambda V: V @ w + b  # noqa: E731
print(
    "probe C", clf.C_[0], "train acc", clf.score((X - mu) / sd, np.r_[np.ones(len(Xh)), np.zeros(len(Xa))]), flush=True
)

res = []
for p in P["test"]:
    H, A = sents(norm(p["human"])), sents(norm(p["ai"]))
    G = align(H, A)
    th, ta = "".join(H), "".join(A)
    (vh, va), (tk_h, tk_a) = states([th, ta], per_token=True)
    sh, sa = float(score(vh)), float(score(va))
    inj = ["".join(H[: g[0]]) + "".join(A[g[2] : g[3]]) + "".join(H[g[1] :]) for g in G]
    rem = ["".join(A[: g[2]]) + "".join(H[g[0] : g[1]]) + "".join(A[g[3] :]) for g in G]
    si, sr = score(states(inj)), score(states(rem))

    def attrib(tk, S, lo, hi):  # summed per-token contribution of chars [lo, hi) to the text logit
        hs, off = tk
        c = (hs @ w) / len(hs)
        start = len("".join(S[:lo]))
        end = len("".join(S[:hi]))
        sel = (off[:, 0] >= start) & (off[:, 0] < end)
        return float(c[sel].sum())

    groups = []
    for k, g in enumerate(G):
        hs_, as_ = "".join(H[g[0] : g[1]]), "".join(A[g[2] : g[3]])
        groups.append(
            {
                "k": k,
                "pos": round(k / max(1, len(G) - 1), 3),
                "human": hs_,
                "ai": as_,
                "sim": round(difflib.SequenceMatcher(None, hs_, as_, autojunk=False).ratio(), 3),
                "inject": round(float(si[k] - sh), 4),
                "remove": round(float(sr[k] - sa), 4),
                "attr_h": round(attrib(tk_h, H, g[0], g[1]), 4),
                "attr_a": round(attrib(tk_a, A, g[2], g[3]), 4),
            }
        )
    res.append(
        {
            "source_id": p["source_id"],
            "register": p["register"],
            "s_human": round(sh, 4),
            "s_ai": round(sa, 4),
            "groups": groups,
        }
    )
    gap = sh - sa
    top = sorted(groups, key=lambda x: x["inject"])[:3]
    print(
        f"{p['source_id']:28} gap {gap:+.2f} groups {len(G)} inject sum {sum(x['inject'] for x in groups):+.2f} "
        f"remove sum {sum(x['remove'] for x in groups):+.2f} top3 inject {[round(x['inject'], 2) for x in top]}",
        flush=True,
    )
json.dump(res, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
