"""Activation route, test 1 (2026-12-07): typicality in a style subspace instead of a score along one line.
Style subspace at layer L: top-k principal directions of the differences h(human) - h(ai) of same-content train pairs
(mean-pooled states, data/detector checks_in.json, split train) - content cancels inside a pair. Every text is projected
into it; the human reference is the cloud of train-split human texts there. Score = -Mahalanobis distance to the human
cloud (higher = more typical of human writing; overshooting in any direction lowers it). A bounded variant is flat
inside the human 90% region. Writes typ.npy (n, configs) + typ.json (names) for check_eval.py.
usage (box): venv/bin/python typicality.py checks_in.json H.npy typ.npy
"""

import json
import sys

import numpy as np

rows = json.load(open(sys.argv[1], encoding="utf-8"))
H = np.load(sys.argv[2], mmap_mode="r")
LAYERS = (6, 12, 18, 24, 30, 36)
tr_pairs = {}
for r in rows:
    if r["group"] == "pair" and r["split"] == "train":
        tr_pairs.setdefault(r["pair"], {})[r["side"]] = r["id"]
TH = np.array([v["human"] for v in tr_pairs.values() if len(v) == 2])
TA = np.array([v["ai"] for v in tr_pairs.values() if len(v) == 2])
cols, names = [], []
for li, l in enumerate(LAYERS):
    if l not in (6, 12, 18, 24):
        continue
    X = np.asarray(H[:, li], dtype=np.float32)
    mu = X[np.concatenate([TH, TA])].mean(0)
    sd = X[np.concatenate([TH, TA])].std(0) + 1e-4
    Z = (X - mu) / sd
    Dd = Z[TH] - Z[TA]
    U, S, Vt = np.linalg.svd(Dd - 0 * Dd.mean(0), full_matrices=False)  # uncentered: keep the mean shift direction
    for k in (4, 16, 64):
        P = Z @ Vt[:k].T  # (n, k)
        ref = P[TH]
        m, C = ref.mean(0), np.cov(ref, rowvar=False) + 1e-3 * np.eye(k)
        Ci = np.linalg.inv(C)
        d2 = np.einsum("ij,jk,ik->i", P - m, Ci, P - m)
        q90 = np.quantile(d2[TH], 0.9)
        cols += [-d2, -np.maximum(0, d2 - q90)]
        names += [f"typ_L{l}_k{k}", f"typB_L{l}_k{k}"]
        print(l, k, "var share of diffs", round(float((S[:k] ** 2).sum() / (S**2).sum()), 3), flush=True)
np.save(sys.argv[3], np.stack(cols, 1).astype(np.float32))
json.dump(names, open(sys.argv[3].replace(".npy", ".json"), "w"))
print("configs", len(names))
