"""Typicality scores for new texts (same construction as scripts/typicality.py, fitted on the step-0 check texts).
usage (box): venv/bin/python typ_score.py checks_in.json H.npy new.json Hnew.npy out.json
  new.json: list of rows with "text"; Hnew.npy: step1_feats.py output for new.json.
out.json: list of {config: score} in the order of new.json; configs typ_L12_k64, typ_L24_k64.
"""

import json
import sys

import numpy as np

LAYERS = (6, 12, 18, 24, 30, 36)
CONFIGS = ((12, 64), (24, 64))
rows = json.load(open(sys.argv[1], encoding="utf-8"))
H = np.load(sys.argv[2], mmap_mode="r")
Hn = np.load(sys.argv[4], mmap_mode="r")
tr = {}
for r in rows:
    if r["group"] == "pair" and r["split"] == "train":
        tr.setdefault(r["pair"], {})[r["side"]] = r["id"]
TH = np.array([v["human"] for v in tr.values() if len(v) == 2])
TA = np.array([v["ai"] for v in tr.values() if len(v) == 2])
out = [{} for _ in range(Hn.shape[0])]
for l, k in CONFIGS:
    li = LAYERS.index(l)
    X = np.asarray(H[:, li], dtype=np.float32)
    ref = X[np.concatenate([TH, TA])]
    mu, sd = ref.mean(0), ref.std(0) + 1e-4
    Z = (X - mu) / sd
    _, _, Vt = np.linalg.svd(Z[TH] - Z[TA], full_matrices=False)
    P = Z[TH] @ Vt[:k].T
    m, Ci = P.mean(0), np.linalg.inv(np.cov(P, rowvar=False) + 1e-3 * np.eye(k))
    Pn = ((np.asarray(Hn[:, li], dtype=np.float32) - mu) / sd) @ Vt[:k].T
    d2 = np.einsum("ij,jk,ik->i", Pn - m, Ci, Pn - m)
    for i, v in enumerate(d2):
        out[i][f"typ_L{l}_k{k}"] = float(-v)
json.dump(out, open(sys.argv[5], "w"))
print("scored", len(out))
