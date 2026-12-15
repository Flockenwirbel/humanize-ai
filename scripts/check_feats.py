"""Step 0 of docs/plans/detector-plan.md (box): per text of checks_in.json, the existing detectors' readings
  probe scores of run1 probes at layers 6/12/18/24/30/36 (mean over tokens of h.w + b, first token excluded)
  SAE feature means at layers 18 and 24 (sae18b, sae24b; mean over tokens of the TopK activation, 16384 each)
out: OUT/probes.npy (n, 6) float32, OUT/sae18.npy, OUT/sae24.npy (n, 16384) float16
usage: venv/bin/python check_feats.py checks_in.json run1 sae_dir OUT    (sae_dir holds sae18b/sae.pt, sae24b/sae.pt)
"""

import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
dev = "cuda"
rows = json.load(open(sys.argv[1], encoding="utf-8"))
run, sdir, OUT = sys.argv[2], sys.argv[3], sys.argv[4]
os.makedirs(OUT, exist_ok=True)
LAYERS = (6, 12, 18, 24, 30, 36)
z = np.load(f"{run}/probes.npz")
W = torch.stack([torch.tensor(z[f"w{l}"], dtype=torch.float32) for l in LAYERS]).to(dev)  # (6, D)
B = torch.tensor([float(z[f"b{l}"]) for l in LAYERS], device=dev)
tok = AutoTokenizer.from_pretrained(MODEL)
lm = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()


class SAE:
    def __init__(self, path):
        ck = torch.load(path, map_location=dev)
        st = ck["state"]
        self.W_enc, self.b_enc, self.b_dec = st["W_enc"].float(), st["b_enc"].float(), st["b_dec"].float()
        self.mu, self.s, self.k = ck["mu"].to(dev).float(), ck["s"].to(dev).float(), ck["k"]

    def mean_acts(self, h):
        x = (h - self.mu) / self.s
        pre = torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        v, i = pre.topk(self.k, dim=-1)
        on = torch.zeros_like(pre).scatter_(1, i, v)
        return on.mean(0)


saes = {18: SAE(f"{sdir}/sae18b/sae.pt"), 24: SAE(f"{sdir}/sae24b/sae.pt")}
n = len(rows)
P = np.zeros((n, len(LAYERS)), np.float32)
S = {l: np.lib.format.open_memmap(f"{OUT}/sae{l}.npy", mode="w+", dtype=np.float16, shape=(n, 16384)) for l in saes}
order = sorted(range(n), key=lambda i: len(rows[i]["text"]))
BS = 8
with torch.no_grad():
    for k0 in range(0, n, BS):
        b = order[k0 : k0 + BS]
        enc = tok([rows[i]["text"] for i in b], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(
            dev
        )
        hs = lm(**enc, output_hidden_states=True).hidden_states
        m = enc["attention_mask"].bool()
        for j, i in enumerate(b):
            pos = torch.where(m[j])[0][1:]
            for li, l in enumerate(LAYERS):
                P[i, li] = float((hs[l][j, pos].float() @ W[li]).mean() + B[li])
            for l, sae in saes.items():
                S[l][i] = sae.mean_acts(hs[l][j, pos].float()).half().cpu().numpy()
        if k0 % 800 == 0:
            print(k0, "of", n, flush=True)
np.save(f"{OUT}/probes.npy", P)
for l in S:
    S[l].flush()
print("done", flush=True)
