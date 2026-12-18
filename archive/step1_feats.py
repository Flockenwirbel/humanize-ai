"""Step 1 of docs/plans/detector-plan.md (box): mean-pooled Qwen3-4B hidden states (first token excluded) at layers
6/12/18/24/30/36 for every row of a JSON list of {"id", "text"} -> OUT (n, 6, 2560) float16, row order = list order.
usage: venv/bin/python step1_feats.py step1_in.json OUT.npy
"""

import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
LAYERS = (6, 12, 18, 24, 30, 36)
dev = "cuda"
rows = json.load(open(sys.argv[1], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(MODEL)
lm = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
n = len(rows)
H = np.lib.format.open_memmap(sys.argv[2], mode="w+", dtype=np.float16, shape=(n, len(LAYERS), 2560))
order = sorted(range(n), key=lambda i: len(rows[i]["text"]))
with torch.no_grad():
    for k0 in range(0, n, 8):
        b = order[k0 : k0 + 8]
        enc = tok([rows[i]["text"] for i in b], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(
            dev
        )
        hs = lm(**enc, output_hidden_states=True).hidden_states
        m = enc["attention_mask"].bool()
        for j, i in enumerate(b):
            pos = torch.where(m[j])[0][1:]
            H[i] = torch.stack([hs[l][j, pos].float().mean(0) for l in LAYERS]).half().cpu().numpy()
        if k0 % 1600 == 0:
            print(k0, "of", n, flush=True)
H.flush()
print("done", flush=True)
