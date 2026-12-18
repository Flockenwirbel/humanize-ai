"""Human-ward token bias (2026-12-10, box): token log-odds human vs DeepSeek from the A-half of the clf corpora
(split by hash of the text), saved as a dense bias vector for writer_gen.py (env BIAS=path, ALPHA=scale).
The B-half is kept for evaluation (char n-gram log-odds), so steering and scoring use disjoint texts.
usage (box): venv2/bin/python token_bias.py clf_dir out.npy   (env MINC 50, CLIP 2.0)
"""

import json
import math
import os
import sys
import zlib
from collections import Counter

import numpy as np
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(os.environ.get("MODEL", "/root/work/models/Qwen3-4B"))
d = sys.argv[1]
half = lambda t: zlib.crc32(t.encode()) % 2 == 0  # noqa: E731  A-half
load = lambda fs: [json.loads(l)["text"] for f in fs for l in open(f"{d}/{f}", encoding="utf-8")]  # noqa: E731
H = [t for t in load(["human_essay.jsonl", "human_zhihu_s3000.jsonl"]) if half(t)]
A = [t for t in load(["ai_essay.jsonl", "ai_zhihu.jsonl"]) if half(t)]
ch, ca = Counter(), Counter()
for t in H:
    ch.update(set(tok.encode(t)))
for t in A:
    ca.update(set(tok.encode(t)))
V = len(tok)
bias = np.zeros(V, dtype=np.float32)
minc, clip = int(os.environ.get("MINC", 50)), float(os.environ.get("CLIP", 2.0))
for i in set(ch) | set(ca):
    if ch[i] + ca[i] >= minc and i < V:
        bias[i] = max(-clip, min(clip, math.log((ch[i] + 1) / (len(H) + 2)) - math.log((ca[i] + 1) / (len(A) + 2))))
np.save(sys.argv[2], bias)
top = np.argsort(bias)
print("H", len(H), "A", len(A), "nonzero", int((bias != 0).sum()))
print("most AI:", [tok.decode([int(i)]) for i in top[:25]])
print("most human:", [tok.decode([int(i)]) for i in top[-25:]])
