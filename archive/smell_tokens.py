"""What causes the content-fixed smell: word identity or context? (2026-12-10, box)
Same probe recipe as smell_locate.py (L18, human original vs DeepSeek paraphrase, non-eval pairs). For every token of every
pair text (train and test, human and paraphrase) the per-token contribution c_t = h_t . w (text logit = mean c_t + b).
Saves token ids, char offsets and contributions per text for analysis on the Mac.
usage (box): venv/bin/python smell_tokens.py locate_pairs.json out.json   (env MODEL, LAYER 18, MAXLEN 2048, BS 8)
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
LAYER, MAXLEN, BS = int(os.environ.get("LAYER", 18)), int(os.environ.get("MAXLEN", 2048)), int(os.environ.get("BS", 8))
P = json.load(open(sys.argv[1], encoding="utf-8"))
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
def run(texts):
    pooled, toks = np.zeros((len(texts), model.config.hidden_size), np.float32), [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for k in range(0, len(order), BS):
        idx = order[k : k + BS]
        enc = tok(
            [texts[i] for i in idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAXLEN,
            return_offsets_mapping=True,
        )
        offs = enc.pop("offset_mapping")
        enc = enc.to("cuda")
        h = model(**enc, output_hidden_states=True).hidden_states[LAYER].float()
        m = enc["attention_mask"].clone()
        m[:, 0] = 0
        mf = m.unsqueeze(-1).float()
        pooled[idx] = ((h * mf).sum(1) / mf.sum(1)).cpu().numpy()
        for j, i in enumerate(idx):
            n = int(enc["attention_mask"][j].sum())
            toks[i] = (enc["input_ids"][j, 1:n].cpu().numpy(), offs[j, 1:n].numpy(), h[j, 1:n].cpu().numpy())
    return pooled, toks


rows = [
    (p["source_id"], split, side, norm(p[side]))
    for split in ("train", "test")
    for p in P[split]
    for side in ("human", "ai")
]
pooled, toks = run([r[3] for r in rows])
tr = [i for i, r in enumerate(rows) if r[1] == "train"]
X = pooled[tr]
y = np.array([1.0 if rows[i][2] == "human" else 0.0 for i in tr])
mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=5000).fit((X - mu) / sd, y)
w = clf.coef_[0] / sd
b = float(clf.intercept_[0] - (mu / sd) @ clf.coef_[0])
out = []
for (sid, split, side, text), (ids, off, hs) in zip(rows, toks):
    c = hs @ w
    out.append(
        {
            "source_id": sid,
            "split": split,
            "side": side,
            "text": text,
            "ids": ids.tolist(),
            "off": off[:, 0].tolist(),
            "c": [round(float(x), 4) for x in c],
            "logit": float(c.mean() + b),
        }
    )
json.dump(
    {"b": b, "texts": out, "vocab": {int(i): tok.decode([int(i)]) for t in out for i in t["ids"]}},
    open(sys.argv[2], "w", encoding="utf-8"),
    ensure_ascii=False,
)
print("texts", len(out))
