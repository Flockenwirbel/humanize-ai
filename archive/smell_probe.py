"""Content-fixed "AI smell" probe on frozen Qwen3-4B (2026-12-10, box).

Two probes per layer on mean-pooled hidden states (first token excluded), texts normalized the same way (no markdown,
no line breaks):
  para  human original vs DeepSeek paraphrase of the SAME original (content fixed), non-eval pairs only
  prov  human vs DeepSeek corpus texts (different content), non-eval train split
Then every text set in sets.json is scored; output per set and probe: mean score, share of the draft->human gap
closed ((x - drafts) / (human - drafts)), and paired win rate vs the draft of the same source.
input sets.json: {"train_para": [{source_id, human, ai}], "train_prov": {"human": [...], "ai": [...]},
                  "score": {set_name: [{source_id, text}]}}   (score sets must include "human" and "drafts")
usage (box): venv/bin/python smell_probe.py sets.json out.json   (env MODEL, LAYERS 12,18,24, MAXLEN 1024, BS 8)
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
LAYERS = [int(x) for x in os.environ.get("LAYERS", "12,18,24").split(",")]
MAXLEN, BS = int(os.environ.get("MAXLEN", 1024)), int(os.environ.get("BS", 8))
S = json.load(open(sys.argv[1], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()


def norm(t):
    t = re.sub(r"\*\*|^#+\s*|^>\s*|^[-*]\s+|^\d+[.、]\s*", "", t, flags=re.M)
    t = re.sub(r"([。！？!?…”」）)：:；;，,、])\s*\n+\s*", r"\1", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    return re.sub(r"(?<=[一-鿿，。！？；：“”])\s+|\s+(?=[一-鿿，。！？；：“”])", "", t).strip()


@torch.no_grad()
def feats(texts):
    out = {L: np.zeros((len(texts), model.config.hidden_size), np.float32) for L in LAYERS}
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for k in range(0, len(order), BS):
        idx = order[k : k + BS]
        enc = tok(
            [norm(texts[i]) for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN
        ).to("cuda")
        hs = model(**enc, output_hidden_states=True).hidden_states
        m = enc["attention_mask"].clone()
        m[torch.arange(len(idx)), (m.cumsum(1) == 1).float().argmax(1)] = 0  # drop first real token
        m = m.unsqueeze(-1).float()
        for L in LAYERS:
            v = (hs[L].float() * m).sum(1) / m.sum(1)
            out[L][idx] = v.cpu().numpy()
    return out


tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tp = S["train_para"]
Fh, Fa = feats([p["human"] for p in tp]), feats([p["ai"] for p in tp])
Ph, Pa = feats(S["train_prov"]["human"]), feats(S["train_prov"]["ai"])
names = list(S["score"])
F = {n: feats([r["text"] for r in S["score"][n]]) for n in names}
res = {}
for L in LAYERS:
    for pname, (Xh, Xa) in {"para": (Fh[L], Fa[L]), "prov": (Ph[L], Pa[L])}.items():
        X = np.vstack([Xh, Xa])
        mu, sd = X.mean(0), X.std(0) + 1e-6
        y = np.r_[np.ones(len(Xh)), np.zeros(len(Xa))]
        clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=3000).fit((X - mu) / sd, y)
        sc = {n: clf.decision_function((F[n][L] - mu) / sd) for n in names}
        sid = {n: [r["source_id"] for r in S["score"][n]] for n in names}
        dmap = dict(zip(sid["drafts"], sc["drafts"]))
        h, d = sc["human"].mean(), sc["drafts"].mean()
        for n in names:
            pair = [s > dmap[k] for s, k in zip(sc[n], sid[n]) if k in dmap]
            res[f"L{L}/{pname}/{n}"] = {
                "mean": round(float(sc[n].mean()), 3),
                "gap_closed": round(float((sc[n].mean() - d) / (h - d)), 3),
                "beats_draft": round(float(np.mean(pair)), 3) if pair else None,
                "n": len(sc[n]),
                "per_text": [round(float(x), 3) for x in sc[n]],
            }
        print(
            f"L{L} {pname}: "
            + "  ".join(
                f"{n} {res[f'L{L}/{pname}/{n}']['mean']:+.2f} ({res[f'L{L}/{pname}/{n}']['gap_closed']:+.2f}"
                f"{'' if res[f'L{L}/{pname}/{n}']['beats_draft'] is None else ', win ' + str(res[f'L{L}/{pname}/{n}']['beats_draft'])})"
                for n in names
            ),
            flush=True,
        )
json.dump(res, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
