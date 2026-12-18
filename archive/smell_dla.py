"""Where is the DeepSeek signal written? Direct per-component decomposition of the readout (2026-12-10, box).
The residual stream at layer RL is embedding + sum of every attention and MLP output below it, so the content-fixed probe
score (linear, layer RL) of any token splits exactly into per-component parts. Swap setup as smell_patch.py: H = human text,
Y = H with one DeepSeek group. For the swapped sentence (local: Y's DeepSeek tokens vs H's human tokens, summed) and for the
unchanged tokens after it (downstream, aligned), each component's share of the score difference Y - H.
usage (box): venv/bin/python smell_dla.py locate_pairs.json locate_out.json out.json   (env RL 30, PER_PAIR 2)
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
RL, PER = int(os.environ.get("RL", 30)), int(os.environ.get("PER_PAIR", 2))
P = json.load(open(sys.argv[1], encoding="utf-8"))
R = json.load(open(sys.argv[2], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
model.layers = model.layers[:RL]
OUT = {}


def norm(t):
    t = re.sub(r"\*\*|^#+\s*|^>\s*|^[-*]\s+|^\d+[.、]\s*", "", t, flags=re.M)
    t = re.sub(r"([。！？!?…”」）)：:；;，,、])\s*\n+\s*", r"\1", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    return re.sub(r"(?<=[一-鿿，。！？；：“”])\s+|\s+(?=[一-鿿，。！？；：“”])", "", t).strip()


def hook(name):
    def f(mod, args, out):
        OUT[name] = (out[0] if isinstance(out, tuple) else out).detach()

    return f


model.embed_tokens.register_forward_hook(hook("emb"))
for l, layer in enumerate(model.layers):
    layer.self_attn.register_forward_hook(hook(f"a{l}"))
    layer.mlp.register_forward_hook(hook(f"m{l}"))
NAMES = ["emb"] + [f"{k}{l}" for l in range(RL) for k in ("a", "m")]


def enc(text):
    e = tok(text, return_tensors="pt", truncation=True, max_length=2048, return_offsets_mapping=True)
    return e["input_ids"].cuda(), e["offset_mapping"][0, :, 0].numpy()


@torch.no_grad()
def resid(ids):
    """pre-norm residual stream after RL layers = exact sum of the components (HF's last hidden state is normed)"""
    model(input_ids=ids)
    return sum(OUT[n][0].float() for n in NAMES)


@torch.no_grad()
def comps(ids, w):
    """per component: probe projection per token (component output . w); also the full pre-norm state"""
    h = resid(ids)
    return {n: (OUT[n][0].float() @ w) for n in NAMES}, h


tr = P["train"]
with torch.no_grad():
    X = np.stack([resid(enc(norm(t))[0])[1:].mean(0).cpu().numpy() for p in tr for t in (p["human"], p["ai"])])
mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=5000).fit((X - mu) / sd, np.r_[[1.0, 0.0] * len(tr)])
w = torch.tensor(clf.coef_[0] / sd, device="cuda", dtype=torch.float32)
res = []
for r in R:
    G = r["groups"]
    th = "".join(g["human"] for g in G)
    pos = np.cumsum([0] + [len(g["human"]) for g in G])
    cand = [k for k, g in enumerate(G) if g["sim"] < 0.9 and 0 < k < len(G) * 0.6]
    for k in sorted(cand, key=lambda k: G[k]["inject"])[:PER]:
        g = G[k]
        ty = th[: pos[k]] + g["ai"] + th[pos[k + 1] :]
        ih, oh = enc(th)
        iy, oy = enc(ty)
        shift = len(g["ai"]) - len(g["human"])
        my = {int(o): j for j, o in enumerate(oy)}
        ph, py = [], []
        for j, o in enumerate(oh):
            if o >= pos[k + 1] + 2 and int(o) + shift in my and int(ih[0, j]) == int(iy[0, my[int(o) + shift]]):
                ph.append(j)
                py.append(my[int(o) + shift])
        lh = [j for j, o in enumerate(oh) if pos[k] <= o < pos[k + 1]]
        ly = [j for j, o in enumerate(oy) if pos[k] <= o < pos[k] + len(g["ai"])]
        ch, hh = comps(ih, w)
        cy, hy = comps(iy, w)
        rec = {
            "sid": r["source_id"],
            "k": k,
            "human": g["human"],
            "ai": g["ai"],
            "local_total": float((hy[ly] @ w).sum() - (hh[lh] @ w).sum()),
            "down_total": float((hy[py] @ w).sum() - (hh[ph] @ w).sum()),
            "local": {n: float(cy[n][ly].sum() - ch[n][lh].sum()) for n in NAMES},
            "down": {n: float(cy[n][py].sum() - ch[n][ph].sum()) for n in NAMES},
            "local_tokens_ai": [
                [
                    tok.decode([int(iy[0, j])]),
                    float(sum(cy[n][j] for n in NAMES if n[0] == "m" and int(n[1:]) >= 22)),
                    float(sum(cy[n][j] for n in NAMES)),
                ]
                for j in ly
            ],
            "local_tokens_h": [
                [
                    tok.decode([int(ih[0, j])]),
                    float(sum(ch[n][j] for n in NAMES if n[0] == "m" and int(n[1:]) >= 22)),
                    float(sum(ch[n][j] for n in NAMES)),
                ]
                for j in lh
            ],
        }  # [token, late-MLP (22+) part, total]
        chk = sum(rec["local"].values())
        res.append(rec)
        print(
            r["source_id"],
            k,
            "local",
            round(rec["local_total"], 1),
            "sum of parts",
            round(chk, 1),
            "down",
            round(rec["down_total"], 1),
            flush=True,
        )
json.dump({"names": NAMES, "res": res}, open(sys.argv[3], "w"), ensure_ascii=False)
