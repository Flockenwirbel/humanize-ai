"""Which layers carry the DeepSeek reading forward? Activation patching (2026-12-10, box).
Setup per swap: H = human text, Y = H with one aligned sentence group replaced by DeepSeek's version (smell_locate output).
Readout: content-fixed probe at layer RL (default 30) summed over the unchanged tokens AFTER the swap (aligned by offset),
S(Y) - S(H) = the downstream shift. Then, one layer at a time, the attention output / MLP output of Y at those downstream
positions is replaced by H's, or the residual stream entering layer l is replaced (all downstream positions);
restored = (S(Y) - S(Y patched)) / (S(Y) - S(H)).
usage (box): venv/bin/python smell_patch.py locate_pairs.json locate_out.json out.json   (env RL 30, PER_PAIR 2)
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
NL = RL


def norm(t):
    t = re.sub(r"\*\*|^#+\s*|^>\s*|^[-*]\s+|^\d+[.、]\s*", "", t, flags=re.M)
    t = re.sub(r"([。！？!?…”」）)：:；;，,、])\s*\n+\s*", r"\1", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    return re.sub(r"(?<=[一-鿿，。！？；：“”])\s+|\s+(?=[一-鿿，。！？；：“”])", "", t).strip()


def enc(text):
    e = tok(text, return_tensors="pt", truncation=True, max_length=2048, return_offsets_mapping=True)
    off = e.pop("offset_mapping")[0, :, 0].numpy()
    return e["input_ids"].cuda(), off


CACHE, PATCH = (
    {},
    {},
)  # CACHE[(kind, l)] = output tensor of the H run; PATCH = {"kind": ..., "l": ..., "pos_y": ..., "pos_h": ...}


def make_hook(kind, l):
    def hook(mod, args, out):
        o = out[0] if isinstance(out, tuple) else out
        if PATCH.get("record"):
            CACHE[(kind, l)] = o.detach().clone()
        elif PATCH.get("kind") == kind and PATCH.get("l") == l:
            o = o.clone()
            o[:, PATCH["pos_y"]] = CACHE[(kind, l)][:, PATCH["pos_h"]]
            return (o,) + tuple(out[1:]) if isinstance(out, tuple) else o
        return out

    return hook


def pre_hook(l):
    def hook(mod, args, kwargs):
        if PATCH.get("record"):
            CACHE[("resid", l)] = args[0].detach().clone() if args else kwargs["hidden_states"].detach().clone()
        elif PATCH.get("kind") == "resid" and PATCH.get("l") == l:
            h = (args[0] if args else kwargs["hidden_states"]).clone()
            h[:, PATCH["pos_y"]] = CACHE[("resid", l)][:, PATCH["pos_h"]]
            if args:
                return (h,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = h
            return args, kwargs
        return None

    return hook


HEADS = [
    int(x) for x in os.environ.get("HEADS", "").split(",") if x
]  # e.g. 22,24: per-head patching in these layers only
HD = (
    model.config.head_dim
    if hasattr(model.config, "head_dim")
    else model.config.hidden_size // model.config.num_attention_heads
)


def head_hook(l):
    def hook(mod, args):
        x = args[0]
        if PATCH.get("record"):
            CACHE[("head", l)] = x.detach().clone()
        elif PATCH.get("kind") == "head" and PATCH.get("l") == l:
            x = x.clone()
            s = slice(PATCH["h"] * HD, (PATCH["h"] + 1) * HD)
            x[:, PATCH["pos_y"], s] = CACHE[("head", l)][:, PATCH["pos_h"], s]
            return (x,)
        return None

    return hook


for l in HEADS:
    model.layers[l].self_attn.o_proj.register_forward_pre_hook(head_hook(l))
for l, layer in enumerate(model.layers):
    layer.self_attn.register_forward_hook(make_hook("attn", l))
    layer.mlp.register_forward_hook(make_hook("mlp", l))
    layer.register_forward_pre_hook(pre_hook(l), with_kwargs=True)


@torch.no_grad()
def last(ids):
    return model(input_ids=ids, output_hidden_states=True).hidden_states[RL][0].float()


tr = P["train"]
with torch.no_grad():
    X = np.stack([last(enc(norm(t))[0])[1:].mean(0).cpu().numpy() for p in tr for t in (p["human"], p["ai"])])
y = np.array([1.0, 0.0] * len(tr))
mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=5000).fit((X - mu) / sd, y)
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
        if len(ph) < 20:
            continue
        PATCH.clear()
        PATCH["record"] = True
        s_h = float((last(ih)[ph] @ w).sum())
        PATCH.clear()
        s_y = float((last(iy)[py] @ w).sum())
        rec = {
            "sid": r["source_id"],
            "k": k,
            "n_down": len(ph),
            "s_h": s_h,
            "s_y": s_y,
            "attn": [],
            "mlp": [],
            "resid": [],
            "heads": {},
        }
        for l in HEADS:
            rec["heads"][l] = []
            for hh in range(model.config.num_attention_heads):
                PATCH.clear()
                PATCH.update(kind="head", l=l, h=hh, pos_y=py, pos_h=ph)
                s = float((last(iy)[py] @ w).sum())
                rec["heads"][l].append((s_y - s) / (s_y - s_h))
        for kind in () if HEADS else ("attn", "mlp", "resid"):
            for l in range(NL):
                PATCH.clear()
                PATCH.update(kind=kind, l=l, pos_y=py, pos_h=ph)
                s = float((last(iy)[py] @ w).sum())
                rec[kind].append((s_y - s) / (s_y - s_h) if s_y != s_h else None)
        res.append(rec)
        print(
            r["source_id"],
            k,
            "shift",
            round(s_y - s_h, 1),
            {l: int(np.argmax(v)) for l, v in rec["heads"].items()}
            if HEADS
            else (
                "best attn L",
                int(np.argmax([x or 0 for x in rec["attn"]])),
                "best mlp L",
                int(np.argmax([x or 0 for x in rec["mlp"]])),
            ),
            flush=True,
        )
json.dump(res, open(sys.argv[3], "w"))
