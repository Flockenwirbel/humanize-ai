"""Step 2 of attrib.py: what do the top heads do? For the heads with the largest pair difference (attrib.json), on
matched pairs: per-token contribution to the layer-24 probe (z_t . (W_o^T w)[head]), which token types carry it on each
side, the positions with the largest contribution (with context), and where the head attends (attention to the first
token, to punctuation, mean distance, share inside the same clause).
usage (box): venv/bin/python heads.py train.jsonl run1 attrib.json heads.json   (env NPAIRS 40, NHEADS 10)
"""

import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
L, MAXLEN = 24, 1024
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="eager").to(dev).eval()
model.layers = model.layers[:L]
z = np.load(f"{sys.argv[2]}/probes.npz")
w = torch.tensor(z[f"w{L}"], device=dev, dtype=torch.float32)
att = json.load(open(sys.argv[3]))
heads = [(h["layer"], h["head"]) for h in att["top_heads"][: int(os.environ.get("NHEADS", 10))]]
NH, HD = model.config.num_attention_heads, model.config.head_dim
vo = {l: (model.layers[l].self_attn.o_proj.weight.float().T @ w).view(NH, HD) for l in {h[0] for h in heads}}
cap = {}
for l in vo:
    model.layers[l].self_attn.o_proj.register_forward_pre_hook(lambda m, a, l=l: cap.__setitem__(l, a[0][0].float()))
PUNCT = set("，。！？；：、…—“”‘’（）《》,.!?;:()\"'")


def kind(s):
    s = s.strip()
    if not s:
        return "space"
    if all(c in PUNCT for c in s):
        return "punct:" + s
    return "tok"


@torch.no_grad()
def run(text):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAXLEN).to(dev)
    out = model(**enc, output_attentions=True)
    ids = enc["input_ids"][0].tolist()
    toks = [tok.decode([i]) for i in ids]
    T = len(ids)
    is_p = torch.tensor([kind(t).startswith("punct") for t in toks], device=dev)
    clause = torch.cumsum(is_p.long(), 0)  # clause index of each token (punctuation closes a clause)
    res = {}
    for l, k in heads:
        c = (cap[l].view(T, NH, HD)[:, k] * vo[l][k]).sum(-1)  # (T,) per-token contribution
        A = out.attentions[l][0, k].float()  # (T, T)
        pos = torch.arange(T, device=dev)
        dist = (A * (pos[:, None] - pos[None, :]).clamp(min=0)).sum(1)
        same = (A * (clause[:, None] == clause[None, :])).sum(1)
        res[(l, k)] = {
            "c": c[1:].cpu().numpy(),
            "first": float(A[1:, 0].mean()),
            "punct": float((A[1:] * is_p[None, :]).sum(1).mean()),
            "dist": float(dist[1:].mean()),
            "same_clause": float(same[1:].mean()),
        }
    return toks[1:], res


rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
random.Random(1).shuffle(rows)
rows = rows[: int(os.environ.get("NPAIRS", 40))]
agg = {
    h: {
        s: {
            "by_kind": defaultdict(list),
            "top": [],
            "first": [],
            "punct": [],
            "dist": [],
            "same_clause": [],
            "mean": [],
        }
        for s in ("human", "ai")
    }
    for h in heads
}
for x in rows:
    for side, text in (("human", x["target"]), ("ai", x["input"])):
        toks, res = run(text)
        for h in heads:
            r, a = res[h], agg[h][side]
            a["mean"].append(float(r["c"].mean()))
            for key in ("first", "punct", "dist", "same_clause"):
                a[key].append(r[key])
            for t, v in zip(toks, r["c"]):
                a["by_kind"][kind(t) if kind(t) != "tok" else "tok"].append(float(v))
            for j in np.argsort(-np.abs(r["c"]))[:5]:
                a["top"].append(
                    (
                        float(r["c"][j]),
                        "".join(toks[max(0, j - 8) : j]) + "【" + toks[j] + "】" + "".join(toks[j + 1 : j + 4]),
                    )
                )
out = []
for h in heads:
    e = {"layer": h[0], "head": h[1]}
    for s in ("human", "ai"):
        a = agg[h][s]
        kinds = {k: (round(float(np.mean(v)), 4), len(v)) for k, v in a["by_kind"].items() if len(v) >= 30}
        e[s] = {
            "mean_contrib": round(float(np.mean(a["mean"])), 4),
            "attn_first": round(float(np.mean(a["first"])), 3),
            "attn_punct": round(float(np.mean(a["punct"])), 3),
            "attn_dist": round(float(np.mean(a["dist"])), 1),
            "attn_same_clause": round(float(np.mean(a["same_clause"])), 3),
            "by_kind": dict(sorted(kinds.items(), key=lambda kv: -abs(kv[1][0]))[:12]),
            "top": [t for t in sorted(a["top"], key=lambda t: -abs(t[0]))[:12]],
        }
    out.append(e)
    print(
        json.dumps(
            {
                "head": h,
                "human": {
                    k: e["human"][k]
                    for k in ("mean_contrib", "attn_first", "attn_punct", "attn_dist", "attn_same_clause")
                },
                "ai": {
                    k: e["ai"][k] for k in ("mean_contrib", "attn_first", "attn_punct", "attn_dist", "attn_same_clause")
                },
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
json.dump(out, open(sys.argv[4], "w"), ensure_ascii=False, indent=1)
