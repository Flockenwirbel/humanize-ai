"""What inside Qwen3-4B writes the human/DeepSeek difference? (user 2026-12-07)

The layer-24 residual h24 = embedding + sum over layers 0-23 of (attention output + MLP output). The probe score
s_t = h24_t . w + b is linear in h24, so it splits exactly into contributions:
  embedding: e_t . w
  head (l, k): z_lk,t . (W_o,l^T w)[k]        z = input of o_proj, k-th 128-dim slice (Qwen3 o_proj has no bias)
  neuron (l, n): a_ln,t * (W_down,l^T w)[n]   a = input of down_proj
Per text: mean over tokens (first token excluded, as the probe). Matched pairs (DeepSeek paraphrase vs its own human
original, data/sft/train.jsonl) cancel topic; per pair diff = human - DeepSeek.
Also: per-layer probe (6/12/18/24/30/36) pair accuracy and margin on the same pairs.
out: attrib.json  (components ranked by mean pair diff, with share of the total gap and the share of pairs where the
component points the same way)
usage (box): venv/bin/python attrib.py train.jsonl run1 attrib.json   (env NPAIRS 200, MAXLEN 1024)
"""

import json
import os
import random
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
MAXLEN, L = int(os.environ.get("MAXLEN", 1024)), 24
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
z = np.load(f"{sys.argv[2]}/probes.npz")
w = torch.tensor(z[f"w{L}"], device=dev, dtype=torch.float32)
b0 = float(z[f"b{L}"])
NH, HD = model.config.num_attention_heads, model.config.head_dim
vo = [(model.layers[l].self_attn.o_proj.weight.float().T @ w) for l in range(L)]  # (NH*HD,)
vd = [(model.layers[l].mlp.down_proj.weight.float().T @ w) for l in range(L)]  # (9728,)
cap = {}


def pre(name):
    def f(mod, args):
        cap[name] = args[0][0].float()

    return f


for l in range(L):
    model.layers[l].self_attn.o_proj.register_forward_pre_hook(pre(("o", l)))
    model.layers[l].mlp.down_proj.register_forward_pre_hook(pre(("d", l)))
probes = {
    k: (torch.tensor(z[f"w{k}"], device=dev, dtype=torch.float32), float(z[f"b{k}"])) for k in (6, 12, 18, 24, 30, 36)
}


@torch.no_grad()
def contrib(text):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAXLEN).to(dev)
    out = model(**enc, output_hidden_states=True)
    T = enc["input_ids"].shape[1]
    m = torch.ones(T, dtype=torch.bool, device=dev)
    m[0] = False
    hs = out.hidden_states
    emb = float((hs[0][0].float()[m] @ w).mean())
    heads = torch.stack(
        [(cap[("o", l)][m].view(-1, NH, HD) * vo[l].view(NH, HD)).sum(-1).mean(0) for l in range(L)]
    )  # (L, NH)
    neur = torch.stack([(cap[("d", l)][m] * vd[l]).mean(0) for l in range(L)])  # (L, 9728)
    score = float((hs[L][0].float()[m] @ w).mean()) + b0
    lay = {}
    for k, (wk, bk) in probes.items():
        h = hs[k][0].float() if k < len(hs) - 1 else hs[k][0].float()  # last entry is normed, as in probe.py
        lay[k] = float((h[m] @ wk).mean()) + bk
    return emb, heads, neur, score, lay


rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
random.Random(0).shuffle(rows)
rows = rows[: int(os.environ.get("NPAIRS", 200))]
dH, dN, dE, gaps, agreeH, agreeN = [], None, [], [], None, None
lay_d = {k: [] for k in probes}
check = []
for i, x in enumerate(rows):
    eh, hh, nh, sh, lh = contrib(x["target"])  # human original
    ea, ha, na, sa, la = contrib(x["input"])  # DeepSeek paraphrase
    d_h, d_n = (hh - ha), (nh - na)
    dH.append(d_h.cpu())
    dN = d_n.clone() if dN is None else dN + d_n
    agreeN = (d_n > 0).float() if agreeN is None else agreeN + (d_n > 0).float()
    dE.append(eh - ea)
    gaps.append(sh - sa)
    for k in probes:
        lay_d[k].append(lh[k] - la[k])
    check.append(abs((eh + float(hh.sum()) + float(nh.sum()) + b0) - sh))
    if i % 50 == 0:
        print(i, "gap", round(sh - sa, 2), "sum check", round(check[-1], 4), flush=True)
n = len(rows)
gap = float(np.mean(gaps))
H = torch.stack(dH)  # (n, L, NH)
Hm, Hagree = H.mean(0), (H > 0).float().mean(0)
Nm, Nagree = dN / n, agreeN / n
layer_attn = Hm.sum(1).tolist()
layer_mlp = Nm.sum(1).tolist()
top_heads = sorted(((l, k) for l in range(L) for k in range(NH)), key=lambda p: -abs(float(Hm[p])))[:40]
flat = Nm.flatten()
top_n = torch.argsort(-flat.abs())[:200].tolist()
res = {
    "pairs": n,
    "mean_gap": round(gap, 3),
    "pair_acc_L24": float(np.mean(np.array(gaps) > 0)),
    "max_sum_check_error": round(max(check), 5),
    "embedding": round(float(np.mean(dE)), 3),
    "per_layer": [{"layer": l, "attn": round(layer_attn[l], 3), "mlp": round(layer_mlp[l], 3)} for l in range(L)],
    "probe_layers": {
        k: {"pair_acc": float(np.mean(np.array(v) > 0)), "mean_margin": round(float(np.mean(v)), 3)}
        for k, v in lay_d.items()
    },
    "top_heads": [
        {
            "layer": l,
            "head": k,
            "diff": round(float(Hm[l, k]), 4),
            "share": round(float(Hm[l, k]) / gap, 4),
            "agree": round(float(Hagree[l, k]), 3),
        }
        for l, k in top_heads
    ],
    "top_neurons": [
        {
            "layer": j // Nm.shape[1],
            "neuron": j % Nm.shape[1],
            "diff": round(float(flat[j]), 4),
            "share": round(float(flat[j]) / gap, 4),
            "agree": round(float(Nagree.flatten()[j]), 3),
        }
        for j in top_n
    ],
}
# concentration: how many components (heads + neurons, by |diff|) are needed for 50% / 80% / 100% of the gap
allc = torch.cat([Hm.flatten(), Nm.flatten().cpu() if Nm.is_cuda else Nm.flatten()]).float()
allc = allc.cpu()
srt = torch.sort(allc, descending=True).values
cs = torch.cumsum(srt, 0)
res["concentration"] = {f"{p}%": int((cs < p / 100 * float(allc.sum())).sum()) + 1 for p in (25, 50, 80)}
res["components_total"] = int(allc.numel())
res["sum_positive"] = round(float(allc[allc > 0].sum()), 3)
res["sum_negative"] = round(float(allc[allc < 0].sum()), 3)
json.dump(res, open(sys.argv[3], "w"), indent=1)
print(
    json.dumps(
        {
            k: res[k]
            for k in (
                "pairs",
                "mean_gap",
                "pair_acc_L24",
                "max_sum_check_error",
                "embedding",
                "probe_layers",
                "concentration",
                "components_total",
                "sum_positive",
                "sum_negative",
            )
        },
        indent=1,
    )
)
