"""The heads that carry the DeepSeek reading forward (2026-12-10, box): joint patch of a head set vs random head sets, and what
those heads read inside the swapped DeepSeek sentence.
Same swap / readout setup as smell_patch.py (H = human text, Y = H with one DeepSeek group; probe at layer RL on the unchanged
tokens after the swap). (a) patch all heads in SET jointly at the downstream positions -> share of the shift restored;
(b) same for 3 random sets of equal size from the same layers; (c) attention of the SET heads from downstream positions in Y:
share of mass on the swapped sentence, and attention mass per token string inside it (vs the human sentence in H).
usage (box): venv/bin/python smell_heads.py locate_pairs.json locate_out.json out.json   (env SET "22:31,22:13,22:19,22:14,24:27", RL 30)
"""

import collections
import json
import os
import random
import re
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
RL = int(os.environ.get("RL", 30))
SET = [tuple(map(int, x.split(":"))) for x in os.environ.get("SET", "22:31,22:13,22:19,22:14,24:27").split(",")]
P = json.load(open(sys.argv[1], encoding="utf-8"))
R = json.load(open(sys.argv[2], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
model.layers = model.layers[:RL]
cfg = model.config
HD = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
NH = cfg.num_attention_heads


def norm(t):
    t = re.sub(r"\*\*|^#+\s*|^>\s*|^[-*]\s+|^\d+[.、]\s*", "", t, flags=re.M)
    t = re.sub(r"([。！？!?…”」）)：:；;，,、])\s*\n+\s*", r"\1", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    return re.sub(r"(?<=[一-鿿，。！？；：“”])\s+|\s+(?=[一-鿿，。！？；：“”])", "", t).strip()


def enc(text):
    e = tok(text, return_tensors="pt", truncation=True, max_length=2048, return_offsets_mapping=True)
    return e["input_ids"].cuda(), e["offset_mapping"][0, :, 0].numpy()


CACHE, PATCH = {}, {}
layers_used = sorted({l for l, _ in SET})


def head_hook(l):
    def hook(mod, args):
        x = args[0]
        if PATCH.get("record"):
            CACHE[l] = x.detach().clone()
        elif PATCH.get("heads"):
            hs = [h for ll, h in PATCH["heads"] if ll == l]
            if hs:
                x = x.clone()
                for h in hs:
                    s = slice(h * HD, (h + 1) * HD)
                    x[:, PATCH["pos_y"], s] = CACHE[l][:, PATCH["pos_h"], s]
                return (x,)
        return None

    return hook


for l in layers_used:
    model.layers[l].self_attn.o_proj.register_forward_pre_hook(head_hook(l))


@torch.no_grad()
def run(ids, attn=False):
    o = model(input_ids=ids, output_hidden_states=True, output_attentions=attn)
    return o.hidden_states[RL][0].float(), (o.attentions if attn else None)


tr = P["train"]
X = np.stack([run(enc(norm(t))[0])[0][1:].mean(0).cpu().numpy() for p in tr for t in (p["human"], p["ai"])])
mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=5000).fit((X - mu) / sd, np.r_[[1.0, 0.0] * len(tr)])
w = torch.tensor(clf.coef_[0] / sd, device="cuda", dtype=torch.float32)
rng = random.Random(0)
res, mass_ai, mass_h = [], collections.Counter(), collections.Counter()
cnt_ai, cnt_h = collections.Counter(), collections.Counter()
for r in R:
    G = r["groups"]
    th = "".join(g["human"] for g in G)
    pos = np.cumsum([0] + [len(g["human"]) for g in G])
    cand = [k for k, g in enumerate(G) if g["sim"] < 0.9 and 0 < k < len(G) * 0.6]
    for k in sorted(cand, key=lambda k: G[k]["inject"])[:1]:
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
        hh, att_h = run(ih, attn=True)
        s_h = float((hh[ph] @ w).sum())
        PATCH.clear()
        hy, att_y = run(iy, attn=True)
        s_y = float((hy[py] @ w).sum())

        def restored(heads):
            PATCH.clear()
            PATCH.update(heads=heads, pos_y=py, pos_h=ph)
            return (s_y - float((run(iy)[0][py] @ w).sum())) / (s_y - s_h)

        joint = restored(SET)
        rand = [restored([(l, rng.randrange(NH)) for l, _ in SET]) for _ in range(3)]
        # attention of SET heads from downstream positions
        sy = [j for j, o in enumerate(oy) if pos[k] <= o < pos[k] + len(g["ai"])]
        sh = [j for j, o in enumerate(oh) if pos[k] <= o < pos[k + 1]]
        share = []
        for l, h in SET:
            ay = att_y[l][0, h][py].float()  # downstream queries x keys
            ah = att_h[l][0, h][ph].float()
            share.append((float(ay[:, sy].sum(1).mean()), float(ah[:, sh].sum(1).mean())))
            for j in sy:
                t = tok.decode([int(iy[0, j])])
                mass_ai[t] += float(ay[:, j].sum())
                cnt_ai[t] += 1
            for j in sh:
                t = tok.decode([int(ih[0, j])])
                mass_h[t] += float(ah[:, j].sum())
                cnt_h[t] += 1
        res.append({"sid": r["source_id"], "k": k, "joint": joint, "random": rand, "share_on_sentence": share})
        print(r["source_id"], "joint", round(joint, 3), "random", [round(x, 3) for x in rand], flush=True)
        del att_h, att_y
        torch.cuda.empty_cache()
top = lambda M, C: sorted(((t, round(M[t] / C[t], 3), C[t]) for t in M if C[t] >= 5), key=lambda x: -x[1])[:40]  # noqa: E731
json.dump(
    {"set": SET, "res": res, "top_ai": top(mass_ai, cnt_ai), "top_h": top(mass_h, cnt_h)},
    open(sys.argv[3], "w"),
    ensure_ascii=False,
)
