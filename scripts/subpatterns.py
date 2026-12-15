"""Finer patterns (user 2026-12-07): split each of the 24 saved layer-24 clause groups (patterns_L24.json, 12 DeepSeek-ward,
12 human-ward) into sub-groups, and show every sub-group from both sides: example clauses from human texts and from AI
texts, and how often each side uses it.

1. clauses + clause vectors (layer 24, minus the text mean) for the test+extra texts of export.json, as reward.py build
2. tail clauses per side (DeepSeek-ward: lowest 5% of AI clauses; human-ward: top 5% of human clauses), assigned to the
   saved groups (centroids = mean of each group's saved example clauses)
3. k-means inside each group, K = clip(size // SUB_DIV, 2, 5)
4. every clause of both sides is assigned to its nearest sub-centroid (over all sub-groups) if the similarity is at least
   that sub-group's 10th-percentile member similarity; rate per 1000 chars by side; random examples per side
usage (box): venv/bin/python subpatterns.py export.json run1 out.json   (env SUB_DIV 100, NEX 8)
"""

import json
import os
import random
import re
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = os.environ.get("MODEL", "/root/work/models/Qwen3-4B")
MAXLEN, BS, L = 1024, 8, 24
CL = re.compile(r"[^，。！？；：、…—!?;:]+[，。！？；：、…—!?;:”」』]*")
SENT = re.compile(r"[^。！？\n]*[。！？\n]?")
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
model.layers = model.layers[: L + 1]
model = model.to(dev).eval()


@torch.no_grad()
def forward(texts):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")
    enc = {k: v.to(dev) for k, v in enc.items()}
    H = model(**enc, output_hidden_states=True).hidden_states[L].float()
    mask = enc["attention_mask"].clone()
    mask[torch.arange(len(texts)), mask.float().argmax(1)] = 0
    return H, mask.cpu().numpy(), offs


def sentence_of(text, a, b):
    for m in SENT.finditer(text):
        if m.start() <= a < max(m.end(), m.start() + 1):
            return m.group().strip()
    return text[a:b]


rows = json.load(open(sys.argv[1], encoding="utf-8"))
run, fout = sys.argv[2], sys.argv[3]
z = np.load(f"{run}/probes.npz")
w, b0 = torch.tensor(z[f"w{L}"], device=dev, dtype=torch.float32), float(z[f"b{L}"])
saved = json.load(open(f"{run}/patterns_L{L}.json", encoding="utf-8"))
idx = [i for i, r in enumerate(rows) if r["split"] in ("test", "extra")]
recs, vecs = [], []
order = sorted(idx, key=lambda i: len(rows[i]["text"]))
for k0 in range(0, len(order), BS):
    ids = order[k0 : k0 + BS]
    H, mk, offs = forward([rows[i]["text"] for i in ids])
    st = H @ w + b0
    for k, i in enumerate(ids):
        t = rows[i]["text"]
        pos = [p for p in range(H.shape[1]) if mk[k][p]]
        o = np.array([int(offs[k][p, 0]) for p in pos])
        hm = H[k][pos].mean(0)
        for mt in CL.finditer(t):
            sel = [pos[j] for j in np.where((o >= mt.start()) & (o < mt.end()))[0]]
            if len(sel) >= 3:
                recs.append((i, mt.group(), float(st[k][sel].mean()), mt.start(), mt.end()))
                vecs.append((H[k][sel].mean(0) - hm).half().cpu())
V = torch.nn.functional.normalize(torch.stack(vecs).float().to(dev), dim=1)
sc = np.array([r[2] for r in recs])
hum = np.array([rows[r[0]]["gen"] == "human" for r in recs])
txt = np.array([r[1] for r in recs])
chars = {
    s: sum(len(rows[i]["text"]) for i in idx if (rows[i]["gen"] == "human") == (s == "human")) for s in ("human", "ai")
}
print("clauses", len(recs), "chars", chars, flush=True)

sub_c, sub_meta = [], []
g = torch.Generator(device=dev).manual_seed(0)
for side, tailmask in (
    ("deepseek_ward", (~hum) & (sc <= np.quantile(sc[~hum], 0.05))),
    ("human_ward", hum & (sc >= np.quantile(sc[hum], 0.95))),
):
    msel = np.where(tailmask)[0]
    Z = V[torch.tensor(msel, device=dev)]
    groups = saved[side]
    C = torch.nn.functional.normalize(
        torch.stack(
            [
                Z[torch.tensor(np.isin(txt[msel], list(set(gr["central"]) | set(gr["random"]))), device=dev)].mean(0)
                for gr in groups
            ]
        ),
        dim=1,
    )
    a = (Z @ C.T).argmax(1).cpu().numpy()
    for gi in range(len(groups)):
        mem = np.where(a == gi)[0]
        Zg = Z[torch.tensor(mem, device=dev)]
        K = int(np.clip(len(mem) // int(os.environ.get("SUB_DIV", 100)), 2, 5))
        Cs = Zg[torch.randperm(len(mem), generator=g, device=dev)[:K]].clone()
        for _ in range(30):
            sa = (Zg @ Cs.T).argmax(1)
            Cs = torch.nn.functional.normalize(
                torch.stack([Zg[sa == j].mean(0) if (sa == j).any() else Cs[j] for j in range(K)]), dim=1
            )
        sim = Zg @ Cs.T
        sa = sim.argmax(1).cpu().numpy()
        for j in range(K):
            mj = sa == j
            if mj.sum() < 5:
                continue
            thr = float(np.quantile(sim[torch.tensor(mj, device=dev), j].cpu().numpy(), 0.10))
            sub_c.append(Cs[j])
            sub_meta.append(
                {
                    "side": side,
                    "group": gi,
                    "sub": j,
                    "tail_size": int(mj.sum()),
                    "thr": round(thr, 4),
                    "central": [txt[msel[mem[x]]] for x in np.argsort(-sim[:, j].cpu().numpy()) if sa[x] == j][:6],
                }
            )
SC = torch.stack(sub_c)
best, arg = [], []
for k0 in range(0, V.shape[0], 20000):
    s = V[k0 : k0 + 20000] @ SC.T
    m, ix = s.max(1)
    best.append(m.cpu().numpy())
    arg.append(ix.cpu().numpy())
best, arg = np.concatenate(best), np.concatenate(arg)
rng = random.Random(0)
NEX = int(os.environ.get("NEX", 8))
items = []
for f, mt in enumerate(sub_meta):
    has = np.where((arg == f) & (best >= mt["thr"]))[0]
    ex = {}
    for s, sm in (("human", hum[has]), ("ai", ~hum[has])):
        pick = list(has[sm])
        rng.shuffle(pick)
        ex[s] = [
            {
                "clause": recs[x][1],
                "sentence": sentence_of(rows[recs[x][0]]["text"], recs[x][3], recs[x][4]),
                "register": rows[recs[x][0]]["register"],
            }
            for x in pick[:NEX]
        ]
        mt[f"n_{s}"] = int(sm.sum())
        mt[f"rate_{s}"] = round(1000 * sm.sum() / chars[s], 3)
    mt["examples"] = ex
    items.append(mt)
    print(
        mt["side"],
        mt["group"],
        mt["sub"],
        mt["tail_size"],
        mt["n_human"],
        mt["n_ai"],
        mt["rate_human"],
        mt["rate_ai"],
        flush=True,
    )
json.dump({"layer": L, "chars": chars, "items": items}, open(fout, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("subgroups", len(items))
