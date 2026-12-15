"""Causal test of the heads finding (2026-12-07): do small errors push a DeepSeek text toward human, and through which
heads? On DeepSeek paraphrases (data/sft/train.jsonl inputs) apply one perturbation at a time and measure the layer-24
probe text score and the contribution of the top heads of attrib.json; also the reverse on the human originals.
perturbations (N edits each, env N 5): dup = double a CJK char (的的); swap = swap two adjacent CJK chars;
typo = replace a CJK char by a random common char; shuffle = shuffle sentences (order only, no errors).
usage (box): venv/bin/python perturb.py train.jsonl run1 attrib.json perturb.json   (env NPAIRS 40)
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
L, MAXLEN, N = 24, 1024, int(os.environ.get("N", 5))
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
model.layers = model.layers[:L]
z = np.load(f"{sys.argv[2]}/probes.npz")
w, b0 = torch.tensor(z[f"w{L}"], device=dev, dtype=torch.float32), float(z[f"b{L}"])
heads = [(h["layer"], h["head"]) for h in json.load(open(sys.argv[3]))["top_heads"][:8]]
NH, HD = model.config.num_attention_heads, model.config.head_dim
vo = {l: (model.layers[l].self_attn.o_proj.weight.float().T @ w).view(NH, HD) for l in {h[0] for h in heads}}
cap = {}
for l in vo:
    model.layers[l].self_attn.o_proj.register_forward_pre_hook(lambda m, a, l=l: cap.__setitem__(l, a[0][0].float()))
CJK = re.compile(r"[一-鿿]")
COMMON = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处理府研质"


def perturb(t, kind, rng):
    if kind == "shuffle":
        s = [x for x in re.findall(r"[^。！？]*[。！？]?", t) if x]
        rng.shuffle(s)
        return "".join(s)
    pos = [m.start() for m in CJK.finditer(t)]
    for _ in range(N):
        if len(pos) < 3:
            break
        i = rng.choice(pos[:-1])
        if kind == "dup":
            t = t[:i] + t[i] + t[i:]
        elif kind == "swap" and CJK.match(t[i + 1]):
            t = t[:i] + t[i + 1] + t[i] + t[i + 2 :]
        elif kind == "typo":
            t = t[:i] + rng.choice(COMMON) + t[i + 1 :]
        pos = [m.start() for m in CJK.finditer(t)]
    return t


@torch.no_grad()
def score(text):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAXLEN).to(dev)
    out = model(**enc, output_hidden_states=True)
    h = out.hidden_states[L][0].float()[1:]
    T = enc["input_ids"].shape[1]
    hc = {f"L{l}H{k}": float((cap[l].view(T, NH, HD)[1:, k] * vo[l][k]).sum(-1).mean()) for l, k in heads}
    return float((h @ w).mean()) + b0, hc


rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
random.Random(2).shuffle(rows)
rows = rows[: int(os.environ.get("NPAIRS", 40))]
KINDS = ("dup", "swap", "typo", "shuffle")
res = {s: {k: [] for k in ("orig",) + KINDS} for s in ("ai", "human")}
hres = {s: {k: [] for k in ("orig",) + KINDS} for s in ("ai", "human")}
for j, x in enumerate(rows):
    rng = random.Random(j)
    for side, t in (("ai", x["input"]), ("human", x["target"])):
        for k in ("orig",) + KINDS:
            s, hc = score(t if k == "orig" else perturb(t, k, rng))
            res[side][k].append(s)
            hres[side][k].append(hc)
gap = float(np.mean(res["human"]["orig"]) - np.mean(res["ai"]["orig"]))
out = {"pairs": len(rows), "edits": N, "gap": round(gap, 3), "score": {}, "heads": {}}
for side in ("ai", "human"):
    o = np.array(res[side]["orig"])
    out["score"][side] = {
        k: {
            "mean": round(float(np.mean(res[side][k])), 3),
            "shift": round(float(np.mean(np.array(res[side][k]) - o)), 3),
            "share_of_gap": round(float(np.mean(np.array(res[side][k]) - o)) / gap, 3),
        }
        for k in ("orig",) + KINDS
    }
    out["heads"][side] = {
        k: {
            h: round(float(np.mean([d[h] for d in hres[side][k]]) - np.mean([d[h] for d in hres[side]["orig"]])), 3)
            for h in hres[side]["orig"][0]
        }
        for k in KINDS
    }
json.dump(out, open(sys.argv[4], "w"), indent=1)
print(json.dumps(out["score"], indent=1))
print(json.dumps(out["heads"]["ai"], indent=1))
