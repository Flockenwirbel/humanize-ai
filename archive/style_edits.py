"""Which visible DeepSeek habits does Qwen's human/DeepSeek representation respond to? (2026-12-07)
On DeepSeek drafts apply one meaning-preserving edit type at a time and measure the layer-24 probe text score shift,
as a share of the draft -> human-original gap of the same texts. Shift per text (all texts) and per edited text.
edits
  habits   delete every clause that matches one of the 7 该改 habit regexes (reward.py HABITS)
  ctrl     delete as many random clauses as `habits` deleted in that text (deletion control)
  merge    join two short sentences (< 15 chars each) with ，instead of 。 (fewer clipped beats)
  dash     —— -> ，        colon   ： -> ，
  typo     5 random character replacements (the irregularity reference of perturb.py)
usage (box): venv/bin/python style_edits.py edit_in.json run1 style_edits.json
"""

import json
import random
import re
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL, L, MAXLEN = "/root/work/models/Qwen3-4B", 24, 1024
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
model.layers = model.layers[:L]
z = np.load(f"{sys.argv[2]}/probes.npz")
w, b0 = torch.tensor(z[f"w{L}"], device=dev, dtype=torch.float32), float(z[f"b{L}"])
HABITS = [
    r"这(句)?话听着",
    r"(这件事|这东西|这地方|这事儿?)[，,]",
    r"((放|摆|拼)(在)?一(起|块儿?)(看)?|拼起来)[，,]",
    r"(^|[，。；！？“])(这)?不是[^，。；！？]{1,8}[，。；]",
    r"(这句话|这话|这段话|这四个字)[^。！？]{0,6}(记了|读了|读过|抄|信)",
    r"别(把|光|用|急着)",
    r"(^|[，。；！？“])[^，。；！？不]{1,3}不算?(多|少|大|小|高|低|贵|长|短|快|慢|重|难|远)[，,]",
]
CL = re.compile(r"[^，。！？；：、…—!?;:]+[，。！？；：、…—!?;:”」』]*")
CJK = re.compile(r"[一-鿿]")
COMMON = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经"


def clauses(t):
    return [(m.start(), m.end()) for m in CL.finditer(t)]


def drop(t, spans):
    keep, last = [], 0
    for a, b in sorted(spans):
        keep.append(t[last:a])
        last = b
    keep.append(t[last:])
    return "".join(keep)


def habit_spans(t):
    cs = clauses(t)
    hit = set()
    for p in HABITS:
        for m in re.finditer(p, t):
            k = m.start() + (1 if m.group(0)[:1] in "，。；！？“" else 0)
            for j, (a, b) in enumerate(cs):
                if a <= k < b:
                    hit.add(j)
    return [cs[j] for j in hit]


def edit(t, kind, rng):
    if kind == "habits":
        s = habit_spans(t)
        return drop(t, s), len(s)
    if kind == "ctrl":
        n = len(habit_spans(t))
        cs = clauses(t)
        return (drop(t, rng.sample(cs, n)), n) if n and len(cs) > n else (t, 0)
    if kind == "merge":
        sents = [s for s in re.split(r"(?<=。)", t) if s]
        out, n, prev_short = [], 0, False
        for s in sents:
            short = s.endswith("。") and len(s) < 15 and "\n" not in s
            if out and prev_short and short:
                out[-1] = out[-1][:-1] + "，" + s  # join this short sentence to the previous short one
                n += 1
                prev_short = False
            else:
                out.append(s)
                prev_short = short
        return "".join(out), n
    if kind == "dash":
        return t.replace("——", "，"), t.count("——")
    if kind == "colon":
        return t.replace("：", "，"), t.count("：")
    if kind == "typo":
        pos = [m.start() for m in CJK.finditer(t)]
        for i in rng.sample(pos, min(5, len(pos))):
            t = t[:i] + rng.choice(COMMON) + t[i + 1 :]
        return t, 5


@torch.no_grad()
def score(text):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAXLEN).to(dev)
    h = model(**enc, output_hidden_states=True).hidden_states[L][0].float()[1:]
    return float((h @ w).mean()) + b0


rows = json.load(open(sys.argv[1], encoding="utf-8"))
KINDS = ("habits", "ctrl", "merge", "dash", "colon", "typo")
res = {rg: {"gap": [], **{k: [] for k in KINDS}} for rg in ("essay", "zhihu")}
for j, x in enumerate(rows):
    rng = random.Random(j)
    d0 = score(x["draft"])
    res[x["register"]]["gap"].append(score(x["human"]) - d0)
    for k in KINDS:
        t, n = edit(x["draft"], k, rng)
        res[x["register"]][k].append((score(t) - d0 if n else 0.0, n, len(x["draft"])))
out = {}
for rg, v in res.items():
    gap = float(np.mean(v["gap"]))
    out[rg] = {"texts": len(v["gap"]), "gap": round(gap, 2)}
    for k in KINDS:
        sh = np.array([a for a, n, c in v[k]])
        ns = np.array([n for a, n, c in v[k]])
        ed = ns > 0
        out[rg][k] = {
            "texts_edited": int(ed.sum()),
            "edits_per_1000_chars": round(float(ns.sum() / sum(c for a, n, c in v[k]) * 1000), 2),
            "shift_all": round(float(sh.mean()), 3),
            "share_of_gap_all": round(float(sh.mean()) / gap, 3),
            "shift_edited": round(float(sh[ed].mean()), 3) if ed.any() else None,
            "shift_per_edit": round(float(sh[ed].sum() / ns[ed].sum()), 3) if ed.any() else None,
        }
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(json.dumps(out, indent=1))
