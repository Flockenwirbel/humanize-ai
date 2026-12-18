"""Step 0 of docs/plans/detector-plan.md: collect the texts the five checks need -> data/detector/checks_in.json
Each row: {"id", "group", "text", ...}. Groups
  pair       same-content pairs (DeepSeek paraphrase or fact-checked sentence rewrite vs its human original); side
             human / ai; pair id; split train / val / test by source_id (70 / 15 / 15)
  noise      100 val pairs, both sides, each perturbed by dup / swap / typo (5 edits) and shuffle; base = pair row id
  degraded   v2 ep1/ep2, repetition penalty 1.05/1.10/1.20, list writer ep1 (samples 0-1) on the 40 eval drafts
  eval40     the 40 eval drafts, their human originals, SFT v1 and v3 (samples 0-1) -> checks 3 and 4
  other      Haiku texts (export.json split extra) and 200 human / 200 DeepSeek test texts of export.json
usage: python3 scripts/check_prep.py
"""

import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/detector"
OUT.mkdir(parents=True, exist_ok=True)
SCR = Path(
    "/private/tmp/claude-501/-Users-fedor-Campus-RL-project-humanize-ai/0794af99-761e-4887-ae7e-a32f6c628a47/scratchpad/rw"
)
CJK = re.compile(r"[一-鿿]")
COMMON = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经"


def split_of(s):
    h = int(hashlib.md5(s.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


def perturb(t, kind, rng, n=5):
    if kind == "shuffle":
        s = [x for x in re.findall(r"[^。！？]*[。！？]?", t) if x]
        rng.shuffle(s)
        return "".join(s)
    for _ in range(n):
        pos = [m.start() for m in CJK.finditer(t)]
        if len(pos) < 3:
            break
        i = rng.choice(pos[:-1])
        if kind == "dup":
            t = t[:i] + t[i] + t[i:]
        elif kind == "swap" and CJK.match(t[i + 1]):
            t = t[:i] + t[i + 1] + t[i] + t[i + 2 :]
        elif kind == "typo":
            t = t[:i] + rng.choice(COMMON) + t[i + 1 :]
    return t


pool = {}
for f in ("human_essay.jsonl", "human_zhihu_s3000.jsonl"):
    for r in map(json.loads, open(ROOT / "data/clf" / f, encoding="utf-8")):
        pool[r["source_id"]] = r
eval_src = {i["source_id"] for i in json.load(open(ROOT / "data/oracle40/items.json", encoding="utf-8"))}
rows, pairs = [], []


def add(**r):
    r["id"] = len(rows)
    rows.append(r)
    return r["id"]


# same-content pairs
for f, kind in (("train.jsonl", "para"), ("val.jsonl", "para")):
    for x in map(json.loads, open(ROOT / "data/sft" / f, encoding="utf-8")):
        pairs.append((kind, x["source_id"], x["register"], x["target"], x["input"]))
bold = {json.loads(l)["source_id"]: json.loads(l)["text"] for l in open(ROOT / "data/sft/bold.jsonl", encoding="utf-8")}
for x in map(json.loads, open(ROOT / "data/sft/train_v3.jsonl", encoding="utf-8")):
    if x["source_id"] in bold and x["input"] == bold[x["source_id"]]:
        pairs.append(("bold", x["source_id"], x["register"], x["target"], x["input"]))
for x in map(json.loads, open(ROOT / "data/sft/val_v3.jsonl", encoding="utf-8")):
    if x["source_id"] in bold and x["input"] == bold[x["source_id"]]:
        pairs.append(("bold", x["source_id"], x["register"], x["target"], x["input"]))
pair_ids = []
for p, (kind, s, rg, h, a) in enumerate(pairs):
    if s in eval_src:
        continue
    sp = split_of(s)
    hi = add(group="pair", pair=p, side="human", kind=kind, source_id=s, register=rg, split=sp, text=h)
    ai = add(group="pair", pair=p, side="ai", kind=kind, source_id=s, register=rg, split=sp, text=a)
    pair_ids.append((sp, hi, ai))

# noise variants on 100 val pairs
rng = random.Random(0)
val = [x for x in pair_ids if x[0] == "val"]
rng.shuffle(val)
for _, hi, ai in val[:100]:
    for base in (hi, ai):
        for k in ("dup", "swap", "typo", "shuffle"):
            add(
                group="noise",
                base=base,
                kind=k,
                side=rows[base]["side"],
                register=rows[base]["register"],
                text=perturb(rows[base]["text"], k, random.Random(base * 7 + len(k))),
            )

# degraded writer outputs and the eval drafts
base40 = json.load(open(SCR / "scored40_gated.json", encoding="utf-8"))
for r in base40:
    if r["arm"] in ("draft", "human"):
        add(group="eval40", arm=r["arm"], source_id=r["source_id"], register=r["register"], text=r["text"])
for f, arm, grp in (
    ("scored_v2e1.json", "v2e1", "degraded"),
    ("scored_v2e2.json", "v2e2", "degraded"),
    ("scored_rp105.json", "rp105", "degraded"),
    ("scored_rp110.json", "rp110", "degraded"),
    ("scored_rp120.json", "rp120", "degraded"),
    ("scored_lwe1.json", "lwe1", "degraded"),
    ("scored_s2.json", "v1", "eval40"),
    ("scored_v3e2.json", "v3", "eval40"),
):
    for r in json.load(open(SCR / f, encoding="utf-8")):
        if r["sample"] < 2:
            add(
                group=grp,
                arm=arm,
                sample=r["sample"],
                source_id=r["source_id"],
                register=r["register"],
                text=r["text"],
                finish=r.get("finish", "stop"),
            )

# another generator, and general test texts
exp = json.load(open(ROOT / "data/probe/export.json", encoding="utf-8"))
hz = [r for r in exp if r["split"] == "test" and r["gen"] == "human"]
dz = [r for r in exp if r["split"] == "test" and r["gen"] == "deepseek"]
random.Random(1).shuffle(hz)
random.Random(2).shuffle(dz)
for r in [r for r in exp if r["split"] == "extra"] + hz[:200] + dz[:200]:
    add(group="other", gen=r["gen"], register=r["register"], text=r["text"])

json.dump(rows, open(OUT / "checks_in.json", "w", encoding="utf-8"), ensure_ascii=False)
from collections import Counter

print(
    len(rows),
    Counter(r["group"] for r in rows),
    Counter((r.get("split"), r.get("kind")) for r in rows if r["group"] == "pair"),
)
