"""Step 1 of docs/plans/detector-plan.md: training texts for the paired probe, appended to the step-0 rows
(data/detector/checks_in.json keeps its ids, so check_eval.py works unchanged on the first n rows).
New groups
  aug       every train-split pair, both sides, one noisy copy each: 0-5 random dup / swap / typo edits, and a sentence
            shuffle with probability 0.2 (independent per side), so noise carries no label
  shufh     every train-split human text with its sentences shuffled (degraded human)
  degdraft  300 training drafts (data/detector/deg_drafts.json) and their degraded outputs
  degtrain  v2 ep2 and v2 ep2 + repetition penalty 1.10 outputs on those drafts (data/detector/deg_v2.json, deg_rp110.json)
usage: python3 scripts/step1_prep.py   -> data/detector/step1_in.json
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from check_prep import perturb  # noqa: E402  (module runs its own build on import only via __main__-less code; see below)

D = ROOT / "data/detector"
rows = json.load(open(D / "checks_in.json", encoding="utf-8"))
n0 = len(rows)


def add(**r):
    r["id"] = len(rows)
    rows.append(r)
    return r["id"]


rng = random.Random(11)
for r in rows[:n0]:
    if r["group"] == "pair" and r["split"] == "train":
        t = r["text"]
        for _ in range(rng.randint(0, 5)):
            t = perturb(t, rng.choice(("dup", "swap", "typo")), rng, n=1)
        if rng.random() < 0.2:
            t = perturb(t, "shuffle", rng)
        add(group="aug", base=r["id"], pair=r["pair"], side=r["side"], split="train", register=r["register"], text=t)
        if r["side"] == "human":
            add(
                group="shufh",
                base=r["id"],
                split="train",
                register=r["register"],
                text=perturb(r["text"], "shuffle", rng),
            )
drafts = {x["source_id"]: x for x in json.load(open(D / "deg_drafts.json", encoding="utf-8"))}
did = {s: add(group="degdraft", source_id=s, register=x["register"], text=x["text"]) for s, x in drafts.items()}
for f, arm in (("deg_v2.json", "v2"), ("deg_rp110.json", "rp110")):
    for x in json.load(open(D / f, encoding="utf-8")):
        add(
            group="degtrain",
            arm=arm,
            draft=did[x["source_id"]],
            source_id=x["source_id"],
            register=x["register"],
            finish=x.get("finish"),
            text=x["text"],
        )
json.dump(rows, open(D / "step1_in.json", "w", encoding="utf-8"), ensure_ascii=False)
from collections import Counter

print(n0, len(rows), Counter(r["group"] for r in rows[n0:]))
