"""Build repair-preference pairs from the repaired pool (docs/plans/repair-preference-plan.md, 2026-12-16).

Gates: repaired text exists; replaced or deleted characters <= 5 % of the original rewrite (insertions = restorations, allowed);
repaired length >= 0.85 x draft and >= the original rewrite. Writes DPO pairs and SFT rows (+ a 10 % val split for train/sft.py).
usage: python3 -m humanize.repair.build pool100.json fixed_dir out_dir
"""

import difflib
import json
import os
import sys
from pathlib import Path

pool = json.load(open(sys.argv[1], encoding="utf-8"))
fx, out = Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
keep, why = [], {}
for n, x in enumerate(pool):
    f = fx / f"{n:03d}.txt"
    if not f.exists():
        why["missing"] = why.get("missing", 0) + 1
        continue
    t = f.read_text(encoding="utf-8").strip()
    ops = difflib.SequenceMatcher(None, x["rewrite"], t, autojunk=False).get_opcodes()
    lost = sum(i2 - i1 for tag, i1, i2, _, _ in ops if tag in ("replace", "delete")) / len(x["rewrite"])
    ins = sum(j2 - j1 for tag, _, _, j1, j2 in ops if tag in ("insert", "replace"))
    L = len(t) / len(x["draft"])
    if lost > 0.05:
        why["changed > 5 %"] = why.get("changed > 5 %", 0) + 1
    elif L < float(os.environ.get("MINLEN", 0.85)):  # MINLEN=0 (2026-12-16 pilot): the 0.85 bar kept only 28 of 100
        why["length < 0.85"] = why.get("length < 0.85", 0) + 1
    elif len(t) < len(x["rewrite"]):
        why["shorter"] = why.get("shorter", 0) + 1
    elif t == x["rewrite"]:
        why["unchanged"] = why.get("unchanged", 0) + 1
    else:
        keep.append({"id": x["id"], "register": x["register"], "input": x["draft"], "chosen": t, "rejected": x["rewrite"],
                     "lost": round(lost, 4), "added_chars": ins, "len": round(L, 3)})
with open(out / "pairs.jsonl", "w", encoding="utf-8") as f:
    for p in keep:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
nv = max(1, len(keep) // 10)
for name, part in (("sft_train.jsonl", keep[nv:]), ("sft_val.jsonl", keep[:nv])):
    with open(out / name, "w", encoding="utf-8") as f:
        for p in part:
            f.write(json.dumps({"id": p["id"], "register": p["register"], "input": p["input"], "target": p["chosen"]},
                               ensure_ascii=False) + "\n")
print("pool", len(pool), "kept", len(keep), "dropped", why)
