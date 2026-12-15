"""Reading set for the user (2026-12-12): eval drafts vs SFT run3 ep3 rewrites, blind pairs in the workbench (/#/label).
12 distinct eval drafts, one rewrite each: 6 that Sol passed (score >= 7 and gist kept), 6 that Sol failed (score <= 5);
both registers. Sol's verdicts go to meta only, never to the page.
usage: uv run python scripts/pp_sft3.py [set_name]   (default sft3-read)
"""

import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1] if len(sys.argv) > 1 else "sft3-read"
T = {json.loads(l)["source_id"]: json.loads(l) for l in open(ROOT / "data/tuples.jsonl", encoding="utf-8")}
E = ROOT / "data/dpo/r1/ev4"
A = {json.loads(l)["id"]: json.loads(l) for l in open(E / "abs.jsonl", encoding="utf-8")}
M = {json.loads(l)["id"]: json.loads(l) for l in open(E / "gist.jsonl", encoding="utf-8")}
X = {x["id"]: x["text"] for x in json.load(open(E / "abs_in_s3.json", encoding="utf-8"))}
ids = [i for i in X if i.startswith("s3ep3|")]
rng = random.Random(12)
rng.shuffle(ids)
pick, used = [], set()
for want, n in (("pass", 6), ("fail", 6)):
    k = 0
    for reg, quota in (("essay", 2), ("zhihu", n - 2)):
        got = 0
        for i in ids:
            s = i.split("|")[1]
            ok = A[i]["score"] >= 7 and M[i]["same"]
            if s in used or T[s]["register"] != reg or (want == "pass") != ok or (want == "fail" and A[i]["score"] > 5):
                continue
            pick.append((i, want))
            used.add(s)
            got += 1
            if got == quota:
                break
rng.shuffle(pick)
c = sqlite3.connect(ROOT / "data/workbench.db")
if c.execute("SELECT COUNT(*) FROM para_pairs WHERE set_name = ?", (name,)).fetchone()[0]:
    sys.exit(f"set {name} already exists")
for i, want in pick:
    s = i.split("|")[1]
    meta = {
        "source_id": s,
        "register": T[s]["register"],
        "sample": i,
        "sol_score": A[i]["score"],
        "gist": M[i]["same"],
        "sol": want,
    }
    c.execute(
        "INSERT INTO para_pairs (set_name, a_text, b_text, a_kind, b_kind, meta, left_is_a) VALUES (?,?,?,?,?,?,?)",
        (name, T[s]["draft"], X[i], "draft", "revision", json.dumps(meta, ensure_ascii=False), int(rng.random() < 0.5)),
    )
c.commit()
print(name, len(pick), [(T[i.split("|")[1]]["register"], w, A[i]["score"]) for i, w in pick])
