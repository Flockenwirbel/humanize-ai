"""Put real draft-vs-revision paragraph pairs into para_pairs for the /pp page (session A material).

For each DeepSeek revision of a workbench draft (sources outside the user's test set and heldout), each revision
paragraph is matched to its closest draft paragraph; pairs with 0.5 <= similarity < 0.98 and 40-400 chars qualify.
Sampled per method (QUOTA), at most 2 per revision and 4 per source; REPEATS of them come back later with sides swapped.
usage: uv run python scripts/pp_revise.py [set_name]
"""

import difflib
import json
import random
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1] if len(sys.argv) > 1 else "revise-1"
QUOTA = {"prompted": 120, "teacher4c": 80}
REPEATS = 20
c = sqlite3.connect(ROOT / "data/workbench.db")
c.row_factory = sqlite3.Row
if c.execute("SELECT COUNT(*) FROM para_pairs WHERE set_name = ?", (name,)).fetchone()[0]:
    sys.exit(f"set {name} already exists")
src_of_rev = """SELECT t.source_id FROM revisions r JOIN feedback f ON f.id = r.feedback_id JOIN drafts d ON d.id = f.draft_id
                JOIN tasks t ON t.id = d.task_id WHERE r.id = ?"""
rids = [
    r
    for (r,) in c.execute(
        "SELECT revision_id FROM judgements UNION SELECT a_id FROM comparisons UNION SELECT b_id FROM comparisons"
    )
]
held = {s[0] for s in (c.execute(src_of_rev, (r,)).fetchone() for r in rids) if s}
held |= {s for (s,) in c.execute("SELECT source_id FROM sources WHERE split = 'heldout'")}


def norm(t):
    lines = [l.strip().replace("**", "") for l in t.strip().splitlines()]
    return [l for l in lines if l and not l.startswith("#")]


cands = {m: [] for m in QUOTA}
for r in c.execute("""SELECT r.id rid, f.method, t.source_id, d.id did, d.text dtext, r.text rtext FROM revisions r
                      JOIN feedback f ON f.id = r.feedback_id JOIN drafts d ON d.id = f.draft_id JOIN tasks t ON t.id = d.task_id
                      WHERE r.model NOT IN ('unrevised', 'original')"""):
    if r["source_id"] in held or r["method"] not in QUOTA:
        continue
    dp = norm(r["dtext"])
    for p in norm(r["rtext"]):
        if not dp or not 40 <= len(p) <= 400:
            continue
        best = max(dp, key=lambda x: difflib.SequenceMatcher(None, x, p, autojunk=False).quick_ratio())
        s = difflib.SequenceMatcher(None, best, p, autojunk=False).ratio()
        if 0.5 <= s < 0.98:
            cands[r["method"]].append(
                {
                    "rid": r["rid"],
                    "did": r["did"],
                    "source_id": r["source_id"],
                    "method": r["method"],
                    "draft": best,
                    "rev": p,
                    "sim": round(s, 3),
                }
            )
rng = random.Random(2)
pick = []
for m, q in QUOTA.items():
    pool = cands[m][:]
    rng.shuffle(pool)
    per_rev, per_src = Counter(), Counter()
    for x in pool:
        if len([y for y in pick if y["method"] == m]) >= q:
            break
        if per_rev[x["rid"]] >= 2 or per_src[x["source_id"]] >= 4:
            continue
        per_rev[x["rid"]] += 1
        per_src[x["source_id"]] += 1
        pick.append(x)
rng.shuffle(pick)
order = [(x, rng.random() < 0.5, None) for x in pick]
for k, x in enumerate(
    rng.sample(pick[: len(pick) // 2], REPEATS)
):  # repeats of first-half items, inserted in the second half
    i = pick.index(x)
    pos = rng.randint(max(i + 30, len(order) // 2), len(order))
    first_left = next(l for y, l, _ in order if y is x)
    order.insert(pos, (x, not first_left, i))
for x, left_is_a, rep in order:
    meta = {k: x[k] for k in ("rid", "did", "source_id", "method", "sim")} | (
        {"repeat": True} if rep is not None else {}
    )
    c.execute(
        "INSERT INTO para_pairs (set_name, a_text, b_text, a_kind, b_kind, meta, left_is_a) VALUES (?,?,?,?,?,?,?)",
        (name, x["draft"], x["rev"], "draft", "revision", json.dumps(meta, ensure_ascii=False), left_is_a),
    )
c.commit()
print(
    f"{name}: {len(order)} items ({len(pick)} pairs + {REPEATS} repeats); by method {Counter(x['method'] for x in pick)}; "
    f"candidates { ({m: len(v) for m, v in cands.items()}) }"
)
