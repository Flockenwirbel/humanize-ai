"""Put a blind paragraph-pair set into the workbench DB (table para_pairs) for the /pp page.

Default set 'polish-check': N essay pairs from data/r0/pairs.jsonl (half human paragraphs, half DeepSeek-draft
paragraphs; 0.5 <= similarity < 0.98), original vs DeepSeek-polished copy, left/right random.
usage: uv run python scripts/pp_sample.py [set_name] [n]
"""

import difflib
import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1] if len(sys.argv) > 1 else "polish-check"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
c = sqlite3.connect(ROOT / "data/workbench.db")
c.execute("""CREATE TABLE IF NOT EXISTS para_pairs (
    id INTEGER PRIMARY KEY, set_name TEXT, a_text TEXT, b_text TEXT, a_kind TEXT, b_kind TEXT, meta TEXT,
    left_is_a INTEGER, winner TEXT, seconds REAL, judged_at TEXT)""")
if c.execute("SELECT COUNT(*) FROM para_pairs WHERE set_name = ?", (name,)).fetchone()[0]:
    sys.exit(f"set {name} already exists")
rows = [json.loads(l) for l in (ROOT / "data/r0/pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
rows = [
    r
    for r in rows
    if r["register"] == "essay"
    and 0.5 <= difflib.SequenceMatcher(None, r["orig"], r["polished"], autojunk=False).ratio() < 0.98
]
rng = random.Random(1)
pick = []
for side in ("human", "ai"):
    pool = [r for r in rows if r["side"] == side]
    pick += rng.sample(pool, n // 2)
rng.shuffle(pick)
for r in pick:
    c.execute(
        "INSERT INTO para_pairs (set_name, a_text, b_text, a_kind, b_kind, meta, left_is_a) VALUES (?,?,?,?,?,?,?)",
        (
            name,
            r["orig"],
            r["polished"],
            "orig",
            "polished",
            json.dumps({"source_id": r["source_id"], "side": r["side"], "family": r["family"]}, ensure_ascii=False),
            rng.random() < 0.5,
        ),
    )
c.commit()
print(f"{name}: {len(pick)} pairs")
