# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow"]
# ///
"""Add more candidate sources to the workbench DB from /Volumes/Fedor/datasets (same filters as fetch_corpus.py).

    uv run python scripts/add_sources.py --register essay --n 40 --seed 1 --split heldout

New rows get status 'candidate', the given split, and sample_rank after the current maximum.
Sources already in the DB are skipped.
"""

import argparse
import random
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_corpus as fc  # noqa: E402

DB = Path("data/workbench.db")
LOADERS = {"essay": fc.load_essays, "zhihu": fc.load_zhihu}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", choices=sorted(LOADERS), required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--split", default="heldout")
    args = ap.parse_args()
    c = sqlite3.connect(DB)
    have = {r[0] for r in c.execute("SELECT source_id FROM sources")}
    pool = [r for r in LOADERS[args.register]() if r["source_id"] not in have]
    rows = random.Random(args.seed).sample(pool, min(args.n, len(pool)))
    rank = c.execute("SELECT COALESCE(MAX(sample_rank), 0) FROM sources").fetchone()[0]
    for i, r in enumerate(rows, 1):
        c.execute(
            """INSERT INTO sources (source_id, register, category, title, author, text, chars, date, date_basis,
                     dataset, origin, license, url, split, sample_rank, status)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'candidate')""",
            (
                r["source_id"],
                r["register"],
                r.get("category"),
                r["title"],
                r.get("author"),
                r["text"],
                len(r["text"]),
                r.get("date"),
                r.get("date_basis"),
                r.get("dataset"),
                r.get("origin"),
                r.get("license"),
                r.get("url"),
                args.split,
                rank + i,
            ),
        )
    c.commit()
    print(f"added {len(rows)} {args.register} sources (pool {len(pool)}), sample_rank {rank + 1}-{rank + len(rows)}")


if __name__ == "__main__":
    main()
