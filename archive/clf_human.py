# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow"]
# ///
"""Human side of the human-vs-AI classifier: every text that passes the fetch_corpus.py filters.

Writes data/clf/human_<register>.jsonl (one record per text, same fields as the pilot sources plus `split`).
`split` is the workbench split when the text is already a workbench source (heldout stays out of training), else "clf".

Usage: uv run scripts/clf_human.py [essay] [zhihu] [news]     (default: essay)
"""

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fetch_corpus as fc  # noqa: E402

OUT = Path("data/clf")
LOADERS = {"essay": fc.load_essays, "zhihu": fc.load_zhihu, "news": fc.load_news}

regs = sys.argv[1:] or ["essay"]
db = dict(sqlite3.connect("data/workbench.db").execute("SELECT source_id, split FROM sources").fetchall())
OUT.mkdir(parents=True, exist_ok=True)
for reg in regs:
    pool = LOADERS[reg]()
    if isinstance(pool, dict):  # load_news returns {category: [records]}
        pool = [r for recs in pool.values() for r in recs]
    with open(OUT / f"human_{reg}.jsonl", "w", encoding="utf-8") as f:
        for rec in pool:
            rec["chars"] = len(rec["text"])
            rec["split"] = db.get(rec["source_id"], "clf")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_db = sum(r["source_id"] in db for r in pool)
    print(f"{reg}: {len(pool)} texts, {n_db} already workbench sources")
