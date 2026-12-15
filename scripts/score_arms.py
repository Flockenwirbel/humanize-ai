"""Score writer arms on the 40 eval drafts (2026-12-10): content pass (filter_sft rule: <=1 main point lost, <=1 invented),
char similarity to the draft (difflib ratio, autojunk off; human original 0.24), habits per 1k chars.
usage: uv run python scripts/score_arms.py data/facts/gen/scored_a.json [...]
"""

import difflib
import json
import re  # noqa: F401  (used by the exec'd habits())
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = open(ROOT / "scripts/filter_sft.py", encoding="utf-8").read()
exec(src[src.index("HABITS = ") : src.index("def grams")])  # HABITS, habits()
drafts = {r["source_id"]: r["text"] for r in json.load(open(ROOT / "data/facts/drafts40.json", encoding="utf-8"))}
checks = {
    (r["arm"], r["source_id"], r["sample"]): r
    for r in map(json.loads, open(ROOT / "data/facts/checks.jsonl", encoding="utf-8"))
}
print(f"{'arm':8}{'n':>4}{'checked':>8}{'content':>8}{'sim med':>8}{'sim<=.5':>8}{'both':>6}{'habits':>7}")
for f in sys.argv[1:]:
    rows = json.load(open(f, encoding="utf-8"))
    arm = rows[0]["arm"]
    sims, cont, both = [], [], []
    for r in rows:
        s = difflib.SequenceMatcher(None, r["text"], drafts[r["source_id"]], autojunk=False).ratio()
        sims.append(s)
        c = checks.get((arm, r["source_id"], r["sample"]))
        if c:
            ok = len(c["main"]) - c["main"].count("kept") <= 1 and len(c["invented"]) <= 1
            cont.append(ok)
            both.append(ok and s <= 0.5)
    print(
        f"{arm:8}{len(rows):4}{len(cont):8}{100 * st.mean(cont) if cont else 0:7.0f}%{st.median(sims):8.2f}"
        f"{100 * st.mean(s <= 0.5 for s in sims):7.0f}%{100 * st.mean(both) if both else 0:5.0f}%{st.mean(habits(r['text']) for r in rows):7.2f}"
    )
