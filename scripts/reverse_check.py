"""Reverse content check of training pairs (2026-12-10): does the human target carry facts the input draft lacks?
Extract the input's list, check the target against it (lost = input facts missing in target, invented = target facts
missing in input). Forward check (redraft.py) only covered the other direction.
usage: uv run python scripts/reverse_check.py pairs.jsonl out.jsonl   (env WORKERS 30; resumable)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fact_check import CHECK, EXTRACT, REG, ask, load, run  # noqa: E402

pairs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
OUT = Path(sys.argv[2])
num = lambda xs: "\n".join(f"{i + 1}. {x}" for i, x in enumerate(xs))  # noqa: E731


def one(p):
    L = ask(EXTRACT.format(reg=REG[p["register"]], text=p["input"]), lambda j: j.get("main") and j.get("details"))
    if not L:
        return None
    L = {"main": L["main"][:10], "details": L["details"][:15]}
    c = ask(
        CHECK.format(draft=p["input"], main=num(L["main"]), details=num(L["details"]), text=p["target"]),
        lambda j: len(j.get("main", [])) == len(L["main"]) and len(j.get("details", [])) == len(L["details"]),
    )
    return c and {
        "source_id": p["source_id"],
        "lost": len(c["main"]) - c["main"].count("kept"),
        "invented": c["invented"],
    }


have = load(OUT, lambda r: r["source_id"])
run([p for p in pairs if p["source_id"] not in have], one, OUT)
R = load(OUT, lambda r: r["source_id"]).values()
print("checked", len(R), "pass both ways", sum(r["lost"] <= 1 and len(r["invented"]) <= 1 for r in R))
