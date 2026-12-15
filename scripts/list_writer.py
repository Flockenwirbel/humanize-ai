"""Probe (2026-12-07): list writer. Qwen learns fact list of a human text -> the human text; at use, it writes from the
draft's fact list. Content is controlled by the list; structure is free. Invention is OK, loss is not (user 2026-12-07).
stages
  extract  N human texts (all essays up to NE, zhihu up to NZ, non-test, not the 40 eval sources) -> data/sft/lists_human.jsonl
           with the same extraction prompt as scripts/fact_check.py
  build    -> data/sft/train_lw.jsonl, val_lw.jsonl  {source_id, register, input: formatted list, target: original}
           and data/facts/drafts40_lists.json (the 40 drafts' lists from data/facts/lists.jsonl, as writer input)
usage: uv run python scripts/list_writer.py STAGE   (env WORKERS 20, NE 150, NZ 250)
"""

import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from bold_data import pool  # noqa: E402
from fact_check import EXTRACT, REG, ask, load, run  # noqa: E402

D = ROOT / "data/sft"
OUT = D / "lists_human.jsonl"


def fmt(l):
    return (
        "要点：\n"
        + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(l["main"]))
        + "\n\n细节：\n"
        + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(l["details"]))
    )


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "extract":
        ess = [s for s in pool if pool[s]["register"] == "essay"]
        zh = [s for s in pool if pool[s]["register"] == "zhihu"]
        rng = random.Random(7)
        rng.shuffle(ess)
        rng.shuffle(zh)
        chosen = ess[: int(os.environ.get("NE", 150))] + zh[: int(os.environ.get("NZ", 250))]
        have = load(OUT, lambda r: r["source_id"])
        todo = [s for s in chosen if s not in have]
        print("extract", len(todo), flush=True)

        def fx(s):
            j = ask(
                EXTRACT.format(reg=REG[pool[s]["register"]], text=pool[s]["text"]),
                lambda j: j.get("main") and j.get("details"),
            )
            return j and {"source_id": s, "main": j["main"][:10], "details": j["details"][:15]}

        run(todo, fx, OUT)
    elif stage == "build":
        rows = [
            {"source_id": s, "register": pool[s]["register"], "input": fmt(l), "target": pool[s]["text"]}
            for s, l in load(OUT, lambda r: r["source_id"]).items()
        ]
        random.Random(0).shuffle(rows)
        for name, part in (("val_lw", rows[:20]), ("train_lw", rows[20:])):
            with open(D / f"{name}.jsonl", "w", encoding="utf-8") as fo:
                for x in part:
                    fo.write(json.dumps(x, ensure_ascii=False) + "\n")
        drafts = {r["source_id"]: r for r in json.load(open(ROOT / "data/facts/drafts40.json", encoding="utf-8"))}
        dl = [
            {"source_id": l["source_id"], "register": drafts[l["source_id"]]["register"], "text": fmt(l)}
            for l in load(ROOT / "data/facts/lists.jsonl", lambda r: r["source_id"]).values()
        ]
        json.dump(dl, open(ROOT / "data/facts/drafts40_lists.json", "w", encoding="utf-8"), ensure_ascii=False)
        print("train", len(rows) - 20, "val", 20, "eval lists", len(dl))
