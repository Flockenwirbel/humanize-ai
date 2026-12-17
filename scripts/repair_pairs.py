"""Minimal repair of student rewrites (docs/plans/repair-preference-plan.md, 2026-12-16).

A fixed generator (DeepSeek GENERATOR role) gets the draft, the student's rewrite and the judge's check reasons for that rewrite
(its letter), and fixes only real grammar/word mistakes and restores sentences/facts the rewrite dropped or reversed.
usage: uv run python scripts/repair_pairs.py items.json out.json      items: [{id, draft, rewrite, sol_check_reasons:[{letter,reason}]}]
out: [{id, rewrite, fixed}] (fixed = None when the call failed)
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
keep = {k: v for k, v in os.environ.items() if k.startswith("GENERATOR_") or k.endswith("_MODEL")}
from workbench import llm  # noqa: E402

llm.load_env()
os.environ.update(keep)

PROMPT = """下面是一篇原稿、一篇改写稿，以及评审对几篇改写稿的意见。改写稿在评审意见里的编号见每条意见前的说明。

你的任务：只修改改写稿里真正的语病、用错的词、读不通的句子；如果改写稿漏掉了原稿的句子或事实、或把事实弄反了，用改写稿的口吻补回或改正。其他地方一字不改：不要润色，不要改得更书面，不要改回原稿的说法。评审意见里说到别的编号的内容不要管。

直接输出修改后的改写稿全文，不要任何说明。

【原稿】
{draft}

【改写稿】
{rewrite}

【评审意见】
{reasons}"""


def job(x):
    rs = "\n\n".join(f"（这一次评审里，本改写稿是 {r['letter']}）\n{r['reason']}" for r in x["sol_check_reasons"])
    msg = PROMPT.format(draft=x["draft"], rewrite=x["rewrite"], reasons=rs)
    for _ in range(3):
        txt, _rec = llm.chat("GENERATOR", [{"role": "user", "content": msg}])
        if txt:
            return {"id": x["id"], "rewrite": x["rewrite"], "fixed": txt.strip()}
    return {"id": x["id"], "rewrite": x["rewrite"], "fixed": None}


items = json.load(open(sys.argv[1], encoding="utf-8"))
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(job, items))
json.dump(res, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print("calls", len(res), "failed", sum(r["fixed"] is None for r in res))
