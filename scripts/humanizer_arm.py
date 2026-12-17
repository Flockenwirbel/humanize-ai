"""Proposal arm "Humanizer-zh prompting" (2026-12-15 user: test the other arms of the proposal).

The proposal's generator (DeepSeek, GENERATOR role in .env) rewrites each eval draft with the Humanizer-zh SKILL.md
(op7418/Humanizer-zh @ f4518a8, unmodified) as the system prompt, as in scripts/oracle_test.py arm H.
Output has the writer_gen.py format, so the eval scripts score it like a student (data/rl/*/eval/gen.json).
usage: uv run python scripts/humanizer_arm.py eval30.json out.json [N_SAMPLES] [FIRST_K_DRAFTS]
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

SKILL = (ROOT / "data/arms/humanizer-zh_SKILL_f4518a8.md").read_text(encoding="utf-8")
USER = "请按照上面的说明编辑下面这篇文章。直接输出最终改写稿，不要附说明。\n\n{t}"
ARM = os.environ.get("ARM", "humanizer")
if ARM == "taste":  # 2026-12-15 user: test the inferred taste (data/proxy/inferred_taste_v4.md, 12-01 era) as an arm
    SKILL = (ROOT / "data/arms/inferred_taste_v4.md").read_text(encoding="utf-8")
    USER = (
        "上面是一位读者判断文章像不像人写的依据。请按这些依据改写下面这篇文章：去掉其中的模板腔和硬伤，"
        "保留依据里说要放过的写法和作者的感情、想法，不新增事实，篇幅与原文相近。直接输出改写后的全文，不要附说明。\n\n{t}"
    )

rows = json.load(open(sys.argv[1], encoding="utf-8"))
out_path, n = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1
if len(sys.argv) > 4:
    rows = rows[: int(sys.argv[4])]


def job(a):
    r, k = a
    for _ in range(3):
        txt, rec = llm.chat("GENERATOR", [{"role": "system", "content": SKILL}, {"role": "user", "content": USER.format(t=r["text"])}])
        if txt:
            return {"arm": ARM, "sample": k, "source_id": r["source_id"], "register": r["register"], "text": txt.strip(),
                    "finish": "stop"}
    return None


with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(job, [(r, k) for r in rows for k in range(n)]))
bad = sum(x is None for x in res)
json.dump([x for x in res if x], open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print("calls", len(res), "returned", len(res) - bad, "failed", bad)
