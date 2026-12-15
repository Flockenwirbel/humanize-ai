"""Sol fixes exactly the errors sol_count.py listed: minimal edit per listed item, applied by script (sol_fix.parse/apply).
usage: uv run python scripts/sol_fixlist.py pairs.json counts.jsonl out.jsonl  (pairs: [{id, register, orig, new}]; env WORKERS 3)
Only pairs with errors > 0 in counts.jsonl. Resumable. Output {id, errors, edits, applied, fixed, reason}."""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sol_call  # noqa: E402
from sol_fix import REG, apply, parse  # noqa: E402

PROMPT = (
    "下面是一篇中文{reg}稿子、它的改写稿，以及一位读者在改写稿里找出的问题清单。请逐条给出最小改动，让改写稿在这些地方读得通、意思对：\n"
    "只改清单里列出的地方，别处一个字也不动；每处改动尽量少，保留改写稿自己的说法和语气，不要改回稿子的原句，"
    "除非是被改错的人名、地名、书名、数字、引文。清单里某条你认为其实没有问题，就跳过它。不要用任何工具，只读文本。\n"
    "每处改动写一行，格式：原文片段 => 改为\n"
    "原文片段必须逐字出自改写稿，尽量短，但在改写稿里只出现一次。最后一行只写：共N处\n\n"
    "【稿子】\n{orig}\n\n【改写稿】\n{new}\n\n【问题清单】\n{issues}"
)


if __name__ == "__main__":
    items = {p["id"]: p for p in json.load(open(sys.argv[1], encoding="utf-8"))}
    cnt = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[2], encoding="utf-8")}
    out = sys.argv[3]
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    todo = [(items[i], c) for i, c in cnt.items() if i in items and c["errors"] > 0 and i not in done]

    def one(pc):
        p, c = pc
        issues = re.sub(r"\n*错误[:：]\s*\d+\s*处\s*$", "", c["reason"].strip())
        ans, err = sol_call.run(PROMPT.format(reg=REG[p["register"]], orig=p["orig"], new=p["new"], issues=issues))
        if not re.search(r"共\s*\d+\s*处", ans):
            print("noanswer", p["id"], err, flush=True)
            return
        edits = parse(ans)
        fixed, n = apply(p["new"], edits)
        with open(out, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"id": p["id"], "errors": c["errors"], "edits": edits, "applied": n, "fixed": fixed, "reason": ans},
                    ensure_ascii=False,
                )
                + "\n"
            )

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 3))) as ex:
        list(ex.map(one, todo))
