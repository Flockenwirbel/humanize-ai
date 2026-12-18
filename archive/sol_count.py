"""Sol count of real errors in a rewrite (no fixing): places a native reader trips over.
usage: uv run python scripts/sol_count.py pairs.json out.jsonl  (pairs: [{id, register, orig, new}]; env WORKERS 3)
Resumable. Output {id, errors (int), reason}."""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sol_call  # noqa: E402

PROMPT = (
    "下面是一篇中文{reg}稿子和它的改写稿。请像一个认真的普通读者那样通读改写稿，找出读的时候会卡住、会觉得“这不对”的地方：\n"
    "1. 读不通、意思说不清的句子或短语（例如“把课上住”“喊声喊声才挪过去”）；\n"
    "2. 前后矛盾、意思说反了、逻辑接不上的地方（例如前文说没有，后文又说有；该说“不会”却说成“会”）；\n"
    "3. 用错的字、词、成语，生造的词（例如“驻读”应为“住读”）；\n"
    "4. 和稿子对照，被改错的人名、地名、书名、数字、引文诗句。\n"
    "以下都不算：重复啰嗦、口语、方言、网络用语、中英夹杂、不够规范但意思清楚的搭配、标点、风格、内容删减或改写。"
    "只数确实会让读者卡住或误解的地方。不要用任何工具，只读文本。\n"
    "逐条列出（引用改写稿原文，说明问题），最后一行只写：错误：N处\n\n【稿子】\n{orig}\n\n【改写稿】\n{new}"
)
REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答"}

if __name__ == "__main__":
    items = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()

    def one(p):
        if p["id"] in done:
            return
        ans, err = sol_call.run(PROMPT.format(reg=REG[p["register"]], orig=p["orig"], new=p["new"]))
        m = re.findall(r"错误[:：]\s*(\d+)\s*处", ans)
        if not m:
            print("noanswer", p["id"], err, flush=True)
            return
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": p["id"], "errors": int(m[-1]), "reason": ans}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 3))) as ex:
        list(ex.map(one, items))
