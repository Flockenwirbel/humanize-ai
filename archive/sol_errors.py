"""Sol error count in a rewrite against its draft: wrong characters/words, broken sentences, mangled names/terms/quotes.
usage: uv run python scripts/sol_errors.py pairs.json out.jsonl  (pairs: [{id, register, orig, new}], as gist_in_*.json; env WORKERS 3)
Resumable. Output {id, errors (int), reason}."""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sol_call  # noqa: E402

PROMPT = (
    "下面是一篇中文{reg}稿子和它的改写稿。请只检查改写稿里的语言错误，不评价风格和内容取舍：\n"
    "1. 错字、错词、生造的词（如把成语、固定说法、专名改错，例如“鸦片战争”写成“鸦片战”）；\n"
    "2. 病句、读不通的句子；\n"
    "3. 和稿子对照，被改错的人名、地名、书名、引文、数字。\n"
    "口语、方言、省略、不工整都不算错误。不要用任何工具，只读文本。\n"
    "逐条列出错误（引用原文），最后一行只写：错误：N处\n\n【稿子】\n{orig}\n\n【改写稿】\n{new}"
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
