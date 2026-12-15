"""Ceiling test (2026-12-10): DeepSeek edits only DeepSeek-signature sentences of a draft (rewrite plainly or delete),
leaving all other sentences unchanged. Output in the writer-arm format for fact_check.py / score_arms.py.
usage: uv run python scripts/dehabit.py drafts.json out.json ARM   (env WORKERS 20)
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fact_check import REG, llm  # noqa: E402

PROMPT = (
    "下面是一篇{reg}。只修改下面几类句子，其余句子一字不改：\n"
    "1. 解释性的转述或点评句，如“这话听着……”“说白了……”“换句话说……”“这件事说明……”；\n"
    "2. “不是……而是……”“不在于……而在于……”“与其说……不如说……”式的对举；\n"
    "3. 段落末尾总结性、格言式的短句；\n"
    "4. 成对的对仗句、排比句（如“X是……的，Y是……的”连用）。\n"
    "修改方式：如果删掉不会丢失任何事实或细节，就删掉；否则改成平直的陈述。不得删改任何事实、人物、地点、数字、事件或具体细节，"
    "不要添加新内容。直接输出修改后的全文。\n\n{text}"
)
if (
    os.environ.get("V") == "2"
):  # v2: delete only content-free glosses; keep the author's facts, opinions and conclusions; keep voice
    PROMPT = (
        "下面是一篇{reg}。只修改下面几类句子，其余句子一字不改：\n"
        "1. 解释性的转述或点评句，如“这话听着……”“说白了……”“换句话说……”“把这两个……放在一起……”；\n"
        "2. “不是……而是……”“不在于……而在于……”“与其说……不如说……”式的对举；\n"
        "3. 段落末尾总结性、格言式的短句；\n"
        "4. 成对的对仗句、排比句。\n"
        "修改方式：只有当这句话不含任何事实、数字、细节或作者的观点和结论时才删掉；否则保留它的全部内容，只把句式改成作者平常说话的样子"
        "（例如把“不是A，而是B”改成直接说B，把格言式结尾改成一句平实的话）。保持原文的口吻和人称，不要改成书面说明文。"
        "不得删改任何事实、人物、地点、数字、事件、具体细节或作者的观点，不要添加新内容。直接输出修改后的全文。\n\n{text}"
    )

rows = json.load(open(sys.argv[1], encoding="utf-8"))
arm = sys.argv[3]


def one(r):
    for _ in range(3):
        out, rec = llm.chat(
            "GENERATOR", [{"role": "user", "content": PROMPT.format(reg=REG[r["register"]], text=r["text"])}]
        )
        if out is None:
            print("api", str(rec.get("error"))[:150], flush=True)  # chains grep for HTTP 403 and stop
        if out:
            return {
                "arm": arm,
                "sample": 0,
                "source_id": r["source_id"],
                "register": r["register"],
                "text": out.strip(),
                "finish": "stop",
            }
    return None


with ThreadPoolExecutor(int(os.environ.get("WORKERS", 20))) as ex:
    res = [x for x in ex.map(one, rows) if x]
json.dump(res, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print("done", len(res))
