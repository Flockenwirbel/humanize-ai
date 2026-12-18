"""Teacher pilot (2026-12-10, design 1): DeepSeek writes from the draft's cached fact list (data/facts/lists.jsonl),
with K real human texts of the same register as voice exemplars; the draft itself is not shown.
usage: uv run python scripts/list_shot.py drafts.json out.json ARM   (env N 10, K 2, WORKERS 10, SEED 0, TEMP 1.0)
"""

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fact_check import REG, llm  # noqa: E402
from list_writer import fmt  # noqa: E402

PROMPT = (
    "你是一位有多年写作经验的作者。下面先给你{k}篇真人写的{reg}，只用来感受真人的写法：句子长短参差、有跳跃、有顺手一提的旁话、"
    "爱用具体的东西而不去解释它、不对称、结尾常常停在一个细节或半句话上。不要使用它们的任何内容、事实、比喻或句子。\n\n{shots}\n\n"
    "现在请你用自己的话写一篇{reg}。它必须包含下面全部内容，一条都不能少，也不能添加清单以外的事实、数字、人物或经历：\n{lst}\n\n"
    "写法要求：\n1. 顺序可以自由调整：可以从中间的一个细节起笔，可以把两条合并，可以让某件事一笔带过、另一件写得很细。\n"
    "2. 作者的观点要保留，但只用一句平直的话说出来，不要铺垫、不要解释这话的意思、不要举例证明它。\n"
    "3. 不写“说白了/换句话说/其实很直白”这类解释句；不用“不是……而是……”“不在于……而在于……”；不写总结或升华的收尾句；"
    "不把句子排成对称的两句、三句或五句。\n"
    "4. 有的段落短到只有一句，有的长；有的地方直接跳过去，不交代前因后果。词用日常的，不要用漂亮的比喻。\n"
    "5. 全文长度在{l1}到{l2}字之间。\n6. 结尾停在内容本身上，不收束。\n只输出正文。"
)

rows = json.load(open(sys.argv[1], encoding="utf-8"))
out, arm = sys.argv[2], sys.argv[3]
n, k = int(os.environ.get("N", 10)), int(os.environ.get("K", 2))
rows = [r for r in rows if r["register"] == "essay"][: n // 2] + [r for r in rows if r["register"] == "zhihu"][
    : n - n // 2
]
L = {x["source_id"]: x for x in map(json.loads, open(ROOT / "data/facts/lists.jsonl", encoding="utf-8"))}
ev = {r["source_id"] for r in rows}
pool = {"essay": [], "zhihu": []}
for f, rg in (("human_essay.jsonl", "essay"), ("human_zhihu_s3000.jsonl", "zhihu")):
    for line in open(ROOT / "data/clf" / f, encoding="utf-8"):
        r = json.loads(line)
        if str(r.get("source_id", "")) not in ev and 400 <= len(r["text"]) <= 1500:
            pool[rg].append(r["text"])
rng = random.Random(int(os.environ.get("SEED", 0)))
cost = {"in": 0, "out": 0}


def one(r):
    shots = "\n\n".join(f"【真人范文{i + 1}】\n{t}" for i, t in enumerate(rng.sample(pool[r["register"]], k)))
    lst = fmt({"main": L[r["source_id"]]["main"], "details": L[r["source_id"]]["details"]})
    p = PROMPT.format(
        k=k, reg=REG[r["register"]], shots=shots, lst=lst, l1=int(len(r["text"]) * 0.85), l2=int(len(r["text"]) * 1.15)
    )
    for _ in range(2):
        txt, rec = llm.chat(
            "GENERATOR", [{"role": "user", "content": p}], temperature=float(os.environ.get("TEMP", 1.0))
        )
        cost["in"] += rec.get("prompt_tokens") or 0
        cost["out"] += rec.get("completion_tokens") or 0
        if txt is None:
            print("api", str(rec.get("error"))[:150], flush=True)
            if "403" in str(rec.get("error")):
                return None
        else:
            return {
                "arm": arm,
                "sample": 0,
                "source_id": r["source_id"],
                "register": r["register"],
                "text": txt.strip(),
                "finish": "stop",
            }
    return None


with ThreadPoolExecutor(int(os.environ.get("WORKERS", 10))) as ex:
    res = [x for x in ex.map(one, rows) if x]
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("done", len(res), "of", len(rows), "tokens in", cost["in"], "out", cost["out"])
