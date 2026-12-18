"""Teacher pilot (2026-12-10): DeepSeek rewrites a draft freely in the voice of real human texts of the same register,
given K human exemplars (random, from data/clf human corpora, excluding eval sources), keeping every fact and opinion.
usage: uv run python scripts/human_shot.py drafts.json out.json ARM   (env N 10, K 2, WORKERS 10, SEED 0)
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

PROMPT = (
    "下面先给你{k}篇真人写的{reg}，只用来体会真人的写法：句子长短不齐，有插话和跳跃，说法平实或口语，具体的东西直接摆出来不加解释，"
    "结尾往往不收束。不要使用它们的任何内容。\n\n{shots}\n\n"
    "然后是一篇AI写的{reg}。请用上面那种真人的写法把它重写一遍：可以打乱顺序、合并或拆开段落、去掉解释和点评，"
    "但原文的每一个事实、人物、地点、数字、事件、具体细节都要保留，作者的观点也要保留（可以换成一句平常的话直接说出来）；"
    "不得添加原文没有的事实或细节。不要用“这话听着……”“说白了”“不是……而是……”“不在于……而在于……”这类句式，"
    "不要段尾格言式的总结，不要成对的对仗排比。篇幅与原文相近。直接输出重写后的全文。\n\n【AI原文】\n{text}"
)

rows = json.load(open(sys.argv[1], encoding="utf-8"))
out, arm = sys.argv[2], sys.argv[3]
n, k = int(os.environ.get("N", 10)), int(os.environ.get("K", 2))
rows = [r for r in rows if r["register"] == "essay"][: n // 2] + [r for r in rows if r["register"] == "zhihu"][
    : n - n // 2
]
ev = {r["source_id"] for r in rows}
pool = {"essay": [], "zhihu": []}
for f, rg in (("human_essay.jsonl", "essay"), ("human_zhihu_s3000.jsonl", "zhihu")):
    for l in open(ROOT / "data/clf" / f, encoding="utf-8"):
        r = json.loads(l)
        if str(r.get("source_id", "")) not in ev and 500 <= len(r["text"]) <= 1200:
            pool[rg].append(r["text"])
rng = random.Random(int(os.environ.get("SEED", 0)))
cost = {"in": 0, "out": 0}


def one(r):
    shots = "\n\n".join(f"【真人范文{i + 1}】\n{t}" for i, t in enumerate(rng.sample(pool[r["register"]], k)))
    for _ in range(2):
        txt, rec = llm.chat(
            "GENERATOR",
            [{"role": "user", "content": PROMPT.format(k=k, reg=REG[r["register"]], shots=shots, text=r["text"])}],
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
