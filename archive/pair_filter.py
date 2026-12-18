"""Can draft -> human-original pairs pass a content filter? (2026-12-07)
For each pair DeepSeek lists the draft's main points (5-10) and judges whether the ORIGINAL contains each, and lists facts or
events the original has that the draft lacks (added). The draft's decorative details are not required (content rule B).
input: the draft pairs of data/sft/train_v2.jsonl + val_v2.jsonl (those not in the paraphrase train.jsonl / val.jsonl)
output: data/sft/pair_check.jsonl; summary of how many pass at several thresholds
usage: uv run python scripts/pair_filter.py [N]   (N pairs sampled, default all; env WORKERS 15)
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fact_check import ask, load, run  # noqa: E402

D = ROOT / "data/sft"
OUT = D / "pair_check.jsonl"
PROMPT = (
    "下面是同一题材的两篇文章：A 是 AI 写的稿子，B 是真人写的原文。\n"
    "1. 列出 A 的主要事实和要点（发生的事、人物、地点、数字、观点和论证的转折），5到10条；修饰性的描写、比喻、抒情句不算要点。"
    '逐条判断 B 是否包含："kept"（B 里有，说法不同也算）、"changed"（B 里有但内容不同）、"missing"（B 里没有）。\n'
    "2. 列出 B 里有、而 A 里没有的具体事实或事件（added），例如人物、经历、地点、数字、物件；B 多出的议论、感受、评价、描写不算。\n"
    '只输出JSON：{{"main": [{{"item": "...", "v": "kept"}}], "added": ["..."]}}\n\n【A】\n{a}\n\n【B】\n{b}'
)

if __name__ == "__main__":
    pairs = {}
    for f in ("train_v2.jsonl", "val_v2.jsonl"):
        for x in map(json.loads, open(D / f, encoding="utf-8")):
            pairs.setdefault(x["source_id"], []).append(x)
    # a source with two rows in v2 has a paraphrase pair and a draft pair; the draft pair is the one not in train/val.jsonl
    ptext = {json.loads(l)["input"] for f in ("train.jsonl", "val.jsonl") for l in open(D / f, encoding="utf-8")}
    drafts = [x for xs in pairs.values() for x in xs if x["input"] not in ptext]
    random.Random(0).shuffle(drafts)
    if len(sys.argv) > 1:
        drafts = drafts[: int(sys.argv[1])]
    have = load(OUT, lambda r: r["source_id"])
    todo = [x for x in drafts if x["source_id"] not in have]
    print("draft pairs", len(drafts), "todo", len(todo), flush=True)

    def fc(x):
        j = ask(PROMPT.format(a=x["input"], b=x["target"]), lambda j: j.get("main"))
        return j and {
            "source_id": x["source_id"],
            "register": x["register"],
            "main": [m.get("v") for m in j["main"]],
            "added": j.get("added", []),
            "items": j,
        }

    run(todo, fc, OUT)
    res = [
        r for r in load(OUT, lambda r: r["source_id"]).values() if r["source_id"] in {x["source_id"] for x in drafts}
    ]
    print("checked", len(res))
    for rg in ("essay", "zhihu"):
        v = [r for r in res if r["register"] == rg]
        if not v:
            continue
        print(rg, len(v))
        for lost in (0, 1, 2):
            for add in (0, 1, 2, 3):
                n = sum(len(r["main"]) - r["main"].count("kept") <= lost and len(r["added"]) <= add for r in v)
                print(f"  main lost <= {lost}, added <= {add}: {n} ({100 * n / len(v):.0f}%)")
