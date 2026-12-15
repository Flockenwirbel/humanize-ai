"""SFT v3 data (2026-12-07): input = DeepSeek BOLD rewrite of a human text (every sentence rewritten, same content and order),
target = the human original. Content is fixed by a DeepSeek fact check of the rewrite against the original, so the pair
differs in style and sentence structure but not in facts (v2's draft -> original pairs taught dropping and inventing).

Pool: as scripts/sft_data.py (non-test human texts minus the 40 eval sources); all essays + ZHIHU (1000) zhihu answers.
stages
  rewrite  -> data/sft/bold.jsonl         {source_id, register, text}   (resumable)
  check    -> data/sft/bold_check.jsonl   {source_id, main:[v], details:[v], invented:[..]}  (one call per pair; resumable)
  build    keep pairs with main lost (missing+changed) <= MAIN_LOST (1), details kept >= DET (0.7), invented <= INV (1),
           length 0.75-1.25 -> data/sft/train_v3.jsonl (bold pairs + data/sft/train.jsonl paraphrase pairs), val_v3.jsonl
usage: uv run python scripts/bold_data.py STAGE   (env WORKERS 10, ZHIHU 1000)
"""

import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fact_check import ask, load, run  # noqa: E402

D = ROOT / "data/sft"
BOLD, CHK = D / "bold.jsonl", D / "bold_check.jsonl"
REWRITE = (
    "请把下面这篇文章逐句重写一遍：保留叙述和论述的先后顺序，但每一句都换一种写法——改句式、调整句内语序、合并或拆分句子、换用词语。"
    "必须保留原文的全部事实、细节和观点，不增加原文没有的任何事实，篇幅和原文相近。直接输出重写后的全文，不要标题，不要解释。\n\n{t}"
)
CHECK = (
    "下面是一篇原文和它的改写稿。请：\n"
    "1. 列出原文的主要事实和要点（发生的事、人物、地点、数字、观点和论证的转折），5到10条，逐条判断改写稿是否保留；\n"
    "2. 列出原文最具体、最有画面感的细节（具体的物件、动作、感官描写、独到的观察），按重要性排序，最多15条，逐条判断；\n"
    '判断用 "kept"（保留了，换了说法也算）、"changed"（提到了但内容被改错）、"missing"（没有）。\n'
    "3. 列出改写稿里新增的、原文没有的具体事实或事件（invented）；新增的议论、感受、评价不算。\n"
    '只输出JSON：{{"main": [{{"item": "...", "v": "kept"}}], "details": [{{"item": "...", "v": "kept"}}], "invented": ["..."]}}\n\n'
    "【原文】\n{o}\n\n【改写稿】\n{r}"
)

test_src = {
    r["source_id"] for r in json.load(open(ROOT / "data/probe/export.json", encoding="utf-8")) if r["split"] == "test"
}
eval_src = {i["source_id"] for i in json.load(open(ROOT / "data/oracle40/items.json", encoding="utf-8"))}
pool = {}
for f in ("human_essay.jsonl", "human_zhihu_s3000.jsonl"):
    for r in map(json.loads, open(ROOT / "data/clf" / f, encoding="utf-8")):
        if r["source_id"] not in test_src and r["source_id"] not in eval_src:
            pool[r["source_id"]] = r
ess = [s for s in pool if pool[s]["register"] == "essay"]
zh = [s for s in pool if pool[s]["register"] == "zhihu"]
random.Random(0).shuffle(zh)
chosen = ess + zh[: int(os.environ.get("ZHIHU", 1000))]

if __name__ == "__main__":
    stage = sys.argv[1]
    bold = load(BOLD, lambda r: r["source_id"])
    if stage == "rewrite":
        todo = [s for s in chosen if s not in bold]
        print("rewrite", len(todo), flush=True)

        def fr(s):
            from workbench import llm

            for _ in range(4):
                out, _rec = llm.chat("GENERATOR", [{"role": "user", "content": REWRITE.format(t=pool[s]["text"])}])
                if out:
                    return {"source_id": s, "register": pool[s]["register"], "text": out.strip()}

        run(todo, fr, BOLD)
    elif stage == "check":
        have = load(CHK, lambda r: r["source_id"])
        todo = [s for s in bold if s not in have and 0.75 <= len(bold[s]["text"]) / len(pool[s]["text"]) <= 1.25]
        print("check", len(todo), flush=True)

        def fc(s):
            j = ask(CHECK.format(o=pool[s]["text"], r=bold[s]["text"]), lambda j: j.get("main") and j.get("details"))
            return j and {
                "source_id": s,
                "main": [x.get("v") for x in j["main"]],
                "details": [x.get("v") for x in j["details"]],
                "invented": j.get("invented", []),
                "items": j,
            }

        run(todo, fc, CHK)
    elif stage == "build":
        ML, DT, IV = (
            int(os.environ.get("MAIN_LOST", 1)),
            float(os.environ.get("DET", 0.7)),
            int(os.environ.get("INV", 1)),
        )
        chk = load(CHK, lambda r: r["source_id"])
        keep, drop = [], {"main": 0, "details": 0, "invented": 0}
        for s, c in chk.items():
            if len(c["main"]) - c["main"].count("kept") > ML:
                drop["main"] += 1
            elif c["details"].count("kept") / len(c["details"]) < DT:
                drop["details"] += 1
            elif len(c["invented"]) > IV:
                drop["invented"] += 1
            else:
                keep.append(
                    {
                        "source_id": s,
                        "register": pool[s]["register"],
                        "input": bold[s]["text"],
                        "target": pool[s]["text"],
                    }
                )
        para = [json.loads(l) for l in open(D / "train.jsonl", encoding="utf-8")]
        pval = [json.loads(l) for l in open(D / "val.jsonl", encoding="utf-8")]
        vs = {x["source_id"] for x in pval}
        val = [x for x in keep if x["source_id"] in vs]  # same sources as the paraphrase val split, no leak
        rng = random.Random(1)
        rest = [x for x in keep if x["source_id"] not in vs]
        rng.shuffle(rest)
        val += rest[: max(0, 60 - len(val))]
        vids = {x["source_id"] for x in val}
        train = [x for x in keep if x["source_id"] not in vids] + [x for x in para if x["source_id"] not in vids]
        rng.shuffle(train)
        for name, part in (("train_v3", train), ("val_v3", val)):
            with open(D / f"{name}.jsonl", "w", encoding="utf-8") as fo:
                for x in part:
                    fo.write(json.dumps(x, ensure_ascii=False) + "\n")
        regs = {}
        for x in keep:
            regs[x["register"]] = regs.get(x["register"], 0) + 1
        print("checked", len(chk), "kept", len(keep), regs, "dropped", drop, "train", len(train), "val", len(val))
