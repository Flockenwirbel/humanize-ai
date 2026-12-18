"""SFT warm-up data for the direct writer (user decision 2026-12-06): input = DeepSeek paraphrase of a human text,
target = the human original. Content is fixed; only the style differs.

Pool: human texts of data/clf/human_essay.jsonl and human_zhihu_s3000.jsonl that are not in the test split of
data/probe/export.json and are not sources of the 40 eval drafts (data/oracle40/items.json).
stages
  paraphrase  DeepSeek paraphrases each pool text (same prompt as edit_test.py) -> data/sft/paraphrase.jsonl (resumable);
              the 78 train-split paraphrases of data/edit/paraphrase.jsonl are reused
  build       filter (length ratio 0.75-1.25; at most NUM_TOL=1 number of the original missing from the paraphrase)
              -> data/sft/train.jsonl, val.jsonl (5% of sources), each {"source_id", "register", "input", "target"}
usage: uv run python scripts/sft_data.py STAGE   (env WORKERS, LIMIT)
"""

import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from workbench import llm  # noqa: E402

llm.load_env()
D = ROOT / "data/sft"
D.mkdir(parents=True, exist_ok=True)
P = D / "paraphrase.jsonl"
PROMPT = (
    "请把下面这篇文章用你自己的话完整地改写一遍：保留全部内容、事实、观点和顺序，篇幅和原文相近，不增加也不删减信息。"
    "直接输出改写后的全文，不要标题，不要解释。\n\n{t}"
)
stage = sys.argv[1]

test_src = {
    r["source_id"] for r in json.load(open(ROOT / "data/probe/export.json", encoding="utf-8")) if r["split"] == "test"
}
eval_src = {i["source_id"] for i in json.load(open(ROOT / "data/oracle40/items.json", encoding="utf-8"))}
pool = {}
for f in ("human_essay.jsonl", "human_zhihu_s3000.jsonl"):
    for r in map(json.loads, open(ROOT / "data/clf" / f, encoding="utf-8")):
        if r["source_id"] not in test_src and r["source_id"] not in eval_src:
            pool[r["source_id"]] = r

if stage == "paraphrase":
    if not P.exists():  # reuse earlier train-split paraphrases
        with open(P, "w", encoding="utf-8") as fo:
            for r in map(json.loads, open(ROOT / "data/edit/paraphrase.jsonl", encoding="utf-8")):
                if r["source_id"] in pool:
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    have = {json.loads(l)["source_id"] for l in open(P, encoding="utf-8")}
    todo = [s for s in pool if s not in have][: int(os.environ.get("LIMIT", 10**9))]
    lock = threading.Lock()
    n = [0]

    def job(s):
        for _ in range(3):
            try:
                out, _rec = llm.chat("GENERATOR", [{"role": "user", "content": PROMPT.format(t=pool[s]["text"])}])
            except Exception as e:  # noqa: BLE001
                out = None
                print(s, "error", str(e)[:100], flush=True)
            if out:
                with lock, open(P, "a", encoding="utf-8") as fo:
                    fo.write(
                        json.dumps(
                            {"source_id": s, "register": pool[s]["register"], "text": out.strip()}, ensure_ascii=False
                        )
                        + "\n"
                    )
                    n[0] += 1
                    if n[0] % 100 == 0:
                        print("done", n[0], "of", len(todo), flush=True)
                return

    print("pool", len(pool), "have", len(have), "todo", len(todo), flush=True)
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 40))) as ex:
        list(ex.map(job, todo))
    print("paraphrases", sum(1 for _ in open(P, encoding="utf-8")), flush=True)

elif stage == "build":
    NUM = re.compile(r"\d+(?:\.\d+)?")
    keep, drop = [], {"length": 0, "numbers": 0}
    seen = set()
    for r in map(json.loads, open(P, encoding="utf-8")):
        s = r["source_id"]
        if s in seen or s not in pool:
            continue
        seen.add(s)
        o, p = pool[s]["text"], r["text"]
        if not 0.75 <= len(p) / len(o) <= 1.25:
            drop["length"] += 1
            continue
        # numbers of the target missing from the input would teach invention; allow 1 (e.g. 3 -> 三)
        if len(set(NUM.findall(o)) - set(NUM.findall(p))) > int(os.environ.get("NUM_TOL", 1)):
            drop["numbers"] += 1
            continue
        keep.append({"source_id": s, "register": pool[s]["register"], "input": p, "target": o})
    rng = random.Random(0)
    rng.shuffle(keep)
    nv = max(20, len(keep) // 20)
    for name, part in (("val", keep[:nv]), ("train", keep[nv:])):
        with open(D / f"{name}.jsonl", "w", encoding="utf-8") as fo:
            for x in part:
                fo.write(json.dumps(x, ensure_ascii=False) + "\n")
    regs = {}
    for x in keep:
        regs[x["register"]] = regs.get(x["register"], 0) + 1
    print("kept", len(keep), regs, "dropped", drop, "val", nv)
