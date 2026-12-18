"""Fact retention of rewrites, checked by DeepSeek (user decision 2026-12-06: DeepSeek may check facts, never style).

Two levels (user, 2026-12-06): main points (5-10; nearly all must survive) and the most specific details (<=15; share
kept, loose bar); invented facts/events counted separately (added comments or feelings do not count).
stages
  extract  drafts.json -> data/facts/lists.jsonl  {source_id, main:[..], details:[..]}   (once per draft, resumable)
  check    drafts.json scored_a.json [scored_b.json ...] -> data/facts/checks.jsonl  (env SAMPLES=2 per draft per arm)
  report   -> per arm: main kept %, main changed %, details kept %, invented per text
usage: uv run python scripts/fact_check.py STAGE drafts.json [scored files]   (env WORKERS 20, SAMPLES 2)
"""

import json
import os
import re
import statistics as st
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import llm  # noqa: E402

llm.load_env()
D = ROOT / "data/facts"
D.mkdir(parents=True, exist_ok=True)
LISTS, CHECKS = D / "lists.jsonl", D / "checks.jsonl"
REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答"}
EXTRACT = (
    "下面是一篇{reg}。请列出两类内容：\n"
    "1. main：全文的主要事实和要点——发生的事、人物、地点、数字、作者的观点和论证的转折，5到10条；\n"
    "2. details：文中最具体、最有画面感的细节——具体的物件、动作、感官描写、作者独到的观察，按重要性排序，最多15条。\n"
    '每条一句话，尽量简短，用原文的说法。只输出JSON：{{"main": [...], "details": [...]}}\n\n{text}'
)
CHECK = (
    "下面是一篇原文、从原文整理出的要点清单和细节清单，以及一篇改写稿。\n"
    '逐条判断改写稿是否保留了该条："kept"（保留了，换了说法也算），"changed"（提到了，但内容被改错或改得不一样），'
    '"missing"（改写稿里没有）。\n'
    "再列出改写稿里新增的、原文没有的具体事实或事件（invented），例如编造的人物、经历、地点、数字、物件；"
    "新增的议论、感受、评价不算。\n"
    '只输出JSON：{{"main": [与要点清单逐条对应的判断], "details": [与细节清单逐条对应的判断], "invented": ["..."]}}\n\n'
    "【原文】\n{draft}\n\n【要点清单】\n{main}\n\n【细节清单】\n{details}\n\n【改写稿】\n{text}"
)


def ask(prompt, check=None):
    for k in range(6):  # DeepSeek returns intermittent HTTP 400s; back off and retry
        if k:
            time.sleep(5 * k)
        try:
            out, rec = llm.chat("GENERATOR", [{"role": "user", "content": prompt}], temperature=0)
            if out is None:
                print("api", str(rec.get("error"))[:150], flush=True)
            m = re.search(r"\{.*\}", out or "", re.S)
            j = json.loads(m.group(0))
            if check is None or check(j):
                return j
        except Exception as e:  # noqa: BLE001
            print("retry", str(e)[:100], flush=True)
    return None


def load(p, key):
    return {key(r): r for r in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else {}


def run(jobs, fn, out):
    lock = threading.Lock()
    n = [0]

    def job(x):
        r = fn(x)
        if r:
            with lock, open(out, "a", encoding="utf-8") as fo:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                n[0] += 1
                if n[0] % 50 == 0:
                    print("done", n[0], "of", len(jobs), flush=True)

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 20))) as ex:
        list(ex.map(job, jobs))


if __name__ == "__main__":
    stage = sys.argv[1]
    drafts = {r["source_id"]: r for r in json.load(open(sys.argv[2], encoding="utf-8"))}
    lists = load(LISTS, lambda r: r["source_id"])
    if stage == "extract":
        todo = [s for s in drafts if s not in lists]

        def fx(s):
            j = ask(
                EXTRACT.format(reg=REG[drafts[s]["register"]], text=drafts[s]["text"]),
                lambda j: j.get("main") and j.get("details"),
            )
            return j and {"source_id": s, "main": j["main"][:10], "details": j["details"][:15]}

        print("extract", len(todo), flush=True)
        run(todo, fx, LISTS)
    elif stage == "check":
        have = load(CHECKS, lambda r: (r["arm"], r["source_id"], r["sample"]))
        ns = int(os.environ.get("SAMPLES", 2))
        todo = [
            r
            for f in sys.argv[3:]
            for r in json.load(open(f, encoding="utf-8"))
            if r["sample"] < ns and r["source_id"] in lists and (r["arm"], r["source_id"], r["sample"]) not in have
        ]

        def fc(r):
            L = lists[r["source_id"]]
            num = lambda xs: "\n".join(f"{i + 1}. {x}" for i, x in enumerate(xs))  # noqa: E731
            j = ask(
                CHECK.format(
                    draft=drafts[r["source_id"]]["text"], main=num(L["main"]), details=num(L["details"]), text=r["text"]
                ),
                lambda j: len(j.get("main", [])) == len(L["main"]) and len(j.get("details", [])) == len(L["details"]),
            )
            return j and {
                "arm": r["arm"],
                "source_id": r["source_id"],
                "sample": r["sample"],
                "register": r["register"],
                "finish": r.get("finish", "stop"),
                "chars": len(r["text"]),
                "main": j["main"],
                "details": j["details"],
                "invented": j.get("invented", []),
            }

        print("check", len(todo), flush=True)
        run(todo, fc, CHECKS)
    if stage in ("check", "report"):
        by = defaultdict(list)
        for r in load(CHECKS, lambda r: (r["arm"], r["source_id"], r["sample"])).values():
            by[(r["arm"], r["register"])].append(r)
        print(
            f"{'arm':10}{'reg':6}{'n':>4}{'main kept':>10}{'changed':>8}{'det kept':>9}{'invented':>9}{'all main%':>10}"
        )
        for (arm, rg), v in sorted(by.items()):
            mk = [x.count("kept") / len(x) for x in (r["main"] for r in v)]
            mc = [x.count("changed") / len(x) for x in (r["main"] for r in v)]
            dk = [x.count("kept") / len(x) for x in (r["details"] for r in v)]
            print(
                f"{arm:10}{rg:6}{len(v):4}{100 * st.mean(mk):10.0f}{100 * st.mean(mc):8.0f}{100 * st.mean(dk):9.0f}"
                f"{st.mean(len(r['invented']) for r in v):9.2f}{100 * st.mean(x == 1 for x in mk):10.0f}"
            )
