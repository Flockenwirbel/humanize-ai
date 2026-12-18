"""Pilot (2026-12-10): content-matched drafts for human originals. DeepSeek extracts the human text's fact list, writes a new
draft from the list alone (never sees the original), then checks the draft against the list. Pair = (new draft -> human).
output data/facts/hum/redraft.jsonl {source_id, register, list, draft, check, sim}
usage: uv run python scripts/redraft.py   (env N 10: N/2 essays + N/2 zhihu from data/facts/hum/human.json; WORKERS 10)
"""

import difflib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fact_check import CHECK, EXTRACT, REG, ask, llm, load, run  # noqa: E402
from list_writer import fmt  # noqa: E402

OUT = ROOT / os.environ.get("OUT", "data/facts/hum/redraft.jsonl")
LIST = os.environ.get(
    "LIST", "orig"
)  # orig: fact_check EXTRACT (original wording); neutral: own wording, covers every passage
EXTRACT_N = (
    "下面是一篇{reg}。请按原文顺序列出两类内容：\n"
    "1. main：全文的事实和要点——发生的事、人物、地点、数字、作者的观点和论证的转折。原文的每一段、每一层意思都要至少有一条，"
    "包括抒情、议论、引用和题外话，不要遗漏，8到15条；\n"
    "2. details：文中最具体的细节——具体的物件、动作、感官描写、作者独到的观察，按重要性排序，最多15条。\n"
    '每条一句话，用你自己的平实说法概括，不要照抄原文的句子和修辞。只输出JSON：{{"main": [...], "details": [...]}}\n\n{text}'
)
WRITE = (
    "请根据下面的要点和细节写一篇{reg}，约{n}字。清单里的每一条要点和细节都要写进去，"
    "不要添加清单以外的具体事实、人物、经历或数字。直接输出正文。\n\n{lst}"
)
STRICT = (
    "\n\n注意：不要为了丰富画面编造清单里没有的场景、动作、对话、人物反应或细节；可以发议论、抒情，"
    "但所有具体的事都只能来自清单。"
)
RETRY = os.environ.get(
    "RETRY"
)  # file of first-pass records: redraft those failing content from the same list, with STRICT


def one(h, L=None):
    if L is None:
        L = ask(
            (EXTRACT_N if LIST == "neutral" else EXTRACT).format(reg=REG[h["register"]], text=h["text"]),
            lambda j: j.get("main") and j.get("details"),
        )
        if not L:
            return None
        L = {"main": L["main"][: 15 if LIST == "neutral" else 10], "details": L["details"][:15]}
    prompt = WRITE.format(reg=REG[h["register"]], n=round(len(h["text"]), -1), lst=fmt(L)) + (STRICT if RETRY else "")
    draft, _ = llm.chat("GENERATOR", [{"role": "user", "content": prompt}])
    if not draft:
        return None
    num = lambda xs: "\n".join(f"{i + 1}. {x}" for i, x in enumerate(xs))  # noqa: E731
    c = ask(
        CHECK.format(draft=h["text"], main=num(L["main"]), details=num(L["details"]), text=draft),
        lambda j: len(j.get("main", [])) == len(L["main"]) and len(j.get("details", [])) == len(L["details"]),
    )
    sim = difflib.SequenceMatcher(None, draft, h["text"], autojunk=False).ratio()
    return {
        "source_id": h["source_id"],
        "register": h["register"],
        "list": L,
        "draft": draft.strip(),
        "check": c,
        "sim": round(sim, 3),
    }


if __name__ == "__main__":
    H = json.load(open(ROOT / "data/facts/hum/human.json", encoding="utf-8"))
    n = int(os.environ.get("N", 10))
    rng = random.Random(1)
    pick = (
        H
        if n == 0
        else [
            h
            for rg in ("essay", "zhihu")
            for h in rng.sample([h for h in H if h["register"] == rg and len(h["text"]) <= 2500], n // 2)
        ]
    )
    have = load(OUT, lambda r: r["source_id"])
    if RETRY:
        Hd = {h["source_id"]: h for h in H}
        bad = [
            r
            for r in map(json.loads, open(ROOT / RETRY, encoding="utf-8"))
            if r["source_id"] not in have
            and not (
                r["check"]
                and len(r["check"]["main"]) - r["check"]["main"].count("kept") <= 1
                and len(r["check"]["invented"]) <= 1
            )
        ]
        print("retry", len(bad), flush=True)
        run(bad, lambda r: one(Hd[r["source_id"]], r["list"]), OUT)
    else:
        run([h for h in pick if h["source_id"] not in have], one, OUT)
    for r in [] if n == 0 else load(OUT, lambda r: r["source_id"]).values():
        c = r["check"] or {"main": [], "details": [], "invented": []}
        print(
            f"{r['source_id'][:28]:28} {r['register']:5} len {len(r['draft']):5} sim {r['sim']:.2f} "
            f"main {c['main'].count('kept')}/{len(c['main'])} det {c['details'].count('kept')}/{len(c['details'])} inv {len(c['invented'])}"
        )
