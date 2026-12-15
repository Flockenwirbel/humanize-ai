"""Filtered SFT filter (proposal: keep revisions with reward 1 = acceptable expression + no unacceptable content change).
Reward 1 only if all hold (2026-12-07, user OK):
  content    DeepSeek fact check: at most MAIN_LOST main points missing/changed, at most INV invented facts
  revised    share of the draft's 10-grams kept <= COPY (near-copies of the draft are not revisions)
  habits     the 7 regex habits per 1000 chars <= the human p90 of the register (human originals of the 40 drafts + pair humans)
  not broken no sentence with Qwen NLL above BROKEN (per register, from the drafts' sentence NLL distribution), if nll_out.json
             is given; reported separately until the threshold is set from the numbers
usage: uv run python scripts/filter_sft.py [nll_out.json]   (env MAIN_LOST 1, INV 1, COPY 0.6)
-> data/facts/filter.json (per candidate: conditions) and a printed table per arm
"""

import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN_LOST, INV, COPY = (
    int(os.environ.get("MAIN_LOST", 1)),
    int(os.environ.get("INV", 1)),
    float(os.environ.get("COPY", 0.6)),
)
HABITS = [
    r"这(句)?话听着",
    r"(这件事|这东西|这地方|这事儿?)[，,]",
    r"((放|摆|拼)(在)?一(起|块儿?)(看)?|拼起来)[，,]",
    r"(^|[，。；！？“])(这)?不是[^，。；！？]{1,8}[，。；]",
    r"(这句话|这话|这段话|这四个字)[^。！？]{0,6}(记了|读了|读过|抄|信)",
    r"别(把|光|用|急着)",
    r"(^|[，。；！？“])[^，。；！？不]{1,3}不算?(多|少|大|小|高|低|贵|长|短|快|慢|重|难|远)[，,]",
]  # reward.py HABITS


def habits(t):
    return 1000 * sum(len(re.findall(p, t)) for p in HABITS) / max(1, len(t))


def grams(t, n=10):
    t = re.sub(r"\s", "", t)
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def copy_share(t, d):
    g = grams(d)
    return len(g & grams(t)) / max(1, len(g))


drafts = {
    r["source_id"]: r
    for f in ("data/facts/drafts40.json", "data/sft/rft_drafts.json")
    for r in json.load(open(ROOT / f, encoding="utf-8"))
}
rows0 = json.load(open(ROOT / "data/detector/checks_in.json", encoding="utf-8"))
humans = defaultdict(list)
for r in rows0:
    if (r["group"] == "eval40" and r["arm"] == "human") or (r["group"] == "pair" and r["side"] == "human"):
        humans[r["register"]].append(habits(r["text"]))
HMAX = {rg: sorted(v)[int(0.9 * len(v))] for rg, v in humans.items()}
checks = {
    (r["arm"], r["source_id"], r["sample"]): r
    for r in map(json.loads, open(ROOT / "data/facts/checks.jsonl", encoding="utf-8"))
}
nll = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else None

cands = []
GEN = os.environ.get("GEN")  # candidate files (glob); default = the eval-40 arms
for f in (
    sorted(glob.glob(GEN))
    if GEN
    else sorted(glob.glob(str(ROOT / "data/facts/gen/scored_*.json")))
    + [str(ROOT / "data/facts/gen/bon_v3.json"), str(ROOT / "data/facts/gen/steer18.json")]
):
    for r in json.load(open(f, encoding="utf-8")):
        c = checks.get((r["arm"], r["source_id"], r["sample"]))
        if not c:
            continue
        d = drafts[r["source_id"]]["text"]
        x = {
            "arm": r["arm"],
            "source_id": r["source_id"],
            "sample": r["sample"],
            "register": r["register"],
            "lost": len(c["main"]) - c["main"].count("kept"),
            "invented": len(c["invented"]),
            "copy": round(copy_share(r["text"], d), 3),
            "habits": round(habits(r["text"]), 2),
            "len": round(len(r["text"]) / len(d), 2),
            "finish": r.get("finish", "stop"),
        }
        x["content"] = x["lost"] <= MAIN_LOST and x["invented"] <= INV
        x["revised"] = x["copy"] <= COPY
        x["habit_ok"] = x["habits"] <= HMAX[r["register"]]
        x["guards"] = 0.75 <= x["len"] <= 1.25 and x["finish"] == "stop"
        if nll is not None:
            s = nll.get(f"{r['arm']}|{r['source_id']}|{r['sample']}", [])
            x["max_nll"] = round(max((v for _, v, _ in s), default=0), 2)
            x["worst"] = max(s, key=lambda z: z[1])[0] if s else ""
        x["pass"] = x["content"] and x["revised"] and x["habit_ok"] and x["guards"]
        cands.append(x)
json.dump(cands, open(ROOT / os.environ.get("OUT", "data/facts/filter.json"), "w"), ensure_ascii=False, indent=0)
print(
    "human p90 habits/1k:", {k: round(v, 2) for k, v in HMAX.items()}, " COPY", COPY, "MAIN_LOST", MAIN_LOST, "INV", INV
)
print(
    "draft->human original copy share:",
    {
        rg: round(
            st.mean(
                copy_share(r["text"], drafts[r["source_id"]]["text"])
                for r in rows0
                if r["group"] == "eval40" and r["arm"] == "human" and r["register"] == rg
            ),
            3,
        )
        for rg in ("essay", "zhihu")
    },
)
by = defaultdict(list)
for x in cands:
    by[(x["arm"], x["register"])].append(x)
print(
    f"{'arm':8}{'reg':6}{'n':>4}{'content':>8}{'revised':>8}{'habits':>7}{'guards':>7}{'PASS':>6}{'copy':>6}{'srcs':>5}"
)
for (a, rg), v in sorted(by.items()):
    print(
        f"{a:8}{rg:6}{len(v):4}"
        + "".join(
            f"{100 * st.mean(x[k] for x in v):8.0f}"
            if k in ("content", "revised")
            else f"{100 * st.mean(x[k] for x in v):7.0f}"
            for k in ("content", "revised", "habit_ok", "guards")
        )
        + f"{100 * st.mean(x['pass'] for x in v):6.0f}{st.mean(x['copy'] for x in v):6.2f}"
        f"{len({x['source_id'] for x in v if x['pass']}):5}"
    )
print(
    "drafts with >= 1 passing candidate:",
    len({x["source_id"] for x in cands if x["pass"]}),
    "of",
    len({x["source_id"] for x in cands}),
)
