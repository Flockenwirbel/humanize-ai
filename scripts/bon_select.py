"""Best-of-N with the combined reward (2026-12-07, user OK): guards + fact gate + typicality.
For each generated rewrite of the 40 eval drafts:
  guards     length 0.75-1.25 of the draft, finish == stop, 10-gram duplication <= human p99 (essay 0.015, zhihu 0.09)
  fact gate  DeepSeek check (data/facts/checks.jsonl): at most 1 main point missing or changed
  style      typicality typ_L24_k64 (higher = closer to the human cloud; scripts/typ_score.py), habits per 1000 chars
Selection per draft: among BON samples passing guards and gate, the one with the highest typicality.
usage: uv run --with numpy python scripts/bon_select.py GEN.json TYP.json [GEN2.json TYP2.json ...]
  TYP.json = typ_score.py output aligned with GEN.json. Writes data/facts/bon_report.json and data/facts/bon_examples.md.
"""

import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
HABITS = [
    r"这(句)?话听着",
    r"(这件事|这东西|这地方|这事儿?)[，,]",
    r"((放|摆|拼)(在)?一(起|块儿?)(看)?|拼起来)[，,]",
    r"(^|[，。；！？“])(这)?不是[^，。；！？]{1,8}[，。；]",
    r"(这句话|这话|这段话|这四个字)[^。！？]{0,6}(记了|读了|读过|抄|信)",
    r"别(把|光|用|急着)",
    r"(^|[，。；！？“])[^，。；！？不]{1,3}不算?(多|少|大|小|高|低|贵|长|短|快|慢|重|难|远)[，,]",
]  # reward.py HABITS
DUPMAX = {"essay": 0.015, "zhihu": 0.09}
KEY = "typ_L24_k64"


def dup(t, n=10):
    t = re.sub(r"\s", "", t)
    g = [t[i : i + n] for i in range(len(t) - n + 1)]
    return 0 if not g else 1 - len(set(g)) / len(g)


def habits(t):
    return 1000 * sum(len(re.findall(p, t)) for p in HABITS) / max(1, len(t))


drafts = {r["source_id"]: r for r in json.load(open(ROOT / "data/facts/drafts40.json", encoding="utf-8"))}
checks = {
    (r["arm"], r["source_id"], r["sample"]): r
    for r in map(json.loads, open(ROOT / "data/facts/checks.jsonl", encoding="utf-8"))
}
# reference points: draft and human from the step-0 check texts
rows0 = json.load(open(ROOT / "data/detector/checks_in.json", encoding="utf-8"))
T0 = np.load(ROOT / "data/detector/typ.npy")
c0 = json.load(open(ROOT / "data/detector/typ.json")).index(KEY)
ref = {
    (r["arm"], r["source_id"]): float(T0[r["id"], c0])
    for r in rows0
    if r["group"] == "eval40" and r.get("sample", 0) == 0
}

cands = []
for g, t in zip(sys.argv[1::2], sys.argv[2::2]):
    for r, s in zip(json.load(open(g, encoding="utf-8")), json.load(open(t))):
        d = drafts[r["source_id"]]
        r = dict(r, typ=s[KEY], hab=habits(r["text"]), lenr=len(r["text"]) / len(d["text"]))
        r["guard"] = (
            0.75 <= r["lenr"] <= 1.25 and r.get("finish", "stop") == "stop" and dup(r["text"]) <= DUPMAX[r["register"]]
        )
        c = checks.get((r["arm"], r["source_id"], r["sample"]))
        if c:
            r["main_kept"] = c["main"].count("kept") / len(c["main"])
            r["det_kept"] = c["details"].count("kept") / len(c["details"])
            r["invented"] = len(c["invented"])
            r["gate"] = len(c["main"]) - c["main"].count("kept") <= 1
        cands.append(r)

sel = {}
for r in cands:
    if r["arm"] == "BON" and r["guard"] and r.get("gate"):
        if r["source_id"] not in sel or r["typ"] > sel[r["source_id"]]["typ"]:
            sel[r["source_id"]] = r
arms = defaultdict(list)
for r in cands:
    arms[r["arm"]].append(r)
arms["BON_sel"] = list(sel.values())
arms["BON_s0"] = [r for r in arms.get("BON", []) if r["sample"] == 0]


def summ(v):
    ok = [r for r in v if r["guard"]]
    ch = [r for r in ok if "gate" in r]
    return {
        "n": len(v),
        "guard%": round(100 * len(ok) / max(1, len(v))),
        "checked": len(ch),
        "gate%": round(100 * st.mean(r["gate"] for r in ch)) if ch else None,
        "typ": round(st.mean(r["typ"] for r in ok), 1) if ok else None,
        "typ_vs_draft": round(st.mean(r["typ"] - ref[("draft", r["source_id"])] for r in ok), 1) if ok else None,
        "above_draft%": round(100 * st.mean(r["typ"] > ref[("draft", r["source_id"])] for r in ok)) if ok else None,
        "above_human%": round(100 * st.mean(r["typ"] > ref[("human", r["source_id"])] for r in ok)) if ok else None,
        "habits/1k": round(st.mean(r["hab"] for r in ok), 2) if ok else None,
        "main_kept%": round(100 * st.mean(r["main_kept"] for r in ch)) if ch else None,
        "det_kept%": round(100 * st.mean(r["det_kept"] for r in ch)) if ch else None,
        "invented": round(st.mean(r["invented"] for r in ch), 2) if ch else None,
        "len": round(st.mean(r["lenr"] for r in ok), 2) if ok else None,
    }


rep = {
    "draft_typ": round(st.mean(ref[("draft", s)] for s in drafts), 1),
    "human_typ": round(st.mean(ref[("human", s)] for s in drafts), 1),
    "draft_habits/1k": round(st.mean(habits(d["text"]) for d in drafts.values()), 2),
    "drafts_with_selection": len(sel),
    "arms": {},
}
for a in sorted(arms):
    for rg in ("essay", "zhihu", "all"):
        v = [r for r in arms[a] if rg == "all" or r["register"] == rg]
        if v:
            rep["arms"][f"{a} {rg}"] = summ(v)
json.dump(rep, open(ROOT / "data/facts/bon_report.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "arms"}, ensure_ascii=False))
for k, v in rep["arms"].items():
    print(f"{k:16}", json.dumps(v, ensure_ascii=False))

# examples: draft, a random v3 sample (sample 0), the selected one
s0 = {r["source_id"]: r for r in arms["BON_s0"]}
pick = sorted(sel, key=lambda s: -(sel[s]["typ"] - s0[s]["typ"]))[:3]
out = [
    "# Best-of-N 示例（v3 × 8，过长度/重复/事实门后取典型度最高）\n",
    f"典型度越高越接近人写文本群（L24, k=64）。40 篇平均：初稿 {rep['draft_typ']}，人写 {rep['human_typ']}。\n",
]
for s in pick:
    out.append(f"\n## {s}\n\n### 初稿　典型度 {ref[('draft', s)]:.0f}\n\n{drafts[s]['text']}\n")
    for name, r in (("v3 随机一份（sample 0）", s0[s]), ("best-of-8 选中", sel[s])):
        mk = f"，要点保留 {100 * r['main_kept']:.0f}%" if "main_kept" in r else ""
        out.append(f"\n### {name}　典型度 {r['typ']:.0f}{mk}\n\n{r['text']}\n")
open(ROOT / "data/facts/bon_examples.md", "w", encoding="utf-8").write("".join(out))
print("examples", pick)
