"""Usable rate, policy (M) minus s4r7m6 (S) scored in the same run, with a 95 % bootstrap range over drafts (2026-12-16,
examiner question "is the GRPO gain over SFT significant?"). Same usable rule as rl_list.py evalstats.
usage: python3 scripts/usable_ci.py EVAL_DIR [EVAL_DIR ...]
"""

import json
import random
import sys
from collections import defaultdict


def jl(p):
    try:
        return [json.loads(l) for l in open(p, encoding="utf-8")]
    except FileNotFoundError:
        return []


def per_draft(d):
    C = {r["id"]: r for r in jl(f"{d}/chk.jsonl")}
    ev = {x["id"]: x for x in json.load(open(f"{d}/ev_in.json", encoding="utf-8"))}
    a1 = {r["id"]: r["score"] for r in jl(f"{d}/abs1.jsonl")}
    a2 = {r["id"]: r["score"] for r in jl(f"{d}/abs2.jsonl")}
    b1 = {r["id"]: r["score"] for r in jl(f"{d}/abs_s1.jsonl")}
    b2 = {r["id"]: r["score"] for r in jl(f"{d}/abs_s2.jsonl")}
    byd = defaultdict(lambda: {"S": [], "M": []})
    for i, x in ev.items():
        src, tag = i.split("|")[0], i.split("|")[1]
        j = i if tag[0] == "M" else f"t07|{src}|{tag[1:]}"
        s1, s2 = (a1, a2) if tag[0] == "M" else (b1, b2)
        if j not in s1 or j not in s2:
            continue
        ok = (s1[j] + s2[j]) / 2 >= 7 and C.get(i, {}).get("m", 0) >= 0.5 and len(x["new"]) / len(x["orig"]) >= 0.85
        byd[src][tag[0]].append(ok)
    return {k: v for k, v in byd.items() if v["S"] and v["M"]}


random.seed(0)
wins = 0
for d in sys.argv[1:]:
    byd = per_draft(d)
    ds = list(byd)
    rate = lambda keys, t: sum(sum(byd[k][t]) for k in keys) / sum(len(byd[k][t]) for k in keys)
    diff = rate(ds, "M") - rate(ds, "S")
    bs = sorted(rate(s, "M") - rate(s, "S") for s in ([random.choice(ds) for _ in ds] for _ in range(4000)))
    lo, hi = bs[100], bs[3899]
    wins += diff > 0
    print(f"{d}: drafts {len(ds)}  policy {rate(ds, 'M'):.3f}  s4r7m6 {rate(ds, 'S'):.3f}  diff {diff:+.3f}  95% [{lo:+.3f}, {hi:+.3f}]")
n = len(sys.argv) - 1
print(f"policy ahead in {wins} of {n} runs; chance of that or more if equal (sign test, one-sided): {sum(__import__('math').comb(n, k) for k in range(wins, n + 1)) / 2 ** n:.4f}")
