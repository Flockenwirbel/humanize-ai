"""Analyse smell_locate.py output: where the content-fixed smell sits and what the carrying edits have in common.
usage: uv run python scripts/smell_analyze.py locate_out.json
"""

import collections
import difflib
import json
import math
import re
import statistics as st
import sys

R = json.load(open(sys.argv[1], encoding="utf-8"))
G = [dict(g, sid=r["source_id"], reg=r["register"], gap=r["s_human"] - r["s_ai"]) for r in R for g in r["groups"]]
print(f"pairs {len(R)}  groups {len(G)}  mean gap {st.mean(r['s_human'] - r['s_ai'] for r in R):.2f}")
print(
    "additivity: sum(inject)/gap",
    round(st.median(sum(g["inject"] for g in r["groups"]) / -(r["s_human"] - r["s_ai"]) for r in R), 2),
    " sum(remove)/gap",
    round(st.median(sum(g["remove"] for g in r["groups"]) / (r["s_human"] - r["s_ai"]) for r in R), 2),
)

# 1. identical sentences carry nothing? (context vs local)
for lo, hi in ((0.98, 1.01), (0.8, 0.98), (0.5, 0.8), (0, 0.5)):
    x = [g for g in G if lo <= g["sim"] < hi]
    if x:
        print(
            f"sim [{lo},{hi}): n {len(x):4}  mean inject {st.mean(g['inject'] for g in x):+.3f}  per 100 chars "
            f"{st.mean(g['inject'] / max(1, len(g['ai'])) * 100 for g in x):+.3f}"
        )

# 2. concentration within a pair
shares = []
for r in R:
    v = sorted((-g["inject"] for g in r["groups"]), reverse=True)
    tot = sum(x for x in v if x > 0)
    k = max(1, round(len(v) * 0.2))
    shares.append(sum(v[:k]) / tot if tot else 0)
print("share of AI-ward injection carried by the top 20% of groups:", round(st.median(shares), 2))

# 3. position
for name, f in (
    ("first group", lambda g: g["pos"] == 0),
    ("last group", lambda g: g["pos"] == 1),
    ("middle", lambda g: 0 < g["pos"] < 1),
):
    x = [g for g in G if f(g) and g["sim"] < 0.98]
    print(
        f"{name:12} n {len(x):4}  inject per 100 chars {st.mean(g['inject'] / max(1, len(g['ai'])) * 100 for g in x):+.3f}"
    )

# 4. local attribution vs causal effect
xs = [g["attr_a"] - g["attr_h"] for g in G]
ys = [g["inject"] for g in G]
mx, my = st.mean(xs), st.mean(ys)
cor = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / math.sqrt(
    sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)
)
print("corr(local attribution diff, causal inject):", round(cor, 2))

# 5. what the edits insert/delete, weighted by causal effect: char n-grams inserted by DeepSeek vs removed from the human
ins, dele, base_i, base_d = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
for g in G:
    sm = difflib.SequenceMatcher(None, g["human"], g["ai"], autojunk=False)
    wgt = max(0.0, -g["inject"])
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        for n in (1, 2):
            for k in range(j1, j2 - n + 1):
                ins[g["ai"][k : k + n]] += wgt
                base_i[g["ai"][k : k + n]] += 1
            for k in range(i1, i2 - n + 1):
                dele[g["human"][k : k + n]] += wgt
                base_d[g["human"][k : k + n]] += 1
top = lambda C, B: [(k, B[k], round(C[k], 1)) for k, _ in sorted(C.items(), key=lambda kv: -kv[1]) if B[k] >= 8][:30]  # noqa: E731
print("DeepSeek inserts (ngram, count, effect-weighted):", top(ins, base_i))
print("DeepSeek deletes from human:", top(dele, base_d))


# 6. surface deltas per group, correlated with injection (per 100 chars of the group)
def feats(t):
    n = max(1, len(t))
    cl = [c for c in re.split(r"[，。！？；：、,!?;:]", t) if c]
    return {
        "len": len(t),
        "comma": t.count("，") / n * 100,
        "dun": t.count("、") / n * 100,
        "quote": t.count("“") / n * 100,
        "digit": len(re.findall(r"\d", t)) / n * 100,
        "de": t.count("的") / n * 100,
        "le": t.count("了") / n * 100,
        "clause_len": st.mean(map(len, cl)) if cl else n,
        "sentences": len(re.findall(r"[。！？]", t)) or 1,
    }


rows = [(g, feats(g["human"]), feats(g["ai"])) for g in G if g["sim"] < 0.98 and g["human"] and g["ai"]]
print("feature delta (ai - human) correlation with inject (negative = DeepSeek-side value carries smell):")
for k in rows[0][1]:
    xs = [a[k] - h[k] for _, h, a in rows]
    ys = [g["inject"] for g, _, _ in rows]
    mx, my = st.mean(xs), st.mean(ys)
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) or 1
    print(f"  {k:10} mean delta {mx:+.2f}  corr {sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / den:+.2f}")

# 7. strongest single places
print("\n=== 15 strongest injections (DeepSeek's version of one aligned group put into the human text) ===")
for g in sorted(G, key=lambda g: g["inject"])[:15]:
    print(
        f"\n[{g['sid']} pos {g['pos']:.2f} inject {g['inject']:+.2f} gap {g['gap']:.1f} sim {g['sim']:.2f}]\n H: {g['human']}\n D: {g['ai']}"
    )
