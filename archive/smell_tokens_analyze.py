"""Analyse smell_tokens.py output: is the content-fixed smell carried by word identity (a lexicon) or by context?
usage: uv run python scripts/smell_tokens_analyze.py tokens_out.json locate_out.json
"""

import collections
import difflib
import json
import math
import statistics as st
import sys

T = json.load(open(sys.argv[1], encoding="utf-8"))
L = {r["source_id"]: r for r in json.load(open(sys.argv[2], encoding="utf-8"))}
V = {int(k): v for k, v in T["vocab"].items()}
X = T["texts"]
by = {(t["source_id"], t["side"]): t for t in X}


def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    d = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / d if d else 0.0


# 1. how much of the per-token contribution is token identity (train texts, ids seen >= 10 times)
g = collections.defaultdict(list)
for t in X:
    if t["split"] == "train":
        for i, c in zip(t["ids"], t["c"]):
            g[i].append(c)
allc = [c for v in g.values() if len(v) >= 10 for c in v]
m = st.mean(allc)
sst = sum((c - m) ** 2 for c in allc)
ssw = sum(sum((c - st.mean(v)) ** 2 for c in v) for v in g.values() if len(v) >= 10)
print(f"1. token identity explains {1 - ssw / sst:.2f} of per-token contribution variance (n tokens {len(allc)})")

# 2. same characters in the same place (equal spans of human vs paraphrase): same contribution in both contexts?
pa, pb, diffs = [], [], []
for sid in {t["source_id"] for t in X}:
    h, a = by[(sid, "human")], by[(sid, "ai")]
    sm = difflib.SequenceMatcher(None, h["text"], a["text"], autojunk=False)
    hmap = {o: (i, c) for i, o, c in zip(h["ids"], h["off"], h["c"])}
    amap = {o: (i, c) for i, o, c in zip(a["ids"], a["off"], a["c"])}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal" or i2 - i1 < 6:
            continue
        for k in range(i1 + 2, i2 - 2):  # skip span edges (tokenization may differ there)
            if k in hmap and (j1 + k - i1) in amap and hmap[k][0] == amap[j1 + k - i1][0]:
                pa.append(hmap[k][1])
                pb.append(amap[j1 + k - i1][1])
print(
    f"2. identical token at an identical place, human vs paraphrase context: n {len(pa)}  corr {corr(pa, pb):.2f}  "
    f"mean in human text {st.mean(pa):+.3f}  in paraphrase {st.mean(pb):+.3f}"
)

# 3. lexicon from train texts (shrunk mean per token id), tested on held-out texts
glob = st.mean(c for v in g.values() for c in v)
lex = {i: (sum(v) + 5 * glob) / (len(v) + 5) for i, v in g.items()}
lx = lambda ids: [lex.get(i, glob) for i in ids]  # noqa: E731
te = [t for t in X if t["split"] == "test"]
acc_lex = st.mean(
    st.mean(lx(by[(s, "human")]["ids"])) > st.mean(lx(by[(s, "ai")]["ids"])) for s in {t["source_id"] for t in te}
)
acc_true = st.mean(by[(s, "human")]["logit"] > by[(s, "ai")]["logit"] for s in {t["source_id"] for t in te})
print(
    f"3. held-out pairs ranked correctly (human above its paraphrase): probe {acc_true:.2f}  context-free lexicon {acc_lex:.2f}"
)
gap_true = [by[(s, "human")]["logit"] - by[(s, "ai")]["logit"] for s in {t["source_id"] for t in te}]
gap_lex = [
    st.mean(lx(by[(s, "human")]["ids"])) - st.mean(lx(by[(s, "ai")]["ids"])) for s in {t["source_id"] for t in te}
]
print(
    f"   lexicon gap / probe gap (mean): {st.mean(gap_lex) / st.mean(gap_true):.2f}   corr across pairs {corr(gap_true, gap_lex):.2f}"
)


# 4. sentence-group injections (causal, smell_locate) predicted by in-context contributions vs by the lexicon
def span_tokens(t, lo, hi):
    return [(i, c) for i, o, c in zip(t["ids"], t["off"], t["c"]) if lo <= o < hi]


inj, pred_ctx, pred_lex = [], [], []
for sid, r in L.items():
    h, a = by[(sid, "human")], by[(sid, "ai")]
    if "".join(g_["human"] for g_ in r["groups"]) != h["text"] or "".join(g_["ai"] for g_ in r["groups"]) != a["text"]:
        continue
    nh = len(h["ids"])
    ph = pa_ = 0
    for g_ in r["groups"]:
        th = span_tokens(h, ph, ph + len(g_["human"]))
        ta = span_tokens(a, pa_, pa_ + len(g_["ai"]))
        ph += len(g_["human"])
        pa_ += len(g_["ai"])
        if g_["sim"] >= 0.98:
            continue
        inj.append(g_["inject"])
        pred_ctx.append((sum(c for _, c in ta) - sum(c for _, c in th)) / nh)
        pred_lex.append((sum(lex.get(i, glob) for i, _ in ta) - sum(lex.get(i, glob) for i, _ in th)) / nh)
print(
    f"4. causal sentence injections (n {len(inj)}): corr with in-context contributions {corr(inj, pred_ctx):.2f}, "
    f"with context-free lexicon {corr(inj, pred_lex):.2f}"
)

# 5. the lexicon itself: tokens with >= 30 train occurrences, most DeepSeek-ward and most human-ward
items = [(V[i], len(v), (sum(v) + 5 * glob) / (len(v) + 5)) for i, v in g.items() if len(v) >= 30]
items.sort(key=lambda x: x[2])
print("5. most DeepSeek-ward tokens:", [(w, n, round(c, 2)) for w, n, c in items[:40]])
print("   most human-ward tokens:", [(w, n, round(c, 2)) for w, n, c in items[-40:]])
