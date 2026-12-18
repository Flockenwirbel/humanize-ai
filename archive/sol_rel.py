"""Test-retest reliability of Sol checks as GRPO uses them (2026-12-14, user: iterate until nothing about Sol is noisy).
usage: python3 scripts/sol_rel.py KIND passA.jsonl passB.jsonl [KIND passA passB ...]
KIND: abs (key score), gist (key same), cnt (key errors). Groups = id without the last "|k" (one draft's samples).
Per check: n, means A/B (drift), overall corr, within-draft corr (deviations from the draft mean, pooled), pair agreement
(pairs of one draft that pass A orders strictly: share that B orders the same way / ties / reversed)."""

import json
import statistics as st
import sys
from collections import defaultdict

KEY = {
    "abs": "score",
    "gist": "same",
    "cnt": "errors",
    "clean": "clean",
    "gistf": "gistf",
}  # gistf: fraction of passes "传达" (averaged files)


def load(p, k):
    o = {}
    for l in open(p, encoding="utf-8"):
        x = json.loads(l)
        o.setdefault(x["id"], float(x[k]) if k != "same" else float(bool(x[k])))
    return o


def report(kind, a, b):
    ids = sorted(set(a) & set(b))
    g = defaultdict(list)
    for i in ids:
        g[i.rsplit("|", 1)[0]].append(i)
    da, db = [], []
    same = tie = rev = 0
    for v in g.values():
        ma, mb = st.mean(a[i] for i in v), st.mean(b[i] for i in v)
        da += [a[i] - ma for i in v]
        db += [b[i] - mb for i in v]
        for x in range(len(v)):
            for y in range(x + 1, len(v)):
                sa = a[v[x]] - a[v[y]]
                if sa == 0:
                    continue
                sb = b[v[x]] - b[v[y]]
                same += sa * sb > 0
                tie += sb == 0
                rev += sa * sb < 0
    c = lambda x, y: round(st.correlation(x, y), 2) if len(set(x)) > 1 and len(set(y)) > 1 else None
    n = same + tie + rev or 1
    print(
        f"{kind:5s} n {len(ids)} mean A {st.mean(a[i] for i in ids):.2f} B {st.mean(b[i] for i in ids):.2f} | corr {c([a[i] for i in ids], [b[i] for i in ids])}"
        f" | within-draft corr {c(da, db)} | pairs ordered by A: same {same / n:.0%} tie {tie / n:.0%} reversed {rev / n:.0%} (n {n})"
    )
    return a, b


if __name__ == "__main__":
    args = sys.argv[1:]
    for j in range(0, len(args), 3):
        report(args[j], load(args[j + 1], KEY[args[j]]), load(args[j + 2], KEY[args[j]]))
