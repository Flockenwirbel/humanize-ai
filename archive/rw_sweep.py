"""Offline reward sweep on scored samples (no Sol calls). usage: python3 scripts/rw_sweep.py DIR  (env grid via SWEEP="HW,EW,COPYW;...")
For each setting: rows -> within-draft correlation of the advantage with human, grammar/word, meaning, copy share; and the mean
grammar/word / meaning of the top-advantage sample per draft vs the draft mean (what the gradient pushes toward)."""

import json
import os
import statistics as st
import subprocess
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
d = sys.argv[1]
H = {json.loads(l)["id"]: json.loads(l) for l in open(f"{d}/hum.jsonl")}
C = {json.loads(l)["id"]: json.loads(l) for l in open(f"{d}/chk.jsonl")}


def cp4(t, src, n=4):
    a, b = {t[k : k + n] for k in range(len(t) - n + 1)}, {src[k : k + n] for k in range(len(src) - n + 1)}
    return len(a & b) / max(1, len(a))


def wcorr(rows, f):  # pooled within-draft correlation of adv with f
    g = defaultdict(list)
    for r in rows:
        g[r["sid"]].append(r)
    xs, ys = [], []
    for v in g.values():
        if len(v) < 2:
            continue
        fm = st.mean(f(r) for r in v)
        am = st.mean(r["adv"] for r in v)
        xs += [r["adv"] - am for r in v]
        ys += [f(r) - fm for r in v]
    num = sum(a * b for a, b in zip(xs, ys))
    den = (sum(a * a for a in xs) * sum(b * b for b in ys)) ** 0.5 or 1
    return num / den


for s in os.environ.get("SWEEP", "2,1,20;2,3,20;2,5,20;1,3,20;1,5,20").split(";"):
    hw, ew, cw, mw = (s.split(",") + ["3"])[:4]
    env = dict(os.environ, HW=hw, EW=ew, COPYW=cw, MW=mw, DECOPY="0")
    subprocess.run([sys.executable, "scripts/rl_list.py", "rows", d], env=env, capture_output=True, check=True)
    rows = [json.loads(l) for l in open(f"{d}/grpo_rows.jsonl")]
    sc = [r for r in rows if r["id"] in H and r["id"] in C]
    for r in sc:
        r["sid"] = r["id"].rsplit("|", 1)[0]
    g = defaultdict(list)
    for r in sc:
        g[r["sid"]].append(r)
    top = [max(v, key=lambda r: r["adv"]) for v in g.values() if len(v) > 1]
    dm = lambda f: st.mean(f(t) - st.mean(f(r) for r in g[t["sid"]]) for t in top)
    fh, fg, fm, fc = (
        (lambda r: H[r["id"]]["h"]),
        (lambda r: C[r["id"]]["gw"]),
        (lambda r: C[r["id"]]["m"]),
        (lambda r: cp4(r["text"], r["input"])),
    )
    print(
        f"HW {hw} EW {ew} COPYW {cw} MW {mw} | within-draft corr: human {wcorr(sc, fh):+.2f} gw {wcorr(sc, fg):+.2f} meaning {wcorr(sc, fm):+.2f}"
        f" copy {wcorr(sc, fc):+.2f} | top vs draft mean: human {dm(fh):+.2f} gw {dm(fg):+.2f} meaning {dm(fm):+.3f} copy {dm(fc):+.3f}"
    )
