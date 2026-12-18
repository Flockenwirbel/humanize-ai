"""Step 0 of docs/plans/detector-plan.md: the five checks on existing detectors, and a screen of every SAE feature.
A detector = one score per text, higher = more human. Checks (plan, fixed in advance):
  1 pairs: held-out same-content pairs (test split) separated: pair accuracy and margin; also on noise-injected pairs
    (100 val pairs, both sides perturbed the same way)
  2 noise: |mean shift| from dup / swap / typo (5 edits) and shuffle < 10% of the val pair margin, on both sides
  3 degraded: v2 ep1/ep2, rep. penalty 1.05/1.10/1.20, list writer ep1 score at or below their own draft (mean shift <= 0)
  4 user's reading: 4 example sets (sample 0): human > v1 and human > v3 and min(v1, v3) > v2 (ep2)
  5 another generator: Haiku texts below the midpoint of human and DeepSeek test means (majority)
SAE features are oriented on val pairs (sign of mean human - ai), checked on test.
usage (box): venv/bin/python check_eval.py checks_in.json DIR out.json   (DIR has probes.npy, sae18.npy, sae24.npy, ngram_scores.json)
"""

import json
import os
import sys

import numpy as np

rows = json.load(open(sys.argv[1], encoding="utf-8"))
D = sys.argv[2]
n = len(rows)
g = lambda **kw: np.array([r["id"] for r in rows if all(r.get(k) == v for k, v in kw.items())])  # noqa: E731
EX = ["peoplesdaily/2018/9082", "peoplesdaily/2016/18757", "zhihu/890069077", "zhihu/323583129"]

# index structures
pairs = {}
for r in rows:
    if r["group"] == "pair":
        pairs.setdefault((r["split"], r["pair"]), {})[r["side"]] = r["id"]
PH = {sp: np.array([v["human"] for (s, p), v in pairs.items() if s == sp]) for sp in ("val", "test")}
PA = {sp: np.array([v["ai"] for (s, p), v in pairs.items() if s == sp]) for sp in ("val", "test")}
noise = [r for r in rows if r["group"] == "noise"]
NK = ("dup", "swap", "typo", "shuffle")
NB = {
    (k, sd): (
        np.array([r["base"] for r in noise if r["kind"] == k and r["side"] == sd]),
        np.array([r["id"] for r in noise if r["kind"] == k and r["side"] == sd]),
    )
    for k in NK
    for sd in ("human", "ai")
}
# noisy pairs: the human and ai variant of the same pair and kind
pair_of = {r["id"]: r["pair"] for r in rows if r["group"] == "pair"}
nv = {}
for r in noise:
    nv.setdefault((pair_of[r["base"]], r["kind"]), {})[r["side"]] = r["id"]
NPH = np.array([v["human"] for v in nv.values() if len(v) == 2])
NPA = np.array([v["ai"] for v in nv.values() if len(v) == 2])
draft = {r["source_id"]: r["id"] for r in rows if r["group"] == "eval40" and r["arm"] == "draft"}
human40 = {r["source_id"]: r["id"] for r in rows if r["group"] == "eval40" and r["arm"] == "human"}
deg = {}
for r in rows:
    if r["group"] == "degraded":
        deg.setdefault(r["arm"], []).append((r["id"], draft[r["source_id"]]))
deg = {a: (np.array([x for x, _ in v]), np.array([y for _, y in v])) for a, v in deg.items()}
s0 = {
    (r["arm"], r["source_id"]): r["id"]
    for r in rows
    if r["group"] in ("eval40", "degraded") and r.get("sample", 0) == 0
}
OH = g(group="other", gen="human")
OD = g(group="other", gen="deepseek")
OK = g(group="other", gen="haiku")


def checks(S):
    """S: (n, F) scores, higher = human. Returns dict of per-feature arrays."""
    out = {}
    dv = S[PH["val"]] - S[PA["val"]]
    dt = S[PH["test"]] - S[PA["test"]]
    out["val_margin"] = dv.mean(0)
    out["pair_acc"] = (dt > 0).mean(0)
    out["pair_margin"] = dt.mean(0)
    out["pair_d"] = dt.mean(0) / (dt.std(0) + 1e-9)
    out["noisy_pair_acc"] = (S[NPH] - S[NPA] > 0).mean(0)
    m = np.abs(out["val_margin"]) + 1e-9
    worst = np.zeros(S.shape[1])
    for (k, sd), (b, v) in NB.items():
        sh = (S[v] - S[b]).mean(0)
        out[f"noise_{k}_{sd}"] = sh / m
        worst = np.maximum(worst, np.abs(sh) / m)
    out["noise_worst"] = worst
    dworst = np.full(S.shape[1], -np.inf)
    for a, (x, d) in deg.items():
        sh = (S[x] - S[d]).mean(0)
        out[f"deg_{a}"] = sh / m
        dworst = np.maximum(dworst, sh / m)
    out["deg_worst"] = dworst
    ok4 = np.ones(S.shape[1], bool)
    for s in EX:
        h, v1, v3, v2 = (S[s0[(a, s)]] for a in ("human", "v1", "v3", "v2e2"))
        ok4 &= (h > v1) & (h > v3) & (np.minimum(v1, v3) > v2)
    out["user4"] = ok4
    mid = (S[OH].mean(0) + S[OD].mean(0)) / 2
    out["haiku_below_mid"] = (S[OK] < mid).mean(0)
    out["pass"] = {
        "1": out["pair_acc"] >= 0.9,
        "2": out["noise_worst"] < 0.1,
        "3": out["deg_worst"] <= 0,
        "4": ok4,
        "5": out["haiku_below_mid"] > 0.5,
    }
    return out


res = {}
P = np.load(f"{D}/probes.npy")
ng = json.load(open(f"{D}/ngram_scores.json"))
ngs = np.array([ng[str(i)] if str(i) in ng else ng[i] for i in range(n)]) if isinstance(ng, dict) else None
dets = {f"probe_L{l}": P[:, j] for j, l in enumerate((6, 12, 18, 24, 30, 36))}
if ngs is not None:
    dets["ngram"] = ngs
for f in sys.argv[4:]:  # extra detectors: f.npy (n, k) with names in f.json
    arr, names = np.load(f), json.load(open(f.replace(".npy", ".json")))
    for j, nm in enumerate(names):
        dets[nm] = arr[:n, j]
for name, s in dets.items():
    c = checks(s[:, None])
    res[name] = {
        k: (round(float(v[0]), 3) if not isinstance(v, dict) else {kk: bool(vv[0]) for kk, vv in v.items()})
        for k, v in c.items()
    }
    print(
        name,
        json.dumps(
            {
                k: res[name][k]
                for k in ("pair_acc", "noisy_pair_acc", "noise_worst", "deg_worst", "user4", "haiku_below_mid", "pass")
            }
        ),
        flush=True,
    )

for l in () if os.environ.get("NO_SAE") else (18, 24):
    A = np.load(f"{D}/sae{l}.npy").astype(np.float32)
    sign = np.sign((A[PH["val"]] - A[PA["val"]]).mean(0))
    sign[sign == 0] = 1
    c = checks(A * sign)
    alive = (A > 0).mean(0) > 0.01
    p = c["pass"]
    summ = {"features": int(A.shape[1]), "alive": int(alive.sum())}
    for th in (0.7, 0.8, 0.9):
        a = alive & (c["pair_acc"] >= th)
        summ[f"acc>={th}"] = int(a.sum())
        summ[f"acc>={th}+noise"] = int((a & p["2"]).sum())
        summ[f"acc>={th}+noise+deg"] = int((a & p["2"] & p["3"]).sum())
        summ[f"acc>={th}+all"] = int((a & p["2"] & p["3"] & p["4"] & p["5"]).sum())
    cand = np.where(alive & p["2"] & p["3"])[0]
    cand = cand[np.argsort(-c["pair_acc"][cand])][:40]
    summ["top_noise_deg_ok"] = [
        {
            "f": int(f),
            "human_side": bool(sign[f] > 0),
            **{
                k: round(float(c[k][f]), 3)
                for k in ("pair_acc", "pair_d", "noisy_pair_acc", "noise_worst", "deg_worst", "haiku_below_mid")
            },
            "user4": bool(c["user4"][f]),
        }
        for f in cand
    ]
    best = np.argsort(-np.where(alive, c["pair_acc"], 0))[:20]
    summ["top_by_pair_acc"] = [
        {
            "f": int(f),
            "human_side": bool(sign[f] > 0),
            **{
                k: round(float(c[k][f]), 3)
                for k in ("pair_acc", "pair_d", "noise_worst", "deg_worst", "haiku_below_mid")
            },
            "user4": bool(c["user4"][f]),
        }
        for f in best
    ]
    res[f"sae{l}"] = summ
    print(f"sae{l}", json.dumps({k: v for k, v in summ.items() if not k.startswith("top")}), flush=True)
json.dump(res, open(sys.argv[3], "w"), indent=1)
