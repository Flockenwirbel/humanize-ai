"""Out-of-genre test, scoring (2026-12-16). Same usable rule as rl_list.py evalstats: single-text Sol mean of 2 passes >= 7,
meaning kept in >= 50 % of the side-by-side check passes, length >= 0.85 x draft. K-r10 ("M") and s4r7m6 ("S") rewrites of each
draft share one side-by-side list, as in the test-set evals.

usage: python scripts/genre_score.py build DIR   (DIR has probe.json, genre_k10.json, genre_sft.json -> ev_in.json, a.json)
       python scripts/genre_score.py stats DIR   (after scoring: per genre and arm)
"""

import json
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize_tuples import norm  # noqa: E402


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def build(d):
    P = {r["source_id"]: r for r in json.load(open(f"{d}/probe.json", encoding="utf-8"))}
    ev, a = [], []
    for tag, f in (("M", "genre_k10.json"), ("S", "genre_sft.json")):
        for x in json.load(open(f"{d}/{f}", encoding="utf-8")):
            s = x["source_id"]
            new = norm(x["text"])
            i = f"{s}|{tag}{x['sample']}"
            ev.append({"id": i, "register": P[s]["register"], "orig": P[s]["draft"], "new": new, "text": new})
            a.append({"id": i, "register": P[s]["register"], "text": new})
    for s, r in P.items():  # calibration: does Sol still tell human from draft in these genres?
        a.append({"id": f"{s}|draft", "register": r["register"], "text": r["draft"]})
        a.append({"id": f"{s}|human", "register": r["register"], "text": r["human"]})
    json.dump(ev, open(f"{d}/ev_in.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(a, open(f"{d}/a.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("side-by-side items", len(ev), "single-text items", len(a))


def stats(d):
    P = {r["source_id"]: r for r in json.load(open(f"{d}/probe.json", encoding="utf-8"))}
    A1 = {r["id"]: r["score"] for r in jl(f"{d}/abs1.jsonl")}
    A2 = {r["id"]: r["score"] for r in jl(f"{d}/abs2.jsonl")}
    H = {r["id"]: r for r in jl(f"{d}/hum.jsonl")}
    C = {r["id"]: r for r in jl(f"{d}/chk.jsonl")}
    sol = lambda i: (A1[i] + A2[i]) / 2 if i in A1 and i in A2 else None  # noqa: E731
    out = defaultdict(lambda: defaultdict(list))
    for x in json.load(open(f"{d}/ev_in.json", encoding="utf-8")):
        s, t = x["id"].rsplit("|", 1)
        g, arm = P[s]["register"], t[0]
        so, L = sol(x["id"]), len(x["new"]) / len(x["orig"])
        if so is None or x["id"] not in C:
            continue
        o = out[(g, arm)]
        o["sol"].append(so)
        o["usable"].append(so >= 7 and C[x["id"]]["m"] >= 0.5 and L >= 0.85)
        o["len"].append(L)
        o["gw"].append(C[x["id"]]["gw"])
        o["m"].append(C[x["id"]]["m"])
        if x["id"] in H:
            o["h"].append(H[x["id"]]["h"])
    for g in ("news", "fiction"):
        for kind in ("human", "draft"):
            v = [sol(f"{s}|{kind}") for s, r in P.items() if r["register"] == g and sol(f"{s}|{kind}") is not None]
            print(f"{g:8s} {kind:6s} sol {st.mean(v):.2f} (n {len(v)})" if v else f"{g} {kind} -")
        for arm, name in (("M", "K-r10"), ("S", "s4r7m6")):
            o = out[(g, arm)]
            if o["sol"]:
                print(f"{g:8s} {name:6s} usable {sum(o['usable'])}/{len(o['usable'])}  sol {st.mean(o['sol']):.2f}  "
                      f"side human {st.mean(o['h']):.2f}  gw {st.mean(o['gw']):.2f}  meaning {st.mean(o['m']):.2f}  "
                      f"len {st.mean(o['len']):.2f}")


if __name__ == "__main__":
    {"build": build, "stats": stats}[sys.argv[1]](sys.argv[2])
