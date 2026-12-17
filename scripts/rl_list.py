"""Line F helpers (2026-12-14, user "Go"): GRPO reward and eval from side-by-side Sol scoring (scripts/sol_list.py, findings §25).
listin DIR                    -> DIR/list_in.json: gated samples (DIR/abs_in.json) with {id, register, text, orig = draft, new}
agg OUT KEY FILE...           -> OUT: per id, mean of KEY over the pass files (same+gistf for KEY=check)
rows DIR                      -> DIR/grpo_rows.jsonl; reward = human + gw - 3 x (1 - meaning share) - 10 x (0.85 - len) if len < 0.85;
                                 gated-out samples: lowest reward of their draft - 1
evalin DIR                    -> DIR/ev_in.json (per eval draft: 4 SFT t07 rewrites "src|Sk" + 4 policy rewrites "src|Mk"), DIR/a.json (policy, single-text Sol)
evalstats DIR LABEL CURVE     -> line appended to CURVE; exit 3 if the stop rule fires (single-text Sol mean < SFT API baseline - 0.5)
"""

import json
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize_tuples import norm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = {json.loads(l)["source_id"]: json.loads(l) for l in open(os.path.join(ROOT, "data/tuples.jsonl"), encoding="utf-8")}
EVAL30 = {
    x["source_id"]: x["text"] for x in json.load(open(os.path.join(ROOT, "data/gate/sf/eval30.json"), encoding="utf-8"))
}


def cp4(t, src, n=4):  # share of the text's 4-grams that occur in the draft
    a, b = {t[k : k + n] for k in range(len(t) - n + 1)}, {src[k : k + n] for k in range(len(src) - n + 1)}
    return len(a & b) / max(1, len(a))


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


mode = sys.argv[1]
if mode == "listin":
    d = sys.argv[2]
    X = json.load(open(f"{d}/abs_in.json", encoding="utf-8"))
    out = [
        {
            "id": x["id"],
            "register": x["register"],
            "text": x["text"],
            "new": x["text"],
            "orig": T[x["id"].rsplit("|", 1)[0]]["draft"],
        }
        for x in X
    ]
    json.dump(out, open(f"{d}/list_in.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("list items", len(out), "drafts", len({x["id"].rsplit("|", 1)[0] for x in out}))

elif mode == "agg":
    out, key, files = sys.argv[2], sys.argv[3], sys.argv[4:]
    P = [{r["id"]: r for r in jl(f)} for f in files]
    P = [p for p in P if p]
    ids = set().union(*map(set, P))
    with open(out, "w", encoding="utf-8") as f:
        for i in sorted(ids):
            v = [p[i] for p in P if i in p]
            rec = {"id": i, "n": len(v)}
            if key == "check":
                rec.update(gw=st.mean(x["clean"] for x in v), m=st.mean(float(x["same"]) for x in v))
            else:
                rec.update(h=st.mean(x["score"] for x in v))
            f.write(json.dumps(rec) + "\n")
    print(
        "agg",
        out,
        len(ids),
        "ids; passes",
        len(P),
        "; ids with all passes",
        sum(len([p for p in P if i in p]) == len(P) for i in ids),
    )

elif mode == "rows":
    d = sys.argv[2]
    S = json.load(open(f"{d}/samples.json", encoding="utf-8"))
    H = {r["id"]: r for r in jl(f"{d}/hum.jsonl")}
    C = {r["id"]: r for r in jl(f"{d}/chk.jsonl")}
    rows = []
    for s in S:
        i, dr = f"{s['source_id']}|{s['sample']}", T[s["source_id"]]["draft"]
        if i in H and i in C:
            x = norm(s["text"])
            L = len(x) / len(dr)
            # HW: weight of human-likeness; COPYW: explicit penalty per unit of copy share (4-gram share of the draft), findings §26
            # EW: penalty per grammar/word point below 10 (2026-12-15 user: "penalise all errors heavily"); EW=1 = lines F/G
            # MW: penalty for meaning lost (share of passes answering 否), default 3 = lines F/G
            r = (
                float(os.environ.get("HW", 1)) * H[i]["h"]
                - float(os.environ.get("EW", 1)) * (10 - C[i]["gw"])
                - float(os.environ.get("MW", 3)) * (1 - C[i]["m"])
                - (10 * (0.85 - L) if L < 0.85 else 0)
                - float(os.environ.get("COPYW", 0)) * cp4(x, dr)
            )
        else:
            x, r = s["text"], None
        rows.append({"id": i, "sid": s["source_id"], "register": s["register"], "input": dr, "text": x, "r": r})
        if r is not None:  # components for ADV_MODE split / pareto (2026-12-16): human, grammar/word, meaning, rules (length + copy)
            rows[-1]["c"] = (H[i]["h"], C[i]["gw"], C[i]["m"],
                             -(10 * (0.85 - L) if L < 0.85 else 0) - float(os.environ.get("COPYW", 0)) * cp4(x, dr))
    g = defaultdict(list)
    for r in rows:
        if r["r"] is not None:
            g[r["sid"]].append(r["r"])
    for r in rows:
        if r["r"] is None:
            r["r"] = min(g[r["sid"]]) - 1 if g[r["sid"]] else 0.0
    g = defaultdict(list)
    for r in rows:
        g[r["sid"]].append(r["r"])
    dev = [r["r"] - st.mean(g[r["sid"]]) for r in rows]
    mode_adv = os.environ.get("ADV_MODE", "sum")
    if mode_adv in ("split", "pareto"):
        # 2026-12-16 user "try'em": change how a group's rewrites are compared, instead of one weighted sum.
        # split: center each component within its draft group, scale each by its own spread, then average (equal say each).
        # pareto: a rewrite's score = (# group members it beats on all of human, grammar/word, meaning) - (# that beat it),
        #         over group size; plus the rules component (length, copy) scaled the same way, so the hard rules still bind.
        # Unscored rows get the group's lowest value minus one spread.
        gi = defaultdict(list)
        for k, r in enumerate(rows):
            gi[r["sid"]].append(k)
        sc_dev = [None] * len(rows)
        if mode_adv == "split":
            parts = []
            for j in range(4):
                v = [None] * len(rows)
                for ks in gi.values():
                    xs = [rows[k]["c"][j] for k in ks if "c" in rows[k]]
                    for k in ks:
                        if "c" in rows[k]:
                            v[k] = rows[k]["c"][j] - st.mean(xs)
                s_ = st.pstdev([a for a in v if a is not None]) or 1.0
                parts.append([a / s_ if a is not None else None for a in v])
            for k in range(len(rows)):
                if "c" in rows[k]:
                    sc_dev[k] = sum(p[k] for p in parts) / 4
        else:
            rule = [None] * len(rows)
            for ks in gi.values():
                sk = [k for k in ks if "c" in rows[k]]
                for k in sk:
                    a = rows[k]["c"]
                    win = sum(all(a[j] >= rows[o]["c"][j] for j in range(3)) and any(a[j] > rows[o]["c"][j] for j in range(3))
                              for o in sk if o != k)
                    lose = sum(all(rows[o]["c"][j] >= a[j] for j in range(3)) and any(rows[o]["c"][j] > a[j] for j in range(3))
                               for o in sk if o != k)
                    sc_dev[k] = (win - lose) / max(1, len(sk) - 1)
                    rule[k] = a[3] - st.mean(rows[o]["c"][3] for o in sk)
            s_ = st.pstdev([a for a in rule if a is not None]) or 1.0
            s2 = st.pstdev([a for a in sc_dev if a is not None]) or 1.0
            for k in range(len(rows)):
                if sc_dev[k] is not None:
                    sc_dev[k] = sc_dev[k] / s2 + rule[k] / s_
        for ks in gi.values():
            have = [sc_dev[k] for k in ks if sc_dev[k] is not None]
            lo = (min(have) - 1) if have else 0.0
            m = st.mean([sc_dev[k] if sc_dev[k] is not None else lo for k in ks])
            for k in ks:
                dev[k] = (sc_dev[k] if sc_dev[k] is not None else lo) - m
        print("adv mode", mode_adv, end="; ")
    if mode_adv == "sum" and (
        os.environ.get("DECOPY", "1") == "1"
    ):  # findings §24/§26: grammar/word and meaning pay for copying the clean draft; remove the pooled within-draft slope

        def cp(t, src, n=4):
            a, b = {t[k : k + n] for k in range(len(t) - n + 1)}, {src[k : k + n] for k in range(len(src) - n + 1)}
            return len(a & b) / max(1, len(a))

        c = [cp(r["text"], r["input"]) for r in rows]
        gc = defaultdict(list)
        for r, v in zip(rows, c):
            gc[r["sid"]].append(v)
        dc = [v - st.mean(gc[r["sid"]]) for r, v in zip(rows, c)]
        slope = sum(a * b for a, b in zip(dev, dc)) / (sum(b * b for b in dc) or 1.0)
        dev = [a - slope * b for a, b in zip(dev, dc)]
        print("decopy slope", round(slope, 2), end="; ")
    sd = st.pstdev(dev) or 1.0
    with open(f"{d}/grpo_rows.jsonl", "w", encoding="utf-8") as f:
        for r, v in zip(rows, dev):
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "register": r["register"],
                        "input": r["input"],
                        "text": r["text"],
                        "adv": v / sd,
                        "r": r["r"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    sc = [r for r in rows if r["id"] in H and r["id"] in C]
    print(
        "rows",
        len(rows),
        "scored",
        len(sc),
        "reward mean",
        round(st.mean(r["r"] for r in sc), 2),
        "human",
        round(st.mean(H[r["id"]]["h"] for r in sc), 2),
        "gw",
        round(st.mean(C[r["id"]]["gw"] for r in sc), 2),
        "meaning",
        round(st.mean(C[r["id"]]["m"] for r in sc), 3),
        end="",
    )
    tr = [(r, v / sd) for r, v in zip(rows, dev) if r["id"].endswith("|T")]
    if tr:  # teacher-guided rounds: how the teacher rewrite ranks in its group
        ts = [r for r, _ in tr if r["id"] in H and r["id"] in C]
        print(
            f"; teacher n {len(tr)} scored {len(ts)} adv mean {st.mean(a for _, a in tr):+.2f} best-in-group {sum(r['r'] >= max(g[r['sid']]) for r, _ in tr)}",
            end="",
        )
        if ts:
            print(
                f" human {st.mean(H[r['id']]['h'] for r in ts):.2f} gw {st.mean(C[r['id']]['gw'] for r in ts):.2f} meaning {st.mean(C[r['id']]['m'] for r in ts):.3f}",
                end="",
            )
    print()

elif mode == "evalin":
    d = sys.argv[2]
    g = json.load(open(f"{d}/gen.json", encoding="utf-8"))
    S = [
        x
        for x in json.load(open(os.path.join(ROOT, "data/cnt2/pairs.json"), encoding="utf-8"))
        if x["id"].startswith("t07|")
    ]
    ev = []
    for x in S:
        _, s, k = x["id"].split("|")
        ev.append({"id": f"{s}|S{k}", "register": x["register"], "orig": EVAL30[s], "new": x["new"], "text": x["new"]})
    a = []
    for x in g:
        t = norm(x["text"])
        ev.append(
            {
                "id": f"{x['source_id']}|M{x['sample']}",
                "register": x["register"],
                "orig": EVAL30[x["source_id"]],
                "new": t,
                "text": t,
            }
        )
        a.append({"id": f"{x['source_id']}|M{x['sample']}", "register": x["register"], "text": t})
    json.dump(ev, open(f"{d}/ev_in.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(a, open(f"{d}/a.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("eval items", len(ev), "policy", len(a))

elif mode == "evalstats":
    d, label, curve = sys.argv[2], sys.argv[3], sys.argv[4]
    H = {r["id"]: r for r in jl(f"{d}/hum.jsonl")}
    C = {r["id"]: r for r in jl(f"{d}/chk.jsonl")}
    a1 = {r["id"]: r["score"] for r in jl(f"{d}/abs1.jsonl")}
    a2 = {r["id"]: r["score"] for r in jl(f"{d}/abs2.jsonl")}
    ev = {x["id"]: x for x in json.load(open(f"{d}/ev_in.json", encoding="utf-8"))}
    side = {}
    for t in "SM":
        k = [i for i in H if i.split("|")[1][0] == t and i in C]
        side[t] = (st.mean(H[i]["h"] for i in k), st.mean(C[i]["gw"] for i in k), st.mean(C[i]["m"] for i in k))
    M = [i for i in a1 if i in a2]
    sol = st.mean((a1[i] + a2[i]) / 2 for i in M)
    L = lambda i: len(ev[i]["new"]) / len(ev[i]["orig"])
    usable = sum((a1[i] + a2[i]) / 2 >= 7 and C.get(i, {}).get("m", 0) >= 0.5 and L(i) >= 0.85 for i in M)
    # SFT single-text Sol (API), ids t07|src|k. 2026-12-15 (findings §28): scored in the same run (DIR/abs_s1, abs_s2) when present —
    # the old baseline files mix reasoned and unreasoned answers from other hours
    same = os.path.exists(f"{d}/abs_s1.jsonl")
    bd = d if same else os.path.join(ROOT, "data/rl/D/base")
    b1 = {r["id"]: r["score"] for r in jl(f"{bd}/{'abs_s1' if same else 'abs1'}.jsonl")}
    b2 = {r["id"]: r["score"] for r in jl(f"{bd}/{'abs_s2' if same else 'abs2'}.jsonl")}
    sft_usable = 0
    for i in [i for i in ev if i.split("|")[1][0] == "S"]:
        s_, k_ = i.split("|")[0], i.split("|")[1][1:]
        j = f"t07|{s_}|{k_}"
        if j in b1 and j in b2 and (b1[j] + b2[j]) / 2 >= 7 and C.get(i, {}).get("m", 0) >= 0.5 and L(i) >= 0.85:
            sft_usable += 1
    base = json.load(open(os.path.join(ROOT, "data/rl/D/base_api.json")))
    if same:
        base = {"sol": st.mean((b1[i] + b2[i]) / 2 for i in b1 if i in b2)}
    stop = ["sol"] if sol < base["sol"] - 0.5 else []
    # 2026-12-15 overnight plan: 95 % ranges over drafts (bootstrap) of policy minus SFT; extra stop rules
    import random

    byd = defaultdict(lambda: {"S": [], "M": []})
    for i in H:
        if i in C:
            byd[i.split("|")[0]][i.split("|")[1][0]].append(
                (H[i]["h"], C[i]["m"], C[i]["gw"], cp4(ev[i]["new"], ev[i]["orig"]))
            )
    ks = [k for k in byd if byd[k]["S"] and byd[k]["M"]]
    rng = random.Random(0)
    ci = {}
    for j, name in enumerate(("human", "meaning", "gw", "copy")):
        g = []
        for _ in range(2000):
            kk = [rng.choice(ks) for _ in ks]
            g.append(st.mean(x[j] for k in kk for x in byd[k]["M"]) - st.mean(x[j] for k in kk for x in byd[k]["S"]))
        g.sort()
        ci[name] = [round(st.mean(g), 3), round(g[50], 3), round(g[1950], 3)]
    prev = [json.loads(l) for l in open(curve)] if os.path.exists(curve) else []
    human_low = ci["human"][2] < 0
    if human_low and prev and prev[-1].get("human_low"):
        stop.append("human lower twice")
    if ci["meaning"][2] < 0:
        stop.append("meaning lower")
    if ci["copy"][1] > 0.03:
        stop.append("copy > SFT + 3 pt")
    if os.environ.get("STOP_MODE") == "fatal":  # 2026-12-15 line K (user: "only fatal failure triggers the gates"); start C2 ep4 =
        # single-text 5.65, side meaning 0.77, gw 7.30
        stop = [
            r
            for r, bad in (
                ("fatal: meaning < 0.60", side["M"][2] < 0.60),
                ("fatal: grammar/word < 6.0", side["M"][1] < 6.0),
                ("fatal: single-text Sol < 4.5", sol < 4.5),
                ("fatal: copy back above SFT + 3 pt", ci["copy"][1] > 0.03),
            )
            if bad
        ]
    s = {
        "label": label,
        "n": len(M),
        "sol": round(sol, 2),
        "ge7": round(sum((a1[i] + a2[i]) / 2 >= 7 for i in M) / len(M), 3),
        "usable": round(usable / len(M), 3),
        "usable_n": usable,
        "sft_usable_n": sft_usable,
        "sft_sol": round(base["sol"], 2),
        "sft_same_run": same,
        "len": round(st.mean(L(i) for i in M), 3),
        "vsSFT_human": round(side["M"][0] - side["S"][0], 2),
        "vsSFT_gw": round(side["M"][1] - side["S"][1], 2),
        "vsSFT_meaning": round(side["M"][2] - side["S"][2], 3),
        "side_SFT": [round(v, 2) for v in side["S"]],
        "side_policy": [round(v, 2) for v in side["M"]],
        "ci_vsSFT": ci,
        "human_low": human_low,
        "stop": stop,
    }
    with open(curve, "a") as f:
        f.write(json.dumps(s) + "\n")
    print(json.dumps(s))
    sys.exit(3 if stop else 0)
