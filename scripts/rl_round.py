"""Helpers for the overnight GRPO loop (2026-12-14). Local side; box work is in scripts/rl_loop.sh.
  prompts LINE ROUND DIR      -> DIR/prompts.json: 300 drafts (75 essay + 225 zhihu), rotating, disjoint per line; never eval30/eval40/heldout
  rows DIR                    -> DIR/grpo_rows.jsonl from DIR/{samples.json,abs_in.json,abs.jsonl,gist.jsonl,cnt.jsonl} (reward as GRPO step 1)
  evalprep DIR                -> DIR/{p.json,a.json} from DIR/gen.json (eval30 x 4)
  evalstats DIR LABEL CURVE   -> one line of stats appended to CURVE; prints it; exit 3 if a stop rule fires
Stop rules (vs SFT student t07 on the same eval, double-scored Sol): Sol mean < t07 - 0.5; copies (sim > 0.9) > 5; mean len < 0.75; errors > t07 + 1.
"""

import difflib
import json
import os
import random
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


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def first(p, k):
    d = {}
    for x in jl(p):
        d.setdefault(x["id"], x[k])
    return d


mode = sys.argv[1]
if mode == "prompts":
    line, rnd, d = sys.argv[2], int(sys.argv[3]), sys.argv[4]
    os.makedirs(d, exist_ok=True)
    pool = [
        t
        for t in T.values()
        if t.get("draft") and not t.get("eval40") and t.get("split") != "heldout" and t["source_id"] not in EVAL30
    ]
    if os.environ.get(
        "TEACHER"
    ):  # 2026-12-15 teacher-guided GRPO: only drafts with a usable Gemini rewrite (data/rl/teacher.json)
        tk = json.load(open(os.environ["TEACHER"], encoding="utf-8"))
        pool = [t for t in pool if t["source_id"] in tk]
    if os.environ.get("EXCLUDE"):  # 2026-12-15 line K: leave out the drafts the start model was trained on (jsonl with "id")
        ex = {json.loads(l)["id"] for f in os.environ["EXCLUDE"].split(",") for l in open(f, encoding="utf-8")}
        pool = [t for t in pool if t["source_id"] not in ex]
    out = []
    for reg, n in (("essay", 75), ("zhihu", 225)):
        c = sorted((t for t in pool if t["register"] == reg), key=lambda t: t["source_id"])
        random.Random(reg).shuffle(c)
        k = (
            2 * (rnd - 2) + (0 if line == "A" else 1)
        ) * n  # line A takes even blocks, B odd blocks; cycles through the pool
        out += [c[(k + i) % len(c)] for i in range(n)]
    json.dump(
        [{"source_id": t["source_id"], "register": t["register"], "text": t["draft"]} for t in out],
        open(f"{d}/prompts.json", "w", encoding="utf-8"),
        ensure_ascii=False,
    )
    print("prompts", len(out))

elif mode == "rows":
    d = sys.argv[2]
    S = json.load(open(f"{d}/samples.json", encoding="utf-8"))
    A, M, E = (
        first(f"{d}/abs.jsonl", "score"),
        first(f"{d}/gist.jsonl", "same"),
        {k: int(v) for k, v in first(f"{d}/cnt.jsonl", "errors").items()},
    )
    med = st.median(E.values()) if E else 6
    rows = []
    for s in S:
        i, dr = f"{s['source_id']}|{s['sample']}", T[s["source_id"]]["draft"]
        if i in A:
            x = norm(s["text"])
            L = len(x) / len(dr)
            r = float(A[i])
            if (A[i] >= 7 or os.environ.get("GIST_ALL") == "1") and M.get(
                i
            ) is False:  # GIST_ALL=1: meaning loss costs 3 at any Sol score (2026-12-14 fix)
                r -= 3
            if L < 0.85:
                r -= 10 * (0.85 - L)
            if i in E:
                r -= float(os.environ.get("ERRW", 0.2)) * (E[i] - med)
        else:  # gated out (length outside 0.6-1.2, copy, loop, cut) or unscored
            x, r = s["text"], 1.0
        rows.append({"id": i, "sid": s["source_id"], "register": s["register"], "input": dr, "text": x, "r": r})
    g = defaultdict(list)
    for r in rows:
        g[r["sid"]].append(r["r"])
    dev = [r["r"] - st.mean(g[r["sid"]]) for r in rows]
    if (
        os.environ.get("DECOPY") == "1"
    ):  # findings §24: copying the draft must neither pay nor cost; remove the pooled within-draft slope of reward on copy share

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
    print(
        "rows",
        len(rows),
        "reward mean",
        round(st.mean(r["r"] for r in rows), 2),
        "scored",
        len(A),
        "gist",
        len(M),
        "counted",
        len(E),
    )

elif (
    mode == "split"
):  # split DIR NAME: DIR/NAME.json -> NAME_s.json (subscription) + NAME_a.json (API), by draft so a group shares one judge
    import hashlib

    d, name = sys.argv[2], sys.argv[3]
    X = json.load(open(f"{d}/{name}.json", encoding="utf-8"))
    side = lambda x: "a" if int(hashlib.md5(x["id"].split("|")[0].encode()).hexdigest(), 16) % 2 else "s"
    for s in "sa":
        json.dump(
            [x for x in X if side(x) == s], open(f"{d}/{name}_{s}.json", "w", encoding="utf-8"), ensure_ascii=False
        )
    print("split", name, sum(side(x) == "s" for x in X), sum(side(x) == "a" for x in X))

elif mode == "evalprep":
    d = sys.argv[2]
    g = json.load(open(f"{d}/gen.json", encoding="utf-8"))
    arm = os.path.basename(d.rstrip("/"))
    p = [
        {
            "id": f"{arm}|{x['source_id']}|{x['sample']}",
            "register": x["register"],
            "orig": EVAL30[x["source_id"]],
            "new": x["text"],
        }
        for x in g
    ]
    json.dump(p, open(f"{d}/p.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(
        [{"id": x["id"], "register": x["register"], "text": x["new"]} for x in p],
        open(f"{d}/a.json", "w", encoding="utf-8"),
        ensure_ascii=False,
    )
    print("eval items", len(p))

elif mode == "evalstats":
    d, label, curve = sys.argv[2], sys.argv[3], sys.argv[4]

    def stats(p, a1, a2, gist, cnt):
        rows = []
        for x in p:
            i = x["id"]
            if i not in a1:
                continue
            s = (a1[i] + a2[i]) / 2 if i in a2 else a1[i]
            L = len(x["new"]) / len(x["orig"])
            sim = difflib.SequenceMatcher(None, x["orig"], x["new"], autojunk=False).ratio()
            rows.append((s, bool(gist.get(i)), L, sim, cnt.get(i)))
        n = len(rows)
        return {
            "n": n,
            "sol": round(st.mean(r[0] for r in rows), 2),
            "ge7": round(sum(r[0] >= 7 for r in rows) / n, 3),
            "usable": round(sum(r[0] >= 7 and r[1] and r[2] >= 0.85 for r in rows) / n, 3),
            "gist": round(sum(r[1] for r in rows) / n, 3),
            "len": round(st.mean(r[2] for r in rows), 3),
            "copies": sum(r[3] > 0.9 for r in rows),
            "sim": round(st.mean(r[3] for r in rows), 3),
            "errors": round(st.mean(int(r[4]) for r in rows if r[4] is not None), 2)
            if any(r[4] is not None for r in rows)
            else None,
        }

    p = json.load(open(f"{d}/p.json", encoding="utf-8"))
    s = stats(
        p,
        first(f"{d}/abs1.jsonl", "score"),
        first(f"{d}/abs2.jsonl", "score"),
        first(f"{d}/gist.jsonl", "same"),
        first(f"{d}/cnt.jsonl", "errors"),
    )
    b = json.load(
        open(os.path.join(ROOT, os.environ.get("BASEFILE", "data/rl/base_t07.json")))
    )  # SFT student, eval30 x 4, same scoring (BASEFILE: API-scored baseline on the box)
    stop = []
    if s["sol"] < b["sol"] - 0.5:
        stop.append("sol")
    if s["copies"] > 5:
        stop.append("copies")
    if s["len"] < 0.75:
        stop.append("len")
    if s["errors"] is not None and b["errors"] is not None and s["errors"] > b["errors"] + 1:
        stop.append("errors")
    rec = {"label": label, **s, "stop": stop}
    open(curve, "a").write(json.dumps(rec) + "\n")
    print(json.dumps(rec))
    sys.exit(3 if stop else 0)

elif mode == "basestats":  # SFT student t07 x 4 with the same double scoring -> data/rl/base_t07.json
    P = [
        x
        for x in json.load(open(os.path.join(ROOT, "data/cnt2/pairs.json"), encoding="utf-8"))
        if x["id"].startswith("t07|")
    ]
    a1 = first(os.path.join(ROOT, "data/cnt2/abs.jsonl"), "score")
    a2 = {
        **first(os.path.join(ROOT, "data/gate/sf/t07re/abs.jsonl"), "score"),
        **first(os.path.join(ROOT, "data/rl/t07re2.jsonl"), "score"),
    }
    g, c = (
        first(os.path.join(ROOT, "data/cnt2/gist.jsonl"), "same"),
        first(os.path.join(ROOT, "data/cnt2/cnt.jsonl"), "errors"),
    )
    rows = []
    for x in P:
        i = x["id"]
        if i in a1:
            s = (a1[i] + a2[i]) / 2 if i in a2 else a1[i]
            L = len(x["new"]) / len(x["orig"])
            rows.append((s, bool(g.get(i)), L, c.get(i)))
    n = len(rows)
    b = {
        "n": n,
        "double": sum(x["id"] in a2 for x in P),
        "sol": round(st.mean(r[0] for r in rows), 2),
        "ge7": round(sum(r[0] >= 7 for r in rows) / n, 3),
        "usable": round(sum(r[0] >= 7 and r[1] and r[2] >= 0.85 for r in rows) / n, 3),
        "gist": round(sum(r[1] for r in rows) / n, 3),
        "len": round(st.mean(r[2] for r in rows), 3),
        "errors": round(st.mean(int(r[3]) for r in rows if r[3] is not None), 2),
    }
    os.makedirs(os.path.join(ROOT, "data/rl"), exist_ok=True)
    json.dump(b, open(os.path.join(ROOT, "data/rl/base_t07.json"), "w"))
    print(json.dumps(b))
