"""DPO round data (2026-12-11 plan): student samples -> free gates -> Sol absolute -> Sol gist on >=7 -> pairs.

usage:
  python scripts/dpo_pairs.py gate  samples.json dir     -> dir/abs_in.json (gated samples, id = source_id|sample), dir/gates.json
  python scripts/dpo_pairs.py gist  dir                  -> dir/gist_in.json (samples with Sol >= CHOSEN_MIN)
  python scripts/dpo_pairs.py pairs dir                  -> dir/pairs.jsonl {register, input, chosen, rejected, ...}
Sol runs in between: codex_absolute.py dir/abs_in.json dir/abs.jsonl ; MODE=gist codex_meaning.py dir/gist_in.json dir/gist.jsonl
Gates: length 0.6–1.2 of the draft, char similarity to the draft < 0.85, no repeated sentence >= 2 times, finished (not cut).
Pairs: chosen = highest Sol >= CHOSEN_MIN (7) passing gist; rejected = gated sample with Sol <= REJ_MAX (5), the one closest
in length to chosen; drafts with a chosen but no such rejected use the draft itself as rejected, capped at DRAFT_REJ_SHARE (0.2).
"""

import difflib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize_tuples import norm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = {json.loads(l)["source_id"]: json.loads(l) for l in open(os.path.join(ROOT, "data/tuples.jsonl"), encoding="utf-8")}
CHOSEN_MIN, REJ_MAX = int(os.environ.get("CHOSEN_MIN", 7)), int(os.environ.get("REJ_MAX", 5))
mode = sys.argv[1]


def loops(x):
    s = [t for t in re.split(r"[。！？]", x) if len(t) > 8]
    return len(s) - len(set(s))


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


if mode == "gate":
    S, d = json.load(open(sys.argv[2], encoding="utf-8")), sys.argv[3]
    os.makedirs(d, exist_ok=True)
    keep, stat = [], {}
    for s in S:
        x, dr = norm(s["text"]), T[s["source_id"]]["draft"]
        why = (
            "cut"
            if s.get("finish") == "length"
            else "len"
            if not 0.6 <= len(x) / len(dr) <= 1.2
            else "loop"
            if loops(x) >= 2
            else "copy"
            if difflib.SequenceMatcher(None, dr, x, autojunk=False).ratio() >= 0.85
            else "ok"
        )
        stat[why] = stat.get(why, 0) + 1
        if why == "ok":
            keep.append({"id": f"{s['source_id']}|{s['sample']}", "register": s["register"], "text": x})
    json.dump(keep, open(f"{d}/abs_in.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(len(S), stat)

elif mode == "gist":
    d = sys.argv[2]
    A = {a["id"]: a for a in jl(f"{d}/abs.jsonl")}
    X = {x["id"]: x for x in json.load(open(f"{d}/abs_in.json", encoding="utf-8"))}
    G = [
        {"id": i, "register": X[i]["register"], "orig": T[i.split("|")[0]]["draft"], "new": X[i]["text"]}
        for i, a in A.items()
        if a["score"] >= CHOSEN_MIN or os.environ.get("GIST_ALL") == "1"
    ]  # GIST_ALL=1: every scored sample (2026-12-14 fix)
    json.dump(G, open(f"{d}/gist_in.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("scored", len(A), "to gist", len(G))

elif (
    mode == "cnt"
):  # 2026-12-13: error counts for the chosen candidates (Sol >= CHOSEN_MIN and gist pass) -> dir/cnt_in.json
    d = sys.argv[2]
    A = {a["id"]: a["score"] for a in jl(f"{d}/abs.jsonl")}
    M = {m["id"]: m["same"] for m in jl(f"{d}/gist.jsonl")}
    X = {x["id"]: x for x in json.load(open(f"{d}/abs_in.json", encoding="utf-8"))}
    C = [
        {"id": i, "register": X[i]["register"], "orig": T[i.split("|")[0]]["draft"], "new": X[i]["text"]}
        for i in A
        if os.environ.get("CNT_ALL") == "1" or (A[i] >= CHOSEN_MIN and M.get(i))
    ]  # CNT_ALL=1 (2026-12-14 RL vs errors): every scored sample
    json.dump(C, open(f"{d}/cnt_in.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("to count", len(C))

elif mode == "pairs":
    d = sys.argv[2]
    A = {a["id"]: a["score"] for a in jl(f"{d}/abs.jsonl")}
    M = {m["id"]: m["same"] for m in jl(f"{d}/gist.jsonl")}
    E = {e["id"]: int(e["errors"]) for e in jl(f"{d}/cnt.jsonl")}  # empty -> selection by Sol only (old behaviour)
    ERR_GAP = int(os.environ.get("ERR_GAP", 3))
    X = {x["id"]: x for x in json.load(open(f"{d}/abs_in.json", encoding="utf-8"))}
    by = {}
    for i in A:
        by.setdefault(i.split("|")[0], []).append(i)
    out, draft_rej, n_ch = [], [], 0
    floor = float(os.environ.get("LEN_FLOOR", 0))  # user 2026-12-11: length floor (0.7 of the draft) on chosen
    short = lambda i: len(X[i]["text"]) < floor * len(T[i.split("|")[0]]["draft"])  # noqa: E731
    for sid, ids in by.items():
        ch = [i for i in ids if A[i] >= CHOSEN_MIN and M.get(i) and not short(i)]
        if not ch:
            continue
        n_ch += 1
        c = min(ch, key=lambda i: (E.get(i, 99), -A[i])) if E else max(ch, key=lambda i: A[i])
        if E and c in E:  # extra pair: same bar (Sol >= 7, gist) but ERR_GAP+ more errors -> rejected
            worse = [i for i in ch if i in E and E[i] >= E[c] + ERR_GAP]
            if worse:
                w = max(worse, key=lambda i: E[i])
                out.append(
                    {
                        "id": sid,
                        "register": T[sid]["register"],
                        "input": T[sid]["draft"],
                        "chosen": X[c]["text"],
                        "chosen_score": A[c],
                        "rejected": X[w]["text"],
                        "rejected_score": A[w],
                        "rejected_kind": "errors",
                    }
                )
        cut = [
            i for i in ids if short(i) and A[i] >= CHOSEN_MIN
        ]  # over-cut but well scored: the behaviour the floor targets
        rej = [i for i in ids if A[i] <= REJ_MAX]
        rec = {
            "id": sid,
            "register": T[sid]["register"],
            "input": T[sid]["draft"],
            "chosen": X[c]["text"],
            "chosen_score": A[c],
        }
        if cut:
            r = max(cut, key=lambda i: A[i])
            out.append({**rec, "rejected": X[r]["text"], "rejected_score": A[r], "rejected_kind": "short"})
        elif rej:
            r = min(rej, key=lambda i: abs(len(X[i]["text"]) - len(X[c]["text"])))
            out.append({**rec, "rejected": X[r]["text"], "rejected_score": A[r], "rejected_kind": "sample"})
        else:
            draft_rej.append({**rec, "rejected": T[sid]["draft"], "rejected_score": None, "rejected_kind": "draft"})
    cap = int(
        float(os.environ.get("DRAFT_REJ_SHARE", 0.2)) * len(out) / (1 - float(os.environ.get("DRAFT_REJ_SHARE", 0.2)))
    )
    out += draft_rej[:cap]
    with open(f"{d}/pairs.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        "drafts",
        len(by),
        "with chosen",
        n_ch,
        "pairs",
        len(out),
        "draft-rejected",
        min(cap, len(draft_rej)),
        "of",
        len(draft_rej),
        "short-rejected",
        sum(r["rejected_kind"] == "short" for r in out),
        "error-rejected",
        sum(r["rejected_kind"] == "errors" for r in out),
        "essay pairs",
        sum(r["register"] == "essay" for r in out),
    )
