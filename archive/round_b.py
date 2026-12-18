"""Round 0 of the rule-(b) loop (2026-12-11): base Qwen rewrites -> free gates -> Sol vs draft -> Sol meaning check on winners.
All texts come from data/tuples.jsonl (normalised; the 40 eval drafts and flagged tuples are never used here).
stages (outputs in data/round_b/):
  calib   -> calib_pairs.json  Sol calibration: 20 eval + 20 other clean tuples, human vs draft  [{id, register, human, ai}]
  genin   -> gen_in.json       writer input: N_ESSAY + N_ZHIHU clean non-eval drafts with task fields  (env N_ESSAY 100, N_ZHIHU 200)
  gate    gen_out.json -> judge_pairs.json   free gates on rewrites; pairs for codex_judge.py with human = REWRITE, ai = DRAFT,
          so "correct": true in Sol's output means Sol judged the rewrite more human than the draft
  meanin  sol_out.jsonl -> meaning_pairs.json   Sol winners -> codex_meaning.py MODE=task pairs {id, register, orig, new, points}
  report  -> report.json + pass.jsonl (rewrites Sol preferred AND judged consistent with rule (b))
usage: python scripts/round_b.py STAGE
"""

import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from normalize_tuples import drop_title, norm  # noqa: E402

D = ROOT / "data/round_b"
D.mkdir(parents=True, exist_ok=True)
T = [json.loads(l) for l in open(ROOT / "data/tuples.jsonl", encoding="utf-8")]
BY = {t["source_id"]: t for t in T}
CLEAN = [t for t in T if not t["issues"]]
rng = random.Random(11)


def dump(name, obj):
    json.dump(obj, open(D / name, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(name, len(obj))


def load_jsonl(name):
    return [json.loads(l) for l in open(D / name, encoding="utf-8")] if (D / name).exists() else []


stage = sys.argv[1]
if stage == "calib":
    ev = rng.sample([t for t in CLEAN if t["eval40"]], 20)
    other = rng.sample([t for t in CLEAN if not t["eval40"]], 20)
    dump(
        "calib_pairs.json",
        [
            {"id": t["source_id"], "register": t["register"], "human": t["human"]["text"], "ai": t["draft"]}
            for t in ev + other
        ],
    )
elif stage == "genin":
    import os

    pool = [t for t in CLEAN if not t["eval40"]]
    rows = []
    for reg, n in (("essay", int(os.environ.get("N_ESSAY", 100))), ("zhihu", int(os.environ.get("N_ZHIHU", 200)))):
        for t in rng.sample([t for t in pool if t["register"] == reg], n):
            k = t["task"]
            rows.append(
                {
                    "source_id": t["source_id"],
                    "register": reg,
                    "text": t["draft"],
                    "topic": k["topic"],
                    "purpose": k["purpose"],
                    "points": "\n".join(f"- {p}" for p in k["points"]),
                }
            )
    dump("gen_in.json", rows)
elif stage == "gate":
    out, seen, rej = [], set(), Counter()
    for o in json.load(open(D / "gen_out.json", encoding="utf-8")):
        t = BY[o["source_id"]]
        d, x = t["draft"], norm(drop_title(o["text"]))
        if o.get("finish") != "stop":
            rej["unfinished"] += 1
        elif len(x) < 200 or re.search(r"无法回答|抱歉", x[:60]):
            rej["refusal/short"] += 1
        elif not 0.8 <= len(x) / len(d) <= 1.2:
            rej["length"] += 1
        elif difflib.SequenceMatcher(None, d, x, autojunk=False).ratio() > 0.95:
            rej["near-copy"] += 1
        elif (o["source_id"], x) in seen:
            rej["duplicate"] += 1
        else:
            seen.add((o["source_id"], x))
            out.append({"id": f"{o['source_id']}|{o['sample']}", "register": t["register"], "human": x, "ai": d})
    print("rejected", dict(rej))
    dump("judge_pairs.json", out)
elif stage == "meanin":
    P = {p["id"]: p for p in json.load(open(D / "judge_pairs.json", encoding="utf-8"))}
    wins = [r for r in load_jsonl("sol_out.jsonl") if r["correct"]]
    dump(
        "meaning_pairs.json",
        [
            {
                "id": r["id"],
                "register": r["register"],
                "orig": P[r["id"]]["ai"],
                "new": P[r["id"]]["human"],
                "points": "\n".join(f"- {p}" for p in BY[r["id"].split("|")[0]]["task"]["points"]),
            }
            for r in wins
        ],
    )
elif stage == "report":
    P = {p["id"]: p for p in json.load(open(D / "judge_pairs.json", encoding="utf-8"))}
    S = {r["id"]: r for r in load_jsonl("sol_out.jsonl")}
    M = {r["id"]: r for r in load_jsonl("meaning_out.jsonl")}
    gen = json.load(open(D / "gen_out.json", encoding="utf-8"))
    rep = {
        "generated": len(gen),
        "gated": len(P),
        "sol_judged": len(S),
        "sol_prefers_rewrite": sum(r["correct"] for r in S.values()),
        "meaning_checked": len(M),
        "meaning_ok": sum(r["same"] for r in M.values()),
    }
    per = defaultdict(lambda: Counter())
    for i, r in S.items():
        reg = P[i]["register"]
        per[reg]["judged"] += 1
        per[reg]["sol_win"] += r["correct"]
        per[reg]["pass"] += r["correct"] and M.get(i, {}).get("same", False)
    rep["per_register"] = {k: dict(v) for k, v in per.items()}
    passed = [i for i, r in S.items() if r["correct"] and M.get(i, {}).get("same")]
    rep["drafts_with_pass"] = len({i.split("|")[0] for i in passed})
    rep["drafts_judged"] = len({i.split("|")[0] for i in S})
    with open(D / "pass.jsonl", "w", encoding="utf-8") as f:
        for i in passed:
            f.write(
                json.dumps(
                    {
                        "id": i,
                        "source_id": i.split("|")[0],
                        "register": P[i]["register"],
                        "draft": P[i]["ai"],
                        "rewrite": P[i]["human"],
                        "sol_reason": S[i]["reason"],
                        "meaning_reason": M[i]["reason"][-800:],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    json.dump(rep, open(D / "report.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
