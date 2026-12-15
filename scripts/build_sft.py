"""SFT data from deepseek -> Gemini Hydrogen -> Sol tuples (user 2026-12-11: "Use deepseek-hydrogen-sol tuples to build enough sft data";
then "stop sampling, start sft data building": one Gemini 4 Hydrogen Medium sample per draft via the agy CLI, teacher prompt with the
uneven-attention rule + stance guard, Sol judges with the repaired (no-faults) reference).
Streaming: DeepSeek draft (tuples.jsonl, clean, non-eval) -> Gemini 4 Hydrogen rewrite via local Antigravity (AGY_WORKERS parallel)
-> Sol absolute score alone (codex_absolute prompt); if score >= MIN_SCORE, Sol gist check (codex_meaning MODE=gist, user 2026-12-11:
lost points don't matter, enough if it reads natural and conveys what the draft wants to tell). keep = score >= MIN_SCORE and gist pass.
Records from the earlier points-count gate are re-decided with the gist check at start (migrate()).
Order: the 297 round-0 training drafts first, then the rest of the clean non-eval pool (seeded shuffle).
Stops when TARGET kept, the pool is exhausted, or Antigravity fails (start error, or 3 empty replies in a row: quota/capacity).
usage: uv run python scripts/build_sft.py   (env TARGET 400, MIN_SCORE 7, AGY_WORKERS 4, SOL_WORKERS 6)
  -> data/sft_gemini/records.jsonl {id, register, draft_raw, rewrite, score, abs_reason, gist, gist_reason, keep}   (resumable)
"""

import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("MODE", "gist")
os.environ.setdefault("CODEX_MODEL", "gpt-6.2-sol")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import agy_rewrite as agy  # noqa: E402
import codex_absolute  # noqa: E402
import codex_meaning  # noqa: E402
from normalize_tuples import drop_title, norm  # noqa: E402

TARGET = int(os.environ.get("TARGET", 400))
MIN_SCORE = int(os.environ.get("MIN_SCORE", 7))
OUT = ROOT / os.environ.get("OUT", "data/sft_gemini/records.jsonl")
LEN_MIN = float(
    os.environ.get("LEN_MIN", 0)
)  # user 2026-12-12: Gemini rewrites must be >= 0.9 of the draft; shorter ones are not judged
MAX_CALLS = int(os.environ.get("MAX_CALLS", 10**9))  # cap on Gemini calls this run (moderate use)
API = os.environ.get("GEMINI_BACKEND") == "api"
MIX = os.environ.get("GEMINI_BACKEND") == "mix"  # user 2026-12-12: subscription (agy CLI) in parallel with the API key
CLI_SLOTS = threading.Semaphore(int(os.environ.get("CLI_WORKERS", 4)))
OUT.parent.mkdir(parents=True, exist_ok=True)

T = {json.loads(l)["source_id"]: json.loads(l) for l in open(ROOT / "data/tuples.jsonl", encoding="utf-8")}
first = [r["id"] for r in json.load(open(ROOT / "data/teach/in_all.json", encoding="utf-8"))]
rest = [i for i, t in T.items() if not t["issues"] and not t["eval40"] and i not in set(first)]
random.Random(17).shuffle(rest)
order = first + rest
if os.environ.get("ORDER") == "kept_first":  # drafts that already gave a kept old-prompt pair come first (higher yield)
    was = set()
    for f in ("records.jsonl", "records_essay_extra.jsonl"):
        for l in open(ROOT / "data/sft_gemini" / f, encoding="utf-8"):
            r = json.loads(l)
            if r["keep"]:
                was.add(r["id"].split("#")[0])
    order = [i for i in order if i in was] + [i for i in order if i not in was]
if os.environ.get("IDS_FILE"):  # explicit call order, one id per line; "<id>#<tag>" = extra sample of <id>
    order = [x.strip() for x in open(ROOT / os.environ["IDS_FILE"], encoding="utf-8") if x.strip()]
    for x in order:
        T[x] = T[x.split("#")[0]]
if os.environ.get("SKIP_FROM"):  # records file whose draft ids are skipped (already tried with an earlier prompt)
    tried = {json.loads(l)["id"].split("#")[0] for l in open(ROOT / os.environ["SKIP_FROM"], encoding="utf-8")}
    order = [i for i in order if i not in tried]
if os.environ.get(
    "RETRY_SHORT"
):  # one more Gemini call "<id>#r1" for every draft whose reply fell under LEN_MIN in OUT
    short = [
        json.loads(l)["id"]
        for l in open(OUT, encoding="utf-8")
        if json.loads(l).get("score") is None and "#" not in json.loads(l)["id"]
    ]
    order = [f"{i}#r1" for i in short]
    for x in order:
        T[x] = T[x.split("#")[0]]
EXTRA = int(
    os.environ.get("ESSAY_EXTRA", 0)
)  # >0: extra Gemini samples "<id>#k" for every pool essay not yet kept (user 2026-12-11: go)
if EXTRA:
    main = {json.loads(l)["id"]: json.loads(l)["keep"] for l in open(OUT, encoding="utf-8")}
    OUT = OUT.parent / "records_essay_extra.jsonl"
    ess = [i for i in order if T[i]["register"] == "essay" and not main.get(i)]
    untried = [i for i in ess if i not in main]
    order = [f"{i}#{k}" for k in range(1, EXTRA + 1) for i in untried + [i for i in ess if i in main]]
    for x in order:
        T[x] = T[x.split("#")[0]]
done = {json.loads(l)["id"]: json.loads(l)["keep"] for l in open(OUT, encoding="utf-8")} if OUT.exists() else {}
kept = [sum(done.values())]
KEPT_BASE = {i.split("#")[0] for i, k in done.items() if k}
stop = threading.Event()
lock = threading.Lock()
empty_run = [0]
META = re.compile(
    r"原文为|全文约|原文标题|标题《|字数"
)  # 88/3317 tuples carry source metadata as "points"; not facts to keep


def fact_points(t):
    return "\n".join("- " + p for p in t["task"]["points"] if not META.search(p))


def sol_score(reg, text):
    ans, _ = codex_absolute.sol_call.run(
        codex_absolute.PROMPT.format(reg=codex_absolute.REG[reg], ref=codex_absolute.REFERENCE, text=text)
    )
    m = re.findall(r"评分[:：]\s*(\d+)", ans)
    return (int(m[-1]) if m else None), ans


def gist(i, rewrite):
    """User 2026-12-11: losing task points is fine; keep if it conveys what the draft wants to tell the reader (MODE=gist)."""
    t = T[i]
    mrec, _ = codex_meaning.judge({"id": i, "register": t["register"], "orig": t["draft"], "new": norm(rewrite)})
    return mrec


def judge(i, rewrite):
    t = T[i]
    ratio = len(norm(rewrite)) / len(t["draft"])
    if ratio < LEN_MIN:  # free gate before any Sol call
        rec = {
            "id": i,
            "register": t["register"],
            "draft_raw": drop_title(t["draft_raw"]),
            "rewrite": rewrite,
            "score": None,
            "abs_reason": None,
            "gist": None,
            "gist_reason": None,
            "keep": False,
            "len": round(ratio, 3),
        }
        with lock:
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{i} len {ratio:.2f} < {LEN_MIN} -  kept {kept[0]}", flush=True)
        return
    score, abs_reason = sol_score(t["register"], norm(rewrite))
    if score is None:
        print("sol noanswer", i, flush=True)
        return
    mrec = gist(i, rewrite) if score >= MIN_SCORE else None  # gist check only where the score already qualifies
    if score >= MIN_SCORE and mrec is None:
        print("sol noanswer (gist)", i, flush=True)
        return
    keep = bool(mrec and mrec["same"])
    rec = {
        "id": i,
        "register": t["register"],
        "draft_raw": drop_title(t["draft_raw"]),
        "rewrite": rewrite,
        "score": score,
        "abs_reason": abs_reason,
        "gist": mrec["same"] if mrec else None,
        "gist_reason": mrec["reason"] if mrec else None,
        "keep": keep,
        "len": round(ratio, 3),
    }
    with lock:
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        kept[0] += keep
        if keep:
            KEPT_BASE.add(i.split("#")[0])
        print(f"{i} score {score} gist {rec['gist']} {'KEEP' if keep else '-'}  kept {kept[0]}", flush=True)
        if kept[0] >= TARGET:
            stop.set()


def migrate():
    """Records judged with the old points-count gate: re-decide keep with the gist check (only where score qualifies)."""
    if not OUT.exists():
        return
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    for r in rows:
        if "gist" not in r:
            m = gist(r["id"], r["rewrite"]) if r["score"] >= MIN_SCORE else None
            r.update(gist=m["same"] if m else None, gist_reason=m["reason"] if m else None, keep=bool(m and m["same"]))
            print("migrated", r["id"], r["score"], r["gist"], flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    done.clear()
    done.update({r["id"]: r["keep"] for r in rows})
    kept[0] = sum(done.values())


QUOTA = {"t": 0.0, "ok": True}
CALLS = [0]


def quota_ok():
    """User 2026-12-11: save Gemini quota for their own work. Stop new Gemini calls once the weekly or 5-hour remaining
    share falls to MIN_WEEKLY / MIN_5H percent (checked at most every 2 min via `agy usage`)."""
    with lock:
        if time.time() - QUOTA["t"] < 120:
            return QUOTA["ok"]
        QUOTA["t"] = time.time()
        out = subprocess.run(["agy", "usage"], capture_output=True, text=True, timeout=120, cwd="/tmp").stdout
        w = re.search(r"Gemini Models\s+Weekly Limit Remaining\s+(\d+)%", out)
        h = re.search(r"Gemini Models\s+Five Hour Limit Remaining\s+(\d+)%", out)
        if w and h:
            QUOTA["ok"] = int(w.group(1)) > int(os.environ.get("MIN_WEEKLY", 40)) and int(h.group(1)) > int(
                os.environ.get("MIN_5H", 40)
            )
            if not QUOTA["ok"]:
                print(
                    f"{'CLI off:' if MIX else 'STOP'} quota floor reached (weekly {w.group(1)}%, 5-hour {h.group(1)}%)",
                    flush=True,
                )
                if not MIX:  # mixed mode: only the subscription side stops, the API side continues
                    stop.set()
        return QUOTA["ok"]


def generate(i, sol_pool):
    if (
        EXTRA and i.split("#")[0] in KEPT_BASE
    ):  # this essay already has a kept extra sample: no more Gemini calls for it
        return
    if i in CACHE:  # Gemini already rewrote it but Sol failed last time: judge again, no new Gemini call
        sol_pool.submit(judge, i, CACHE[i])
        return
    if stop.is_set() or (not API and not MIX and not quota_ok()):
        return
    with lock:
        if CALLS[0] >= MAX_CALLS:
            if not stop.is_set():
                print(f"STOP call cap {MAX_CALLS} reached", flush=True)
            stop.set()
            return
        CALLS[0] += 1
    t = T[i]
    k = t["task"]
    item = {
        "register": t["register"],
        "text": drop_title(t["draft_raw"]),
        "topic": k["topic"],
        "purpose": k["purpose"],
        "points": fact_points(t),
    }
    prompt = agy.PROMPT.format(
        reg=agy.REG[item["register"]], ref=agy.REFERENCE, **{x: item[x] for x in ("topic", "purpose", "points", "text")}
    )
    use_cli = MIX and CLI_SLOTS.acquire(blocking=False)
    if use_cli and not quota_ok():
        CLI_SLOTS.release()
        use_cli = False
    try:
        if MIX and not use_cli:
            ans, cid, _ = agy.api_rewrite(prompt)
        else:
            ans, cid, _ = agy.cli_rewrite(
                prompt
            )  # official agy CLI, AGY_MODEL (default gemini-4-hydrogen-medium); GEMINI_BACKEND=api -> API
    finally:
        if use_cli:
            CLI_SLOTS.release()
    if ans is None:
        print("STOP agy failed (quota/capacity?)", i, cid, flush=True)
        stop.set()
        return
    with lock:
        empty_run[0] = 0 if len(ans) >= 200 else empty_run[0] + 1
        if empty_run[0] >= 3:
            print("STOP 3 empty Gemini replies in a row (quota/capacity?)", cid, flush=True)
            stop.set()
    if len(ans) < 200:
        print("gemini noanswer", i, cid, repr(ans[:150]), flush=True)
        return
    with lock:
        with open(GEN, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "id": i,
                        "rewrite": ans,
                        "conversation_id": cid,
                        "via": "cli" if use_cli or not (API or MIX) else "api",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    sol_pool.submit(judge, i, ans)


migrate()
GEN = OUT.parent / os.environ.get(
    "GEN_FILE", "gemini_raw.jsonl"
)  # every Gemini rewrite as soon as it arrives (so a Sol failure never costs a Gemini call)
CACHE = {json.loads(l)["id"]: json.loads(l)["rewrite"] for l in open(GEN, encoding="utf-8")} if GEN.exists() else {}
CACHE = {i: x for i, x in CACHE.items() if i not in done and i in set(order)}
print("start kept", kept[0], "cached unjudged", len(CACHE), flush=True)
with ThreadPoolExecutor(int(os.environ.get("SOL_WORKERS", 6))) as sol_pool:
    with ThreadPoolExecutor(int(os.environ.get("AGY_WORKERS", 4))) as gen_pool:
        for i in order:
            if i not in done:
                gen_pool.submit(generate, i, sol_pool)
print("END kept", kept[0], "records", sum(1 for _ in open(OUT, encoding="utf-8")) if OUT.exists() else 0, flush=True)
