"""Probe of the ≥0.9-length teacher prompt (user 2026-12-12: "ask Gemini to write 0.9x or more length; always trimming
does not lead to a better result"). N drafts that already have a kept old-prompt Gemini rewrite (half essay, half zhihu),
one Gemini call each with the edited codex_rewrite.PROMPT, then Sol absolute + gist on every reply.
usage: uv run python scripts/len09_probe.py   (env N 10) -> data/sft_gemini/len09/probe.jsonl
"""

import json
import os
import random
import re
import sys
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

N = int(os.environ.get("N", 10))
OUT = ROOT / "data/sft_gemini/len09" / os.environ.get("OUT_NAME", "probe.jsonl")  # raw replies: <OUT stem>_raw.jsonl
OUT.parent.mkdir(parents=True, exist_ok=True)
T = {json.loads(l)["source_id"]: json.loads(l) for l in open(ROOT / "data/tuples.jsonl", encoding="utf-8")}
META = re.compile(r"原文为|全文约|原文标题|标题《|字数")
old = {}
for f in ("records.jsonl", "records_essay_extra.jsonl"):
    for l in open(ROOT / "data/sft_gemini" / f, encoding="utf-8"):
        r = json.loads(l)
        if r["keep"]:
            old.setdefault(r["id"].split("#")[0], r)
rng = random.Random(9)
pick = []
if os.environ.get("IDS"):  # explicit draft ids, comma-separated
    pick = os.environ["IDS"].split(",")
else:
    for reg in ("essay", "zhihu"):
        ids = sorted(i for i in old if T[i]["register"] == reg)
        pick += rng.sample(ids, N // 2)
done = {json.loads(l)["id"] for l in open(OUT, encoding="utf-8")} if OUT.exists() else set()
RAWF = OUT.parent / ("raw.jsonl" if OUT.name == "probe.jsonl" else OUT.stem + "_raw.jsonl")
RAW = {json.loads(l)["id"]: json.loads(l)["rewrite"] for l in open(RAWF, encoding="utf-8")} if RAWF.exists() else {}


def sol_score(reg, text):
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        last = f.name
    subprocess.run(
        [
            "codex",
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "-s",
            "read-only",
            "-m",
            os.environ["CODEX_MODEL"],
            "-o",
            last,
            "-",
        ],
        input=codex_absolute.PROMPT.format(reg=codex_absolute.REG[reg], ref=codex_absolute.REFERENCE, text=text),
        capture_output=True,
        text=True,
        timeout=900,
        cwd=tempfile.gettempdir(),
    )
    ans = open(last, encoding="utf-8").read()
    os.unlink(last)
    m = re.findall(r"评分[:：]\s*(\d+)", ans)
    return (int(m[-1]) if m else None), ans


def one(i):
    if i in done:
        return
    t = T[i]
    k = t["task"]
    points = "\n".join("- " + p for p in k["points"] if not META.search(p))
    prompt = agy.PROMPT.format(
        reg=agy.REG[t["register"]],
        ref=agy.REFERENCE,
        topic=k["topic"],
        purpose=k["purpose"],
        points=points,
        text=drop_title(t["draft_raw"]),
    )
    ans = RAW.get(i)
    if ans is None:
        ans, cid, usage = agy.cli_rewrite(prompt)
        if ans is None:
            print("STOP agy failed", i, cid, flush=True)
            return
        with open(RAWF, "a", encoding="utf-8") as f:  # every Gemini reply saved before judging
            f.write(
                json.dumps({"id": i, "rewrite": ans, "conversation_id": cid, "usage": usage}, ensure_ascii=False) + "\n"
            )
    x, d = norm(ans), t["draft"]
    score, reason = sol_score(t["register"], x)
    g, _ = codex_meaning.judge({"id": i, "register": t["register"], "orig": d, "new": x})
    rec = {
        "id": i,
        "register": t["register"],
        "rewrite": ans,
        "len": round(len(x) / len(d), 3),
        "score": score,
        "abs_reason": reason,
        "gist": g["same"] if g else None,
        "gist_reason": g["reason"] if g else None,
        "old_len": round(len(norm(old[i]["rewrite"])) / len(d), 3) if i in old else None,
        "old_score": old[i]["score"] if i in old else None,
    }
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        i,
        "len",
        rec["len"],
        "(old",
        rec["old_len"],
        ") sol",
        score,
        "(old",
        rec["old_score"],
        ") gist",
        rec["gist"],
        flush=True,
    )


with ThreadPoolExecutor(4) as ex:
    list(ex.map(one, pick))
