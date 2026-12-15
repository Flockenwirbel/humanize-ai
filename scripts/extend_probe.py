"""Two-step teacher probe (2026-12-12): take a Gemini rewrite that already passes Sol (>=7, gist) but is under 0.9x of the draft,
and ask Gemini to lengthen it to >=0.9x by putting back draft content it dropped, in the rewrite's own voice. Then Sol + gist.
usage: uv run python scripts/extend_probe.py   (env N 10, MAXLEN 0.88, OUT_NAME, GEMINI_BACKEND=api)
"""

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("MODE", "gist")
os.environ.setdefault("CODEX_MODEL", "gpt-6.2-sol")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import agy_rewrite as agy  # noqa: E402
import codex_meaning  # noqa: E402
import codex_absolute  # noqa: E402
from normalize_tuples import norm  # noqa: E402


def sol_score(reg, text):
    import re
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


N = int(os.environ.get("N", 10))
MAXLEN = float(os.environ.get("MAXLEN", 0.88))
OUT = ROOT / "data/sft_gemini/len09" / os.environ.get("OUT_NAME", "extend.jsonl")
RAWF = OUT.parent / (OUT.stem + "_raw.jsonl")
T = {json.loads(l)["source_id"]: json.loads(l) for l in open(ROOT / "data/tuples.jsonl", encoding="utf-8")}

PROMPT = (
    "下面是一篇中文{reg}的AI原稿，和一位作者照着原稿改写出的版本。改写版读起来像真人写的，但比原稿短了不少，现在需要把它加长到原稿的九成以上（原稿{n0}字，改写版{n1}字，目标至少{target}字）。\n\n"
    "做法：\n"
    "1. 对照原稿，找出改写版删掉或一笔带过的事实、经过、场面、对话、数据，挑一部分补回去。补的时候用改写版的口气，像这位作者自己在讲。\n"
    "2. 补回的内容要分轻重：优先把作者本来就在意的那一两处讲得更细，其余的一句交代即可。\n"
    "3. 只补事情本身。不要补原稿里替读者归纳判断、点题、解释感受的句子，也不要自己新加感想、评价、金句；讲完一个细节就停。\n"
    "4. 不得新增原稿里没有的事实、人物、数字、引语或事件。改写版已有的句子尽量不动，结尾不改。\n"
    "5. 只输出加长后的全文，不要标题，不要任何说明。\n\n"
    "【原稿】\n{draft}\n\n【改写版】\n{rew}"
)


def pick():
    rows = []
    for f in ("records.jsonl", "records_essay_extra.jsonl"):
        for l in open(ROOT / "data/sft_gemini" / f, encoding="utf-8"):
            r = json.loads(l)
            i = r["id"].split("#")[0]
            if r["keep"] and i in T:
                x = norm(r["rewrite"])
                ln = len(x) / len(T[i]["draft"])
                if ln < MAXLEN and len(T[i]["draft"]) >= 1100:
                    rows.append((i, x, ln, r["score"]))
    seen, out = set(), []
    for row in rows:
        if row[0] not in seen:
            seen.add(row[0])
            out.append(row)
    rng = random.Random(12)
    es = [r for r in out if T[r[0]]["register"] == "essay"]
    zh = [r for r in out if T[r[0]]["register"] == "zhihu"]
    return rng.sample(es, N // 2) + rng.sample(zh, N - N // 2)


done = {json.loads(l)["id"] for l in open(OUT, encoding="utf-8")} if OUT.exists() else set()
RAW = {json.loads(l)["id"]: json.loads(l)["rewrite"] for l in open(RAWF, encoding="utf-8")} if RAWF.exists() else {}


def one(row):
    i, x0, ln0, s0 = row
    if i in done:
        return
    t = T[i]
    d = t["draft"]
    ans = RAW.get(i)
    if ans is None:
        prompt = PROMPT.format(
            reg=agy.REG[t["register"]], n0=len(d), n1=len(x0), target=int(len(d) * 0.92) + 1, draft=d, rew=x0
        )
        ans, cid, usage = agy.cli_rewrite(prompt)
        if ans is None:
            print("STOP agy failed", i, cid, flush=True)
            return
        with open(RAWF, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": i, "rewrite": ans, "usage": usage}, ensure_ascii=False) + "\n")
    x = norm(ans)
    score, reason = sol_score(t["register"], x)
    g, _ = codex_meaning.judge({"id": i, "register": t["register"], "orig": d, "new": x})
    rec = {
        "id": i,
        "register": t["register"],
        "rewrite": ans,
        "base": x0,
        "base_len": round(ln0, 3),
        "base_score": s0,
        "len": round(len(x) / len(d), 3),
        "score": score,
        "abs_reason": reason,
        "gist": g["same"] if g else None,
    }
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(i, "base", rec["base_len"], s0, "-> len", rec["len"], "sol", score, "gist", rec["gist"], flush=True)


with ThreadPoolExecutor(4) as ex:
    list(ex.map(one, pick()))
