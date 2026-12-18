"""Codex (ChatGPT subscription, no API cost) as a blind pairwise judge: which of two texts is human-written.
Calibration (2026-12-10): human originals vs DeepSeek drafts on the same topic, order randomized.
usage: uv run python scripts/codex_judge.py pairs.json out.jsonl   (pairs: [{id, register, human, ai}]; env N 20, WORKERS 4, SEED 0)
Resumable: ids already in out.jsonl are skipped.
"""

import json
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答"}
PROMPT = (
    "下面是两篇同一体裁（{reg}）的中文文章，其中恰好一篇是真人写的，另一篇是AI（大语言模型）写的。"
    "请仔细读，判断哪一篇是真人写的。错字、语病、排版问题不是判断依据。不要用任何工具，只读文本。\n"
    "先用两三句话写出你判断的具体依据（引用原文的词句），最后一行只写：答案：A 或 答案：B\n\n【A】\n{a}\n\n【B】\n{b}"
)

pairs = json.load(open(sys.argv[1], encoding="utf-8"))[: int(os.environ.get("N", 20))]
out = sys.argv[2]
done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
rng = random.Random(int(os.environ.get("SEED", 0)))
jobs = [
    (p, (rng.random() < 0.5) != (os.environ.get("SWAP") == "1")) for p in pairs
]  # SWAP=1: same seed, every order flipped


def one(job):
    p, human_first = job
    if p["id"] in done:
        return None
    a, b = (p["human"], p["ai"]) if human_first else (p["ai"], p["human"])
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        last = f.name
    m_arg = ["-m", os.environ["CODEX_MODEL"]] if os.environ.get("CODEX_MODEL") else []  # e.g. gpt-6.1-terra, gpt-6-luna
    r = subprocess.run(
        ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", *m_arg, "-o", last, "-"],
        input=PROMPT.format(reg=REG[p["register"]], a=a, b=b),
        capture_output=True,
        text=True,
        timeout=900,
        cwd=tempfile.gettempdir(),
    )
    ans = open(last, encoding="utf-8").read()
    os.unlink(last)
    m = re.findall(r"答案[:：]\s*([AB])", ans)
    if not m:
        print("noanswer", p["id"], r.returncode, (r.stderr or ans)[-200:], flush=True)
        return None
    pick_human = (m[-1] == "A") == human_first
    rec = {
        "id": p["id"],
        "register": p["register"],
        "human_first": human_first,
        "answer": m[-1],
        "correct": pick_human,
        "reason": ans[-600:],
    }
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(p["id"], p["register"], "correct" if pick_human else "WRONG", flush=True)
    return rec


with ThreadPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex:
    list(ex.map(one, jobs))
R = [json.loads(l) for l in open(out, encoding="utf-8")]
for rg in ("essay", "zhihu"):
    x = [r for r in R if r["register"] == rg]
    print(rg, sum(r["correct"] for r in x), "/", len(x))
