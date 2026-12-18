"""R0 training pairs: (paragraph, DeepSeek-polished copy of it). The unedited paragraph is the preferred side.

Paragraphs come from human texts (data/clf/human_<reg>.jsonl) and DeepSeek drafts (data/clf/ai_<reg>.jsonl); sources tied
to user-judged/compared texts and the heldout split are excluded. Each paragraph gets one polish from a prompt family,
round-robin (one family can be held out in training to test generalisation). Resumable.
Writes data/r0/pairs.jsonl: source_id, register, side (human|ai), family, orig, polished.
usage: uv run python scripts/polish_pairs.py [workers] [per_text_essay] [per_text_zhihu]
"""

import json
import os
import random
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
keep = {k: v for k, v in os.environ.items() if k.startswith("GENERATOR_") or k.endswith("_MODEL")}
from workbench import llm  # noqa: E402

llm.load_env()
os.environ.update(keep)
workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
PER = {"essay": int(sys.argv[2]) if len(sys.argv) > 2 else 3, "zhihu": int(sys.argv[3]) if len(sys.argv) > 3 else 1}
OUT = ROOT / "data/r0/pairs.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)

FAMILIES = {
    "polish": "请润色下面这段文字，让它更流畅、更有文采。只输出修改后的段落，不要解释。",
    "connect": "请修改下面这段文字，让句与句之间衔接更紧密、逻辑更清楚，可以适当加入关联词。改动尽量少。只输出修改后的段落，不要解释。",
    "formal": "请把下面这段文字改得更书面、更规范、更凝练。改动尽量少。只输出修改后的段落，不要解释。",
    "vivid": "请修改下面这段文字，让表达更生动、更有感染力，用词更准确。改动尽量少。只输出修改后的段落，不要解释。",
}

c = sqlite3.connect("data/workbench.db")
src_of_rev = """SELECT t.source_id FROM revisions r JOIN feedback f ON f.id = r.feedback_id JOIN drafts d ON d.id = f.draft_id
                JOIN tasks t ON t.id = d.task_id WHERE r.id = ?"""
rids = [
    r
    for (r,) in c.execute(
        "SELECT revision_id FROM judgements UNION SELECT a_id FROM comparisons UNION SELECT b_id FROM comparisons"
    )
]
held = {s[0] for s in (c.execute(src_of_rev, (r,)).fetchone() for r in rids) if s}
held |= {s for (s,) in c.execute("SELECT source_id FROM sources WHERE split = 'heldout'")}


def norm(t):  # same as clf_export.norm
    lines = [l.strip().replace("**", "") for l in t.strip().splitlines()]
    return "\n".join(l for l in lines if l and not l.startswith("#"))


def chunks(p, cap=300):
    """A long paragraph (zhihu answers often have no line breaks) cut at sentence ends into pieces of at most ~cap chars."""
    out, cur = [], ""
    for s in re.findall(r"[^。！？]+[。！？”」]*", p):
        if cur and len(cur) + len(s) > cap:
            out.append(cur)
            cur = ""
        cur += s
    return out + [cur] if cur else out


def paras(t):
    ps = [q for p in norm(t).split("\n") for q in ([p] if len(p) <= 400 else chunks(p))]
    return [p for p in ps if 60 <= len(p) <= 400 and not re.match(r"^[（(【\[]", p)]


rng = random.Random(0)
items = []
for reg in PER:
    for side, f in (
        ("human", f"human_{reg}_s3000.jsonl" if reg == "zhihu" else f"human_{reg}.jsonl"),
        ("ai", f"ai_{reg}.jsonl"),
    ):
        for r in map(json.loads, (ROOT / "data/clf" / f).read_text(encoding="utf-8").splitlines()):
            if r["source_id"] in held:
                continue
            ps = paras(r["text"])
            for p in rng.sample(ps, min(PER[reg], len(ps))):
                items.append({"source_id": r["source_id"], "register": reg, "side": side, "orig": p})
fams = list(FAMILIES)
for i, it in enumerate(items):
    it["family"] = fams[i % len(fams)]
done = set()
if OUT.exists():
    done = {(r["source_id"], r["orig"]) for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines())}
todo = [it for it in items if (it["source_id"], it["orig"]) not in done]
print(f"{len(items)} paragraphs, {len(done)} done, {len(todo)} to do; excluded sources {len(held)}", flush=True)
lock = threading.Lock()


def one(it):
    d, r = llm.chat("GENERATOR", [{"role": "user", "content": FAMILIES[it["family"]] + "\n\n" + it["orig"]}])
    if d is None:
        return r.get("error", "")[:120]
    row = {**it, "polished": d.strip().strip('“”"「」'), "model": r["model"]}
    with lock, open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return None


ok = fail = 0
with ThreadPoolExecutor(workers) as ex:
    for i, err in enumerate(ex.map(one, todo), 1):
        if err:
            fail += 1
            print(err, file=sys.stderr, flush=True)
        else:
            ok += 1
        if i % 200 == 0:
            print(f"{i}/{len(todo)} ok {ok} fail {fail}", flush=True)
print(f"done: ok {ok}, fail {fail}")
