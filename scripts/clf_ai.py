"""AI side of the human-vs-AI classifier: for each human text, a light task and a draft, both by GENERATOR (DeepSeek).

Same prompts as the workbench (latest `task_light` and `draft` from the DB), no checker loop. Nothing is written to the DB.
Resumable: texts already in the output are skipped. Failures are logged to stderr and retried on the next run.

Usage: uv run python scripts/clf_ai.py data/clf/human_essay.jsonl data/clf/ai_essay.jsonl [workers] [limit]
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from workbench import app, llm, prompts  # noqa: E402

llm.load_env()
src, out = Path(sys.argv[1]), Path(sys.argv[2])
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 16
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
c = app.conn()
P_TASK = app.latest_prompt(c, "task_light")
P_DRAFT = app.latest_prompt(c, "draft")
done = set()
if out.exists():
    done = {json.loads(l)["source_id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
todo = [r for r in map(json.loads, src.read_text(encoding="utf-8").splitlines()) if r["source_id"] not in done]
if limit:
    todo = todo[:limit]
lock = threading.Lock()


def one(rec):
    q = prompts.fill(
        P_TASK["body"],
        register=prompts.REGISTER_NAMES[rec["register"]],
        title=rec.get("title") or "",
        chars=len(rec["text"]),
        text=rec["text"],
    )
    a, r = llm.chat("CONSTRUCTION", [{"role": "user", "content": q}])
    if a is None:
        return rec["source_id"], f"task: {r.get('error', '')[:150]}"
    try:
        task = app.parse_task(a)
    except Exception as e:
        return rec["source_id"], f"task parse: {e}"
    task["points"] = [str(p) for p in task["points"]]
    rendered = prompts.render_task(task)
    d, r2 = llm.chat("GENERATOR", [{"role": "user", "content": prompts.fill(P_DRAFT["body"], task=rendered)}])
    if d is None:
        return rec["source_id"], f"draft: {r2.get('error', '')[:150]}"
    row = {
        "source_id": rec["source_id"],
        "register": rec["register"],
        "split": rec["split"],
        "model": r2["model"],
        "task_prompt_id": P_TASK["id"],
        "draft_prompt_id": P_DRAFT["id"],
        "task": task,
        "text": d.strip(),
    }
    with lock, open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rec["source_id"], None


ok = fail = 0
with ThreadPoolExecutor(workers) as ex:
    for sid, err in ex.map(one, todo):
        if err:
            fail += 1
            print(sid, err, file=sys.stderr, flush=True)
        else:
            ok += 1
        if (ok + fail) % 100 == 0:
            print(f"{ok + fail}/{len(todo)} ok {ok} fail {fail}", flush=True)
print(f"done: ok {ok}, fail {fail}, total in {out}: {len(done) + ok}")
