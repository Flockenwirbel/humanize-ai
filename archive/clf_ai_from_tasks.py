"""AI side from other generators: drafts written by GENERATOR_PROVIDER from tasks that already exist (no task calls).

Tasks: the workbench's confirmed tasks (splits other than heldout) and the tasks in data/clf/ai_<reg>.jsonl (DeepSeek-built);
one task per source, workbench first. Same `draft` prompt as the workbench. Resumable; nothing goes into the DB.

Usage: GENERATOR_PROVIDER=OPENAI uv run python scripts/clf_ai_from_tasks.py essay data/clf/ai_essay_terra.jsonl [workers] [limit]
       (command-line GENERATOR_* and *_MODEL override .env; set GENERATOR_TEMPERATURE=default for models that reject temperature, e.g. Claude 5.5)
"""

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
keep = {k: v for k, v in os.environ.items() if k.startswith("GENERATOR_") or k.endswith("_MODEL")}
from workbench import app, llm, prompts  # noqa: E402

llm.load_env()
os.environ.update(keep)  # command-line choice wins over .env
reg, out = sys.argv[1], Path(sys.argv[2])
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
c = app.conn()
P_DRAFT = app.latest_prompt(c, "draft")

tasks = {}
for row in c.execute(
    """SELECT t.*, s.split FROM tasks t JOIN sources s ON s.source_id = t.source_id
                        WHERE t.status = 'confirmed' AND s.register = ? AND s.split != 'heldout' ORDER BY t.id""",
    (reg,),
):
    t = app.task_dict(row)
    tasks[t["source_id"]] = (t["split"], t["rendered"])
p = ROOT / f"data/clf/ai_{reg}.jsonl"
if p.exists():
    for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()):
        if r["split"] != "heldout":
            tasks.setdefault(r["source_id"], (r["split"], prompts.render_task(r["task"])))
done = set()
if out.exists():
    done = {json.loads(l)["source_id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
todo = [(s, v) for s, v in sorted(tasks.items()) if s not in done][:limit]
print(
    f"{len(tasks)} tasks, {len(done)} done, {len(todo)} to do; provider {llm.provider('GENERATOR')['model']}",
    flush=True,
)
lock = threading.Lock()


def one(item):
    sid, (split, rendered) = item
    d, r = llm.chat("GENERATOR", [{"role": "user", "content": prompts.fill(P_DRAFT["body"], task=rendered)}])
    if d is None:
        return sid, r.get("error", "")[:150]
    row = {
        "source_id": sid,
        "register": reg,
        "split": split,
        "model": r["model"],
        "draft_prompt_id": P_DRAFT["id"],
        "task_rendered": rendered,
        "text": d.strip(),
    }
    with lock, open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return sid, None


ok = fail = 0
with ThreadPoolExecutor(workers) as ex:
    for sid, err in ex.map(one, todo):
        if err:
            fail += 1
            print(sid, err, file=sys.stderr, flush=True)
        else:
            ok += 1
print(f"done: ok {ok}, fail {fail}")
