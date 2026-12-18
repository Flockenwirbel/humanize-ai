"""Run pilot sources through the whole pipeline: task -> confirm -> draft -> model feedback -> revision.

Resumable: each source continues from the last step it completed. Settings come from .env
(TASK_MODE, DRAFT_SEARCH, FEEDBACK_PROVIDER, REVISER_PROVIDER, ...).

    uv run python scripts/pilot_batch.py [--workers 4] [--register essay] [--limit 5] [--method terra-mimic] [--stop-after draft]
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from workbench import app, llm  # noqa: E402


def latest(c, sql, *args):
    row = c.execute(sql, args).fetchone()
    return dict(row) if row else None


STEPS = ("task", "draft", "feedback", "revision")


def run_source(source_id, method, stop_after="revision"):
    c = app.conn()
    c.execute("PRAGMA busy_timeout = 30000")
    t0, steps = time.monotonic(), []
    task = latest(
        c, "SELECT * FROM tasks WHERE source_id = ? AND status != 'superseded' ORDER BY version DESC LIMIT 1", source_id
    )
    if not task:
        task = app.generate_task(app.SourceIn(source_id=source_id))
        steps.append("task")
    if task["status"] != "confirmed":
        app.confirm_task(task["id"])
        steps.append("confirm")
    if stop_after == "task":
        return source_id, steps, time.monotonic() - t0
    draft = latest(c, "SELECT * FROM drafts WHERE task_id = ? ORDER BY id LIMIT 1", task["id"])
    if not draft:
        draft = app.generate_draft(app.TaskRef(task_id=task["id"]))
        steps.append("draft")
    if stop_after == "draft":
        return source_id, steps, time.monotonic() - t0
    fb = latest(c, "SELECT * FROM feedback WHERE draft_id = ? AND method = ? ORDER BY id LIMIT 1", draft["id"], method)
    if not fb:
        text, _ = app.generate_feedback(c, draft["id"])
        cur = c.execute(
            "INSERT INTO feedback (draft_id, method, author, text) VALUES (?, ?, ?, ?)",
            (draft["id"], method, llm.provider("FEEDBACK")["model"], text),
        )
        c.commit()
        fb = {"id": cur.lastrowid}
        steps.append("feedback")
    if stop_after == "feedback":
        return source_id, steps, time.monotonic() - t0
    if not latest(c, "SELECT id FROM revisions WHERE feedback_id = ?", fb["id"]):
        app.run_revision(c, fb["id"])
        steps.append("revision")
    return source_id, steps, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--register", choices=app.REGISTERS)
    ap.add_argument("--limit", type=int, help="per register")
    ap.add_argument("--method", default="terra-mimic", help="feedback.method for the model-written suggestions")
    ap.add_argument("--stop-after", choices=STEPS, default="revision")
    args = ap.parse_args()
    os.chdir(app.ROOT)
    llm.load_env()
    c = app.conn()
    ids = []
    for reg in [args.register] if args.register else app.REGISTERS:
        rows = c.execute(
            "SELECT source_id FROM sources WHERE status = 'pilot' AND register = ? ORDER BY sample_rank", (reg,)
        ).fetchall()
        ids += [r[0] for r in rows][: args.limit]
    print(f"{len(ids)} sources, {args.workers} workers, feedback method {args.method}", flush=True)
    failed = []
    with ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(run_source, sid, args.method, args.stop_after): sid for sid in ids}
        for i, f in enumerate(as_completed(futures), 1):
            sid = futures[f]
            try:
                _, steps, secs = f.result()
                print(f"[{i}/{len(ids)}] {sid}: {','.join(steps) or 'already done'} ({secs:.0f}s)", flush=True)
            except Exception as e:  # keep going; a rerun resumes this source
                failed.append(sid)
                print(f"[{i}/{len(ids)}] {sid}: FAILED {getattr(e, 'detail', e)}", flush=True)
    print(f"done; {len(failed)} failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
