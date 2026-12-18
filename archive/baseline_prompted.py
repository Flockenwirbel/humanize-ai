"""Starting point of the feedback policy: prompted Qwen3-4B suggests, DeepSeek-flash revises, the reviewer judges T/F.

    uv run python scripts/baseline_prompted.py --prepare            # tasks + drafts for the training sources (DeepSeek)
    uv run python scripts/baseline_prompted.py --suggest [--samples 1]   # Qwen suggestions -> DeepSeek revision -> review queue (tab 六)

Qwen runs with vLLM on the 3090 (`ssh paratera`); tunnel it first: ssh -fNL 18000:127.0.0.1:8000 paratera
Revisions land with hidden = NULL, so the 判定 tab shows them without task, draft or suggestions.
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from workbench import app, llm  # noqa: E402
import pipeline  # noqa: E402

METHOD = "prompted"

# Training sources: the first by sample_rank in each register, plus the zhihu source that already has a draft.
TRAIN = {
    "essay": [
        "peoplesdaily/2010/12584",
        "peoplesdaily/2012/20291",
        "peoplesdaily/2019/5077",
        "peoplesdaily/2019/3880",
        "peoplesdaily/2016/7096",
        "peoplesdaily/2013/21811",
        "peoplesdaily/2017/10364",
    ],
    "news": [
        "thucnews/教育/324267.txt",
        "thucnews/社会/474199.txt",
        "thucnews/科技/556319.txt",
        "thucnews/时政/355541.txt",
        "thucnews/财经/827446.txt",
        "thucnews/娱乐/157058.txt",
    ],
    "zhihu": [
        "zhihu/845370888",
        "zhihu/792933552",
        "zhihu/839160708",
        "zhihu/933686596",
        "zhihu/29993136",
        "zhihu/91067674",
        "zhihu/98910052",
    ],
}
SOURCES = [s for ids in TRAIN.values() for s in ids]
# Fresh held-out essays for validating the proxy judge (next by sample_rank; Claude does not read these texts).
HELDOUT2 = [
    "peoplesdaily/2012/21113",
    "peoplesdaily/2013/9234",
    "peoplesdaily/2019/14965",
    "peoplesdaily/2014/15468",
    "peoplesdaily/2016/7173",
    "peoplesdaily/2013/959",
    "peoplesdaily/2012/10214",
    "peoplesdaily/2012/16582",
    "peoplesdaily/2016/11796",
    "peoplesdaily/2013/24726",
]
SETS = {"train": SOURCES, "heldout2": HELDOUT2}


def roles(args):
    """Policy and generator for this run; set after .env is loaded so they apply to this process only."""
    os.environ.update(
        FEEDBACK_PROVIDER="QWEN",
        QWEN_BASE_URL=args.qwen_url,
        QWEN_MODEL=args.qwen_model,
        QWEN_API_KEY=os.environ.get("QWEN_API_KEY") or "local",
        REVISER_PROVIDER=args.reviser,
        CHECKER_A_PROVIDER=args.checker,
    )


def latest_draft(c, source_id):
    return pipeline.loop_draft(c, source_id)


def prepare(source_id):
    c = app.conn()
    c.execute("PRAGMA busy_timeout = 30000")
    if latest_draft(c, source_id):
        return source_id, "has draft"
    c.execute("UPDATE sources SET status = 'pilot' WHERE source_id = ? AND status = 'candidate'", (source_id,))
    c.commit()
    src = app.one(c, "SELECT * FROM sources WHERE source_id = ?", source_id)
    task = app.confirm_task(app.generate_task(app.SourceIn(source_id=source_id))["id"])
    ids = {"source_id": source_id, "task_id": task["id"]}
    draft = pipeline.write(c, ids, task, task["rendered"], src, int(llm.setting("MAX_ROUNDS_A", "3")))
    return source_id, f"draft {ids['draft_id']} ({len(draft)} chars)"


def suggest(source_id, samples, revise=True):
    c = app.conn()
    c.execute("PRAGMA busy_timeout = 30000")
    d = latest_draft(c, source_id)
    if not d:
        return source_id, "no draft"
    have = c.execute("SELECT COUNT(*) FROM feedback WHERE draft_id = ? AND method = ?", (d["id"], METHOD)).fetchone()[0]
    out = []
    for _ in range(max(samples - have, 0)):
        text, call_id = app.generate_feedback(c, d["id"])
        cur = c.execute(
            "INSERT INTO feedback (draft_id, method, author, text) VALUES (?, ?, ?, ?)",
            (d["id"], METHOD, llm.provider("FEEDBACK")["model"], text),
        )
        c.commit()
        if revise:
            r = app.run_revision(c, cur.lastrowid)
            out.append(f"fb {cur.lastrowid} ({len(text)}) -> rev {r['id']} ({len(r['text'])})")
        else:
            out.append(f"fb {cur.lastrowid} ({len(text)})")
    return source_id, "; ".join(out) or f"already {have}"


def revise_pending(source_id):
    """DeepSeek revisions for this source's prompted suggestions that have none yet (after --suggest --no-revise)."""
    c = app.conn()
    c.execute("PRAGMA busy_timeout = 30000")
    d = latest_draft(c, source_id)
    if not d:
        return source_id, "no draft"
    fids = [
        r[0]
        for r in c.execute(
            """SELECT f.id FROM feedback f WHERE f.draft_id = ? AND f.method = ?
                                       AND NOT EXISTS (SELECT 1 FROM revisions r WHERE r.feedback_id = f.id)""",
            (d["id"], METHOD),
        )
    ]
    out = []
    for fid in fids:
        r = app.run_revision(c, fid)
        out.append(f"fb {fid} -> rev {r['id']} ({len(r['text'])})")
    return source_id, "; ".join(out) or "nothing pending"


def reference(source_id):
    """The unrevised draft as a blind review item: empty suggestions, revision text = draft (proposal's reference)."""
    c = app.conn()
    c.execute("PRAGMA busy_timeout = 30000")
    d = latest_draft(c, source_id)
    if not d:
        return source_id, "no draft"
    if c.execute("SELECT 1 FROM feedback WHERE draft_id = ? AND method = 'reference'", (d["id"],)).fetchone():
        return source_id, "already queued"
    cur = c.execute(
        "INSERT INTO feedback (draft_id, method, author, text) VALUES (?, 'reference', 'none', '')", (d["id"],)
    )
    r = c.execute(
        "INSERT INTO revisions (feedback_id, provider, model, text) VALUES (?, 'none', 'unrevised', ?)",
        (cur.lastrowid, d["text"]),
    )
    c.commit()
    return source_id, f"draft {d['id']} -> rev {r.lastrowid}"


def human(source_id):
    """The human-written source essay as a blind review item (positive control for the judge)."""
    c = app.conn()
    c.execute("PRAGMA busy_timeout = 30000")
    d = latest_draft(c, source_id)
    if not d:
        return source_id, "no draft (run --prepare first; the item hangs off its task)"
    if c.execute("SELECT 1 FROM feedback WHERE draft_id = ? AND method = 'human'", (d["id"],)).fetchone():
        return source_id, "already queued"
    src = app.one(c, "SELECT title, text FROM sources WHERE source_id = ?", source_id)
    text = f"## {src['title']}\n\n{src['text']}" if src["title"] else src["text"]
    cur = c.execute("INSERT INTO feedback (draft_id, method, author, text) VALUES (?, 'human', 'none', '')", (d["id"],))
    r = c.execute(
        "INSERT INTO revisions (feedback_id, provider, model, text) VALUES (?, 'none', 'original', ?)",
        (cur.lastrowid, text),
    )
    c.commit()
    return source_id, f"original -> rev {r.lastrowid}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--suggest", action="store_true")
    ap.add_argument("--reference", action="store_true", help="queue the unrevised drafts for blind T/F")
    ap.add_argument("--human", action="store_true", help="queue the human source essays as blind controls")
    ap.add_argument("--no-revise", action="store_true", help="with --suggest: only sample suggestions (GPU step)")
    ap.add_argument("--revise", action="store_true", help="revise prompted suggestions that have no revision yet")
    ap.add_argument("--samples", type=int, default=1, help="suggestion samples per draft")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--source", nargs="+", help="only these source ids")
    ap.add_argument("--qwen-url", default="http://127.0.0.1:18000/v1")
    ap.add_argument("--qwen-model", default="Qwen3-4B")
    ap.add_argument("--reviser", default="DEEPSEEK", help="fixed generator provider")
    ap.add_argument("--checker", default="OPENAI", help="checker A provider for drafts (DeepSeek is writer-only)")
    ap.add_argument("--set", default="train", choices=sorted(SETS))
    args = ap.parse_args()
    llm.load_env()
    roles(args)
    ids = args.source or SETS[args.set]
    jobs = []
    if args.prepare:
        jobs.append(lambda s: prepare(s))
    if args.suggest:
        jobs.append(lambda s: suggest(s, args.samples, revise=not args.no_revise))
    if args.revise:
        jobs.append(revise_pending)
    if args.reference:
        jobs.append(reference)
    if args.human:
        jobs.append(human)
    for job in jobs:
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(job, s): s for s in ids}
            for f in as_completed(futs):
                try:
                    print(*f.result(), sep=": ", flush=True)
                except Exception as e:  # one source failing must not stop the rest
                    print(futs[f], "FAILED", repr(e)[:300], sep=": ", flush=True)


if __name__ == "__main__":
    main()
