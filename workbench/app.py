"""Pilot workbench: corpus review, task construction, drafts, oracle revisions, blind review.

Run from anywhere: uv run workbench
"""

import json
import os
import random
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import db, facts, llm, prompts
from .overlap import overlap

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
CORPUS = Path("data/corpus")
REGISTERS = ("news", "zhihu", "essay")


@asynccontextmanager
async def lifespan(app):
    c = db.connect()
    db.init(c, prompts.DEFAULTS)
    db.import_candidates(c, CORPUS / "pilot-candidates.jsonl")
    yield


app = FastAPI(title="humanize-ai workbench", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def no_stale_static(request, call_next):
    """Make the browser revalidate static files so a restart always serves the current UI."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def conn():
    return db.connect()


def one(c, sql, *args):
    row = c.execute(sql, args).fetchone()
    if row is None:
        raise HTTPException(404, "记录不存在")
    return dict(row)


def latest_prompt(c, kind):
    return one(c, "SELECT * FROM prompts WHERE kind = ? ORDER BY version DESC LIMIT 1", kind)


def log_call(c, role, prompt_id, record):
    cur = c.execute(
        """INSERT INTO calls (role, provider, model, prompt_id, params, messages, response, raw,
                              prompt_tokens, completion_tokens, latency_ms, error)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            role,
            record.get("provider"),
            record.get("model"),
            prompt_id,
            json.dumps(record.get("params"), ensure_ascii=False),
            json.dumps(record.get("messages"), ensure_ascii=False),
            record.get("response"),
            json.dumps(record.get("raw"), ensure_ascii=False) if record.get("raw") else None,
            record.get("prompt_tokens"),
            record.get("completion_tokens"),
            record.get("latency_ms"),
            record.get("error"),
        ),
    )
    return cur.lastrowid


def task_dict(row):
    t = dict(row)
    t["points"] = json.loads(t["points"] or "[]")
    t["rendered"] = prompts.render_task(t)
    return t


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# --- settings ---------------------------------------------------------------


@app.get("/api/status")
def status():
    c = conn()
    counts = {
        "candidates": c.execute("SELECT COUNT(*) FROM sources").fetchone()[0],
        "pilot": c.execute("SELECT COUNT(*) FROM sources WHERE status = 'pilot'").fetchone()[0],
        "rejected": c.execute("SELECT COUNT(*) FROM sources WHERE status = 'rejected'").fetchone()[0],
    }
    return {
        "providers": llm.status(),
        "counts": counts,
        "env_exists": llm.ENV_PATH.exists(),
        "overlap_flag_chars": int(llm.setting("OVERLAP_FLAG_CHARS", "20")),
        "reviewer": llm.setting("REVIEWER", "researcher"),
    }


@app.post("/api/reload-env")
def reload_env():
    llm.load_env()
    return status()


@app.get("/api/prompts")
def list_prompts():
    return db.rows(conn().execute("SELECT * FROM prompts ORDER BY kind, version DESC"))


class PromptIn(BaseModel):
    kind: str
    body: str
    note: str = ""


@app.post("/api/prompts")
def save_prompt(p: PromptIn):
    if p.kind not in prompts.DEFAULTS:
        raise HTTPException(400, "未知提示词类型")
    c = conn()
    version = c.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM prompts WHERE kind = ?", (p.kind,)).fetchone()[0]
    c.execute("INSERT INTO prompts (kind, version, body, note) VALUES (?, ?, ?, ?)", (p.kind, version, p.body, p.note))
    c.commit()
    return {"kind": p.kind, "version": version}


@app.get("/api/calls")
def list_calls(limit: int = 50):
    return db.rows(
        conn().execute(
            """SELECT id, role, provider, model, prompt_id, latency_ms, prompt_tokens, completion_tokens,
                  error, created_at FROM calls ORDER BY id DESC LIMIT ?""",
            (limit,),
        )
    )


@app.get("/api/calls/{call_id}")
def get_call(call_id: int):
    return one(conn(), "SELECT * FROM calls WHERE id = ?", call_id)


# --- corpus -----------------------------------------------------------------


@app.get("/api/sources")
def list_sources():
    c = conn()
    rows = db.rows(
        c.execute(
            """SELECT s.*, (SELECT COUNT(*) FROM tasks t WHERE t.source_id = s.source_id) AS task_count
           FROM sources s ORDER BY register, sample_rank"""
        )
    )
    return rows


class StatusIn(BaseModel):
    status: str
    reason: str = ""


@app.post("/api/sources/{source_id:path}/status")
def set_source_status(source_id: str, s: StatusIn):
    if s.status not in ("candidate", "rejected"):
        raise HTTPException(400, "状态只能是 candidate 或 rejected")
    c = conn()
    src = one(c, "SELECT * FROM sources WHERE source_id = ?", source_id)
    if c.execute("SELECT COUNT(*) FROM tasks WHERE source_id = ?", (source_id,)).fetchone()[0]:
        raise HTTPException(400, "该文本已有写作任务，不能再剔除")
    c.execute(
        "UPDATE sources SET status = ?, reject_reason = ? WHERE source_id = ?",
        (s.status, s.reason if s.status == "rejected" else None, src["source_id"]),
    )
    c.commit()
    return {"ok": True}


class FinalizeIn(BaseModel):
    keep: int = 20


@app.post("/api/finalize")
def finalize(f: FinalizeIn):
    """Fill each register with the first `keep` non-rejected texts in sample order.

    Texts that already have tasks stay in the pilot. Also writes pilot-rejected.txt and
    pilot.jsonl so the files match scripts/fetch_corpus.py --finalize.
    """
    c = conn()
    c.execute("""UPDATE sources SET status = 'candidate' WHERE status = 'pilot'
                 AND source_id NOT IN (SELECT source_id FROM tasks)""")
    report = {}
    for reg in REGISTERS:
        have = c.execute("SELECT COUNT(*) FROM sources WHERE register = ? AND status = 'pilot'", (reg,)).fetchone()[0]
        ids = [
            r[0]
            for r in c.execute(
                "SELECT source_id FROM sources WHERE register = ? AND status = 'candidate' ORDER BY sample_rank LIMIT ?",
                (reg, max(f.keep - have, 0)),
            )
        ]
        c.executemany("UPDATE sources SET status = 'pilot' WHERE source_id = ?", [(i,) for i in ids])
        report[reg] = have + len(ids)
    c.commit()
    rejected = c.execute(
        "SELECT source_id, reject_reason FROM sources WHERE status = 'rejected' ORDER BY register, sample_rank"
    ).fetchall()
    (CORPUS / "pilot-rejected.txt").write_text(
        "".join(f"{sid}  # {reason}\n" if reason else f"{sid}\n" for sid, reason in rejected), encoding="utf-8"
    )
    pilot_ids = {r[0] for r in c.execute("SELECT source_id FROM sources WHERE status = 'pilot'")}
    with (CORPUS / "pilot.jsonl").open("w", encoding="utf-8") as out:
        for line in (CORPUS / "pilot-candidates.jsonl").open(encoding="utf-8"):
            if json.loads(line)["source_id"] in pilot_ids:
                out.write(line)
    return {"per_register": report, "rejected": len(rejected)}


# --- tasks ------------------------------------------------------------------


@app.get("/api/tasks")
def list_tasks():
    """Pilot sources with their current task (latest version) if any."""
    c = conn()
    out = []
    for s in db.rows(c.execute("SELECT * FROM sources WHERE status = 'pilot' ORDER BY register, sample_rank")):
        t = c.execute(
            "SELECT * FROM tasks WHERE source_id = ? ORDER BY version DESC LIMIT 1", (s["source_id"],)
        ).fetchone()
        s["task"] = task_dict(t) if t else None
        s["versions"] = c.execute("SELECT COUNT(*) FROM tasks WHERE source_id = ?", (s["source_id"],)).fetchone()[0]
        out.append(s)
    return out


@app.get("/api/tasks/history/{source_id:path}")
def task_history(source_id: str):
    return [
        task_dict(r)
        for r in conn().execute("SELECT * FROM tasks WHERE source_id = ? ORDER BY version DESC", (source_id,))
    ]


def parse_task(content, keys=("topic", "purpose", "form", "length", "points")):
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        raise ValueError("回复中没有 JSON 对象")
    data = json.loads(m.group(0))
    missing = [k for k in keys if not data.get(k)]
    if missing or not isinstance(data.get("points", []), list):
        raise ValueError(f"JSON 缺少字段：{missing or ['points 不是列表']}")
    return data


def insert_task(c, source_id, data, origin, call_id=None):
    version = c.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM tasks WHERE source_id = ?", (source_id,)).fetchone()[
        0
    ]
    c.execute("UPDATE tasks SET status = 'superseded' WHERE source_id = ? AND status != 'superseded'", (source_id,))
    cur = c.execute(
        """INSERT INTO tasks (source_id, version, topic, purpose, form, length, points, origin, call_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            source_id,
            version,
            data["topic"],
            data["purpose"],
            data["form"],
            data["length"],
            json.dumps([str(p) for p in data["points"]], ensure_ascii=False),
            origin,
            call_id,
        ),
    )
    return cur.lastrowid


class SourceIn(BaseModel):
    source_id: str


@app.post("/api/tasks/generate")
def generate_task(s: SourceIn):
    c = conn()
    src = one(c, "SELECT * FROM sources WHERE source_id = ? AND status = 'pilot'", s.source_id)
    # TASK_MODE=free: topic, purpose and form only; the drafter writes freely at DRAFT_LENGTH.
    # TASK_MODE=light: topic, purpose, form, length and fact points only (prompt kind task_light).
    mode = llm.setting("TASK_MODE", "points")
    free = mode == "free"
    p = latest_prompt(c, {"free": "task_free", "light": "task_light"}.get(mode, "task"))
    text = prompts.fill(
        p["body"],
        register=prompts.REGISTER_NAMES[src["register"]],
        title=src["title"] or "",
        chars=src["chars"],
        text=src["text"],
    )
    try:
        content, record = llm.chat("CONSTRUCTION", [{"role": "user", "content": text}])
    except llm.LLMError as e:
        raise HTTPException(400, str(e))
    call_id = log_call(c, "construction", p["id"], record)
    if content is None:
        c.commit()
        raise HTTPException(502, f"调用失败（call #{call_id}）：{record.get('error')}")
    try:
        data = parse_task(
            content, ("topic", "purpose", "form") if free else ("topic", "purpose", "form", "length", "points")
        )
        if free:
            data.update(length=f"约{llm.setting('DRAFT_LENGTH', '600')}字", points=[])
    except (ValueError, json.JSONDecodeError) as e:
        c.execute("UPDATE calls SET error = ? WHERE id = ?", (f"解析失败：{e}", call_id))
        c.commit()
        raise HTTPException(502, f"无法解析任务（call #{call_id}）：{e}")
    # Points must not follow the source's paragraph order (materials plan §3.2).
    # Experience and argument items ("经历：", "论证：") keep the author's order and their links; only fact items are shuffled.
    exp = [p for p in data["points"] if p.startswith(("经历", "论证"))]
    facts = [p for p in data["points"] if not p.startswith(("经历", "论证"))]
    random.shuffle(facts)
    data["points"] = exp + facts
    task_id = insert_task(c, s.source_id, data, "model", call_id)
    c.commit()
    return task_dict(one(c, "SELECT * FROM tasks WHERE id = ?", task_id))


class TaskIn(BaseModel):
    topic: str
    purpose: str
    form: str
    length: str
    points: list[str]


@app.post("/api/tasks/{task_id}/edit")
def edit_task(task_id: int, t: TaskIn):
    c = conn()
    old = one(c, "SELECT * FROM tasks WHERE id = ?", task_id)
    points = [p.strip() for p in t.points if p.strip()]
    if not points and json.loads(old["points"] or "[]"):
        raise HTTPException(400, "至少需要一个要点")
    new_id = insert_task(c, old["source_id"], {**t.model_dump(), "points": points}, "edited")
    c.commit()
    return task_dict(one(c, "SELECT * FROM tasks WHERE id = ?", new_id))


@app.post("/api/tasks/{task_id}/confirm")
def confirm_task(task_id: int):
    c = conn()
    t = one(c, "SELECT * FROM tasks WHERE id = ?", task_id)
    if t["status"] == "superseded":
        raise HTTPException(400, "这是旧版本，不能确认")
    c.execute("UPDATE tasks SET status = 'confirmed' WHERE id = ?", (task_id,))
    c.commit()
    return task_dict(one(c, "SELECT * FROM tasks WHERE id = ?", task_id))


# --- drafts -----------------------------------------------------------------


@app.get("/api/drafts")
def list_drafts():
    """Confirmed tasks with their drafts."""
    c = conn()
    out = []
    for t in c.execute(
        """SELECT t.*, s.register, s.title AS source_title FROM tasks t JOIN sources s USING (source_id)
               WHERE t.status = 'confirmed' ORDER BY s.register, s.sample_rank"""
    ):
        t = task_dict(t)
        t["drafts"] = [
            dict(d, overlap=json.loads(d["overlap"] or "null"), facts=json.loads(d["facts"] or "null"))
            for d in c.execute("SELECT * FROM drafts WHERE task_id = ? ORDER BY id", (t["id"],))
        ]
        out.append(t)
    return out


class TaskRef(BaseModel):
    task_id: int


@app.post("/api/drafts/generate")
def generate_draft(r: TaskRef):
    c = conn()
    t = task_dict(one(c, "SELECT * FROM tasks WHERE id = ? AND status = 'confirmed'", r.task_id))
    src = one(c, "SELECT * FROM sources WHERE source_id = ?", t["source_id"])
    # DRAFT_SEARCH=on: the drafter searches the web and lists a source for every concrete fact.
    search = llm.setting("DRAFT_SEARCH", "off") == "on"
    p = latest_prompt(c, "draft_search" if search else "draft")
    try:
        content, record = (llm.chat_search if search else llm.chat)(
            "GENERATOR", [{"role": "user", "content": prompts.fill(p["body"], task=t["rendered"])}]
        )
    except llm.LLMError as e:
        raise HTTPException(400, str(e))
    call_id = log_call(c, "draft", p["id"], record)
    if content is None:
        c.commit()
        raise HTTPException(502, f"调用失败（call #{call_id}）：{record.get('error')}")
    fc = None
    if search:
        content, listed, has_section = facts.split_sources(content)
        fc = facts.check(content, listed, has_section, record["search"]["results"])
    ov = overlap(content, src["text"], flag_chars=int(llm.setting("OVERLAP_FLAG_CHARS", "20")))
    cur = c.execute(
        "INSERT INTO drafts (task_id, provider, model, text, call_id, overlap, facts) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            t["id"],
            record["provider"],
            record["model"],
            content.strip(),
            call_id,
            json.dumps(ov, ensure_ascii=False),
            json.dumps(fc, ensure_ascii=False) if fc else None,
        ),
    )
    c.commit()
    return dict(one(c, "SELECT * FROM drafts WHERE id = ?", cur.lastrowid), overlap=ov, facts=fc)


@app.get("/api/drafts/{draft_id}/source")
def draft_source(draft_id: int):
    """The human source, for checking flagged overlap. Never shown in review."""
    c = conn()
    d = one(c, "SELECT * FROM drafts WHERE id = ?", draft_id)
    t = one(c, "SELECT * FROM tasks WHERE id = ?", d["task_id"])
    return one(c, "SELECT source_id, title, text FROM sources WHERE source_id = ?", t["source_id"])


# --- oracle feedback and revisions ---------------------------------------------


@app.get("/api/oracle")
def list_oracle():
    c = conn()
    out = []
    for d in db.rows(
        c.execute(
            """SELECT d.*, t.topic, t.form, s.register FROM drafts d JOIN tasks t ON t.id = d.task_id
               JOIN sources s ON s.source_id = t.source_id ORDER BY s.register, s.sample_rank, d.id"""
        )
    ):
        d["task"] = task_dict(one(c, "SELECT * FROM tasks WHERE id = ?", d["task_id"]))
        d["overlap"] = json.loads(d["overlap"] or "null")
        d["feedback"] = []
        for f in db.rows(c.execute("SELECT * FROM feedback WHERE draft_id = ? ORDER BY id", (d["id"],))):
            f["revisions"] = db.rows(
                c.execute(
                    """SELECT r.*, j.label, j.comment AS judgement_comment FROM revisions r
                   LEFT JOIN judgements j ON j.revision_id = r.id WHERE r.feedback_id = ? ORDER BY r.id""",
                    (f["id"],),
                )
            )
            d["feedback"].append(f)
        out.append(d)
    return out


def run_revision(c, feedback_id):
    f = one(c, "SELECT * FROM feedback WHERE id = ?", feedback_id)
    d = one(c, "SELECT * FROM drafts WHERE id = ?", f["draft_id"])
    t = task_dict(one(c, "SELECT * FROM tasks WHERE id = ?", d["task_id"]))
    # REVISE_SEARCH=on: the reviser searches before adding facts and lists sources for new ones.
    search = llm.setting("REVISE_SEARCH", "off") == "on"
    p = latest_prompt(c, "revise_search" if search else "revise")
    text = prompts.fill(p["body"], task=t["rendered"], draft=d["text"], feedback=f["text"])
    content, record = (llm.chat_search if search else llm.chat)("REVISER", [{"role": "user", "content": text}])
    call_id = log_call(c, "revise", p["id"], record)
    if content is None:
        c.commit()
        raise HTTPException(502, f"改写失败（call #{call_id}）：{record.get('error')}；建议已保存，可重试")
    fc = None
    if search:
        content, listed, has_section = facts.split_sources(content)
        # Facts already in the draft count as sourced by the draft's own list.
        old = (json.loads(d["facts"]) if d.get("facts") else {}).get("facts", [])
        fc = facts.check(
            content, listed + old, has_section, record["search"]["results"] + [{"url": x["url"]} for x in old]
        )
    cur = c.execute(
        "INSERT INTO revisions (feedback_id, provider, model, text, call_id, facts) VALUES (?, ?, ?, ?, ?, ?)",
        (
            feedback_id,
            record["provider"],
            record["model"],
            content.strip(),
            call_id,
            json.dumps(fc, ensure_ascii=False) if fc else None,
        ),
    )
    c.commit()
    return one(c, "SELECT * FROM revisions WHERE id = ?", cur.lastrowid)


def generate_feedback(c, draft_id):
    """Model-written suggestions for a draft (stand-in for the trained feedback model). Returns (text, call_id)."""
    d = one(c, "SELECT * FROM drafts WHERE id = ?", draft_id)
    t = task_dict(one(c, "SELECT * FROM tasks WHERE id = ?", d["task_id"]))
    p = latest_prompt(c, "feedback")
    content, record = llm.chat(
        "FEEDBACK", [{"role": "user", "content": prompts.fill(p["body"], task=t["rendered"], draft=d["text"])}]
    )
    call_id = log_call(c, "feedback", p["id"], record)
    c.commit()
    if content is None:
        raise HTTPException(502, f"建议生成失败（call #{call_id}）：{record.get('error')}")
    return content.strip(), call_id


class FeedbackIn(BaseModel):
    draft_id: int
    text: str


@app.post("/api/feedback")
def add_feedback(f: FeedbackIn):
    if not f.text.strip():
        raise HTTPException(400, "建议不能为空")
    c = conn()
    one(c, "SELECT id FROM drafts WHERE id = ?", f.draft_id)
    cur = c.execute(
        "INSERT INTO feedback (draft_id, method, author, text) VALUES (?, 'oracle', ?, ?)",
        (f.draft_id, llm.setting("REVIEWER", "researcher"), f.text.strip()),
    )
    c.commit()
    try:
        return run_revision(c, cur.lastrowid)
    except llm.LLMError as e:
        raise HTTPException(400, str(e))


class FeedbackRef(BaseModel):
    feedback_id: int


@app.post("/api/revisions/generate")
def retry_revision(r: FeedbackRef):
    try:
        return run_revision(conn(), r.feedback_id)
    except llm.LLMError as e:
        raise HTTPException(400, str(e))


# --- judge loop T/F (scripts/pipeline.py --loop) ---------------------------------


def loop_progress(c, reviewer):
    rows = c.execute(
        """SELECT j.label, COUNT(*) FROM judgements j JOIN revisions r ON r.id = j.revision_id
                        WHERE j.reviewer = ? AND r.hidden IS NOT 'discarded' GROUP BY j.label""",
        (reviewer,),
    ).fetchall()
    done = dict((r[0], r[1]) for r in rows)
    pending = c.execute(
        """SELECT COUNT(*) FROM revisions r
                           WHERE r.hidden IS NULL
                             AND r.id NOT IN (SELECT revision_id FROM judgements WHERE reviewer = ?)""",
        (reviewer,),
    ).fetchone()[0]
    return {"pending": pending, "true": done.get(1, 0), "false": done.get(0, 0)}


@app.get("/api/loop/next")
def loop_next():
    """A random unjudged loop revision, text only: no task, no draft, no round."""
    c = conn()
    reviewer = llm.setting("REVIEWER", "researcher")
    pending = [
        r[0]
        for r in c.execute(
            """SELECT r.id FROM revisions r
           WHERE r.hidden IS NULL
             AND r.id NOT IN (SELECT revision_id FROM judgements WHERE reviewer = ?)""",
            (reviewer,),
        )
    ]
    progress = loop_progress(c, reviewer)
    if not pending:
        return {"item": None, "progress": progress}
    r = one(c, "SELECT id, text FROM revisions WHERE id = ?", random.choice(pending))
    return {
        "item": {"revision_id": r["id"], "revision": r["text"], "marks": revision_marks(c, r["id"], reviewer)},
        "progress": progress,
    }


def revision_marks(c, revision_id, reviewer):
    return db.rows(
        c.execute(
            "SELECT id, start, end, quote, note FROM marks WHERE revision_id = ? AND reviewer = ? ORDER BY start",
            (revision_id, reviewer),
        )
    )


class MarkIn(BaseModel):
    revision_id: int
    start: int
    end: int
    note: str | None = None


@app.post("/api/marks")
def add_mark(m: MarkIn):
    """The reviewer marks a span of the revision as bad, with an optional note."""
    c = conn()
    text = one(c, "SELECT text FROM revisions WHERE id = ?", m.revision_id)["text"]
    if not 0 <= m.start < m.end <= len(text):
        raise HTTPException(400, "标记范围无效")
    reviewer = llm.setting("REVIEWER", "researcher")
    c.execute(
        "INSERT INTO marks (revision_id, reviewer, start, end, quote, note) VALUES (?, ?, ?, ?, ?, ?)",
        (m.revision_id, reviewer, m.start, m.end, text[m.start : m.end], (m.note or "").strip() or None),
    )
    c.commit()
    return revision_marks(c, m.revision_id, reviewer)


@app.post("/api/marks/{mark_id}/delete")
def delete_mark(mark_id: int):
    c = conn()
    rid = one(c, "SELECT revision_id FROM marks WHERE id = ?", mark_id)["revision_id"]
    c.execute("DELETE FROM marks WHERE id = ?", (mark_id,))
    c.commit()
    return revision_marks(c, rid, llm.setting("REVIEWER", "researcher"))


class VerdictIn(BaseModel):
    revision_id: int
    label: int
    seconds: float | None = None


@app.post("/api/loop/verdict")
def loop_verdict(v: VerdictIn):
    if v.label not in (0, 1):
        raise HTTPException(400, "只能是 0 或 1")
    c = conn()
    one(c, "SELECT id FROM revisions WHERE id = ?", v.revision_id)
    reviewer = llm.setting("REVIEWER", "researcher")
    c.execute(
        """INSERT INTO judgements (revision_id, reviewer, label, seconds) VALUES (?, ?, ?, ?)
                 ON CONFLICT (revision_id, reviewer) DO UPDATE SET label = excluded.label, seconds = excluded.seconds,
                 created_at = datetime('now', 'localtime')""",
        (v.revision_id, reviewer, v.label, v.seconds),
    )
    c.commit()
    return loop_progress(c, reviewer)


# --- pairwise review: revision vs its draft, blind, sides fixed at queue time (scripts/queue_pairs.py) ---


def pair_progress(c):
    done = dict(
        c.execute("SELECT choice, COUNT(*) FROM comparisons WHERE choice IS NOT NULL GROUP BY choice").fetchall()
    )
    pending = c.execute("SELECT COUNT(*) FROM comparisons WHERE choice IS NULL").fetchone()[0]
    return {"pending": pending, "better": done.get(1, 0), "same": done.get(0, 0), "worse": done.get(-1, 0)}


@app.get("/api/pair/next")
def pair_next():
    """A random pending pair as left/right texts; nothing says which one is the draft."""
    c = conn()
    reviewer = llm.setting("REVIEWER", "researcher")
    ids = [r[0] for r in c.execute("SELECT id FROM comparisons WHERE choice IS NULL")]
    progress = pair_progress(c)
    if not ids:
        return {"item": None, "progress": progress}
    p = one(c, "SELECT * FROM comparisons WHERE id = ?", random.choice(ids))

    def side(rid):
        return {
            "revision_id": rid,
            "revision": one(c, "SELECT text FROM revisions WHERE id = ?", rid)["text"],
            "marks": revision_marks(c, rid, reviewer),
        }

    left, right = (p["b_id"], p["a_id"]) if p["b_left"] else (p["a_id"], p["b_id"])
    return {"item": {"id": p["id"], "left": side(left), "right": side(right)}, "progress": progress}


class PairIn(BaseModel):
    id: int
    pick: str  # left | same | right
    seconds: float | None = None


@app.post("/api/pair/verdict")
def pair_verdict(v: PairIn):
    if v.pick not in ("left", "same", "right"):
        raise HTTPException(400, "只能是 left / same / right")
    c = conn()
    p = one(c, "SELECT * FROM comparisons WHERE id = ?", v.id)
    choice = 0 if v.pick == "same" else (1 if (v.pick == "left") == bool(p["b_left"]) else -1)
    c.execute(
        """UPDATE comparisons SET choice = ?, reviewer = ?, seconds = ?, judged_at = datetime('now', 'localtime')
                 WHERE id = ?""",
        (choice, llm.setting("REVIEWER", "researcher"), v.seconds, v.id),
    )
    c.commit()
    return pair_progress(c)


# --- paragraph pairs (/pp): blind "which has less AI smell" on two versions of one paragraph ----------------

PP_SETS = {  # display name and one line for each paragraph-pair set; unknown sets show their raw name
    # the lines stay neutral: they must not hint which side is the original
    "polish-check": ("第 1 组", "每对是同一段文字的两个版本。"),
    "revise-1": ("第 2 组", "每对是同一段文字在写作过程中的两个版本。有少量重复题。"),
    "edit-1": ("第 3 组", "每对是同一段文字的两个版本，只差一句。有少量重复题。"),
    "sft3-read": ("第 4 组", "每对是同一篇文章的两个版本。"),
}
PP_HIDDEN = {
    "polish-check",
    "revise-1",
    "edit-1",
}  # kept in the database, not offered for labelling (superseded 2026-12-05; edit-1 dropped by the user: both sides read strongly AI)
KIND_NAMES = {"orig": "原文", "polished": "润色版", "draft": "初稿", "revision": "改写", "same": "差不多"}


@app.get("/pp")
def pp_page():
    return RedirectResponse("/#/label")


def pp_conn():
    c = conn()
    cols = {r[1] for r in c.execute("PRAGMA table_info(para_pairs)")}
    if not cols:
        raise HTTPException(404, "还没有段落对。用 scripts/pp_sample.py 或 scripts/pp_revise.py 加入。")
    if "highlighted" not in cols:
        c.execute("ALTER TABLE para_pairs ADD COLUMN highlighted INTEGER")
        c.commit()
    return c


@app.get("/api/pp/sets")
def pp_sets():
    """Every paragraph-pair set with its progress; results only for finished sets, so they cannot steer the labelling."""
    try:
        c = pp_conn()
    except HTTPException:
        return []
    out = []
    for (name,) in c.execute("SELECT set_name FROM para_pairs GROUP BY set_name ORDER BY MIN(id)"):
        if name in PP_HIDDEN:
            continue
        rows = [dict(r) for r in c.execute("SELECT * FROM para_pairs WHERE set_name = ? ORDER BY id", (name,))]
        secs = sorted(r["seconds"] for r in rows if r["seconds"])
        done = sum(r["winner"] is not None for r in rows)
        item = {
            "name": name,
            "title": PP_SETS.get(name, (name, ""))[0],
            "about": PP_SETS.get(name, ("", ""))[1],
            "total": len(rows),
            "done": done,
            "median_seconds": secs[len(secs) // 2] if secs else None,
        }
        if done == len(rows):
            first = {}
            agree = n_rep = 0
            wins = {}
            for r in rows:
                key = (r["a_text"], r["b_text"])
                if '"repeat": true' in (r["meta"] or ""):
                    n_rep += 1
                    agree += first.get(key) == r["winner"]
                    continue
                first[key] = r["winner"]
                wins[r["winner"]] = wins.get(r["winner"], 0) + 1
            item["results"] = [
                {"kind": KIND_NAMES.get(k, k), "n": v} for k, v in sorted(wins.items(), key=lambda kv: -kv[1])
            ]
            item["repeats"] = {"n": n_rep, "agree": agree} if n_rep else None
            item["highlighted"] = sum(bool(r["highlighted"]) for r in rows)
        out.append(item)
    return out


@app.get("/api/pp/next")
def pp_next(set_name: str = "polish-check"):
    c = pp_conn()
    done, total = c.execute("SELECT COUNT(winner), COUNT(*) FROM para_pairs WHERE set_name = ?", (set_name,)).fetchone()
    title = PP_SETS.get(set_name, (set_name, ""))[0]
    row = c.execute(
        "SELECT * FROM para_pairs WHERE set_name = ? AND winner IS NULL ORDER BY id LIMIT 1", (set_name,)
    ).fetchone()
    if row is None:
        return {"item": None, "done": done, "total": total, "title": title}
    left, right = (row["a_text"], row["b_text"]) if row["left_is_a"] else (row["b_text"], row["a_text"])
    return {"item": {"id": row["id"], "left": left, "right": right}, "done": done, "total": total, "title": title}


class PPIn(BaseModel):
    id: int
    pick: str  # left | same | right
    seconds: float | None = None
    highlighted: bool = False


@app.post("/api/pp/verdict")
def pp_verdict(v: PPIn):
    if v.pick not in ("left", "same", "right"):
        raise HTTPException(400, "只能是 left / same / right")
    c = pp_conn()
    row = one(c, "SELECT * FROM para_pairs WHERE id = ?", v.id)
    a_won = (v.pick == "left") == bool(row["left_is_a"])
    winner = "same" if v.pick == "same" else (row["a_kind"] if a_won else row["b_kind"])
    c.execute(
        "UPDATE para_pairs SET winner = ?, seconds = ?, highlighted = ?, judged_at = datetime('now', 'localtime') WHERE id = ?",
        (winner, v.seconds, int(v.highlighted), v.id),
    )
    c.commit()
    return {"ok": True}


class PPUndo(BaseModel):
    set_name: str


@app.post("/api/pp/undo")
def pp_undo(u: PPUndo):
    """Take back the latest verdict in a set. Pairs are served in id order, so the latest one is the highest judged id."""
    c = pp_conn()
    row = c.execute(
        "SELECT id FROM para_pairs WHERE set_name = ? AND winner IS NOT NULL ORDER BY id DESC LIMIT 1", (u.set_name,)
    ).fetchone()
    if row is None:
        raise HTTPException(400, "这一组还没有可撤回的判断")
    c.execute(
        "UPDATE para_pairs SET winner = NULL, seconds = NULL, highlighted = NULL, judged_at = NULL WHERE id = ?",
        (row["id"],),
    )
    c.commit()
    return {"id": row["id"]}


# --- probe patterns: clause groups the activation probe pulls toward DeepSeek or toward human ------------

PATTERN_FILE = ROOT / "data/probe/run1/patterns_L24.json"
PATTERN_SIDES = ("deepseek_ward", "human_ward")


def pat_conn():
    c = conn()
    c.execute("""CREATE TABLE IF NOT EXISTS pattern_marks (file TEXT, side TEXT, idx INTEGER, mark TEXT, note TEXT,
                 marked_at TEXT, PRIMARY KEY (file, side, idx))""")
    return c


@app.get("/api/patterns")
def patterns():
    if not PATTERN_FILE.exists():
        raise HTTPException(404, "还没有写法分组。先在 GPU 上跑 scripts/probe.py。")
    p = json.loads(PATTERN_FILE.read_text(encoding="utf-8"))
    c = pat_conn()
    marks = {
        (r["side"], r["idx"]): dict(r)
        for r in c.execute("SELECT * FROM pattern_marks WHERE file = ?", (PATTERN_FILE.name,))
    }
    groups = [
        g
        | {
            "side": s,
            "idx": i,
            "mark": marks.get((s, i), {}).get("mark"),
            "note": marks.get((s, i), {}).get("note") or "",
        }
        for s in PATTERN_SIDES
        for i, g in enumerate(p[s])
    ]
    return {"file": PATTERN_FILE.name, "groups": groups}


class PatIn(BaseModel):
    side: str
    idx: int
    mark: str | None
    note: str = ""


@app.post("/api/patterns/mark")
def pattern_mark(m: PatIn):
    c = pat_conn()
    if m.mark is None:
        c.execute(
            "DELETE FROM pattern_marks WHERE file = ? AND side = ? AND idx = ?", (PATTERN_FILE.name, m.side, m.idx)
        )
    else:
        c.execute(
            "INSERT OR REPLACE INTO pattern_marks VALUES (?,?,?,?,?,datetime('now'))",
            (PATTERN_FILE.name, m.side, m.idx, m.mark, m.note),
        )
    c.commit()
    return {"ok": True}


# --- finer patterns (2026-12-07): each old group split into sub-groups, shown from both sides --------------

SUB_FILE = ROOT / "data/probe/run1/subpatterns_L24.json"
OLD_MARK = {
    "deepseek_ward": {"yes": "AI 味，该改", "neutral": "无所谓", "no": "这样写没问题"},
    "human_ward": {"yes": "人味，值得学", "neutral": "无所谓", "no": "是毛病，别学"},
}


@app.get("/api/subpatterns")
def subpatterns():
    if not SUB_FILE.exists():
        raise HTTPException(404, "还没有细分写法。先在 GPU 上跑 scripts/subpatterns.py。")
    p = json.loads(SUB_FILE.read_text(encoding="utf-8"))
    c = pat_conn()
    marks = {
        (r["side"], r["idx"]): dict(r)
        for r in c.execute("SELECT * FROM pattern_marks WHERE file = ?", (SUB_FILE.name,))
    }
    old = {
        (r["side"], r["idx"]): r["mark"]
        for r in c.execute("SELECT * FROM pattern_marks WHERE file = ?", (PATTERN_FILE.name,))
    }
    items = []
    for i, it in enumerate(p["items"]):
        m = marks.get(("sub", i), {})
        om = old.get((it["side"], it["group"]))
        items.append(
            it
            | {
                "idx": i,
                "mark": m.get("mark"),
                "note": m.get("note") or "",
                "old_mark": OLD_MARK[it["side"]].get(om, "未判") if om else "未判",
            }
        )
    return {"file": SUB_FILE.name, "items": items}


@app.post("/api/subpatterns/mark")
def subpattern_mark(m: PatIn):
    c = pat_conn()
    if m.mark is None:
        c.execute("DELETE FROM pattern_marks WHERE file = ? AND side = 'sub' AND idx = ?", (SUB_FILE.name, m.idx))
    else:
        c.execute(
            "INSERT OR REPLACE INTO pattern_marks VALUES (?,'sub',?,?,?,datetime('now'))",
            (SUB_FILE.name, m.idx, m.mark, m.note),
        )
    c.commit()
    return {"ok": True}


# --- stats --------------------------------------------------------------------


@app.get("/api/stats")
def stats():
    c = conn()
    by_register = db.rows(
        c.execute(
            """SELECT s.register, COUNT(j.id) AS judged, SUM(j.label) AS passed,
                  AVG(j.seconds) AS mean_seconds
           FROM judgements j JOIN revisions r ON r.id = j.revision_id JOIN feedback f ON f.id = r.feedback_id
           JOIN drafts d ON d.id = f.draft_id JOIN tasks t ON t.id = d.task_id
           JOIN sources s ON s.source_id = t.source_id GROUP BY s.register"""
        )
    )
    seconds = sorted(r[0] for r in c.execute("SELECT seconds FROM judgements WHERE seconds IS NOT NULL"))
    pipeline = {}
    for reg in REGISTERS:
        q = lambda sql: c.execute(sql, (reg,)).fetchone()[0]  # noqa: E731
        pipeline[reg] = {
            "pilot": q("SELECT COUNT(*) FROM sources WHERE register = ? AND status = 'pilot'"),
            "tasks_confirmed": q("""SELECT COUNT(*) FROM tasks t JOIN sources s USING (source_id)
                                    WHERE s.register = ? AND t.status = 'confirmed'"""),
            "drafts": q("""SELECT COUNT(*) FROM drafts d JOIN tasks t ON t.id = d.task_id
                           JOIN sources s USING (source_id) WHERE s.register = ?"""),
            "drafts_flagged": q("""SELECT COUNT(*) FROM drafts d JOIN tasks t ON t.id = d.task_id
                                   JOIN sources s USING (source_id)
                                   WHERE s.register = ? AND json_extract(d.overlap, '$.flagged')"""),
            "revisions": q("""SELECT COUNT(*) FROM revisions r JOIN feedback f ON f.id = r.feedback_id
                              JOIN drafts d ON d.id = f.draft_id JOIN tasks t ON t.id = d.task_id
                              JOIN sources s USING (source_id) WHERE s.register = ?"""),
        }
    calls = dict(c.execute("SELECT COUNT(*), COUNT(error) FROM calls").fetchone())
    return {
        "by_register": by_register,
        "median_seconds": seconds[len(seconds) // 2] if seconds else None,
        "pipeline": pipeline,
        "calls": {"total": calls["COUNT(*)"], "failed": calls["COUNT(error)"]},
    }


# --- Sol-flagged sentences (2026-12-15): sentences reasoned Sol held against SFT targets; the user marks each ----

SOLFLAG_FILE = ROOT / "data/sol_flagged/set1.json"


@app.get("/api/solflag")
def solflag():
    if not SOLFLAG_FILE.exists():
        raise HTTPException(404, "还没有 Sol 批评的句子。")
    p = json.loads(SOLFLAG_FILE.read_text(encoding="utf-8"))
    c = pat_conn()
    marks = {
        r["idx"]: dict(r)
        for r in c.execute("SELECT * FROM pattern_marks WHERE file = ? AND side = 'sol'", (SOLFLAG_FILE.name,))
    }
    return {
        "file": SOLFLAG_FILE.name,
        "items": [
            it | {"idx": i, "mark": marks.get(i, {}).get("mark"), "note": marks.get(i, {}).get("note") or ""}
            for i, it in enumerate(p["items"])
        ],
    }


@app.post("/api/solflag/mark")
def solflag_mark(m: PatIn):
    c = pat_conn()
    if m.mark is None:
        c.execute("DELETE FROM pattern_marks WHERE file = ? AND side = 'sol' AND idx = ?", (SOLFLAG_FILE.name, m.idx))
    else:
        c.execute(
            "INSERT OR REPLACE INTO pattern_marks VALUES (?,'sol',?,?,?,datetime('now'))",
            (SOLFLAG_FILE.name, m.idx, m.mark, m.note),
        )
    c.commit()
    return {"ok": True}


BLIND = ROOT / "data/arms/blind"  # 2026-12-16 user: blind ranking of 4 versions per draft (draft, SFT, GRPO, Opus), 10 drafts
BLIND_N = 10


def blind_items():
    items = [x for b in range(6) for x in json.load(open(BLIND / f"batch{b}.json", encoding="utf-8"))]
    random.Random(16).shuffle(items)
    return items[:BLIND_N]


def blind_done():
    f = BLIND / "human.jsonl"
    return {json.loads(l)["source_id"] for l in open(f, encoding="utf-8")} if f.exists() else set()


@app.get("/blind")
def blind_page():
    return FileResponse(STATIC / "blind.html")


@app.get("/api/blind/next")
def blind_next():
    items, done = blind_items(), blind_done()
    todo = [x for x in items if x["source_id"] not in done]
    if not todo:
        return {"done": True, "total": len(items)}
    x = todo[0]
    return {"done": False, "total": len(items), "finished": len(items) - len(todo), "source_id": x["source_id"],
            "texts": [{"label": "甲乙丙丁"[k], "key": L, "text": x["texts"][L]} for k, L in enumerate("ABCD")]}


class BlindVerdict(BaseModel):
    source_id: str
    rank: dict  # key (A-D) -> 1..4, 1 = most like a person wrote it
    mistakes: dict  # key -> free note on clear mistakes ("" if none)
    note: str = ""


@app.post("/api/blind/verdict")
def blind_verdict(v: BlindVerdict):
    if set(v.rank) != set("ABCD") or not all(r in (1, 2, 3, 4) for r in v.rank.values()):  # ties allowed (user, 12-16)
        raise HTTPException(400, "四篇都要给名次（1–4，可以并列）")
    if v.source_id in blind_done():
        raise HTTPException(400, "这一篇已经交过了")
    with open(BLIND / "human.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(v.model_dump(), ensure_ascii=False) + "\n")
    return {"ok": True}


READ = ROOT / "data/arms/read"  # 2026-12-16 user: blind single-text read, 10 K-r10 + 10 SFT test rewrites (20 drafts)


def read_done():
    f = READ / "human.jsonl"
    return {json.loads(l)["n"] for l in open(f, encoding="utf-8")} if f.exists() else set()


@app.get("/read")
def read_page():
    return FileResponse(STATIC / "read.html")


@app.get("/api/read/next")
def read_next():
    items, done = json.load(open(READ / "items.json", encoding="utf-8")), read_done()
    todo = [x for x in items if x["n"] not in done]
    if not todo:
        return {"done": True, "total": len(items)}
    return {"done": False, "total": len(items), "finished": len(items) - len(todo), **todo[0]}


class ReadVerdict(BaseModel):
    n: int
    human: bool  # reads as written by a person
    note: str = ""


@app.post("/api/read/verdict")
def read_verdict(v: ReadVerdict):
    if v.n in read_done():
        raise HTTPException(400, "这一篇已经交过了")
    with open(READ / "human.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(v.model_dump(), ensure_ascii=False) + "\n")
    return {"ok": True}


def main():
    import uvicorn

    os.chdir(ROOT)
    llm.load_env()
    port = int(llm.setting("WORKBENCH_PORT", "8765"))
    print(f"工作台：http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
