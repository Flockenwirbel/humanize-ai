"""SQLite storage: linked records source → task → draft → feedback → revision → judgement."""

import json
import sqlite3
from pathlib import Path

DB_PATH = Path("data/workbench.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    register TEXT NOT NULL,
    category TEXT, title TEXT, author TEXT, text TEXT NOT NULL, chars INTEGER,
    date TEXT, date_basis TEXT, dataset TEXT, origin TEXT, license TEXT, url TEXT,
    split TEXT, sample_rank INTEGER,
    status TEXT NOT NULL DEFAULT 'candidate',   -- candidate | rejected | pilot
    reject_reason TEXT
);
CREATE TABLE IF NOT EXISTS prompts (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,                         -- task | draft | revise
    version INTEGER NOT NULL,
    body TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    UNIQUE (kind, version)
);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY,
    role TEXT, provider TEXT, model TEXT, prompt_id INTEGER REFERENCES prompts(id),
    params TEXT, messages TEXT, response TEXT, raw TEXT,
    prompt_tokens INTEGER, completion_tokens INTEGER, latency_ms INTEGER, error TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    version INTEGER NOT NULL,
    topic TEXT, purpose TEXT, form TEXT, length TEXT,
    points TEXT,                                -- JSON list, shuffled
    origin TEXT NOT NULL,                       -- model | edited
    call_id INTEGER REFERENCES calls(id),
    status TEXT NOT NULL DEFAULT 'pending',     -- pending | confirmed | superseded
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    UNIQUE (source_id, version)
);
CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    provider TEXT, model TEXT, text TEXT NOT NULL,
    call_id INTEGER REFERENCES calls(id),
    overlap TEXT,                               -- JSON
    facts TEXT,                                 -- JSON, search-grounded drafts only
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY,
    draft_id INTEGER NOT NULL REFERENCES drafts(id),
    method TEXT NOT NULL,                       -- oracle | judge | loop (later: humanizer-zh, sft, ppo, grpo)
    author TEXT, text TEXT NOT NULL,
    round INTEGER,                              -- judge-loop round (method = loop)
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS revisions (
    id INTEGER PRIMARY KEY,
    feedback_id INTEGER NOT NULL REFERENCES feedback(id),
    provider TEXT, model TEXT, text TEXT NOT NULL,
    call_id INTEGER REFERENCES calls(id),
    facts TEXT,                                 -- JSON, search-grounded revisions only
    hidden TEXT,                                -- why it is kept out of review (info_lost | copy | screen | unchecked | superseded); NULL = shown
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS steps (            -- checker/judge loop log for scripts/pipeline.py
    id INTEGER PRIMARY KEY,
    source_id TEXT, task_id INTEGER, draft_id INTEGER, feedback_id INTEGER, revision_id INTEGER,
    step TEXT NOT NULL,                         -- write | check_a | judge | check_b | revise | check_a_final | screen | drop
    round INTEGER, pass INTEGER, detail TEXT,
    call_id INTEGER REFERENCES calls(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS notebook (          -- judge loop: the judge's running notes on what the reviewer accepts and rejects
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    judgement_id INTEGER NOT NULL,              -- the last judgement absorbed
    call_id INTEGER REFERENCES calls(id),
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS judgements (
    id INTEGER PRIMARY KEY,
    revision_id INTEGER NOT NULL REFERENCES revisions(id),
    reviewer TEXT NOT NULL,
    label INTEGER NOT NULL CHECK (label IN (0, 1)),
    draft_better INTEGER,                       -- 1 = rejected because the draft was better
    comment TEXT,
    seconds REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    UNIQUE (revision_id, reviewer)
);
CREATE TABLE IF NOT EXISTS comparisons (        -- pairwise review: is text b (a revision) better than text a (its draft)?
    id INTEGER PRIMARY KEY,
    a_id INTEGER NOT NULL REFERENCES revisions(id),   -- base: the draft, stored as an unrevised revision row
    b_id INTEGER NOT NULL REFERENCES revisions(id),   -- candidate revision
    b_left INTEGER NOT NULL,                    -- 1 = b shown on the left (fixed when queued)
    reviewer TEXT,
    choice INTEGER CHECK (choice IN (-1, 0, 1)),  -- 1 = b better, 0 = about the same, -1 = b worse; NULL = pending
    seconds REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    judged_at TEXT
);
CREATE TABLE IF NOT EXISTS marks (              -- reviewer-marked bad spans of a revision, [start, end) in characters
    id INTEGER PRIMARY KEY,
    revision_id INTEGER NOT NULL REFERENCES revisions(id),
    reviewer TEXT NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    quote TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init(conn, default_prompts):
    conn.executescript(SCHEMA)
    for table in ("drafts", "revisions"):
        if "facts" not in {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN facts TEXT")
    if "hidden" not in {r[1] for r in conn.execute("PRAGMA table_info(revisions)")}:
        conn.execute("ALTER TABLE revisions ADD COLUMN hidden TEXT")
    if "round" not in {r[1] for r in conn.execute("PRAGMA table_info(feedback)")}:
        conn.execute("ALTER TABLE feedback ADD COLUMN round INTEGER")
    if "draft_better" not in {r[1] for r in conn.execute("PRAGMA table_info(judgements)")}:
        conn.execute("ALTER TABLE judgements ADD COLUMN draft_better INTEGER")
    for kind, body in default_prompts.items():
        conn.execute(
            "INSERT OR IGNORE INTO prompts (kind, version, body, note) VALUES (?, 1, ?, '默认')",
            (kind, body),
        )
    conn.commit()


def import_candidates(conn, path):
    """Load sampler output once; later runs keep review state."""
    if not path.exists():
        return 0
    n = 0
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        cur = conn.execute(
            """INSERT OR IGNORE INTO sources
               (source_id, register, category, title, author, text, chars, date, date_basis,
                dataset, origin, license, url, split, sample_rank)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                r["source_id"],
                r["register"],
                r.get("category"),
                r.get("title"),
                r.get("author"),
                r["text"],
                r["chars"],
                r.get("date"),
                r.get("date_basis"),
                r.get("dataset"),
                r.get("origin"),
                r.get("license"),
                r.get("url"),
                r.get("split"),
                r.get("sample_rank"),
            ),
        )
        n += cur.rowcount
    conn.commit()
    return n


def rows(cur):
    return [dict(r) for r in cur.fetchall()]
