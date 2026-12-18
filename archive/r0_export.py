"""Export R0 data for the GPU box: polished pairs (data/r0/pairs.jsonl) + the user's tests.

Pairs kept when 0.5 <= similarity(orig, polished) < 0.98 (a real minimal edit). Val = 10% of sources (seed 0);
family HOLDOUT (default 'vivid') is never trained on and reported separately.
Eval texts are normalised (clf_export.norm) and also split into paragraphs as polish_pairs.paras does (>= 20 chars).
Writes data/r0/export_r0.json. usage: uv run python scripts/r0_export.py
"""

import difflib
import json
import os
import random
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT = os.environ.get("HOLDOUT", "vivid")
c = sqlite3.connect(ROOT / "data/workbench.db")


def norm(t):  # same as clf_export.norm
    lines = [l.strip().replace("**", "") for l in t.strip().splitlines()]
    return "\n".join(l for l in lines if l and not l.startswith("#"))


def chunks(p, cap=300):  # same as polish_pairs.chunks
    out, cur = [], ""
    for s in re.findall(r"[^。！？]+[。！？”」]*", p):
        if cur and len(cur) + len(s) > cap:
            out.append(cur)
            cur = ""
        cur += s
    return out + [cur] if cur else out


def paras(t):
    ps = [q for p in norm(t).split("\n") for q in ([p] if len(p) <= 400 else chunks(p))]
    return [p for p in ps if len(p) >= 20]


rows = [json.loads(l) for l in (ROOT / "data/r0/pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
rows = [
    r for r in rows if 0.5 <= difflib.SequenceMatcher(None, r["orig"], r["polished"], autojunk=False).ratio() < 0.98
]
srcs = sorted({r["source_id"] for r in rows})
random.Random(0).shuffle(srcs)
val_src = set(srcs[: len(srcs) // 10])
part = lambda r: "holdout" if r["family"] == HOLDOUT else ("val" if r["source_id"] in val_src else "train")  # noqa: E731
pairs = [
    {
        "orig": r["orig"],
        "pol": r["polished"],
        "part": part(r),
        "reg": r["register"],
        "side": r["side"],
        "family": r["family"],
    }
    for r in rows
]

reg_of_rev = dict(
    c.execute("""SELECT r.id, s.register FROM revisions r JOIN feedback f ON f.id = r.feedback_id JOIN drafts d ON d.id = f.draft_id
                               JOIN tasks t ON t.id = d.task_id JOIN sources s ON s.source_id = t.source_id""")
)
judged = [(rid, lab) for rid, lab in c.execute("SELECT revision_id, label FROM judgements")]
model = dict(c.execute("SELECT id, model FROM revisions"))
txt = dict(c.execute("SELECT id, text FROM revisions"))
imp = c.execute("""WITH x AS (SELECT f.draft_id d, r.model m, j.label l, r.id rid FROM judgements j JOIN revisions r ON r.id = j.revision_id
                              JOIN feedback f ON f.id = r.feedback_id)
                   SELECT a.rid, b.rid, b.l - a.l FROM x a JOIN x b ON a.d = b.d WHERE a.m = 'unrevised' AND b.m != 'unrevised'""").fetchall()
exp = [
    (a, b, ch if ch is not None else {33: -1}.get(cid))
    for cid, a, b, ch in c.execute("SELECT id, a_id, b_id, choice FROM comparisons WHERE choice IS NOT NULL OR id = 33")
]
exp = [e for e in exp if e[2] and e[0] in reg_of_rev and e[1] in reg_of_rev]
ids = {r for r, _ in judged} | {x for a, b, _ in imp + exp for x in (a, b)}
out = {
    "pairs": pairs,
    "eval": {str(i): {"text": norm(txt[i]), "paras": paras(txt[i]), "reg": reg_of_rev.get(i)} for i in ids},
    "judged": [[r, l, model[r] == "original"] for r, l in judged],
    "implicit": [list(x) for x in imp if x[2]],
    "explicit": [list(x) for x in exp],
}
p = ROOT / "data/r0/export_r0.json"
p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
from collections import Counter  # noqa: E402

print(
    p,
    Counter(x["part"] for x in pairs),
    "eval texts",
    len(ids),
    "implicit",
    len(out["implicit"]),
    "explicit",
    len(out["explicit"]),
)
