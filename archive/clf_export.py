"""Export the classifier data for the GPU box: same rows, exclusions and val split as clf_train.py, plus the user tests.

Writes data/clf/export_<tag>.json: {"train": [[text, label]], "val": [[text, label]],
  "eval": {rid: text}, "judged": [[rid, label, is_original]], "implicit": [[a, b, u]], "explicit": [[a, b, u]]}
label 1 = human. HUMAN_CAP caps human texts per register (random, seed 0; 0 = all).
usage: REGS=essay,zhihu HUMAN_CAP=0 uv run python scripts/clf_export.py <tag>
"""

import json
import os
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGS = os.environ.get("REGS", "essay").split(",")
CAP = int(os.environ.get("HUMAN_CAP", "0"))
tag = sys.argv[1] if len(sys.argv) > 1 else "_".join(REGS)
c = sqlite3.connect(ROOT / "data/workbench.db")

src_of_rev = """SELECT t.source_id FROM revisions r JOIN feedback f ON f.id = r.feedback_id JOIN drafts d ON d.id = f.draft_id
                JOIN tasks t ON t.id = d.task_id WHERE r.id = ?"""
judged = [(rid, lab) for rid, lab in c.execute("SELECT revision_id, label FROM judgements")]
cmp_ids = [r[0] for r in c.execute("SELECT a_id FROM comparisons UNION SELECT b_id FROM comparisons")]
cmp_ids = [rid for rid in cmp_ids if c.execute(src_of_rev, (rid,)).fetchone()]
held = {c.execute(src_of_rev, (rid,)).fetchone()[0] for rid in [r for r, _ in judged] + cmp_ids}
held |= {s for (s,) in c.execute("SELECT source_id FROM sources WHERE split = 'heldout'")}


def norm(t):
    """Same surface for every text: AI drafts and workbench originals carry a '## title' line, markdown and blank-line
    paragraphs; the corpus texts do not. Drop heading lines and markdown emphasis, one newline between paragraphs."""
    lines = [l.strip().replace("**", "") for l in t.strip().splitlines()]
    return "\n".join(l for l in lines if l and not l.startswith("#"))


def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


rows = []
for reg in REGS:
    hum = []
    for p in sorted((ROOT / "data/clf").glob(f"human_{reg}*.jsonl")):
        hum += [(r["source_id"], r["text"], 1) for r in load(p)]
    hum = list({(s, t): (s, t, y) for s, t, y in hum}.values())
    if CAP and len(hum) > CAP:  # keep humans whose source has an AI counterpart first, then random
        ai_src = {r["source_id"] for p in (ROOT / "data/clf").glob(f"ai_{reg}*.jsonl") for r in load(p)}
        random.Random(0).shuffle(hum)
        hum = sorted(hum, key=lambda r: r[0] not in ai_src)[:CAP]
    rows += hum
    for p in sorted((ROOT / "data/clf").glob(f"ai_{reg}*.jsonl")):
        rows += [(r["source_id"], r["text"], 0) for r in load(p)]
rows += [(s, t, 0) for s, t in c.execute("SELECT t.source_id, d.text FROM drafts d JOIN tasks t ON t.id = d.task_id")]
rows = list({(s, t): (s, t, y) for s, t, y in rows}.values())
rows = [(s, norm(t), y) for s, t, y in rows if s not in held]
srcs = sorted({r[0] for r in rows})
random.Random(0).shuffle(srcs)
val_src = set(srcs[: len(srcs) // 10])
train = [[t, y] for s, t, y in rows if s not in val_src]
val = [[t, y] for s, t, y in rows if s in val_src]

txt = {rid: t for rid, t in c.execute("SELECT id, text FROM revisions")}
model = {rid: m for rid, m in c.execute("SELECT id, model FROM revisions")}
imp = c.execute("""WITH x AS (SELECT f.draft_id d, r.model m, j.label l, r.id rid FROM judgements j JOIN revisions r ON r.id = j.revision_id
                              JOIN feedback f ON f.id = r.feedback_id)
                   SELECT a.rid, b.rid, b.l - a.l FROM x a JOIN x b ON a.d = b.d WHERE a.m = 'unrevised' AND b.m != 'unrevised'""").fetchall()
exp = [
    (a, b, ch if ch is not None else {33: -1}.get(cid))
    for cid, a, b, ch in c.execute("SELECT id, a_id, b_id, choice FROM comparisons WHERE choice IS NOT NULL OR id = 33")
]
ids = {rid for rid, _ in judged} | set(cmp_ids)
exp = [e for e in exp if e[2] is not None and e[0] in ids and e[1] in ids]
out = {
    "train": train,
    "val": val,
    "eval": {str(i): norm(txt[i]) for i in ids},
    "judged": [[r, l, model[r] == "original"] for r, l in judged],
    "implicit": imp,
    "explicit": exp,
}
p = ROOT / f"data/clf/export_{tag}.json"
p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(
    f"{p}: train human {sum(y for _, y in train)} ai {sum(1 - y for _, y in train)}; val {len(val)}; eval {len(ids)}; "
    f"excluded sources {len(held)}"
)
