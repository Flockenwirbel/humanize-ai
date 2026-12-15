"""Human-vs-AI classifier on data/clf (human texts vs DeepSeek counterparts), tested on the user's verdicts.

Train: data/clf/human_<reg>*.jsonl (label 1) vs data/clf/ai_<reg>.jsonl (label 0) for REGS, plus the workbench's own
DeepSeek drafts (label 0). Excluded from training: workbench split 'heldout' and every source tied to a user-judged
or compared text.
Features: char 1-3gram tf-idf (FEAT=char), pipeline.style_metrics (FEAT=style), or both.
Test: in-domain held-out AUC (random 10% of training sources), user T/F AUC (all, AI-only),
      implicit pairs (draft vs revision both T/F-judged), explicit comparisons (tab 六).
usage: REGS=essay,zhihu FEAT=char C=1 uv run --with scikit-learn --with numpy --with scipy python scripts/clf_train.py
"""

import json
import os
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from pipeline import style_metrics  # noqa: E402

FEAT = os.environ.get("FEAT", "char")
C = float(os.environ.get("C", "1.0"))
REGS = os.environ.get("REGS", "essay").split(",")
NGRAM = int(os.environ.get("NGRAM", "3"))
c = sqlite3.connect(ROOT / "data/workbench.db")

src_of_rev = """SELECT t.source_id FROM revisions r JOIN feedback f ON f.id = r.feedback_id JOIN drafts d ON d.id = f.draft_id
                JOIN tasks t ON t.id = d.task_id WHERE r.id = ?"""
judged = [(rid, lab) for rid, lab in c.execute("SELECT revision_id, label FROM judgements")]
cmp_ids = [r[0] for r in c.execute("SELECT a_id FROM comparisons UNION SELECT b_id FROM comparisons")]
cmp_ids = [rid for rid in cmp_ids if c.execute(src_of_rev, (rid,)).fetchone()]
held = {c.execute(src_of_rev, (rid,)).fetchone()[0] for rid in [r for r, _ in judged] + cmp_ids}
held |= {s for (s,) in c.execute("SELECT source_id FROM sources WHERE split = 'heldout'")}


def norm(t):  # same as clf_export.norm: no heading lines / markdown emphasis, one newline between paragraphs
    lines = [l.strip().replace("**", "") for l in t.strip().splitlines()]
    return "\n".join(l for l in lines if l and not l.startswith("#"))


def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


rows = []  # (source_id, text, label)
for reg in REGS:
    for p in sorted((ROOT / "data/clf").glob(f"human_{reg}*.jsonl")):
        rows += [(r["source_id"], r["text"], 1) for r in load(p)]
    for p in sorted((ROOT / "data/clf").glob(f"ai_{reg}*.jsonl")):  # ai_<reg>.jsonl (DeepSeek), ai_<reg>_<model>.jsonl
        rows += [(r["source_id"], r["text"], 0) for r in load(p)]
rows += [(s, t, 0) for s, t in c.execute("SELECT t.source_id, d.text FROM drafts d JOIN tasks t ON t.id = d.task_id")]
rows = list({(s, t): (s, t, y) for s, t, y in rows}.values())  # human files may repeat (zhihu full + sample)
rows = [(s, norm(t), y) for s, t, y in rows if s not in held]
srcs = sorted({r[0] for r in rows})
random.Random(0).shuffle(srcs)
val_src = set(srcs[: len(srcs) // 10])
train = [r for r in rows if r[0] not in val_src]
val = [r for r in rows if r[0] in val_src]
print(
    f"REGS {REGS} FEAT {FEAT} C {C}: train human {sum(r[2] for r in train)}, ai {sum(1 - r[2] for r in train)}; "
    f"val {len(val)}; excluded sources {len(held)}"
)

tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, NGRAM), min_df=3, sublinear_tf=True, max_features=500000)
scaler = StandardScaler()


def feats(texts, fit=False):
    parts = []
    if FEAT in ("char", "both"):
        parts.append(tfidf.fit_transform(texts) if fit else tfidf.transform(texts))
    if FEAT in ("style", "both"):
        s = np.array([style_metrics(t) for t in texts], dtype=float)
        parts.append(csr_matrix(scaler.fit_transform(s) if fit else scaler.transform(s)))
    return hstack(parts).tocsr()


clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(
    feats([r[1] for r in train], fit=True), np.array([r[2] for r in train])
)


def score(texts):
    return clf.decision_function(feats(texts))


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(
        ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    )


vs = score([r[1] for r in val])
print(f"in-domain val AUC {auc([s for s, r in zip(vs, val) if r[2]], [s for s, r in zip(vs, val) if not r[2]]):.3f}")

txt = {rid: norm(t) for rid, t in c.execute("SELECT id, text FROM revisions")}
model = {rid: m for rid, m in c.execute("SELECT id, model FROM revisions")}
ids = list({rid for rid, _ in judged} | set(cmp_ids))
sc = dict(zip(ids, score([txt[i] for i in ids])))
pos = [sc[r] for r, l in judged if l == 1]
neg = [sc[r] for r, l in judged if l == 0]
print(f"user T/F AUC all {auc(pos, neg):.3f} (T {len(pos)}, F {len(neg)})")
pos2 = [sc[r] for r, l in judged if l == 1 and model[r] != "original"]
print(f"user T/F AUC AI-only {auc(pos2, neg):.3f} (T {len(pos2)}, F {len(neg)})")
imp = c.execute("""WITH x AS (SELECT f.draft_id d, r.model m, j.label l, r.id rid FROM judgements j JOIN revisions r ON r.id = j.revision_id
                              JOIN feedback f ON f.id = r.feedback_id)
                   SELECT a.rid, b.rid, b.l - a.l FROM x a JOIN x b ON a.d = b.d WHERE a.m = 'unrevised' AND b.m != 'unrevised'""").fetchall()
exp = [
    (a, b, ch if ch is not None else {33: -1}.get(cid))
    for cid, a, b, ch in c.execute("SELECT id, a_id, b_id, choice FROM comparisons WHERE choice IS NOT NULL OR id = 33")
]
exp = [e for e in exp if e[2] is not None and e[0] in sc and e[1] in sc]
for name, ps in (("implicit", imp), ("explicit", exp)):
    dec = [(a, b, u) for a, b, u in ps if u]
    ag = sum(np.sign(sc[b] - sc[a]) == u for a, b, u in dec)
    print(
        f"{name} pairs {len(ps)}, user-decisive {len(dec)}: agree {ag} opposite {len(dec) - ag}; "
        f"revision scored higher {sum(sc[b] > sc[a] for a, b, _ in ps)}/{len(ps)}"
    )
