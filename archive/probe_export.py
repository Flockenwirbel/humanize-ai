"""Export matched human / DeepSeek texts (essay, zhihu) plus Haiku essays for the activation probe (scripts/probe.py).

Normalization removes everything layout-related so the probe cannot use it: markdown (#, **, list markers, quotes),
blank lines and all line breaks (Zhihu human answers have none), and whitespace next to CJK characters.
Split by source: TEST_FRAC of sources per register go to test; workbench 'heldout' sources are left out entirely.
Only sources with both a human and a DeepSeek text are used, so train/test are matched pairs.
Human Zhihu answers that are not essay-like (emoji, mostly unpunctuated lines, runs of short captions) are dropped
with their DeepSeek twin. Lost line breaks become full stops on both sides, so no text turns into a run-on.
usage: uv run python scripts/probe_export.py   -> data/probe/export2.json   (run1 used export.json: no filter, lines joined bare)
"""

import json
import random
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_FRAC = 0.2
FILES = {
    ("essay", "human"): "human_essay",
    ("essay", "deepseek"): "ai_essay",
    ("essay", "haiku"): "ai_essay_haiku",
    ("zhihu", "human"): "human_zhihu_s3000",
    ("zhihu", "deepseek"): "ai_zhihu",
}


END = r"[。！？!?…”」』）)：:；;，,、~～]$"
EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿️]")


def segments(t):
    """lines; Zhihu human answers lost their line breaks to spaces, so whitespace between CJK characters is a break too"""
    segs = []
    for l in t.strip().splitlines():
        segs += re.split(r"(?<=[^\x00-\x7f])\s+(?=[^\x00-\x7f])", l.strip())
    return [s.strip() for s in segs if s.strip()]


def norm(t):
    out = []
    for l in segments(t):
        if l.startswith("#"):
            continue
        l = re.sub(r"^(?:[-*+>]|\d+[.、)])\s+", "", l).replace("**", "").replace("__", "")
        if len(l) <= 40 and not re.search(END, l):  # titles and subheadings, both sides
            continue
        if not re.search(END, l):  # a line break that ended a sentence: keep it as a full stop instead of a run-on
            l += "。"
        out.append(l)
    s = "".join(out)
    s = re.sub(r"(?<=[^\x00-\x7f])\s+|\s+(?=[^\x00-\x7f])", "", s)
    return re.sub(r"\s+", " ", s).strip()


def essay_like(t):
    """human Zhihu answers kept for the comparison: no emoji; mostly punctuated lines; not a run of short captions"""
    segs = segments(t)
    if not segs or EMOJI.search(t):
        return False
    bare = sum(not re.search(END, s) for s in segs) / len(segs)
    med = sorted(len(s) for s in segs)[len(segs) // 2]
    return bare <= 0.3 and med >= 15


held = {
    s
    for (s,) in sqlite3.connect(ROOT / "data/workbench.db").execute(
        "SELECT source_id FROM sources WHERE split = 'heldout'"
    )
}
texts, dropped = {}, 0
for (reg, gen), f in FILES.items():
    for l in (ROOT / f"data/clf/{f}.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if reg == "zhihu" and gen == "human" and not essay_like(r["text"]):
                dropped += 1
                continue
            t = norm(r["text"])
            if r["source_id"] not in held and len(t) >= 200:
                texts[(reg, gen, r["source_id"])] = t
print(f"human zhihu answers dropped as not essay-like: {dropped}")
rows = []
rng = random.Random(0)
for reg in ("essay", "zhihu"):
    srcs = sorted(s for (r, g, s) in texts if r == reg and g == "human" and (reg, "deepseek", s) in texts)
    rng.shuffle(srcs)
    test = set(srcs[: int(len(srcs) * TEST_FRAC)])
    for s in srcs:
        for gen in ("human", "deepseek"):
            rows.append(
                {
                    "source_id": s,
                    "register": reg,
                    "gen": gen,
                    "split": "test" if s in test else "train",
                    "text": texts[(reg, gen, s)],
                }
            )
    if reg == "essay":  # Haiku: never trained on, only scored
        rows += [
            {"source_id": s, "register": reg, "gen": "haiku", "split": "extra", "text": t}
            for (r, g, s), t in texts.items()
            if r == reg and g == "haiku"
        ]
for i, r in enumerate(rows):
    r["id"] = i
out = ROOT / "data/probe/export2.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
from collections import Counter

print(out, Counter((r["register"], r["gen"], r["split"]) for r in rows))
