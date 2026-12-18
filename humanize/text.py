"""Put human texts and DeepSeek drafts in data/tuples.jsonl into the same layout (2026-12-11).

Zhihu human texts lost every line break in the corpus and essays lost many, while most drafts carry markdown, a title line
and paragraph breaks; a judge could tell them apart by layout alone. Both sides get the same treatment:
- drafts only: a leading title line is dropped (markdown heading, bold-only line, or a short line without final punctuation
  followed by a blank line); humans have their titles in metadata;
- both: markdown marks removed (#, **, list bullets, quote marks >), line breaks joined (dropped after punctuation, else "。"),
  whitespace next to Chinese characters or punctuation removed.
Raw texts are kept as human.text_raw / draft_raw. Known defects are flagged in "issues" (nothing dropped):
refusal (draft is a refusal), verse (human is a poem, draft prose), truncated (Zhihu human ends on a colon).
usage: python -m humanize.text data/tuples.jsonl   (rewrites the file in place; idempotent)

Also the text measures shared by gates and rewards: copy_share (4-gram overlap with the draft), loops (repeated sentences).
"""

import json
import re
import statistics
import sys

PUNCT = "。！？!?…”」）)：:；;，,、"


def drop_title(t):
    lines = t.strip().split("\n")
    first = lines[0].strip()
    blank_after = len(lines) > 1 and not lines[1].strip()
    if (
        re.match(r"^#+\s", first)
        or re.fullmatch(r"\*\*[^*]+\*\*", first)
        or (len(first) <= 40 and first[-1:] not in PUNCT and blank_after)
    ):
        return "\n".join(lines[1:]).strip()
    return t.strip()


def norm(t):
    t = re.sub(r"\*\*|^#+\s*|^>\s*|^[-*]\s+", "", t, flags=re.M)
    t = re.sub(rf"([{PUNCT}])\s*\n+\s*", r"\1", t)
    t = re.sub(r"\s*\n+\s*", "。", t)
    return re.sub(r"(?<=[一-鿿，。！？；：“”、（）])\s+|\s+(?=[一-鿿，。！？；：“”、（）])", "", t).strip()


def copy_share(t, src, n=4):
    """Share of the text's n-grams that occur in src (the draft)."""
    a, b = {t[k : k + n] for k in range(len(t) - n + 1)}, {src[k : k + n] for k in range(len(src) - n + 1)}
    return len(a & b) / max(1, len(a))


def loops(x):
    """Number of repeated sentences (longer than 8 characters)."""
    s = [t for t in re.split(r"[。！？]", x) if len(t) > 8]
    return len(s) - len(set(s))


def main(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    for r in rows:
        fix(r)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "rows;", {k: sum(k in r["issues"] for r in rows) for k in ("refusal", "verse", "truncated")})


def fix(r):
    h, d = r["human"], r
    h.setdefault("text_raw", h["text"])
    d.setdefault("draft_raw", d["draft"])
    h["text"] = norm(h["text_raw"])
    d["draft"] = norm(drop_title(d["draft_raw"]))
    issues = []
    if len(d["draft_raw"]) < 200 and "无法回答" in d["draft_raw"]:
        issues.append("refusal")
    raw_lines = [l for l in h["text_raw"].split("\n") if l.strip()]
    if r["register"] == "essay" and len(raw_lines) >= 15 and statistics.median(len(l) for l in raw_lines) < 20:
        issues.append("verse")
    if r["register"] == "zhihu" and re.search(r"[：:]\s*$", h["text_raw"].strip()):
        issues.append("truncated")
    r["issues"] = issues


if __name__ == "__main__":
    main(sys.argv[1])
