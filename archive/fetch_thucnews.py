"""Sample a pilot set of pre-2020 human Chinese texts from THUCNews (F01 input).

THUCNews is Sina News RSS content from 2005-2011, released by THUNLP in 2016,
so every article predates 2020. We read only the first few MB of each category
file from the Hugging Face mirror via HTTP range requests.

Usage: python3 scripts/fetch_thucnews.py --per-category 6 --out data/corpus/thucnews-pilot.jsonl
"""

import argparse
import json
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path

MIRROR = "https://huggingface.co/datasets/Tongjilibo/THUCNews/resolve/main/"
# Categories dominated by tables, odds or templated market reports are skipped.
CATEGORIES = ["教育", "社会", "科技", "时政", "财经", "娱乐", "家居", "房产", "时尚", "游戏", "体育"]
DATE_EVIDENCE = "THUCNews：新浪新闻 RSS 2005–2011 年内容，THUNLP 2016 年发布（http://thuctc.thunlp.org/）"

BOILERPLATE = re.compile(r"(点击|责任编辑|免责声明|记者\s*\S{2,4}\s*报道|http|www\.|＞|>>|\|)")


def fetch_head(category, nbytes):
    url = MIRROR + urllib.parse.quote(f"{category}.jsonl")
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    # Drop the last, possibly truncated line.
    return data.decode("utf-8", errors="ignore").splitlines()[:-1], url


def clean(text):
    paras = [p.strip().replace("　", "") for p in text.split("\n")]
    return "\n".join(p for p in paras if p)


def acceptable(text, min_chars, max_chars):
    if not min_chars <= len(text) <= max_chars:
        return False
    if BOILERPLATE.search(text):
        return False
    paras = text.split("\n")
    # Need real paragraph structure, not a one-line brief or a list.
    return len(paras) >= 3 and sum(len(p) for p in paras) / len(paras) >= 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=6)
    ap.add_argument("--min-chars", type=int, default=500)
    ap.add_argument("--max-chars", type=int, default=1500)
    ap.add_argument("--head-mb", type=float, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/corpus/thucnews-pilot.jsonl")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for cat in CATEGORIES:
        lines, url = fetch_head(cat, int(args.head_mb * 2**20))
        pool = []
        for line in lines:
            rec = json.loads(line)
            text = clean(rec["content"])
            if acceptable(text, args.min_chars, args.max_chars):
                pool.append((rec, text))
        picked = rng.sample(pool, min(args.per_category, len(pool)))
        print(f"{cat}: {len(lines)} read, {len(pool)} passed filter, {len(picked)} sampled")
        for rec, text in picked:
            rows.append(
                {
                    "source_id": f"thucnews/{cat}/{rec['id']}",
                    "corpus": "THUCNews",
                    "category": cat,
                    "title": rec["title"],
                    "text": text,
                    "chars": len(text),
                    "date_evidence": DATE_EVIDENCE,
                    "license": "apache-2.0 (HF mirror Tongjilibo/THUCNews)",
                    "url": url,
                    "split": None,
                }
            )
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} texts to {out}")


if __name__ == "__main__":
    main()
