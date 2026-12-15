# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow"]
# ///
"""Sample pilot candidates of pre-2020 human Chinese texts (docs/plans/materials-plan.md §5.1).

Three registers, read from the local copies in /Volumes/Fedor/datasets:
  news   THUCNews (Sina News 2005-2011)
  zhihu  Zhihu-KOL answers with answer_creation_time before 2020
  essay  People's Daily 2010-2019, 副刊 essays picked by a heuristic

Step 1 samples ~35 candidates per register in a fixed random order and writes
  data/corpus/pilot-candidates.jsonl   one record per text
  data/corpus/pilot-candidates.md      the same texts for reading by hand
Step 2 (--finalize) reads data/corpus/pilot-rejected.txt (one source_id per line,
"# reason" allowed) and keeps the first 20 non-rejected per register in sample order:
  data/corpus/pilot.jsonl

Usage:
  uv run scripts/fetch_corpus.py
  uv run scripts/fetch_corpus.py --finalize
"""

import argparse
import glob
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path("/Volumes/Fedor/datasets")
OUT_DIR = Path("data/corpus")
MIN_CHARS, MAX_CHARS = 800, 2000

# --- news: THUCNews --------------------------------------------------------

# Lottery, stocks and horoscopes are tables, odds or templated reports.
NEWS_CATEGORIES = ["教育", "社会", "科技", "时政", "财经", "娱乐", "家居", "房产", "时尚", "游戏", "体育"]
NEWS_META = {
    "dataset": "THUCNews (HF mirror Tongjilibo/THUCNews)",
    "origin": "Sina News RSS, collected and released by THUNLP (THUCTC, 2016), http://thuctc.thunlp.org/",
    "license": "THUCTC terms: free for research, commercial use by request to THUNLP; mirror's Apache-2.0 label is not authoritative",
    "date_basis": "corpus-level: Sina News 2005-2011, no per-article date",
}
NEWS_BOILERPLATE = re.compile(r"(点击|责任编辑|免责声明|http|www\.|＞|>>|\|)")
NEWS_TITLE_TAG = re.compile(r"\s*[(（](组?图|附图|视频|图文|多图)[)）]")
NEWS_LABEL = re.compile(r"^(作者|文|来源|导读|导语|编者按)[:：/]")
NEWS_CREDIT = re.compile(r"^[⊙◎]?(本报讯|本报记者|记者|文/|实习生|通讯员)|我要评论|^[(（].{0,20}[)）]$")
NEWS_TAIL_CREDIT = re.compile(r"\s*[(（]\s*(本报)?(记者|通讯员|实习生)[^)）]{0,30}[)）]$")


def is_complete(para):
    return para.endswith(("。", "！", "？", "”", "…", "）")) and len(para) >= 30


def clean_news(text):
    paras = [p.strip().replace("　", "") for p in text.split("\n")]
    paras = [p for p in paras if p]
    # Leading subtitles, bylines and labels; trailing credits and related-article links.
    while paras and (
        NEWS_LABEL.match(paras[0])
        and len(paras[0]) < 40
        or NEWS_CREDIT.search(paras[0])
        and len(paras[0]) < 40
        or not is_complete(paras[0])
        and len(paras[0]) < 40
    ):
        paras.pop(0)
    if paras:
        paras[0] = NEWS_LABEL.sub("", paras[0])
    while paras and (NEWS_CREDIT.search(paras[-1]) and len(paras[-1]) < 40 or not is_complete(paras[-1])):
        paras.pop()
    if paras:
        paras[-1] = NEWS_TAIL_CREDIT.sub("", paras[-1])
    return "\n".join(paras)


def news_ok(text):
    if not MIN_CHARS <= len(text) <= MAX_CHARS or NEWS_BOILERPLATE.search(text):
        return False
    paras = text.split("\n")
    # Need real paragraph structure, not a one-line brief or a list.
    return len(paras) >= 3 and len(text) / len(paras) >= 40


def load_news():
    pools = {}
    for cat in NEWS_CATEGORIES:
        pool, seen = [], set()
        with open(ROOT / "THUCNews" / f"{cat}.jsonl", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                text = clean_news(rec["content"])
                if not news_ok(text):
                    continue
                digest = hashlib.sha1(text.encode()).hexdigest()
                if digest in seen:  # the mirror repeats ~11k bodies
                    continue
                seen.add(digest)
                pool.append(
                    {
                        "source_id": f"thucnews/{cat}/{rec['id']}",
                        "register": "news",
                        "category": cat,
                        "title": NEWS_TITLE_TAG.sub("", rec["title"]),
                        "text": text,
                        "date": None,
                        **NEWS_META,
                    }
                )
        pools[cat] = pool
        print(f"news {cat}: {len(pool)} pass filter")
    return pools


# --- zhihu: Zhihu-KOL ------------------------------------------------------

ZHIHU_META = {
    "dataset": "Zhihu-KOL (HF wangrui6/Zhihu-KOL)",
    "origin": "zhihu.com answers; copyright remains with the answer authors",
    "license": "no license stated on the HF card; local research use only, not redistributed",
    "date_basis": "answer_creation_time (answer may have been edited later)",
}
ZHIHU_OPENERS = re.compile(r"^\s*(谢邀|谢谢邀请|泻药|感谢邀请|利益相关|匿了|先占坑)[^。！？]{0,30}?[。！？，,：:\s]+")
ZHIHU_STRIP = [
    re.compile(r"[-—=_*~·]{3,}"),  # separators
    re.compile(r"(编辑于|发布于)\s*\d{4}-\d{2}-\d{2}.*$"),
    re.compile(
        r"[^。！？\s]*(点赞|求赞|点个赞|且赞且珍惜|码字不易|关注我|求关注|喜欢的话|赞同一下|收藏)[^。！？\s]*[。！？]?"
    ),
    re.compile(r"[\(（]?(图片来源|图源|图片来自|如图)[^）)。]*[）)]?"),
    re.compile(r"分[隔割]线"),
]
ZHIHU_LISTY = re.compile(r"(?:^|\s)(?:\d{1,2}[\.、．]|[①-⑳]|[一二三四五六七八九十]{1,2}、|[（(]\d{1,2}[)）])")


def clean_zhihu(text):
    text = ZHIHU_OPENERS.sub("", text)
    for pat in ZHIHU_STRIP:
        text = pat.sub("", text)
    # Paragraph breaks in this dump survive only as spaces; keep them as spaces.
    return re.sub(r"\s+", " ", text).strip()


def zhihu_ok(text):
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        return False
    if re.search(r"http|www\.|zhihu\.com|知乎live|专栏|公众号|微信号|二维码|留言|@", text, re.I):
        return False
    # A year from 2020 on, or an "更新" stamp, means the answer was edited after the cutoff.
    if re.search(r"202\d|20[01]\d[-./年]\d{1,2}[-./月]\d{1,2}日?\s*更新|\d{4}更新", text):
        return False
    return len(ZHIHU_LISTY.findall(text)) < 5


def load_zhihu():
    import pyarrow.parquet as pq

    pool = []
    for path in sorted(glob.glob(str(ROOT / "Zhihu-KOL" / "data" / "*.parquet"))):
        table = pq.read_table(path, columns=["INSTRUCTION", "RESPONSE", "METADATA"])
        for q, a, meta in zip(*(table[c].to_pylist() for c in table.column_names)):
            meta = json.loads(meta)
            created = meta.get("answer_creation_time") or ""
            if not created or created >= "2020":
                continue
            text = clean_zhihu(a or "")
            if not zhihu_ok(text):
                continue
            pool.append(
                {
                    "source_id": f"zhihu/{int(meta['answer_id'])}",
                    "register": "zhihu",
                    "category": None,
                    "title": q,
                    "text": text,
                    "date": created[:10],
                    "url": meta.get("url"),
                    **ZHIHU_META,
                }
            )
    print(f"zhihu: {len(pool)} pass filter")
    return pool


# --- essay: People's Daily 副刊 --------------------------------------------

ESSAY_META = {
    "dataset": "people_daily_news (HF Papersnake/people_daily_news, part of CialloCorpus)",
    "origin": "人民日报; text copyright 人民日报社",
    "license": "HF card states CC0-1.0 for the compilation; local research use only, not redistributed",
    "date_basis": "per-article publication date",
}
# No page field exists, so commentary and reporting are excluded by content.
ESSAY_POLITICAL = re.compile(
    r"习近平|习主席|总书记|党中央|中共|十八大|十九大|社会主义|新时代|要坚持|必须坚持|全面推进|新华社|记者|"
    r"代表大会|人大|政协|国务院|部署|贯彻|落实|党员|干部|改革|脱贫|据介绍|据了解|公司|企业|亿元|万元"
)
FIRST_PERSON = re.compile(r"我(?![国们党军省市县区校院部])")
# Older years open with "作者　　"; the byline is not part of the essay.
BYLINE = re.compile(r"^([^。，！？“”：\n]{1,15}?)　　(?=\S)")


def essay_ok(title, text):
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        return False
    # Column tags "（青年观）", subtitles "——" and colons mark commentary or series.
    if re.search(r"[（(【]|\n|——|：", title):
        return False
    if ESSAY_POLITICAL.search(text):
        return False
    if len(FIRST_PERSON.findall(text)) < 8:
        return False
    return len(re.findall(r"\d", text)) / len(text) <= 0.01


def clean_essay(text):
    author = None
    m = BYLINE.match(text)
    if m:
        author, text = m.group(1).strip(), text[m.end() :]
    paras = [p.strip(" 　\xa0") for p in re.split(r"\n|　　", text)]
    paras = [p for p in paras if p]
    # Trailing credits: "（作者为……）", book notes, "题书法：……", "制图：……".
    while paras and re.match(
        r"^[（(].*[)）]$|^(题字|题书法|书法|插图|人物速写|采访整理|制图|版式设计|摄影)[:：]", paras[-1]
    ):
        paras.pop()
    if paras and paras[0].startswith("编者按"):
        paras.pop(0)
    return author, "\n".join(paras)


def load_essays():
    pool = []
    for year in range(2010, 2020):
        with gzip.open(ROOT / "people_daily_news" / f"{year}.jsonl.gz", "rt", encoding="utf-8") as f:
            for lineno, line in enumerate(f):
                rec = json.loads(line)
                if not essay_ok(rec["title"], rec["text"]):
                    continue
                author, text = clean_essay(rec["text"])
                pool.append(
                    {
                        "source_id": f"peoplesdaily/{year}/{lineno}",
                        "register": "essay",
                        "category": None,
                        "title": rec["title"],
                        "author": author,
                        "text": text,
                        "date": rec["date"].replace(".", "-"),
                        **ESSAY_META,
                    }
                )
    print(f"essay: {len(pool)} pass filter")
    return pool


# --- sampling and output -----------------------------------------------------


def split_for(source_id):
    # All pilot items are held out from later training and test sets.
    return "pilot"


def finish(rec):
    rec["chars"] = len(rec["text"])
    rec["split"] = split_for(rec["source_id"])
    return rec


def sample(args):
    rng = random.Random(args.seed)
    rows = []

    news = load_news()
    order = []
    for cat in NEWS_CATEGORIES:
        rng.shuffle(news[cat])
    # Round-robin over categories so news is spread evenly.
    while len(order) < args.candidates and any(news.values()):
        for cat in NEWS_CATEGORIES:
            if news[cat] and len(order) < args.candidates:
                order.append(news[cat].pop())
    rows += order

    for pool in (load_zhihu(), load_essays()):
        rows += rng.sample(pool, min(args.candidates, len(pool)))

    rows = [finish(r) for r in rows]
    jsonl = OUT_DIR / "pilot-candidates.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with jsonl.open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            row["sample_rank"] = i
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_review(rows, OUT_DIR / "pilot-candidates.md")
    print(f"wrote {len(rows)} candidates to {jsonl}")


def write_review(rows, path):
    lines = [
        "# Pilot candidates",
        "",
        "Put the `source_id` of every text to drop in `data/corpus/pilot-rejected.txt`,",
        "one per line, optionally followed by `# reason`. Then run",
        "`uv run scripts/fetch_corpus.py --finalize`. The first 20 kept per register, in this order, form the pilot.",
        "",
    ]
    for reg in ("news", "zhihu", "essay"):
        group = [r for r in rows if r["register"] == reg]
        lines += [f"## {reg} ({len(group)})", ""]
        for i, r in enumerate(group, 1):
            info = " · ".join(str(x) for x in (r.get("category"), r.get("author"), r["date"], f"{r['chars']} 字") if x)
            lines += [f"### {reg} {i}. {r['title']}", "", f"`{r['source_id']}` · {info}", ""]
            lines += [f"> {p}" if p else ">" for p in r["text"].replace("\n", "\n\n").split("\n")]
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def finalize(args):
    rejected = set()
    reject_file = OUT_DIR / "pilot-rejected.txt"
    if reject_file.exists():
        for line in reject_file.read_text(encoding="utf-8").splitlines():
            sid = line.split("#", 1)[0].strip()
            if sid:
                rejected.add(sid)
    rows = [json.loads(l) for l in (OUT_DIR / "pilot-candidates.jsonl").open(encoding="utf-8")]
    unknown = rejected - {r["source_id"] for r in rows}
    if unknown:
        raise SystemExit(f"unknown source_ids in {reject_file}: {sorted(unknown)}")
    kept = []
    for reg in ("news", "zhihu", "essay"):
        group = [r for r in rows if r["register"] == reg and r["source_id"] not in rejected][: args.keep]
        if len(group) < args.keep:
            print(f"warning: only {len(group)} {reg} texts left; sample more candidates")
        kept += group
    out = OUT_DIR / "pilot.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rejected)} rejected; wrote {len(kept)} texts to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--candidates", type=int, default=35, help="candidates per register")
    ap.add_argument("--keep", type=int, default=20, help="pilot texts per register")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    finalize(args) if args.finalize else sample(args)


if __name__ == "__main__":
    main()
