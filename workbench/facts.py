"""Check that concrete facts in a search-grounded draft are listed with sources the search returned."""

import re
from urllib.parse import unquote, urlsplit

MARK = "【事实来源】"

# Arabic-numeral quantities and dates, and book/article titles. Chinese numerals are not caught.
MENTION = re.compile(r"\d[\d,，.]*\s*(?:年|月|日|号|时|点|%|％|万|亿|千|百|余|多)?|《[^》]+》")


def _norm(text):
    return re.sub(r"[\s,，]", "", text)


def _url_key(url):
    """Host and path only: models often drop query strings or re-encode when copying a link."""
    u = urlsplit(url.strip())
    return (u.netloc.lower().removeprefix("www."), unquote(u.path).rstrip("/"))


def split_sources(content):
    """Return (article, listed facts, whether the sources section was present)."""
    article, sep, tail = content.partition(MARK)
    facts = []
    for line in tail.splitlines():
        line = re.sub(r"^\s*(?:[-•*]|\d+[.、)）])\s*", "", line).strip()
        if not line or line == "无":
            continue
        fact, bar, url = line.replace("|", "｜").rpartition("｜")
        facts.append({"fact": fact.strip(), "url": url.strip()} if bar else {"fact": line, "url": ""})
    return article.strip(), facts, bool(sep)


def check(article, facts, has_section, results):
    listed = _norm("".join(f["fact"] for f in facts))
    searched = {_url_key(r["url"]) for r in results}
    title, _, body = article.strip().partition("\n")  # the draft's own title may be written as 《…》
    body = re.sub(r"(?m)^\s*\d+[.、)）]\s*", "", body if body else title)  # list numbering is not a fact
    mentions = sorted({m.group(0).strip() for m in MENTION.finditer(body)})
    unsupported = [m for m in mentions if _norm(m) not in listed]
    unknown_urls = [f["url"] for f in facts if _url_key(f["url"]) not in searched]
    return {
        "section": has_section,
        "facts": facts,
        "searched": len(results),
        "mentions": mentions,
        "unsupported": unsupported,
        "unknown_urls": unknown_urls,
        "flagged": bool(unsupported or unknown_urls or not has_section),
    }
