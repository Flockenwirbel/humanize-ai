"""Character n-gram overlap between a draft and its human source."""

import difflib
import re


def _norm(text):
    return re.sub(r"\s+", "", text)


def overlap(draft, source, n=8, flag_chars=20):
    d, s = _norm(draft), _norm(source)
    grams = [d[i : i + n] for i in range(len(d) - n + 1)]
    source_grams = {s[i : i + n] for i in range(len(s) - n + 1)}
    shared = sum(g in source_grams for g in grams)
    m = difflib.SequenceMatcher(None, d, s, autojunk=False).find_longest_match(0, len(d), 0, len(s))
    longest = d[m.a : m.a + m.size]
    return {
        "n": n,
        "ngram_share": round(shared / len(grams), 4) if grams else 0.0,
        "longest_chars": m.size,
        "longest": longest,
        "flagged": m.size >= flag_chars,
    }
