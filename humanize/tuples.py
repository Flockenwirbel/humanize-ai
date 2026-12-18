"""The project's fixed data: human text -> task -> DeepSeek draft tuples, and the eval30 drafts. Loaded once, on first use."""

import json
from functools import cache

from .config import DATA


@cache
def tuples():
    """{source_id: tuple row} from data/tuples.jsonl."""
    return {json.loads(l)["source_id"]: json.loads(l) for l in open(DATA / "tuples.jsonl", encoding="utf-8")}


@cache
def eval30():
    """{source_id: draft text} of the 30 eval drafts."""
    return {x["source_id"]: x["text"] for x in json.load(open(DATA / "gate/sf/eval30.json", encoding="utf-8"))}


def draft(source_id):
    return tuples()[source_id]["draft"]
