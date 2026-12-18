"""JSON / JSONL helpers shared by every step."""

import json
import os


def read_jsonl(path):
    """All records of a JSONL file; [] when the file does not exist."""
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def first_value(path, key):
    """{id: rec[key]} keeping the first record of each id."""
    d = {}
    for x in read_jsonl(path):
        d.setdefault(x["id"], x[key])
    return d


def done_ids(path, key=lambda r: r["id"]):
    """Keys already present in an output JSONL (for resumable runs)."""
    return {key(json.loads(l)) for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()


def append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_jsonl(path, recs):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_json(path):
    return json.load(open(path, encoding="utf-8"))


def dump_json(obj, path):
    json.dump(obj, open(path, "w", encoding="utf-8"), ensure_ascii=False)
