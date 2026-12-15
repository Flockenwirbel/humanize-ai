"""Checker agreement (2026-12-10): re-run the fact_check CHECK prompt with a gateway model (Anthropic Messages format)
on outputs DeepSeek already checked, and compare verdicts (content pass: <=1 main lost, <=1 invented).
usage: GW_URL=... GW_KEY=... GW_MODEL=LongCat-2.5 uv run python scripts/checker_agree.py ARM:file.json [...]   (env N per arm, WORKERS 10)
"""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fact_check import CHECK  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
URL, KEY, MODEL = (
    os.environ["GW_URL"].rstrip("/") + "/v1/messages",
    os.environ["GW_KEY"],
    os.environ.get("GW_MODEL", "LongCat-2.5"),
)
drafts = {r["source_id"]: r for r in json.load(open(ROOT / "data/facts/drafts40.json", encoding="utf-8"))}
lists = {r["source_id"]: r for r in map(json.loads, open(ROOT / "data/facts/lists.jsonl", encoding="utf-8"))}
ds = {
    (r["arm"], r["source_id"], r["sample"]): r
    for r in map(json.loads, open(ROOT / "data/facts/checks.jsonl", encoding="utf-8"))
}
num = lambda xs: "\n".join(f"{i + 1}. {x}" for i, x in enumerate(xs))  # noqa: E731
ok = lambda c: len(c["main"]) - c["main"].count("kept") <= 1 and len(c["invented"]) <= 1  # noqa: E731


def ask(prompt, L):
    for _ in range(3):
        try:
            req = urllib.request.Request(
                URL,
                data=json.dumps(
                    {"model": MODEL, "max_tokens": 8000, "messages": [{"role": "user", "content": prompt}]}
                ).encode(),
                headers={
                    "x-api-key": KEY,
                    "authorization": f"Bearer {KEY}",
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    r = json.loads(resp.read())
            except urllib.error.HTTPError as e:
                r = {"error": e.read().decode()[:200]}
            if "error" in r:
                print("api", str(r["error"])[:150], flush=True)
                continue
            text = "".join(b.get("text", "") for b in r["content"] if b.get("type") == "text")
            j = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
            if len(j.get("main", [])) == len(L["main"]) and len(j.get("details", [])) == len(L["details"]):
                return j
        except Exception as e:  # noqa: BLE001
            print("retry", str(e)[:100], flush=True)
    return None


def one(key_row):
    (arm, r) = key_row
    L = lists[r["source_id"]]
    j = ask(
        CHECK.format(
            draft=drafts[r["source_id"]]["text"], main=num(L["main"]), details=num(L["details"]), text=r["text"]
        ),
        L,
    )
    return (arm, r, j)


jobs = []
for spec in sys.argv[1:]:
    arm, f = spec.split(":", 1)
    rows = [
        r
        for r in json.load(open(ROOT / f, encoding="utf-8"))
        if (r["sample"] == 0 and (arm, r["source_id"], 0) in ds)
        or (os.environ.get("MODE") == "score" and r["sample"] < 2)
    ]
    jobs += [(arm, r) for r in rows[: int(os.environ.get("N", 40))]]
with ThreadPoolExecutor(int(os.environ.get("WORKERS", 10))) as ex:
    res = list(ex.map(one, jobs))
agree = {}
for arm, r, j in res:
    if not j:
        continue
    d = ds.get((arm, r["source_id"], r["sample"]))
    a = agree.setdefault(arm, [0, 0, 0, 0])  # n, same verdict, deepseek pass, gateway pass
    a[0] += 1
    a[1] += bool(d) and ok(d) == ok(j)
    a[2] += bool(d) and ok(d)
    a[3] += ok(j)
    with open(ROOT / "data/facts/checks_gw.jsonl", "a", encoding="utf-8") as fo:
        fo.write(
            json.dumps(
                {
                    "checker": MODEL,
                    "arm": arm,
                    "source_id": r["source_id"],
                    "sample": r["sample"],
                    "main": j["main"],
                    "details": j["details"],
                    "invented": j.get("invented", []),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
for arm, (n, same, dp, gp) in agree.items():
    print(
        f"{arm:6} n {n}  verdict agreement {100 * same / n:.0f}%  DeepSeek pass {100 * dp / n:.0f}%  {MODEL} pass {100 * gp / n:.0f}%"
    )
print("failed calls", sum(j is None for _, _, j in res))
