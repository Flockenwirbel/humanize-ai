"""Teacher pilot (2026-12-10): a lab-gateway model (Anthropic Messages format) rewrites DeepSeek drafts the way a real
author of the register would write them, keeping every fact. Output in writer-arm format.
usage: GW_URL=... GW_KEY=... GW_MODEL=LongCat-2.5 uv run python scripts/gw_rewrite.py drafts.json out.json ARM   (env N 10, WORKERS 5)
"""

import json
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fact_check import REG  # noqa: E402

URL, KEY, MODEL = (
    os.environ["GW_URL"].rstrip("/") + "/v1/messages",
    os.environ["GW_KEY"],
    os.environ.get("GW_MODEL", "LongCat-2.5"),
)
PROMPT = (
    "下面是一篇AI写的{reg}。请把它改写成一位真实的{who}会写出来的样子：用他自己平常的说话方式，句子长短随意，"
    "可以有口语、停顿、不完美的衔接；不要AI常见的套路——解释性的转述（“这话听着……”“说白了”）、“不是……而是……”式对举、"
    "段尾的格言式总结、成对的排比对仗、过分工整的结构。\n"
    "内容上：原文的每一个事实、人物、地点、数字、事件、具体细节和作者的观点都必须保留，不得删减，也不得添加原文没有的事实或细节。"
    "篇幅与原文相近。直接输出改写后的全文。\n\n{text}"
)
WHO = {"essay": "报纸副刊的散文作者", "zhihu": "知乎答主"}


def call(prompt):
    req = urllib.request.Request(
        URL,
        data=json.dumps(
            {"model": MODEL, "max_tokens": 12000, "messages": [{"role": "user", "content": prompt}]}
        ).encode(),
        headers={
            "x-api-key": KEY,
            "authorization": f"Bearer {KEY}",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                r = json.loads(resp.read())
            text = "".join(b.get("text", "") for b in r["content"] if b.get("type") == "text").strip()
            if text:
                return text
        except urllib.error.HTTPError as e:
            print("api", e.code, e.read().decode()[:150], flush=True)
        except Exception as e:  # noqa: BLE001
            print("retry", str(e)[:100], flush=True)
    return None


rows = json.load(open(sys.argv[1], encoding="utf-8"))
n = int(os.environ.get("N", 10))
rows = [r for rg in ("essay", "zhihu") for r in rows if r["register"] == rg][:0] or [
    r for r in rows if r["register"] == "essay"
][: n // 2] + [r for r in rows if r["register"] == "zhihu"][: n - n // 2]
arm = sys.argv[3]


def one(r):
    t = call(PROMPT.format(reg=REG[r["register"]], who=WHO[r["register"]], text=r["text"]))
    return t and {
        "arm": arm,
        "sample": 0,
        "source_id": r["source_id"],
        "register": r["register"],
        "text": t,
        "finish": "stop",
    }


with ThreadPoolExecutor(int(os.environ.get("WORKERS", 5))) as ex:
    res = [x for x in ex.map(one, rows) if x]
json.dump(res, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print("done", len(res), "of", len(rows))
