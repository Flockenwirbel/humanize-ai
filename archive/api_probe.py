"""API fault probe (2026-12-15): the same single-text Sol prompt repeated, logging per call the returned model name, reasoning tokens
and score. usage: python3 scripts/api_probe.py items.json out.jsonl REPEATS   (items: [{id, register, text}]; env WORKERS)"""

import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codex_absolute as ca  # noqa: E402  (PROMPT, REG, REFERENCE; its main runs only under __main__)
import sol_call  # noqa: E402

items, out, rep = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2], int(sys.argv[3])


def one(job):
    p, k = job
    e = sol_call._env()
    body = json.dumps(
        {
            "model": sol_call.MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": ca.PROMPT.format(reg=ca.REG[p["register"]], ref=ca.REFERENCE, text=p["text"]),
                }
            ],
            "reasoning_effort": os.environ.get("SOL_EFFORT", "medium"),
        }
    ).encode()
    req = urllib.request.Request(
        e["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
        data=body,
        headers={"Authorization": "Bearer " + e["OPENAI_API_KEY"], "Content-Type": "application/json"},
    )
    try:
        d = json.load(urllib.request.urlopen(req, timeout=600))
    except Exception as x:  # noqa: BLE001
        return {"id": p["id"], "k": k, "err": repr(x)[-150:]}
    ans = d["choices"][0]["message"]["content"] or ""
    m = re.findall(r"评分[:：]\s*(\d+)", ans)
    u = d.get("usage", {})
    return {
        "id": p["id"],
        "k": k,
        "model": d.get("model"),
        "score": int(m[-1]) if m else None,
        "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "completion": u.get("completion_tokens"),
        "fp": d.get("system_fingerprint"),
        "len_answer": len(ans),
    }


with ThreadPoolExecutor(int(os.environ.get("WORKERS", 10))) as ex, open(out, "w") as f:
    for r in ex.map(one, [(p, k) for p in items for k in range(rep)]):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
