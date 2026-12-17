"""Out-of-genre test (2026-12-16, user: "Can you test it on other genres?"). Human texts from Hugging Face (Fedor not available):
news = THUCNews (Tongjilibo/THUCNews, one article per category), fiction = an excerpt from each of 5 modern novels
(qhchina/100_top_chinese_novels). Each gets a task and a draft exactly as data/tuples.jsonl was built: workbench prompts TASK
(points mode) and DRAFT, CONSTRUCTION and GENERATOR roles = DeepSeek (.env), then the normalize_tuples layout.

usage: uv run python scripts/genre_probe.py fetch OUT.json      (human texts only, no model calls)
       uv run python scripts/genre_probe.py draft OUT.json      (adds task + draft; 2 DeepSeek calls per text, resumable)
"""

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from normalize_tuples import drop_title, norm  # noqa: E402

NEWS = ["星座", "彩票", "时尚", "房产", "游戏"]
NOVELS = ["11_寒夜", "3_骆驼祥子", "2_边城", "20_棋王", "24_半生缘"]
NAMES = {"news": "新闻", "fiction": "小说"}
LO, HI = 800, 1500


def fetch(out):
    from huggingface_hub import hf_hub_download

    rows = []
    for c in NEWS:
        p = hf_hub_download("Tongjilibo/THUCNews", f"{c}.jsonl", repo_type="dataset")
        for i, l in enumerate(open(p, encoding="utf-8")):
            x = json.loads(l)
            t = norm(x.get("text") or x.get("content") or "")
            if LO <= len(t) <= HI:
                rows.append({"source_id": f"thucnews/{c}/{i}", "register": "news", "title": x.get("title", ""), "text": t})
                break
    for b in NOVELS:
        p = hf_hub_download("qhchina/100_top_chinese_novels", f"data/{b}.txt", repo_type="dataset")
        paras = [q.strip() for q in open(p, encoding="utf-8").read().split("\n") if q.strip()]
        start, cur = int(len(paras) * 0.4), []
        for q in paras[start:]:
            cur.append(q)
            if sum(map(len, cur)) >= LO:
                break
        t = norm("\n".join(cur))
        rows.append({"source_id": f"novel/{b}/{start}", "register": "fiction", "title": b.split("_", 1)[1], "text": t[: HI + 300]})
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in rows:
        print(r["source_id"], len(r["text"]), r["text"][:40])


def draft(out):
    from workbench import llm, prompts

    llm.load_env()
    os.environ["DEEPSEEK_MODEL"] = os.environ.get("PROBE_MODEL", "deepseek-flash")  # the model data/tuples.jsonl drafts name
    rows = json.load(open(out, encoding="utf-8"))
    for r in rows:
        if r.get("draft"):
            continue
        tp = prompts.fill(prompts.TASK, register=NAMES[r["register"]], title=r["title"], chars=len(r["text"]), text=r["text"])
        ans, rec = llm.chat("CONSTRUCTION", [{"role": "user", "content": tp}])
        if ans is None:
            sys.exit(f"DeepSeek call failed: {rec.get('error', '')[:300]}")
        r["task"] = json.loads(re.search(r"\{.*\}", ans, re.S).group(0))
        dp = prompts.fill(prompts.DRAFT, task=prompts.render_task(r["task"]))
        raw, rec = llm.chat("GENERATOR", [{"role": "user", "content": dp}])
        if raw is None:
            sys.exit(f"DeepSeek call failed: {rec.get('error', '')[:300]}")
        r["draft_raw"], r["draft"] = raw, norm(drop_title(raw))
        json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(r["source_id"], "task points", len(r["task"].get("points", [])), "draft", len(r["draft"]), "human", len(r["text"]))


if __name__ == "__main__":
    {"fetch": fetch, "draft": draft}[sys.argv[1]](sys.argv[2])
