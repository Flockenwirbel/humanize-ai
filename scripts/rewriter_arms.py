"""Contrast arms (2026-12-15 user): original draft -> {Opus, GPT, Gemini} rewrite -> Sol judge, each rewriter with two prompts:
"taste" (the inferred taste doc + rewrite instruction) and "plain" (only "humanize it"). One rewrite per eval30 draft.

  prompts OUTDIR             write OUTDIR/{taste,plain}/NN.txt (the exact prompt every rewriter gets, as one user message)
  run gpt|gemini OUTDIR      call the API on every prompt file -> OUTDIR/{arm}_{model}.json (writer_gen format)
  collect opus OUTDIR        gather Opus subagent answers OUTDIR/opus_{arm}/NN.txt -> OUTDIR/{arm}_opus.json
GPT = gpt-6.2-sol (relay .env OPENAI_*, medium effort); Gemini = scripts/agy_rewrite.py api_rewrite (gemini-4-hydrogen, medium).
"""

import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
for _l in open(ROOT / ".env", encoding="utf-8"):  # same reader as sol_call._env (the box has no workbench/)
    if "=" in _l and not _l.lstrip().startswith("#"):
        _k, _v = _l.split("=", 1)
        os.environ.setdefault(_k.strip(), _v.split(" #")[0].strip().strip('"'))
EV = json.load(open(ROOT / "data/gate/sf/eval30.json", encoding="utf-8"))
TASTE = (ROOT / "data/arms/inferred_taste_v4.md").read_text(encoding="utf-8")
PROMPTS = {
    "taste": TASTE
    + "\n\n---\n\n上面是一位读者判断文章像不像人写的依据。请按这些依据改写下面这篇文章：去掉其中的模板腔和硬伤，"
    "保留依据里说要放过的写法和作者的感情、想法，不新增事实，篇幅与原文相近。直接输出改写后的全文，不要附说明。\n\n{t}",
    "plain": "请把这篇文章改得像人写的。\n\n{t}",
}


def gpt(prompt):
    body = json.dumps({"model": os.environ.get("GPT_MODEL", "gpt-6.2-sol"), "reasoning_effort": "medium",
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    for _ in range(4):
        try:
            req = urllib.request.Request(os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions", data=body,
                                         headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                                                  "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001
            print("gpt error", repr(e)[:200], flush=True)
    return None


def gemini(prompt):
    from agy_rewrite import api_rewrite

    return api_rewrite(prompt)[0]


def rec(arm, model, i, text):
    r = EV[i]
    return {"arm": f"{arm}_{model}", "sample": 0, "source_id": r["source_id"], "register": r["register"], "text": text,
            "finish": "stop"}


cmd, *a = sys.argv[1:]
if cmd == "prompts":
    for arm, p in PROMPTS.items():
        (Path(a[0]) / arm).mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(EV):
            (Path(a[0]) / arm / f"{i:02d}.txt").write_text(p.replace("{t}", r["text"]), encoding="utf-8")
elif cmd == "run":
    model, out = a
    fn = {"gpt": gpt, "gemini": gemini}[model]
    for arm in PROMPTS:
        ps = [(Path(out) / arm / f"{i:02d}.txt").read_text(encoding="utf-8") for i in range(len(EV))]
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(fn, ps))
        json.dump([rec(arm, model, i, t) for i, t in enumerate(res) if t], open(Path(out) / f"{arm}_{model}.json", "w",
                  encoding="utf-8"), ensure_ascii=False)
        print(model, arm, "returned", sum(bool(t) for t in res), "of", len(res), flush=True)
elif cmd == "collect":
    model, out = a
    for arm in PROMPTS:
        got = [(i, (Path(out) / f"{model}_{arm}" / f"{i:02d}.txt")) for i in range(len(EV))]
        res = [rec(arm, model, i, f.read_text(encoding="utf-8").strip()) for i, f in got if f.exists()]
        json.dump(res, open(Path(out) / f"{arm}_{model}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(model, arm, "collected", len(res), "of", len(EV))
