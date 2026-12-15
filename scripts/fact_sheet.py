"""Fact sheets for the student (user 2026-12-11: student writes from a style-free sheet, not from the draft's prose; DeepSeek extracts).
The same extractor runs on human originals (training: sheet -> human text) and on DeepSeek drafts (inference: sheet -> rewrite).
Sheets are complete (every concrete item, so the human target adds nothing the input lacks), neutral (no source wording or
rhetoric) and grouped by type; items are shuffled within each group (seeded) so text order does not leak structure.
usage: uv run python scripts/fact_sheet.py SIDE [N]   SIDE = human | draft; N = number of clean tuples (pilot), default all
   -> data/sheets/{SIDE}.jsonl  {source_id, sheet:{group:[items]}, prompt_tokens, completion_tokens}   (resumable)
Stops at the first HTTP error (no retry loops; 403 = balance gone).
"""

import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import llm  # noqa: E402

llm.load_env()
p = llm.provider("GENERATOR")
assert (p["name"], p["model"]) == ("DEEPSEEK", "deepseek-flash"), p[
    "name"
]  # guard against the 2026-12-10 provider mix-up

GROUPS = ["人物、背景与事件", "具体细节", "观点与判断", "他人的话"]
PROMPT = (
    "下面是一篇中文{reg}。请把它包含的全部信息整理成一份事实清单，供另一位作者据此重写全文。要求：\n"
    "1. 完整：文中出现的每一个具体信息都要列出——人物、地点、时间、数字、名称、物件、发生的事和经历、具体的细节和观察、"
    "作者的观点、判断和理由。数字、名称、时间写进相应的条目里，不单独列。不要列入文中没有的东西。\n"
    "2. 不重复：每条信息只在一个类别里出现一次，同一件事不要拆成几条，也不要换个说法再列一遍。\n"
    "3. 中性：每条用平实、简短的陈述句直接陈述内容（不要以“作者称”开头，观点类写成“认为……”即可），"
    "不要沿用原文的修辞、比喻、句式和语气；比喻、夸张和抒情只记下它表达的实际意思。\n"
    "4. “他人的话”只放文中其他人物说过的话（谁说的、说了什么，转述大意）；作者自己的话不算引语，按内容归入其他类别。\n"
    "5. 按类别分组，不按原文顺序，没有的类别给空列表。只输出JSON：\n"
    "{{" + ", ".join(f'"{g}": [...]' for g in GROUPS) + "}}\n\n【文本】\n{text}"
)
REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答"}

side = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else None
T = [json.loads(l) for l in open(ROOT / "data/tuples.jsonl", encoding="utf-8")]
T = [t for t in T if not t["issues"]]
if n:
    T = random.Random(5).sample(T, n)
out = ROOT / f"data/sheets/{side}.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(l)["source_id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
stop = threading.Event()
lock = threading.Lock()


def one(t):
    if stop.is_set() or t["source_id"] in done:
        return
    text = t["human"]["text"] if side == "human" else t["draft"]
    ans, rec = llm.chat(
        "GENERATOR", [{"role": "user", "content": PROMPT.format(reg=REG[t["register"]], text=text)}], temperature=0
    )
    if ans is None:
        stop.set()
        print("STOP", t["source_id"], str(rec.get("error"))[:300], flush=True)
        return
    try:
        j = json.loads(re.search(r"\{.*\}", ans, re.S).group(0))
    except Exception:  # noqa: BLE001
        print("badjson", t["source_id"], flush=True)
        return
    rng = random.Random(t["source_id"])
    sheet = {}
    for g in GROUPS:
        items = [str(x) for x in j.get(g, []) if str(x).strip()]
        rng.shuffle(items)
        sheet[g] = items
    with lock, open(out, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "source_id": t["source_id"],
                    "register": t["register"],
                    "sheet": sheet,
                    "prompt_tokens": rec.get("prompt_tokens"),
                    "completion_tokens": rec.get("completion_tokens"),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    print(
        t["source_id"],
        sum(map(len, sheet.values())),
        "items",
        rec.get("prompt_tokens"),
        rec.get("completion_tokens"),
        flush=True,
    )


with ThreadPoolExecutor(int(os.environ.get("WORKERS", 5))) as ex:
    list(ex.map(one, T))
