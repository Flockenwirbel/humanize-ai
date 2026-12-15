"""Targeted-edit probe (2026-12-15, user: "find why the student is so fucked and attack that"). Findings §29: the student's rewording
of the draft body buys no human-likeness (within-draft corr +0.05) and costs errors/meaning; human-likeness comes from not stating the
point the AI way (closing / claim lines), which the student does by dropping the point. Probe: Gemini edits ONLY the AI-tell lines,
keeping the point, and leaves the rest verbatim. usage: python3 scripts/edit_probe.py ids.json out.jsonl   (env WORKERS 5)"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agy_rewrite as agy  # noqa: E402
from codex_absolute import REFERENCE  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = {json.loads(l)["source_id"]: json.loads(l) for l in open(os.path.join(ROOT, "data/tuples.jsonl"), encoding="utf-8")}
REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答"}
PROMPT = (
    "下面是一篇AI写的中文{reg}稿子。请只做有针对性的修改，让它读起来像一位真人作者自己写的、没有经过AI润色。\n\n"
    "关于真人文本和AI文本的区别，参考：\n{ref}\n\n"
    "规则：\n"
    "1. 只改带AI痕迹的句子：模板式开场、用金句或警句收束、首尾呼应和反复点题、工整的对照和排比、场景结尾补的抒情句、把读者自己能感到的东西说破的句子。"
    "其余句子原样保留，一字不改。\n"
    "2. 改这些句子时，作者想表达的意思、立场和情感必须保留：不要删掉，而是换成真人会怎么说——用具体的细节、作者自己的反应，或更朴素直接的说法表达出来。\n"
    "3. 不要增加稿子里没有的事实。全文长度不少于原稿的0.9倍。\n"
    "4. 只输出改好的全文，不要任何说明。\n\n稿子：\n{text}"
)

ids, out = json.load(open(sys.argv[1])), sys.argv[2]
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()


def one(i):
    if i in done:
        return
    t = T[i]
    ans, rid, usage = agy.api_rewrite(PROMPT.format(reg=REG[t["register"]], ref=REFERENCE, text=t["draft"]))
    if ans is None:
        print("fail", i, rid, flush=True)
        return
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": i, "register": t["register"], "text": ans}, ensure_ascii=False) + "\n")
    print("ok", i, len(ans) / len(t["draft"]), flush=True)


with ThreadPoolExecutor(int(os.environ.get("WORKERS", 5))) as ex:
    list(ex.map(one, ids))
