"""Codex (gpt-6.2-sol by default) meaning check: does the rewrite change any meaning of the original, sentence by sentence?
usage: uv run python scripts/codex_meaning.py pairs.json out.jsonl   (pairs: [{id, register, orig, new, points?}]; env WORKERS 4, CODEX_MODEL,
MODE=task: rule (b) check against the task's fact points)
Resumable: ids already in out.jsonl are skipped.
"""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sol_call  # noqa: E402

PROMPT = (
    "下面是一篇中文{reg}的原文和它的改写稿。请逐句对照，找出改写稿在意思上与原文不同的地方："
    "事实、数字、人物、事件、因果或逻辑关系、作者的判断和立场、说法的范围（个人/普遍）、肯定/否定、程度，有任何改变都算；"
    "新增了原文没有的内容也算。只是换了说法、语序、合并或拆分句子、删掉不含信息的解释或重复，不算改变。不要用任何工具，只读文本。\n"
    "先逐条列出改变（引用原文和改写稿的对应词句），没有就写“无”。最后一行只写：结论：一致 或 结论：有改变\n\n"
    "【原文】\n{orig}\n\n【改写稿】\n{new}"
)
REG = {"essay": "报纸副刊散文", "zhihu": "知乎回答"}
if (
    os.environ.get("MODE") == "task"
):  # rule (b), user 2026-12-11: task facts/claims are the reference; draft-only atmosphere may go
    PROMPT = (
        "下面是一个中文{reg}写作任务的要点清单、AI按任务写成的稿子，以及这篇稿子的改写稿。改写规则：要点清单里的每一条事实和观点都必须保留，"
        "不得改错（包括人物、数字、事件、因果、作者的判断和立场）；稿子里要点之外、为渲染气氛添加的场景、道具、比喻等可以删掉或压缩；"
        "不得新增要点和稿子里都没有的事实、人物、数字、引语或事件（新增的议论、感受不算；作者以第一人称加入的反应、插话、犹豫、改口、"
        "回想和自己的所见所闻也不算，例如“我有时看见年轻人在图书驿站里看书”“这些事很少听他自己提过”）。不要用任何工具，只读文本。\n"
        "先逐条列出：丢失或改错的要点（引用要点和改写稿的词句）、新增的事实（引用改写稿），没有就写“无”。"
        "只算实质的丢失或改错：要点的事实或观点没了、被说错、被改了意思，或者稿子要表达的情感、态度没有了；只省掉一个修饰词、换了概括程度而意思不变的，不算；"
        "要点之外的稿子细节（动作、次序、频率、程度等小处）改动了，也不算。"
        "最后一行只写：丢失改错 N 处，新增 M 处（N、M 为阿拉伯数字）\n\n"
        "【要点清单】\n{points}\n\n【稿子】\n{orig}\n\n【改写稿】\n{new}"
    )
if (
    os.environ.get("MODE") == "gist"
):  # user 2026-12-11: losing points is fine; enough if it conveys what the draft wants to tell the reader
    PROMPT = (
        "下面是一篇中文{reg}稿子和它的改写稿。请判断：改写稿有没有把稿子想告诉读者的东西传达出来——主旨、作者的立场和态度、想让读者感受到的情感。"
        "个别要点、细节丢了或改了都不要紧，只看读者读完改写稿，得到的主要意思和感受是否和读完稿子时一致。不要用任何工具，只读文本。\n"
        "先用两三句话说明理由，最后一行只写：结论：传达 或 结论：没有传达\n\n【稿子】\n{orig}\n\n【改写稿】\n{new}"
    )


def judge(p):
    """One Sol meaning check -> record dict, or (None, error tail)."""
    ans, err = sol_call.run(
        PROMPT.format(reg=REG[p["register"]], orig=p["orig"], new=p["new"], points=p.get("points", ""))
    )
    if (
        os.environ.get("MODE") == "task"
    ):  # pass = content bar the user set earlier: <=1 lost/changed point, <=1 invented fact
        c = re.findall(r"丢失改错\s*(\d+)\s*处[，,]\s*新增\s*(\d+)\s*处", ans)
        if not c:
            return None, err
        lost, added = map(int, c[-1])
        return {"id": p["id"], "same": lost <= 1 and added <= 1, "lost": lost, "invented": added, "reason": ans}, None
    if os.environ.get("MODE") == "gist":
        m = re.findall(r"结论[:：]\s*(传达|没有传达)", ans)
        if not m:
            return None, err
        return {"id": p["id"], "same": m[-1] == "传达", "reason": ans}, None
    m = re.findall(r"结论[:：]\s*(一致|有改变)", ans)
    if not m:
        return None, err
    return {"id": p["id"], "same": m[-1] == "一致", "reason": ans}, None


if __name__ == "__main__":
    pairs = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()

    def one(p):
        if p["id"] in done:
            return
        rec, err = judge(p)
        if rec is None:
            print("noanswer", p["id"], err, flush=True)
            return
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(p["id"], "pass" if rec["same"] else "fail", flush=True)

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex:
        list(ex.map(one, pairs))
