"""Sol minimal error fixes for a rewrite against its draft: returns an edit list (original span => fix), applied by script.
usage: python -m humanize.judge.fix pairs.json out.jsonl  (pairs: [{id, register, orig, new}]; env WORKERS 3)
Resumable. Output {id, edits: [[src, dst], ...], applied: int, fixed: text, reason}. An edit applies only if src occurs exactly once."""

import json
import os
import re
import sys

from ..prompts import REG
from . import call
from .runner import run_resumable

PROMPT = (
    "下面是一篇中文{reg}稿子和它的改写稿。请只找出改写稿里确实的错误，并给出最小改动：\n"
    "1. 错别字、用错的词或成语（例如“零零总总”应为“林林总总”）；\n"
    "2. 和稿子对照，被改错的人名、地名、书名、数字，以及被改动了字句的诗文引文；\n"
    "3. 根本读不通、无法理解的句子，或明显不合常理的搭配（例如“身上穿的衣袋”）。\n"
    "改写稿对情节、动作、神态、情绪、细节的改写不算错误，即使和稿子不同也不改，绝不要把改写稿改回稿子的说法。\n"
    "以下都不算错误，一律不改：重复啰嗦（如“又再度”“自己自立门户”）、口语、方言、网络用语、中英夹杂、"
    "搭配不够规范但意思能懂、标点、语序不够工整、风格和内容取舍。拿不准的不改。不要用任何工具，只读文本。\n"
    "每处错误写一行，格式：原文片段 => 改为\n"
    "原文片段必须逐字出自改写稿，尽量短，但在改写稿里只出现一次。没有错误就写“无”。最后一行只写：共N处\n\n"
    "【稿子】\n{orig}\n\n【改写稿】\n{new}"
)
def parse(ans):
    edits = []
    for line in ans.splitlines():
        if "=>" not in line:
            continue
        src, dst = line.split("=>", 1)
        src = re.sub(r"^\s*(\d+[.、)]\s*)?", "", src).strip().strip("“”\"'「」` ")
        dst = dst.strip().strip("“”\"'「」` ")
        if dst in ("（删去）", "(删去)", "删去", "删除"):
            dst = ""
        if src:
            edits.append([src, dst])
    return edits


def apply(text, edits):
    n = 0
    for src, dst in edits:
        if text.count(src) == 1:
            text = text.replace(src, dst)
            n += 1
    return text, n


def judge(p):
    ans, err = call.run(PROMPT.format(reg=REG[p["register"]], orig=p["orig"], new=p["new"]))
    if not re.search(r"共\s*\d+\s*处", ans):
        return None, err
    edits = parse(ans)
    fixed, n = apply(p["new"], edits)
    return {"id": p["id"], "edits": edits, "applied": n, "fixed": fixed, "reason": ans}, None


if __name__ == "__main__":
    items = json.load(open(sys.argv[1], encoding="utf-8"))
    run_resumable(items, sys.argv[2], judge, int(os.environ.get("WORKERS", 3)))
