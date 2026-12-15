"""Listwise Sol scoring (2026-12-14, user: iterate until nothing about Sol is noisy). One call sees all samples of one draft
side by side and scores each, so differences between near-identical siblings are judged directly.
usage: python3 scripts/sol_list.py items.json out.jsonl   items: [{id "...|k", register, text}] (abs_in format)
env: SEED (order shuffle per draft, default 0), WORKERS (8), LIST_PROMPT (human; default)
Output one line per item: {id, score, pos, reason}. Resumable per draft.
"""

import json
import os
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sol_call  # noqa: E402
from codex_absolute import REFERENCE, REG  # noqa: E402

L = "ABCDEFGHIJ"
PROMPTS = {
    "human": (
        "下面是同一篇中文{reg}的{n}个改写版本，编号 {labels}。请判断每一版读起来像不像真人作者写的、没有经过AI润色的文本。参考标准：\n{ref}\n"
        "这只是参考，请通读每一版整体判断，不要只数特征。几个版本内容相近，请把它们放在一起比较，找出它们写法上真正的差别，"
        "让分数反映这些差别：写法明显更像真人的给更高分，明显更像AI的给更低分，确实分不出高下的给同分。不要用任何工具，只读文本。\n"
        "先用几句话比较各版的差别（引用原文词句），最后每版单独一行写：X：N（X 为编号，N 为 1 到 10 的整数，10 = 确定是真人写的，1 = 确定是AI写的或AI润色过的）\n\n{texts}"
    ),
    # check: meaning (same question as codex_meaning MODE=gist) + bounded clean-reading score, replacing the open-ended error count
    "check": (
        "下面是一篇中文{reg}稿子和它的{n}个改写版本，编号 {labels}。请对每一版回答两件事，几个版本放在一起比较着判断：\n"
        "1. 传达：改写版有没有把稿子想告诉读者的东西传达出来——主旨、作者的立场和态度、想让读者感受到的情感。"
        "个别要点、细节丢了或改了都不要紧，只看读者读完这一版，得到的主要意思和感受是否和读完稿子时一致。\n"
        "2. 通顺：这一版有没有语法错误和用字用词错误。只算这两类：病句（成分残缺、搭配不当、句式杂糅、语序错乱、读不通的句子）；"
        "错别字、多字漏字、用错的词或成语、生造的词（例如“值不值值得”“谁顾不上擦眼泪”“把课上住”）。"
        "意思准不准、前后是否一致、事实和稿子是否一致，都不在这里算；措辞可以更好、口语、方言、网络用语、重复啰嗦、内容删减或改写也不算错误。"
        "按这类错误的多少和严重程度给 1 到 10 分：10 = 没有语法和用字错误，错误越多越严重分越低。\n"
        "不要用任何工具，只读文本。先用几句话比较各版（引用原文词句），最后每版单独一行写：X：传达=是 或 否，通顺=N\n\n"
        "【稿子】\n{orig}\n\n{texts}"
    ),
}
CHECK_RE = r"^\s*[【\[]?([{labels}])[】\]]?\s*[:：]\s*传达\s*[=＝:：]\s*(是|否)\s*[，,；;、\s]*通顺\s*[=＝:：]\s*(\d+)"


def main(inp, out):
    items = json.load(open(inp, encoding="utf-8"))
    g = defaultdict(list)
    for x in items:
        g[x["id"].rsplit("|", 1)[0]].append(x)
    done = (
        {json.loads(l)["id"].rsplit("|", 1)[0] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    )
    kind = os.environ.get("LIST_PROMPT", "human")
    tpl = PROMPTS[kind]
    seed = os.environ.get("SEED", "0")

    def one(k):
        if k in done:
            return
        v = sorted(g[k], key=lambda x: x["id"])
        random.Random(f"{seed}|{k}").shuffle(v)
        if os.environ.get(
            "ROT"
        ):  # rotation r of the seed's order: passes ROT=0..n-1 put every sample in every position once (position bias cancels)
            r = int(os.environ["ROT"]) % len(v)
            v = v[-r:] + v[:-r] if r else v
        labels = L[: len(v)]
        texts = "\n\n".join(
            f"【改写版 {labels[j]}】\n{x.get('new', x.get('text'))}"
            if kind == "check"
            else f"【{labels[j]}】\n{x['text']}"
            for j, x in enumerate(v)
        )
        ans, err = sol_call.run(
            tpl.format(
                reg=REG[v[0]["register"]],
                n=len(v),
                labels="、".join(labels),
                ref=REFERENCE,
                texts=texts,
                orig=v[0].get("orig", ""),
            )
        )
        if kind == "check":
            sc = {m[0]: (m[1] == "是", int(m[2])) for m in re.findall(CHECK_RE.format(labels=labels), ans, flags=re.M)}
        else:
            sc = {
                m[0]: int(m[1]) for m in re.findall(rf"^\s*[【\[]?([{labels}])[】\]]?\s*[:：]\s*(\d+)", ans, flags=re.M)
            }
        if set(sc) != set(labels):
            print("noanswer", k, err[-200:] if err else ans[-200:].replace("\n", " "), flush=True)
            return
        with open(out, "a", encoding="utf-8") as f:
            for j, x in enumerate(v):
                rec = {"id": x["id"], "pos": j, "reason": ans if j == 0 else ""}
                rec.update(
                    {"same": sc[labels[j]][0], "clean": sc[labels[j]][1]}
                    if kind == "check"
                    else {"score": sc[labels[j]]}
                )
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 8))) as ex:
        list(ex.map(one, list(g)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
