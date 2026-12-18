"""Probe C judge: for each cut point (k tokens before an error), does each resampled continuation repeat the listed problem?
usage: uv run python scripts/sol_recur.py pc_out.json out.jsonl   (pc_out rows: {id, k, prefix_tail, err, fix, quote, problem, conts}); env WORKERS
Output per row: {id, k, labels: [same|other|ok ...]}. Resumable on (id, k)."""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sol_call  # noqa: E402

PROMPT = (
    "下面是一篇中文文章里的一处问题，以及从问题之前某处重新续写出的几个版本。原来的句子：“{quote}”。问题说明：{problem}\n"
    "请逐个判断每个续写版本（连同前文一起读）：同样的问题还在，写“同样”；没有这个问题但有别的读不通、说错的地方，写“别的”；读得通、没毛病，写“没问题”。"
    "不要用任何工具，只读文本。每个版本一行，格式：编号. 同样/别的/没问题\n\n前文（结尾部分）：……{prefix}\n\n续写版本：\n{conts}"
)

if os.environ.get("GENERIC") == "1":  # random cut points, no specific problem: same criteria as sol_count
    PROMPT = (
        "下面是一篇中文文章的前文（结尾部分）和从这里续写出的几个版本。请像一个认真的普通读者那样，逐个判断每个续写版本（连同前文一起读）："
        "有读不通、意思说不清、前后矛盾或意思说反、用错字词或生造词的地方，写“别的”；读得通、没这些毛病，写“没问题”。"
        "重复啰嗦、口语、方言、标点、风格都不算毛病。不要用任何工具，只读文本。每个版本一行，格式：编号. 别的/没问题{quote}{problem}\n\n"
        "前文（结尾部分）：……{prefix}\n\n续写版本：\n{conts}"
    )


def main():
    rows = json.load(open(sys.argv[1], encoding="utf-8"))
    out = sys.argv[2]
    done = set()
    if os.path.exists(out):
        done = {(json.loads(l)["id"], json.loads(l)["k"]) for l in open(out, encoding="utf-8")}

    def one(r):
        if (r["id"], r["k"]) in done:
            return
        conts = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(r["conts"]))
        ans, err = sol_call.run(
            PROMPT.format(
                quote=r.get("quote", "") if os.environ.get("GENERIC") != "1" else "",
                problem=r.get("problem", "") if os.environ.get("GENERIC") != "1" else "",
                prefix=r["prefix_tail"],
                conts=conts,
            )
        )
        labs = []
        for i in range(len(r["conts"])):
            m = re.search(rf"(?m)^\s*{i + 1}\s*[.、．]\s*(同样|别的|没问题)", ans)
            labs.append({"同样": "same", "别的": "other", "没问题": "ok"}[m.group(1)] if m else None)
        if None in labs:
            print("noanswer", r["id"], r["k"], err, flush=True)
            return
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], "k": r["k"], "labels": labs, "reason": ans}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 10))) as ex:
        list(ex.map(one, rows))


if __name__ == "__main__":
    main()
