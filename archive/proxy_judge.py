"""Proxy reward: an LLM judge that sees only the text (as the reviewer does) and answers T/F.
Agreement is measured against the reviewer's own T/F labels.

    uv run python scripts/proxy_judge.py --labels                      # export labels -> data/proxy/labels.jsonl
    uv run python scripts/proxy_judge.py --eval --provider OPENAI [--votes 3] [--prompt v1]
"""

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from workbench import llm  # noqa: E402

OUT = ROOT / "data" / "proxy"
DBS = [ROOT / "data" / "workbench.db", ROOT / "data" / "archive" / "workbench-2026-11-23-pilot1.db"]

PROMPTS = {
    "v1": """下面是一篇中文文章。请判断一位挑剔的中文读者会不会接受它：读起来像人写的，没有明显的机器写作痕迹。

这位读者会因为下列问题拒绝（问题明显，或者同类问题反复出现）：
- 短分句、短句堆在一起，分句之间没有关系；整段几乎全是短句。
- 段落用结论句或短句领起；「先说结论」式开头；每段都由结论领起。
- 段末用一句总结、点题的话收住（如「我记住了他们。」），或用停顿、站住之类的动作收段（如「脚步停住了」）。
- 生造的比喻、拟人、装饰性的「像……」意象；不合常理的描写。
- 空洞的议论、拔高意义；「不是……而是」式的空洞区分；空洞的总结。
- 提示语式的过渡和标签（如「数据也支持这种判断：」「核心判断」）；谈论写作本身的话。
- 罗列事实、堆砌名词而没有展开；把人物写成一串短特征。
- 体裁不清，例如新闻写成了新闻评论或分析。

这位读者不会因为下列情况拒绝：零星的小套话；有实际关系的「也」、排比、破折号；用在平常语境里的成语和固定说法；人物的动作和身体细节。

【文章】
{text}

只输出一个 JSON 对象：{{"pass": true 或 false, "reasons": ["拒绝时引用最主要的问题句子"]}}""",
}
# v2: same reader description, a 1-10 score instead of pass/fail; the threshold is fitted to the reviewer's labels.
PROMPTS["v2"] = (
    PROMPTS["v1"]
    .split("【文章】")[0]
    .replace(
        "请判断一位挑剔的中文读者会不会接受它：读起来像人写的，没有明显的机器写作痕迹。",
        "请估计一位挑剔的中文读者接受它的可能性：读起来像人写的，没有明显的机器写作痕迹。",
    )
    + """【文章】
{text}

只输出一个 JSON 对象：{{"score": 1 到 10 的整数（10 = 这位读者一定接受，1 = 一定拒绝）, "reasons": ["最主要的问题句子"]}}"""
)


# v3: the reader's taste as inferred from the training split (data/proxy/inferred_taste_v1.md), 1-10 score.
TASTE = (OUT / "inferred_taste_v1.md").read_text(encoding="utf-8") if (OUT / "inferred_taste_v1.md").exists() else ""
PROMPTS["v3"] = (
    "下面先是一位中文读者的判断依据，是从他对大量文章的接受/拒绝和批注中归纳出来的；然后是一篇新文章。"
    "请按这位读者的口味，估计他接受这篇文章的可能性。\n\n"
    + TASTE.replace("{", "{{").replace("}", "}}")
    + """\n\n【文章】
{text}

只输出一个 JSON 对象：{{"score": 1 到 10 的整数（10 = 这位读者一定接受，1 = 一定拒绝）, "reasons": ["最主要的依据，引用文章句子"]}}"""
)
HELD_OUT = {
    "peoplesdaily/2019/3880",
    "peoplesdaily/2017/10364",
    "peoplesdaily/2019/5077",
    "thucnews/财经/827446.txt",
    "thucnews/娱乐/157058.txt",
    "zhihu/29993136",
    "zhihu/98910052",
}
EXCLUDED = {"peoplesdaily/2012/20291"}


def export_labels():
    rows = []
    for db in DBS:
        c = sqlite3.connect(db)
        for rid, text, label, src, reg, method in c.execute("""
                SELECT r.id, r.text, j.label, t.source_id, s.register, f.method
                FROM judgements j JOIN revisions r ON r.id = j.revision_id JOIN feedback f ON f.id = r.feedback_id
                JOIN drafts d ON d.id = f.draft_id JOIN tasks t ON t.id = d.task_id JOIN sources s ON s.source_id = t.source_id
                WHERE j.reviewer = 'researcher'"""):
            rows.append(
                {
                    "db": db.name,
                    "revision_id": rid,
                    "source_id": src,
                    "register": reg,
                    "method": method,
                    "label": label,
                    "text": text,
                }
            )
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "labels;", Counter((r["register"], r["label"]) for r in rows))


def judge(text, prompt, votes):
    """Majority of `votes` calls (pass prompts) or mean score (score prompts); returns (pass or score, raw replies)."""
    replies, vals = [], []
    for _ in range(votes):
        content, rec = llm.chat(
            "JUDGE",
            [{"role": "user", "content": PROMPTS[prompt].format(text=text)}],
            temperature=0 if votes == 1 else None,
        )
        replies.append(content or rec.get("error"))
        m = re.search(r"\{.*\}", content or "", re.S)
        try:
            d = json.loads(m.group(0))
            vals.append(float(d["score"]) if "score" in d else bool(d["pass"]))
        except Exception:
            pass
    if not vals:
        return None, replies
    if isinstance(vals[0], float):
        return sum(vals) / len(vals), replies
    return sum(vals) * 2 > len(vals), replies


def scored(rows, results):
    """For score prompts: agreement at every threshold (T = score >= threshold)."""
    pairs = [(r["label"], s) for r, (s, _) in zip(rows, results) if s is not None]
    best = None
    for th in sorted({s for _, s in pairs}):
        pred = [(l, s >= th) for l, s in pairs]
        acc = sum(l == p for l, p in pred) / len(pred)
        tp = sum(1 for l, p in pred if l and p)
        tn = sum(1 for l, p in pred if not l and not p)
        print(
            f"  th>={th:g}: acc={acc:.2f} T-recall={tp}/{sum(l for l, _ in pairs)} F-recall={tn}/{sum(1 for l, _ in pairs if not l)}"
        )
        best = max(best or (0, 0), (acc, th))
    # rank agreement: share of (T, F) pairs where the T text scores higher (AUC)
    t = [s for l, s in pairs if l]
    f = [s for l, s in pairs if not l]
    auc = sum((a > b) + 0.5 * (a == b) for a in t for b in f) / (len(t) * len(f)) if t and f else float("nan")
    print(f"  n={len(pairs)} failed={len(rows) - len(pairs)} AUC={auc:.2f} best acc={best[0]:.2f} at th>={best[1]:g}")


def evaluate(args):
    rows = [json.loads(line) for line in open(OUT / "labels.jsonl", encoding="utf-8")]
    if args.register:
        rows = [r for r in rows if r["register"] == args.register]
    rows = [r for r in rows if r["source_id"] not in EXCLUDED]
    if args.split == "heldout":
        rows = [r for r in rows if r["source_id"] in HELD_OUT]
    elif args.split == "train":
        rows = [r for r in rows if r["source_id"] not in HELD_OUT]
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda r: judge(r["text"], args.prompt, args.votes), rows))
    model = llm.provider("JUDGE")["model"]
    tag = f"{args.prompt}_{model}_v{args.votes}_{args.split}"
    with open(OUT / f"eval_{tag}.jsonl", "w", encoding="utf-8") as f:
        for r, (p, replies) in zip(rows, results):
            f.write(
                json.dumps(
                    {k: r[k] for k in ("db", "revision_id", "source_id", "register", "method", "label")}
                    | {"proxy": p, "replies": replies},
                    ensure_ascii=False,
                )
                + "\n"
            )
    if any(isinstance(p, float) for p, _ in results):
        print(tag)
        scored(rows, results)
        return
    pairs = [(r["label"], p) for r, (p, _) in zip(rows, results) if p is not None]
    n = len(pairs)
    tp = sum(1 for l, p in pairs if l and p)
    tn = sum(1 for l, p in pairs if not l and not p)
    pos = sum(1 for l, _ in pairs if l)
    neg = n - pos
    po = (tp + tn) / n
    pe = (pos / n) * (sum(p for _, p in pairs) / n) + (neg / n) * (1 - sum(p for _, p in pairs) / n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0
    print(
        f"{tag}: n={n} failed={len(rows) - n} acc={po:.2f} kappa={kappa:.2f} "
        f"T-recall={tp}/{pos} F-recall={tn}/{neg} proxy-T={sum(p for _, p in pairs)}"
    )
    for reg in sorted({r["register"] for r in rows}):
        sub = [(r["label"], p) for r, (p, _) in zip(rows, results) if p is not None and r["register"] == reg]
        print(f"  {reg}: n={len(sub)} agree={sum(l == p for l, p in sub)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--provider", default="OPENAI", help="judge provider from .env (OPENAI, DEEPSEEK, GLM, QWEN)")
    ap.add_argument("--prompt", default="v1", choices=sorted(PROMPTS))
    ap.add_argument("--votes", type=int, default=1)
    ap.add_argument("--split", default="all", choices=["all", "train", "heldout"])
    ap.add_argument("--register")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    llm.load_env()
    os.environ["JUDGE_PROVIDER"] = args.provider
    if args.labels:
        export_labels()
    if args.eval:
        evaluate(args)


if __name__ == "__main__":
    main()
