"""Oracle test: does a whole-text rewrite under the user's forbid list read less AI than the draft, and than Humanizer-zh?

No feedback model: DeepSeek (GENERATOR role) rewrites each draft directly. Files in data/oracle/.
arms  D  unrevised draft
      F  forbid list: the 10 DeepSeek habits the user marked 该改 (写法归类, 2026-12-05) + the structural faults the user has named
      H  Humanizer-zh SKILL.md (op7418/Humanizer-zh @ f4518a8) as the system prompt, unmodified
stages
  prep     N_PER drafts per register from data/edit/box_in_drafts.json, bottom length quartile, seed 0 -> items.json
  rewrite  F and H for every item -> rewrites.jsonl (resumable)
  check    length ratio and missing numbers/quoted strings per rewrite -> printed table
usage: uv run python scripts/oracle_test.py STAGE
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
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
keep = {k: v for k, v in os.environ.items() if k.startswith("GENERATOR_") or k.endswith("_MODEL")}
from workbench import llm  # noqa: E402

llm.load_env()
os.environ.update(keep)
D = ROOT / os.environ.get("ORACLE_DIR", "data/oracle")
D.mkdir(parents=True, exist_ok=True)
N_PER = int(os.environ.get("N_PER", 3))
stage = sys.argv[1]
lock = threading.Lock()

FORBID = """下面是一篇文章的初稿。请通读后修改全文，让它读起来不像 AI 写的。

必须保留：初稿的全部事实、数字、人名、引语、描写和观点，顺序大体不变；篇幅与初稿相近（增减不超过两成）。不要增加初稿没有的事实、经历或情绪。

下面这些写法，在初稿中空洞或密集出现时要改掉；有实际作用、和上下文有真实联系的可以保留：
1. 短促的判词句，如“它只是慢”“它更像一个取舍旋钮”
2. “这话听着X”
3. 切成碎片的短拍子，如“歇不下来，”“垫完了，”
4. 用“X这东西，”“X这件事，”起头
5. “这几组数字放在一起，”“这几句话放一块儿，”
6. “不是X，（是Y）”式的先否定再纠正
7. “这段话我读了几遍”式的自述
8. “别把X当Y”式的告诫
9. “钱不多，”式的短判断起句
10. 机械的动作短句，如“胶带一粘，”“马力往上堆，”
篇章层面：
11. 互不相关的短分句用逗号堆在一起
12. 段落结尾用一句总结或点题收束
13. 把事实一条条罗列，不展开，不连成叙述
14. 为修饰而修饰的比喻、拟人

修改时把相关的内容用完整的句子连起来，句子之间要有真实的关系；不要换上另一套固定句式。直接输出改写后的全文，不要标题，不要解释。

【初稿】
{t}"""

BOLD_HEAD = """下面是一篇文章的初稿。请把它完全重写一遍：不要在原句上修改。先读懂它讲了哪些事实、经过和观点，然后放下初稿，用你自己的句子和段落从头写一篇。可以重新安排句子和段落，合并或拆开内容，删掉空话。

必须保留：初稿的全部事实、数字、人名、引语和观点，以及事情的先后经过；篇幅与初稿相近（增减不超过两成）。不要增加初稿没有的事实、经历或情绪。
"""
BOLD_LIST = (
    """
重写时，下面这些写法不要空洞或密集地出现：
"""
    + FORBID.split("下面这些写法，在初稿中空洞或密集出现时要改掉；有实际作用、和上下文有真实联系的可以保留：\n")[
        1
    ].split("\n\n修改时")[0]
    + "\n"
)
BOLD_TAIL = """
句子之间要有真实的关系；不要换上另一套固定句式。直接输出全文，不要标题，不要解释。

【初稿】
{t}"""
PROMPTS = {"F": FORBID, "FB": BOLD_HEAD + BOLD_LIST + BOLD_TAIL, "RB": BOLD_HEAD + BOLD_TAIL}
RULE_B = (
    """下面是一篇{reg}的初稿。请把它重写成一篇读起来像人写的{reg}。

必须保留：初稿的全部事实（数字、人名、事件、引语）、作者的立场，以及原来的人称和口吻。
可以改动：笑点、包袱、开头的铺垫和框架句、段落末尾的总结句、过渡和顺序都可以删、合并、改写或调整次序，不必保留初稿的写法和节拍。与初稿不同本身不是问题。
不允许：编造初稿没有的事实、经历、轶事或情绪；篇幅超出初稿增减两成（初稿约 {n} 字）。
"""
    + BOLD_LIST
    + BOLD_TAIL.replace("{t}", "{draft}")
)
# FS: two calls; the writer never sees the draft's sentences
FACTS = """把下面这篇文章的内容整理成一份要点清单：按原文顺序，列出每一件事、每个事实、数字、人名、引语（引语照抄原文）、作者的观点和态度，以及文章用的人称和口吻。只写要点，每条一行，不要照抄原文的叙述句和修辞。

【文章】
{t}"""
REG_NAME = {"essay": "报纸副刊散文", "zhihu": "知乎回答"}
WRITE = (
    """请根据下面的要点清单，写一篇{reg}，约 {n} 字（增减不超过两成）。

要点清单里的事实、数字、人名、引语和观点都要写进去，事情的先后经过不变；不要增加清单没有的事实、经历或情绪。用清单说明的人称和口吻来写。
"""
    + BOLD_LIST.replace("重写时", "写的时候")
    + """
句子之间要有真实的关系；不要换上另一套固定句式。直接输出全文，不要标题，不要解释。

【要点清单】
{facts}"""
)
# EX / EXFS: two human texts of the same register (train split, other sources) as the style anchor
EX_HEAD = """下面先给你两篇真人写的{reg}，只作为文风的样子：句子的长短、句与句怎么连、用词和口气。样文的内容与本题无关，不要写进来。

【样文一】
{ex1}

【样文二】
{ex2}

"""
EX_TASK = """请用样文那样的文风，把下面这篇初稿的内容从头重写一篇{reg}：不要沿用初稿的句子和节奏，句式、断句和衔接都学样文。
必须保留：初稿的事实、数字、人名、引语、观点和事情的先后经过；约 {n} 字（增减不超过两成）。不要增加初稿没有的事实、经历或情绪。直接输出全文，不要标题，不要解释。

【初稿】
{draft}"""
EXFS_TASK = """请用样文那样的文风，根据下面的要点清单写一篇{reg}：句式、断句和衔接都学样文。
要点清单里的事实、数字、人名、引语和观点都要写进去，事情的先后经过不变；约 {n} 字（增减不超过两成）。不要增加清单没有的事实、经历或情绪。用清单说明的人称和口吻来写。直接输出全文，不要标题，不要解释。

【要点清单】
{facts}"""
# RH: bold rewrite + an explicit rule against the clipped-beat rhythm
RHYTHM = """
节奏：不要把三五个字的短分句一个接一个地排下去（如“油采完了，人一走，房子一盖起来，”“歇不下来，垫完了，”）。把相关的意思用连词、介词、从句连成完整的句子，句子之间写明因果、转折、先后的关系；短句只在确有必要时偶尔用。
"""
PROMPTS["RH"] = BOLD_HEAD + RHYTHM + BOLD_TAIL
ARMS = os.environ.get("ARMS", "F,H").split(",")


def exemplars(it):
    if not hasattr(exemplars, "pool"):
        rows = json.load(open(ROOT / "data/probe/export.json", encoding="utf-8"))
        exemplars.pool = {
            r_: [
                x["text"]
                for x in rows
                if x["gen"] == "human"
                and x["split"] == "train"
                and x["register"] == r_
                and 600 <= len(x["text"]) <= 1600
            ]
            for r_ in ("essay", "zhihu")
        }
    return random.Random(it["source_id"]).sample(exemplars.pool[it["register"]], 2)


SKILL = (D / "humanizer-zh_SKILL_f4518a8.md").read_text(encoding="utf-8")
HUMANIZER_USER = "请按照上面的说明编辑下面这篇文章。直接输出最终改写稿，不要附说明。\n\n{t}"


def call(messages):
    for _ in range(3):
        out, rec = llm.chat("GENERATOR", messages)
        if out:
            return out.strip()
    return None


if stage == "prep":
    drafts = json.load(open(ROOT / "data/edit/box_in_drafts.json", encoding="utf-8"))
    rng = random.Random(0)
    items = []
    for reg in ("peoplesdaily", "zhihu"):
        pool = sorted((x for x in drafts if x["key"].split("/")[0] == reg), key=lambda x: len(x["text"]))
        pool = pool[: len(pool) // int(os.environ.get("POOL_DIV", 4))]
        for x in rng.sample(pool, N_PER):
            items.append(
                {
                    "source_id": x["key"].split("|")[0],
                    "register": "essay" if reg == "peoplesdaily" else "zhihu",
                    "draft": x["text"],
                }
            )
    json.dump(items, open(D / "items.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(items), "items;", [len(i["draft"]) for i in items])

elif stage == "rewrite":
    items = json.load(open(D / "items.json", encoding="utf-8"))
    R = D / os.environ.get("OUT", "rewrites.jsonl")
    have = {(r["source_id"], r["arm"]) for r in map(json.loads, open(R, encoding="utf-8"))} if R.exists() else set()

    fs_facts = {
        r["source_id"]: r["facts"]
        for f in D.glob("rewrites*.jsonl")
        for r in map(json.loads, open(f, encoding="utf-8"))
        if r["arm"] == "FS"
    }

    def job(a):
        it, arm = a
        extra = {}
        if arm == "FS":
            facts = call([{"role": "user", "content": FACTS.format(t=it["draft"])}])
            if not facts:
                print(it["source_id"], arm, "FAILED (facts)", flush=True)
                return
            extra["facts"] = facts
            msgs = [
                {
                    "role": "user",
                    "content": WRITE.format(reg=REG_NAME[it["register"]], n=round(len(it["draft"]), -1), facts=facts),
                }
            ]
        elif arm == "B":
            msgs = [
                {
                    "role": "user",
                    "content": RULE_B.format(
                        reg=REG_NAME[it["register"]], n=round(len(it["draft"]), -1), draft=it["draft"]
                    ),
                }
            ]
        elif arm in ("EX", "EXFS"):
            ex1, ex2 = exemplars(it)
            kw = dict(reg=REG_NAME[it["register"]], n=round(len(it["draft"]), -1))
            if arm == "EX":
                task = EX_TASK.format(draft=it["draft"], **kw)
            else:  # reuse the FS fact sheet so EXFS and FS differ only in the style anchor
                facts = fs_facts.get(it["source_id"])
                if not facts:
                    print(it["source_id"], arm, "SKIPPED (no FS facts yet)", flush=True)
                    return
                task = EXFS_TASK.format(facts=facts, **kw)
            msgs = [{"role": "user", "content": EX_HEAD.format(reg=REG_NAME[it["register"]], ex1=ex1, ex2=ex2) + task}]
        elif arm.rstrip("0123456789") in PROMPTS:  # RB2..RB8: further samples of the same prompt (best-of-N)
            msgs = [{"role": "user", "content": PROMPTS[arm.rstrip("0123456789")].format(t=it["draft"])}]
        else:
            msgs = [
                {"role": "system", "content": SKILL},
                {"role": "user", "content": HUMANIZER_USER.format(t=it["draft"])},
            ]
        out = call(msgs)
        if out:
            with lock, open(R, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps({"source_id": it["source_id"], "arm": arm, "text": out} | extra, ensure_ascii=False)
                    + "\n"
                )
        print(it["source_id"], arm, "ok" if out else "FAILED", flush=True)

    jobs = [(it, arm) for it in items for arm in ARMS if (it["source_id"], arm) not in have]
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", 6))) as ex:
        list(ex.map(job, jobs))

elif stage == "check":
    items = {i["source_id"]: i for i in json.load(open(D / "items.json", encoding="utf-8"))}
    TOK = re.compile(r"\d+(?:\.\d+)?|“[^”]{2,20}”")
    for r in map(json.loads, open(D / "rewrites.jsonl", encoding="utf-8")):
        d = items[r["source_id"]]["draft"]
        miss = [t for t in dict.fromkeys(TOK.findall(d)) if t not in r["text"]]
        print(f"{r['source_id']:<32} {r['arm']}  len {len(r['text']) / len(d):.2f}  missing {miss[:6]}")
