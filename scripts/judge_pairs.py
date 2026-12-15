"""Pairwise LLM judge vs the user's decisive pairs (implicit draft/revision pairs + explicit comparisons).

Each pair is shown in both orders (A/B swapped); a verdict counts only if both orders agree, else it's a tie.
usage: JUDGE_PROVIDER=DEEPSEEK DEEPSEEK_MODEL=glm-5.3 uv run python scripts/judge_pairs.py [workers]
"""

import os
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
keep = {k: v for k, v in os.environ.items() if k.startswith("JUDGE_") or k.endswith("_MODEL")}
from workbench import llm  # noqa: E402

llm.load_env()
os.environ.update(keep)
workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
c = sqlite3.connect("data/workbench.db")
txt = dict(c.execute("SELECT id, text FROM revisions"))
imp = c.execute("""WITH x AS (SELECT f.draft_id d, r.model m, j.label l, r.id rid FROM judgements j JOIN revisions r ON r.id = j.revision_id
                              JOIN feedback f ON f.id = r.feedback_id)
                   SELECT a.rid, b.rid, b.l - a.l FROM x a JOIN x b ON a.d = b.d WHERE a.m = 'unrevised' AND b.m != 'unrevised'""").fetchall()
exp = [
    (a, b, ch if ch is not None else {33: -1}.get(cid))
    for cid, a, b, ch in c.execute("SELECT id, a_id, b_id, choice FROM comparisons WHERE choice IS NOT NULL OR id = 33")
]
pairs = [("implicit", a, b, u) for a, b, u in imp if u] + [
    ("explicit", a, b, u) for a, b, u in exp if u and a in txt and b in txt
]

PROMPT = """下面是两篇内容相近的中文文章 A 和 B，都可能由 AI 写成或改写过。
请判断：哪一篇读起来更像人写的、AI 味更少？看用词、句式和段落是否自然，不看内容好坏。

【A】
{a}

【B】
{b}

只回答一个字母：A 或 B。"""


def ask(x, y):
    d, r = llm.chat("JUDGE", [{"role": "user", "content": PROMPT.format(a=x, b=y)}], temperature=0)
    if d is None:
        return None
    m = re.findall(r"\b([AB])\b", d.strip()[-20:]) or re.findall(r"([AB])", d.strip()[-5:])
    return m[-1] if m else None


def one(p):
    kind, a, b, u = p
    v1 = ask(txt[a], txt[b])  # A=a, B=b
    v2 = ask(txt[b], txt[a])  # A=b, B=a
    s1 = {"B": 1, "A": -1}.get(v1)  # +1 = judge prefers b
    s2 = {"A": 1, "B": -1}.get(v2)
    s = s1 if s1 is not None and s1 == s2 else 0
    return kind, u, s, (v1, v2)


with ThreadPoolExecutor(workers) as ex:
    res = list(ex.map(one, pairs))
model = llm.provider("JUDGE")["model"]
for kind in ("implicit", "explicit"):
    rs = [r for r in res if r[0] == kind]
    ag = sum(s == u for _, u, s, _ in rs)
    op = sum(s == -u for _, u, s, _ in rs)
    print(
        f"{model} {kind}: {len(rs)} decisive pairs: agree {ag}, opposite {op}, order-inconsistent/failed {len(rs) - ag - op}"
    )
bias = sum(v == ("A", "A") or v == ("B", "B") for *_, v in res)
print(
    f"{model}: same letter in both orders (position bias) {bias}/{len(res)}; unparsed {sum(None in v for *_, v in res)}"
)
