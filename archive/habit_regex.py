"""Count the named DeepSeek habits with plain regexes (no model): occurrences per 1,000 characters, per corpus.

Ground truth for the SAE-derived habit names. Corpora: data/probe/export2.json (human / deepseek / haiku, essay / zhihu),
plus any extra JSON list of {"gen", "register", "text"} given as further arguments (e.g. DeepSeek paraphrases of human texts).
usage: uv run python scripts/habit_regex.py [extra.json ...]
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = {
    "这句话我记了很久": r"(这句话|这话|这段话|这四个字)[^。！？]{0,6}(记了|读了|抄)",
    "忽然觉得/想起": r"忽然(觉得|想起|明白)",
    "风从…": r"风从",
    "裤脚": r"裤脚",
    "像谁…": r"像(是)?谁",
    "上面写着": r"上面(写|刻)着",
    "不是X，是Y": r"不是[^，。；！？]{1,12}，(而)?是",
    "别把/别光": r"别(把|光|只|急着)",
    "这话听着": r"这(句)?话(听着|挺|说得|我)",
    "X这件事，/这东西，": r"(这件事|这东西|这事儿?)[，,]",
    "放在一起": r"(放|摆|拼)在一(起|块)",
    "摆在那儿": r"(摆|放|在)那儿",
    "说清楚": r"(说|写|讲)(得很)?(清楚|明白)",
    "句首 当然/偏偏/可惜/多半": r"(^|[。！？])(当然|偏偏|可惜|多半)",
    "嘛 / 你懂的": r"嘛[，。！]|你懂的",
    "——": r"——",
}


def count(rows):
    agg = defaultdict(lambda: defaultdict(float))
    chars = defaultdict(int)
    for r in rows:
        k = f"{r['gen']}/{r['register']}"
        chars[k] += len(r["text"])
        for name, p in PATTERNS.items():
            agg[k][name] += len(re.findall(p, r["text"]))
    return {k: {n: round(1000 * agg[k][n] / chars[k], 3) for n in PATTERNS} for k in sorted(chars)}, dict(chars)


rows = json.load(open(ROOT / "data/probe/export2.json", encoding="utf-8"))
for f in sys.argv[1:]:
    rows += json.load(open(f, encoding="utf-8"))
res, chars = count(rows)
keys = list(res)
print("per 1,000 chars".ljust(28) + "".join(k.rjust(18) for k in keys))
for n in PATTERNS:
    print(n.ljust(28 - sum(1 for c in n if ord(c) > 127)) + "".join(f"{res[k][n]:18.3f}" for k in keys))
out = ROOT / "data/probe/habit_regex.json"
out.write_text(json.dumps({"per_1k_chars": res, "chars": chars}, ensure_ascii=False, indent=1), encoding="utf-8")
