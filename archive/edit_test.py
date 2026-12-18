"""Edit test and paraphrase control (DeepSeek through the GENERATOR role; no Claude calls). Files in data/edit/.

stages
  prep        test sources: all essay pairs + ZHIHU_N zhihu pairs (seed 0) -> box_in_drafts.json (drafts, keys "<src>|draft")
  paraphrase  DeepSeek paraphrases each human original of those sources, content kept -> paraphrase.jsonl
  select      needs drafts_scored.json (habit_score.py on box_in_drafts.json). Per draft: flagged = up to 3 sentences with the
              largest habit sum (> 0, >= 8 chars); random = for each flagged sentence an unflagged one of similar length -> plan.json
  rewrite     arms, each rewrites only its sentences and they are spliced back (rest unchanged) -> rewrites.jsonl
                a1  flagged, generic instruction          a2  flagged + habit names        a2r  a2 again (noise floor)
                rnd random length-matched sentences, generic   c  flagged + names + closest human passage (upper bound only)
  box         -> box_in_all.json: drafts, every rewrite, paraphrases, human originals (keys "<src>|<arm>")
  analyze     needs all_scored.json (habit_score.py) + all_ngram.json (ngram_det.py score) -> analysis.json, printed table
usage: uv run python scripts/edit_test.py STAGE [workers]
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
D = ROOT / "data/edit"
D.mkdir(parents=True, exist_ok=True)
stage = sys.argv[1]
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ZHIHU_N = 100
rows = json.load(open(ROOT / "data/probe/export2.json", encoding="utf-8"))
text_of = {(r["gen"], r["source_id"]): r["text"] for r in rows}
SENT = re.compile(r"[^。！？!?]+[。！？!?”」』）)]*")
lock = threading.Lock()


def sources():
    t = [r for r in rows if r["split"] == "test" and r["gen"] == "deepseek"]
    ess = [r["source_id"] for r in t if r["register"] == "essay"]
    zh = sorted(r["source_id"] for r in t if r["register"] == "zhihu")
    return ess + random.Random(0).sample(zh, ZHIHU_N)


reg_of = {r["source_id"]: r["register"] for r in rows}


def done_keys(path, key):
    return {json.loads(l)[key] for l in open(path, encoding="utf-8")} if path.exists() else set()


def call(prompt):
    for _ in range(3):
        out, rec = llm.chat("GENERATOR", [{"role": "user", "content": prompt}])
        if out:
            return out.strip()
    return None


if stage == "prep":
    json.dump(
        [{"key": f"{s}|draft", "text": text_of[("deepseek", s)]} for s in sources()],
        open(D / "box_in_drafts.json", "w", encoding="utf-8"),
        ensure_ascii=False,
    )
    print(len(sources()), "drafts")

elif stage == "paraphrase":
    P = D / "paraphrase.jsonl"
    have = done_keys(P, "source_id")
    PROMPT = (
        "请把下面这篇文章用你自己的话完整地改写一遍：保留全部内容、事实、观点和顺序，篇幅和原文相近，不增加也不删减信息。"
        "直接输出改写后的全文，不要标题，不要解释。\n\n{t}"
    )

    def job(s):
        out = call(PROMPT.format(t=text_of[("human", s)]))
        if out:
            with lock, open(P, "a", encoding="utf-8") as f:
                f.write(json.dumps({"source_id": s, "register": reg_of[s], "text": out}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, [s for s in sources() if s not in have]))
    print("paraphrases", len(done_keys(P, "source_id")))

elif stage == "select":
    sc = {r["key"].split("|")[0]: r for r in json.load(open(D / "drafts_scored.json", encoding="utf-8"))}
    rng = random.Random(1)
    plan = {}
    for s, r in sc.items():
        sents = [x for x in r["sentences"] if len(x[0].strip()) >= 8]
        flagged = sorted([x for x in sents if x[3] > 0], key=lambda x: -x[3])[:3]
        if not flagged:
            continue
        rest = [x for x in sents if x not in flagged]
        rnd = []
        for x in flagged:
            cand = sorted([y for y in rest if y not in rnd], key=lambda y: abs(len(y[0]) - len(x[0])))[:3]
            if cand:
                rnd.append(rng.choice(cand))
        plan[s] = {
            "register": reg_of[s],
            "flagged": [[x[0], sorted(x[4], key=lambda k: -x[4][k])[:2]] for x in flagged],
            "random": [x[0] for x in rnd],
        }
    json.dump(plan, open(D / "plan.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(
        len(plan), "drafts with flagged sentences;", sum(len(p["flagged"]) for p in plan.values()), "flagged sentences"
    )

elif stage == "rewrite":
    plan = json.load(open(D / "plan.json", encoding="utf-8"))
    R = D / "rewrites.jsonl"
    have = done_keys(R, "key")
    HEAD = (
        "下面是一篇文章，以及其中需要改写的几句（已编号）。请只改写这几句：换一种说法，意思和事实（数字、人名、引语）不变，"
        "长度相近，和上下文自然衔接。其余部分不要动。按编号输出改写后的句子，每句一行，格式为“1. ……”，不要解释。\n\n【全文】\n{text}\n\n【需要改写的句子】\n{items}"
    )
    hum_sents = {s: SENT.findall(text_of[("human", s)]) for s in plan}

    def bigrams(t):
        return {t[i : i + 2] for i in range(len(t) - 1)}

    def closest_human(s, sent):
        hs = hum_sents[s]
        if not hs:
            return ""
        b = bigrams(sent)
        j = max(range(len(hs)), key=lambda i: len(b & bigrams(hs[i])) / (len(b | bigrams(hs[i])) or 1))
        return "".join(hs[max(0, j - 1) : j + 2])

    def items(s, arm):
        p = plan[s]
        if arm == "rnd":
            return [(x, "") for x in p["random"]]
        out = []
        for sent, names in p["flagged"]:
            note = ""
            if arm in ("a2", "a2r", "c"):
                note += f"（这句用了“{'”“'.join(names)}”这种写法，改写时不要再用这种写法。）"
            if arm == "c":
                note += f"（参考：一位作者写相近内容时是这样写的，只看写法，不要照抄：{closest_human(s, sent)}）"
            out.append((sent, note))
        return out

    def job(key):
        s, arm = key.split("|")
        its = items(s, arm)
        if not its:
            return
        text = text_of[("deepseek", s)]
        prompt = HEAD.format(text=text, items="\n".join(f"{i + 1}. {x}{n}" for i, (x, n) in enumerate(its)))
        for _ in range(2):
            out = call(prompt)
            if not out:
                continue
            got = {int(m.group(1)): m.group(2).strip() for m in re.finditer(r"^\s*(\d+)[.、．]\s*(.+)$", out, re.M)}
            if all(i + 1 in got for i in range(len(its))):
                new = text
                for i, (x, _) in enumerate(its):
                    new = new.replace(x, got[i + 1], 1)
                with lock, open(R, "a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "key": key,
                                "source_id": s,
                                "arm": arm,
                                "register": reg_of[s],
                                "text": new,
                                "edits": [[x, got[i + 1]] for i, (x, _) in enumerate(its)],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                return

    keys = [f"{s}|{a}" for s in plan for a in ("a1", "a2", "a2r", "rnd", "c")]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, [k for k in keys if k not in have]))
    print("rewrites", len(done_keys(R, "key")), "of", len(keys))

elif stage == "box":
    out = [{"key": f"{s}|draft", "text": text_of[("deepseek", s)]} for s in sources()]
    out += [{"key": f"{s}|human", "text": text_of[("human", s)]} for s in sources()]
    for f, arm in ((D / "rewrites.jsonl", None), (D / "paraphrase.jsonl", "para")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            out.append({"key": r.get("key") or f"{r['source_id']}|{arm}", "text": r["text"]})
    json.dump(out, open(D / "box_in_all.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(len(out), "texts")

elif stage == "sample":
    # 2% of rewrites (at least 3 per arm), stratified by arm and register, plus 3 paraphrases, for Claude to read
    rng = random.Random(7)
    rw = [json.loads(l) for l in open(D / "rewrites.jsonl", encoding="utf-8")]
    out = []
    for arm in ("a1", "a2", "a2r", "rnd", "c"):
        for reg in ("essay", "zhihu"):
            pool = [r for r in rw if r["arm"] == arm and r["register"] == reg]
            out += rng.sample(pool, min(len(pool), max(2 if reg == "zhihu" else 1, round(0.02 * len(pool)))))
    lines = []
    for r in out:
        lines.append(f"## {r['key']} ({r['register']})\n")
        for old, new in r["edits"]:
            lines.append(f"- 原：{old}\n- 改：{new}\n")
    paras = [json.loads(l) for l in open(D / "paraphrase.jsonl", encoding="utf-8")]
    for p in rng.sample(paras, 3):
        lines.append(
            f"## {p['source_id']}|para ({p['register']})\n\n原文：{text_of[('human', p['source_id'])][:400]}\n\n转述：{p['text'][:400]}\n"
        )
    (D / "review_sample.md").write_text("\n".join(lines), encoding="utf-8")
    print(len(out), "rewrites + 3 paraphrases ->", D / "review_sample.md")

elif stage == "pairs":
    import sqlite3

    rw = {}
    for l in open(D / "rewrites.jsonl", encoding="utf-8"):
        r = json.loads(l)
        rw[(r["source_id"], r["arm"])] = r
    rng = random.Random(5)

    def window(s, arm):
        """the first edited sentence with two sentences of context on each side: (draft excerpt, rewritten excerpt)"""
        old, new = rw[(s, arm)]["edits"][0]
        sents = SENT.findall(text_of[("deepseek", s)])
        if old not in sents or old.strip() == new.strip():
            return None
        i = sents.index(old)
        a = "".join(sents[max(0, i - 2) : i + 3])
        return a, a.replace(old, new, 1)

    picks = {"a2": [], "rnd": []}
    for reg in ("essay", "zhihu"):
        srcs = [s for s in sources() if reg_of[s] == reg]
        rng.shuffle(srcs)
        used = set()
        for arm, n in (("a2", 8), ("rnd", 3)):
            for s in srcs:
                if len([p for p in picks[arm] if reg_of[p[0]] == reg]) >= n:
                    break
                if s in used or (s, arm) not in rw:
                    continue
                w = window(s, arm)
                if w:
                    picks[arm].append((s, arm, w))
                    used.add(s)
    items = [
        (s, arm, w, rng.random() < 0.5, False) for arm in picks for s, _, w in [(p[0], p[1], p[2]) for p in picks[arm]]
    ]
    rng.shuffle(items)
    for x in rng.sample([i for i in items if i[1] == "a2"], 3):  # swapped repeats, placed in the second half
        items.insert(rng.randint(len(items) // 2 + 1, len(items)), (x[0], x[1], x[2], not x[3], True))
    c = sqlite3.connect(ROOT / "data/workbench.db")
    if c.execute("SELECT COUNT(*) FROM para_pairs WHERE set_name = 'edit-1'").fetchone()[0]:
        sys.exit("edit-1 already exists")
    for s, arm, (a, b), left_is_a, rep in items:
        meta = {"source_id": s, "arm": arm, "register": reg_of[s]} | ({"repeat": True} if rep else {})
        c.execute(
            "INSERT INTO para_pairs (set_name, a_text, b_text, a_kind, b_kind, meta, left_is_a) VALUES (?,?,?,?,?,?,?)",
            ("edit-1", a, b, "draft", "revision", json.dumps(meta, ensure_ascii=False), left_is_a),
        )
    c.commit()
    print("edit-1:", len(items), "pairs;", {k: len(v) for k, v in picks.items()}, "+ 3 repeats")

elif stage == "analyze":
    import numpy as np

    S = {r["key"]: r for r in json.load(open(D / "all_scored.json", encoding="utf-8"))}
    NG = json.load(open(D / "all_ngram.json", encoding="utf-8"))
    src = (ROOT / "scripts/habit_regex.py").read_text(
        encoding="utf-8"
    )  # reuse its PATTERNS dict without running the script
    PAT = eval(src[src.index("PATTERNS = {") + len("PATTERNS = ") : src.index("}\n", src.index("PATTERNS = {")) + 1])
    texts = {r["key"]: r["text"] for r in json.load(open(D / "box_in_all.json", encoding="utf-8"))}

    def regex_rate(t):
        return (
            1000
            * sum(len(re.findall(p, t)) for n, p in PAT.items() if n not in ("句首 当然/偏偏/可惜/多半", "嘛 / 你懂的"))
            / max(len(t), 1)
        )

    def facts(t):
        return set(re.findall(r"\d[\d.,%万亿千百]*|“[^”]{1,20}”|《[^》]{1,30}》", t))

    CONN = re.compile(
        r"因为|所以|但是|可是|然而|于是|如果|虽然|而且|并且|因此|只是|不过|甚至|何况|既然|即使|尽管|否则|然后|接着|同时"
    )

    def clauses(
        t,
    ):  # diagnostics from the user's notes: short clauses piled up, few connectives (warnings only, not scores)
        cs = [c for c in re.split(r"[，。；：！？、,;:!?]", t) if c.strip()]
        return (sum(len(c) <= 6 for c in cs) / max(len(cs), 1), 100 * len(CONN.findall(t)) / max(len(cs), 1))

    def metrics(key, base):
        a, b = S[key], S[base]
        fb = facts(texts[base])
        return {
            "habit": a["habit"] - b["habit"],
            "mass": a["mass"] - b["mass"],
            "probe24": a["probe24"] - b["probe24"],
            "ngram": NG[key] - NG[base],
            "log_ppl": float(np.log(a["ppl"] / b["ppl"])),
            "len_ratio": len(texts[key]) / len(texts[base]),
            "regex": regex_rate(texts[key]) - regex_rate(texts[base]),
            "facts_kept": (len(fb & facts(texts[key])) / len(fb)) if fb else 1.0,
            "short_clauses": clauses(texts[key])[0] - clauses(texts[base])[0],
            "conn_per_100": clauses(texts[key])[1] - clauses(texts[base])[1],
        }

    def boot(v, n=2000):
        v = np.array(v)
        rng = np.random.RandomState(0)
        bs = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(n)]
        return [
            round(float(v.mean()), 4),
            round(float(np.percentile(bs, 2.5)), 4),
            round(float(np.percentile(bs, 97.5)), 4),
        ]

    res = {}
    for reg in ("essay", "zhihu"):
        srcs = [s for s in sources() if reg_of[s] == reg and f"{s}|draft" in S]
        for arm in ("a1", "a2", "a2r", "rnd", "c"):
            ms = [metrics(f"{s}|{arm}", f"{s}|draft") for s in srcs if f"{s}|{arm}" in S]
            if ms:
                res[f"{reg}/{arm} vs draft"] = {"n": len(ms)} | {k: boot([m[k] for m in ms]) for k in ms[0]}
        for x, y in (("a2", "a1"), ("a2", "rnd"), ("a1", "rnd"), ("c", "a2"), ("a2r", "a2")):
            ms = [metrics(f"{s}|{x}", f"{s}|{y}") for s in srcs if f"{s}|{x}" in S and f"{s}|{y}" in S]
            if ms:
                res[f"{reg}/{x} vs {y}"] = {"n": len(ms)} | {
                    k: boot([m[k] for m in ms]) for k in ("habit", "mass", "probe24", "ngram", "log_ppl", "regex")
                }
        ms = [metrics(f"{s}|para", f"{s}|human") for s in srcs if f"{s}|para" in S]
        if ms:
            res[f"{reg}/paraphrase vs human"] = {"n": len(ms)} | {k: boot([m[k] for m in ms]) for k in ms[0]}
        ms = [metrics(f"{s}|draft", f"{s}|human") for s in srcs if f"{s}|human" in S]
        res[f"{reg}/draft vs human"] = {"n": len(ms)} | {k: boot([m[k] for m in ms]) for k in ms[0]}
    json.dump(res, open(D / "analysis.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = [
        "habit",
        "mass",
        "probe24",
        "ngram",
        "log_ppl",
        "regex",
        "len_ratio",
        "facts_kept",
        "short_clauses",
        "conn_per_100",
    ]
    print("mean [95% CI]".ljust(26) + "".join(c.rjust(24) for c in cols))
    for k, v in res.items():
        print(
            f"{k} (n {v['n']})".ljust(26)
            + "".join((f"{v[c][0]:.3f} [{v[c][1]:.2f},{v[c][2]:.2f}]" if c in v else "").rjust(24) for c in cols)
        )
