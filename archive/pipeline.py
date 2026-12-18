"""Checked pipeline: task -> writer <-> checker A -> judge <-> checker B -> fresh reviser -> checker A, screen -> review.
With --loop: judge -> fresh reviser on the original draft -> checker A -> human T/F; an F sends the source back to the judge.

Each source runs end to end; a source that a checker still rejects after MAX_ROUNDS_A / MAX_ROUNDS_B
rounds is dropped and logged in `steps`. Revisions that lose information, copy the source, or fail the
screen (SCREEN=on) are stored with `hidden` set and kept out of review. Roles and knobs come from .env.

    uv run python scripts/pipeline.py [--workers 4] [--register zhihu] [--limit 5]
    uv run python scripts/pipeline.py --loop [--watch 30]
    uv run python scripts/pipeline.py --export data/sft/loop_accepted.jsonl
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from workbench import app, llm, prompts  # noqa: E402
from workbench.overlap import overlap  # noqa: E402

METHOD = "judge"


class Dropped(Exception):
    pass


def call(c, role, kind, messages, step, ids):
    """One logged model call; returns (content, call_id)."""
    p = app.latest_prompt(c, kind)
    content, record = llm.chat(role, messages)
    call_id = app.log_call(c, role.lower(), p["id"], record)
    c.commit()
    if content is None:
        raise RuntimeError(f"{step} call #{call_id} failed: {record.get('error')}")
    return content.strip(), call_id


def verdict(content):
    m = re.search(r"\{.*\}", content, re.S)
    data = json.loads(m.group(0)) if m else {}
    problems = data.get("missing") or data.get("problems") or []
    return bool(data.get("pass")) and not problems, [str(x) for x in problems]


def log(c, ids, step, rnd, ok, detail, call_id):
    c.execute(
        """INSERT INTO steps (source_id, task_id, draft_id, feedback_id, revision_id, step, round, pass, detail, call_id)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            ids.get("source_id"),
            ids.get("task_id"),
            ids.get("draft_id"),
            ids.get("feedback_id"),
            ids.get("revision_id"),
            step,
            rnd,
            None if ok is None else int(ok),
            detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False),
            call_id,
        ),
    )
    c.commit()


def without_quotes(text, source, points):
    """Drop what the task supplies (quotations and phrases of its info items) before the copy check."""
    strip = lambda s: re.sub(r"[^\w]|[了的着]", "", s)  # noqa: E731  punctuation, quote marks and particles (a task fact with 了/的 added is still the task's)
    text, source = strip(text), strip(source)
    pieces = {strip(x) for x in re.split(r"[，。；：、,;:！？!?\n（）()]", "\n".join(points))}
    for piece in sorted(pieces, key=len, reverse=True):
        if len(piece) >= 4:
            text, source = text.replace(piece, ""), source.replace(piece, "")
    return text, source


def leaked_spans(feedback, draft, source, points):
    """Spans of at least LEAK_FLAG_CHARS characters the judge's suggestions share with the original but not with the draft or task."""
    flag = int(llm.setting("LEAK_FLAG_CHARS", "10"))
    d, s = without_quotes(draft, source, points)
    t, _ = without_quotes(feedback, source, points)
    while (ov := overlap(d, s, flag_chars=flag))["flagged"]:
        d, s, t = (x.replace(ov["longest"], "") for x in (d, s, t))
    out = []
    while (ov := overlap(t, s, flag_chars=flag))["flagged"]:
        out.append(ov["longest"])
        t, s = t.replace(ov["longest"], ""), s.replace(ov["longest"], "")
    return out


def strip_leaks(feedback, leaks):
    """Drop every clause of the suggestions whose punctuation-free form contains a leaked span."""
    norm = lambda x: re.sub(r"[^\w]", "", x)  # noqa: E731
    parts = re.split(r"(?<=[，。；！？])", feedback)
    return "".join(p for p in parts if not any(l in norm(p) for l in leaks))


def copied(text, draft, source, points):
    """The revision shares a long span with the source that the draft did not already share."""
    flag = int(llm.setting("OVERLAP_FLAG_CHARS", "20"))
    d, s = without_quotes(draft, source, points)
    t, _ = without_quotes(text, source, points)
    # Spans the draft already shares (task facts, names, dates) are not the suggestions' doing.
    while (ov := overlap(d, s, flag_chars=flag))["flagged"]:
        d, s, t = (x.replace(ov["longest"], "") for x in (d, s, t))
    return overlap(t, s, flag_chars=flag)["flagged"]


def targets(feedback):
    """Quoted draft phrases of each suggestion item."""
    items = [b for b in re.split(r"\n(?=\d+\. )", feedback) if re.match(r"\d+\. ", b)]
    return [qs for qs in (re.findall(r"“([^”]{4,})”", it) for it in items) if qs]


def vanished(wanted, after):
    """Items (by their quotes) that no longer appear in the new suggestion set."""
    return [qs for qs in wanted if not any(q[:8] in after for q in qs)]


def fill(c, kind, **values):
    return prompts.fill(app.latest_prompt(c, kind)["body"], **values)


def check_a(c, ids, task, text, step, rnd):
    content, call_id = call(
        c, "CHECKER_A", "check_a", [{"role": "user", "content": fill(c, "check_a", task=task, draft=text)}], step, ids
    )
    ok, problems = verdict(content)
    log(c, ids, step, rnd, ok, problems, call_id)
    return ok, problems


def run_source(source_id, reuse=None):
    """reuse = (task, draft row): skip task and writer, rerun judge and reviser on that draft."""
    c = app.conn()
    c.execute("PRAGMA busy_timeout = 30000")
    t0 = time.monotonic()
    ids = {"source_id": source_id}
    max_a, max_b = int(llm.setting("MAX_ROUNDS_A", "3")), int(llm.setting("MAX_ROUNDS_B", "3"))
    keep_items = llm.setting("KEEP_ITEMS", "on") == "on"
    src = app.one(c, "SELECT * FROM sources WHERE source_id = ?", source_id)

    if reuse:
        task, d = reuse
        ids.update(task_id=task["id"], draft_id=d["id"])
        rendered, draft = task["rendered"], d["text"]
    else:
        task = app.generate_task(app.SourceIn(source_id=source_id))
        task = app.confirm_task(task["id"])
        ids["task_id"] = task["id"]
        rendered = task["rendered"]
        draft = write(c, ids, task, rendered, src, max_a)
    return judge_and_revise(c, ids, task, rendered, draft, src, max_a, max_b, keep_items, t0)


def write(c, ids, task, rendered, src, max_a):
    # Writer <-> checker A: the writer keeps its conversation and fixes what A reports.
    messages = [{"role": "user", "content": fill(c, "draft", task=rendered)}]
    for rnd in range(1, max_a + 1):
        draft, call_id = call(c, "GENERATOR", "draft" if rnd == 1 else "pushback_a", messages, "write", ids)
        log(c, ids, "write", rnd, None, f"{len(draft)} chars", call_id)
        ok, problems = check_a(c, ids, rendered, draft, "check_a", rnd)
        if ok:
            break
        messages += [
            {"role": "assistant", "content": draft},
            {"role": "user", "content": fill(c, "pushback_a", problems="\n".join(f"- {p}" for p in problems))},
        ]
    else:
        log(c, ids, "drop", None, False, "checker A rejected every draft", None)
        raise Dropped("checker A")
    ov = overlap(draft, src["text"], flag_chars=int(llm.setting("OVERLAP_FLAG_CHARS", "20")))
    cur = c.execute(
        "INSERT INTO drafts (task_id, provider, model, text, call_id, overlap) VALUES (?, ?, ?, ?, ?, ?)",
        (
            task["id"],
            llm.provider("GENERATOR")["name"],
            llm.provider("GENERATOR")["model"],
            draft,
            call_id,
            json.dumps(ov, ensure_ascii=False),
        ),
    )
    c.commit()
    ids["draft_id"] = cur.lastrowid
    return draft


def judge_and_revise(c, ids, task, rendered, draft, src, max_a, max_b, keep_items, t0):
    # Judge <-> checker B: the judge sees the original; B checks levels, contradictions and leaks.
    messages = [{"role": "user", "content": fill(c, "judge", original=src["text"], task=rendered, draft=draft)}]
    wanted = []  # every item any earlier round had; one that vanishes stays wanted until it is back
    for rnd in range(1, max_b + 1):
        feedback, call_id = call(c, "JUDGE", "judge" if rnd == 1 else "pushback_b", messages, "judge", ids)
        log(c, ids, "judge", rnd, None, f"{len(feedback)} chars", call_id)
        content, call_id = call(
            c,
            "CHECKER_B",
            "check_b",
            [
                {
                    "role": "user",
                    "content": fill(c, "check_b", original=src["text"], task=rendered, draft=draft, feedback=feedback),
                }
            ],
            "check_b",
            ids,
        )
        ok, problems = verdict(content)
        log(c, ids, "check_b", rnd, ok, problems, call_id)
        # A fix for B must not cost the earlier items: anything that vanished goes back to the judge.
        if keep_items:
            gone = vanished(wanted, feedback)
            wanted = gone + targets(feedback)
            if rnd > 1:
                gone = [
                    f"上一版中针对“{qs[0]}”的条目在这一版里不见了；请把它放回正确的层面，问题和改法保持原样。"
                    for qs in gone
                ]
                log(c, ids, "keep_items", rnd, not gone, gone, None)
                ok, problems = ok and not gone, problems + gone
        if ok:
            break
        messages += [
            {"role": "assistant", "content": feedback},
            {"role": "user", "content": fill(c, "pushback_b", problems="\n".join(f"- {p}" for p in problems))},
        ]
    else:
        log(c, ids, "drop", None, False, "checker B rejected every suggestion set", None)
        raise Dropped("checker B")
    cur = c.execute(
        "INSERT INTO feedback (draft_id, method, author, text) VALUES (?, ?, ?, ?)",
        (ids["draft_id"], METHOD, llm.provider("JUDGE")["model"], feedback),
    )
    c.commit()
    ids["feedback_id"] = cur.lastrowid

    text, hidden = revise(c, ids, task, rendered, draft, feedback, src, max_a)
    if hidden is None and llm.setting("SCREEN", "on") in ("on", "label"):
        content, call_id = call(
            c,
            "JUDGE",
            "screen",
            [{"role": "user", "content": fill(c, "screen", original=src["text"], draft=text)}],
            "screen",
            ids,
        )
        ok, problems = verdict(content)
        log(c, ids, "screen", 1, ok, problems, call_id)
        hidden = None if ok or llm.setting("SCREEN", "on") == "label" else "screen"
    c.execute("UPDATE revisions SET hidden = ? WHERE id = ?", (hidden, ids["revision_id"]))
    c.commit()
    return hidden or "review", time.monotonic() - t0


def revise(c, ids, task, rendered, draft, feedback, src, max_a):
    """Fresh reviser: task, draft and suggestions only; checker A pushes lost information back to it.
    Returns (text, hidden) with hidden = info_lost | copy | None; the revision stays 'unchecked' until the caller sets it."""
    messages = [{"role": "user", "content": fill(c, "revise", task=rendered, draft=draft, feedback=feedback)}]
    style_on = llm.setting("STYLE_CHECK", "on") == "on"
    info_fails = (
        0  # information problems get MAX_ROUNDS_A tries of their own; style and length pushbacks do not use them up
    )
    rounds = max(max_a, int(llm.setting("STYLE_MAX_ROUNDS", "8")) if style_on else 0)
    for rnd in range(1, rounds + 1):
        text, call_id = call(c, "REVISER", "revise" if rnd == 1 else "pushback_a", messages, "revise", ids)
        if rnd == 1:
            cur = c.execute(
                "INSERT INTO revisions (feedback_id, provider, model, text, call_id, hidden) VALUES (?, ?, ?, ?, ?, 'unchecked')",
                (ids["feedback_id"], llm.provider("REVISER")["name"], llm.provider("REVISER")["model"], text, call_id),
            )
            ids["revision_id"] = cur.lastrowid
        else:
            c.execute("UPDATE revisions SET text = ?, call_id = ? WHERE id = ?", (text, call_id, ids["revision_id"]))
        c.commit()
        log(c, ids, "revise", rnd, None, f"{len(text)} chars", call_id)
        ok, problems = check_a(c, ids, rendered, text, "check_a_final", rnd)
        # Nothing the suggestions did not ask to cut may disappear from the draft either (CHECK_KEEP=off skips this).
        if llm.setting("CHECK_KEEP", "on") == "on":
            content, kid = call(
                c,
                "CHECKER_A",
                "check_keep",
                [{"role": "user", "content": fill(c, "check_keep", draft=draft, feedback=feedback, revision=text)}],
                "check_keep",
                ids,
            )
            kept, lost = verdict(content)
            log(c, ids, "check_keep", rnd, kept, lost, kid)
            ok, problems = ok and kept, problems + lost
        # A revision shorter than the task's lower length bound goes back to be filled out (LENGTH_CHECK=off skips this).
        low = min_length(task)
        short = llm.setting("LENGTH_CHECK", "on") == "on" and low and len(text) < low
        if short:
            log(c, ids, "length", rnd, False, f"{len(text)} < {low}", None)
        # Style numbers that did not move toward the human original go back to the reviser (STYLE_CHECK=off skips this).
        gaps = style_gaps(text, draft, src["text"]) if style_on else []
        if style_on:
            log(
                c,
                ids,
                "style",
                rnd,
                not gaps,
                [f"{g[0]}: 修改稿 {fmt(g[1])}, 人写 {fmt(g[2])}, 初稿 {fmt(g[3])}" for g in gaps],
                None,
            )
        if ok and not short and not gaps:
            break
        info_fails += not ok
        if info_fails >= max_a:
            break
        messages.append({"role": "assistant", "content": text})
        if not ok:
            messages.append(
                {"role": "user", "content": fill(c, "pushback_a", problems="\n".join(f"- {p}" for p in problems))}
            )
        else:
            parts = [fill(c, "pushback_length", chars=len(text), length=task["length"])] if short else []
            if gaps:
                rows = "\n".join(f"| {g[0]} | {fmt(g[1])} | {fmt(g[2])} |" for g in gaps)
                parts.append(
                    fill(c, "pushback_style", table=f"| 项目 | 你的修改稿 | 人写文章 |\n|---|---|---|\n{rows}")
                )
            messages.append({"role": "user", "content": "\n\n".join(parts)})
    if not ok:
        return text, "info_lost"
    if short:
        return text, "short"
    if gaps:
        return text, "style"
    if copied(text, draft, src["text"], task["points"]):
        log(c, ids, "copy", 1, False, "revision copies the source", None)
        return text, "copy"
    return text, None


def min_length(task):
    """Lower bound of the task's length, e.g. 1600 from '约1600—1800字'; None when it has no number."""
    nums = [int(n) for n in re.findall(r"\d+", task.get("length") or "")]
    return min(nums) if nums else None


# --- judge loop (--loop): judge -> fresh reviser on the original draft -> human T/F; F goes back to the judge ---

LEVELS = ("【段落】", "【句子】", "【词语】")


def loop_draft(c, source_id):
    """The draft the loop revises: the source's latest draft on a confirmed task."""
    row = c.execute(
        """SELECT d.* FROM drafts d JOIN tasks t ON t.id = d.task_id
                       WHERE t.source_id = ? AND t.status = 'confirmed' ORDER BY d.id DESC LIMIT 1""",
        (source_id,),
    ).fetchone()
    return dict(row) if row else None


def loop_rounds(c, draft_id):
    """Every loop round of a draft: its feedback, latest revision and the reviewer's label."""
    reviewer = llm.setting("REVIEWER", "researcher")
    out = []
    for f in c.execute("SELECT * FROM feedback WHERE draft_id = ? ORDER BY round, id", (draft_id,)).fetchall():
        # Extra samples on the same suggestions are hidden as 'sibling'; the round's revision is the latest non-sibling one.
        r = c.execute(
            "SELECT * FROM revisions WHERE feedback_id = ? ORDER BY hidden IS 'sibling', id DESC LIMIT 1", (f["id"],)
        ).fetchone()
        if (
            r and r["hidden"] == "discarded"
        ):  # round written after a false copy flag (old check counted spans the draft already had)
            continue
        # The latest verdict from any reviewer (the user, or Claude pre-screening revisions before they reach the user).
        j = (
            r
            and c.execute(
                "SELECT label FROM judgements WHERE revision_id = ? ORDER BY id DESC LIMIT 1", (r["id"],)
            ).fetchone()
        )
        out.append({"feedback": dict(f), "revision": dict(r) if r else None, "label": j["label"] if j else None})
    return out


def loop_state(rounds, cap):
    """(state, round): judge = write suggestions for this round; revise = rerun the reviser on this round's
    suggestions; waiting = revision is in the T/F queue; accepted; dropped = cap reached without T."""
    if not rounds:
        return "judge", 1
    last = rounds[-1]
    rnd, r = last["feedback"]["round"], last["revision"]
    if r is None or r["hidden"] == "unchecked":
        return "revise", rnd
    if r["hidden"] is None and last["label"] is None:
        return "waiting", rnd
    if last["label"] == 1:
        return "accepted", rnd
    return ("dropped", rnd) if rnd >= cap else ("judge", rnd + 1)


def outcome(c, rd):
    r = rd["revision"]
    if r["hidden"] == "copy":
        return "修改稿与原文有大段相同的文字（建议里很可能带出了原文的措辞），没有交给评审者。"
    if r["hidden"] == "style":
        return "修改稿的写法数字（虚词、分段等）反复修改后仍没有向人写的文章靠拢，没有交给评审者。"
    if r["hidden"] == "short":
        return f"修改稿只有 {len(r['text'])} 字，补写后仍短于写作任务要求的篇幅，没有交给评审者。"
    if r["hidden"] == "superseded":
        return (
            f"修改稿只有 {len(r['text'])} 字，明显短于写作任务要求的篇幅，而且检查步骤把建议要求删去的意象和议论又加了回来，"
            "没有交给评审者。"
        )
    if r["hidden"] == "info_lost":
        rows = c.execute(
            """SELECT detail FROM steps WHERE revision_id = ? AND step IN ('check_a_final', 'check_keep') AND pass = 0
                            ORDER BY id DESC LIMIT 2""",
            (r["id"],),
        ).fetchall()
        problems = [p for row in rows for p in json.loads(row["detail"] or "[]")]
        return "修改稿丢失或写错了信息，没有交给评审者：" + "；".join(problems)
    t, k = r["text"], 10  # the marked span in 【】 with a few characters on each side, so short marks can be located
    marks = [
        f"{t[max(0, m['start'] - k) : m['start']]}【{m['quote']}】{t[m['end'] : m['end'] + k]}".replace("\n", " ")
        for m in c.execute(
            "SELECT start, end, quote FROM marks WHERE revision_id = ? ORDER BY start, end DESC", (r["id"],)
        )
    ]
    if not marks:
        return "评审者判定：读起来不像人写的。"
    return (
        "评审者判定：读起来不像人写的。评审者在修改稿中标出了以下不好的地方（【】内是标出的文字，前后是上下文；只标位置，没有说明原因）：\n"
        + "\n".join(f"- {q}" for q in marks)
    )


def history(c, rounds):
    keep = int(llm.setting("JUDGE_HISTORY", "0"))
    shown = rounds[-keep:] if keep else rounds
    return "\n\n".join(
        f"〔第 {rd['feedback']['round']} 轮〕\n【建议】\n{rd['feedback']['text']}\n\n【修改稿】（{len(rd['revision']['text'])} 字）\n{rd['revision']['text']}\n\n【结果】{outcome(c, rd)}"
        for rd in shown
    )


STYLE_ROWS = [
    ("“了”（每千字）", lambda s, n: s.count("了") / n),
    ("“的”（每千字）", lambda s, n: s.count("的") / n),
    ("“着”（每千字）", lambda s, n: s.count("着") / n),
    ("“也”（每千字）", lambda s, n: s.count("也") / n),
    ("“不是”（每千字）", lambda s, n: s.count("不是") / n),
    ("“呢”“吗”“吧”（每千字）", lambda s, n: sum(s.count(x) for x in "呢吗吧") / n),
    ("问句数", lambda s, n: s.count("？")),
    ("省略号数", lambda s, n: s.count("……")),
    ("感叹号数", lambda s, n: s.count("！")),
    ("逗号（每千字）", lambda s, n: s.count("，") / n),
    ("每句逗号数", lambda s, n: s.count("，") / max(len(re.findall(r"[。！？]", s)), 1)),
]


def style_metrics(t):
    """Measured style of one text (long quotations and the title removed), in the order of style_labels()."""
    s = re.sub(r"“[^”]{25,}”", "", t)
    n = max(len(s), 1) / 1000
    paras = [p for p in s.split("\n") if p.strip() and not p.lstrip().startswith("#")]
    split = lambda x: [y for y in re.split(r"[。！？]", x) if y.strip()]  # noqa: E731
    sents = split("\n".join(paras))
    clauses = [y for y in re.split(r"[，。；：！？、]", "".join(paras)) if y.strip()]
    return [f(s, n) for _, f in STYLE_ROWS] + [
        len(paras),
        sum(len(split(p)) == 1 for p in paras),
        len(sents) / max(len(paras), 1),
        sum(map(len, sents)) / max(len(sents), 1),
        sum(map(len, clauses)) / max(len(clauses), 1),
    ]


def style_labels():
    return [r[0] for r in STYLE_ROWS] + [
        "段落数",
        "一句成段的段落数",
        "平均每段句数",
        "平均句长（字）",
        "平均分句长（字）",
    ]


def fmt(v):
    return f"{v:.1f}" if isinstance(v, float) else str(v)


# Measures the reviser must move toward the human original (STYLE_CHECK); each must end closer than the draft was.
STYLE_CHECKED = [
    "“了”（每千字）",
    "“的”（每千字）",
    "“着”（每千字）",
    "“也”（每千字）",
    "“不是”（每千字）",
    "问句数",
    "逗号（每千字）",
    "每句逗号数",
]
# Paragraph counts are not checked or shown: matching them made revisers chop transitions into their own paragraphs.
PARA_LABELS = {"段落数", "一句成段的段落数", "平均每段句数"}


def style_gaps(text, draft, original):
    """Checked measures where the revision is not closer to the original than the draft: [(label, revision, original, draft)]."""
    labels, r, d, o = style_labels(), style_metrics(text), style_metrics(draft), style_metrics(original)
    out = []
    for lab in STYLE_CHECKED:
        i = labels.index(lab)
        if abs(r[i] - o[i]) >= abs(d[i] - o[i]) and abs(r[i] - o[i]) > 0.05:
            out.append((lab, r[i], o[i], d[i]))
    return out


def style_table(texts):
    """Measured style of each text (long quotations removed): particles, connectives, questions, paragraphing, sentence length."""
    cols = {name: style_metrics(t) for name, t in texts}
    labels = style_labels()
    head = "| 项目 | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1)
    rows = [
        f"| {lab} | " + " | ".join(fmt(v[i]) for v in cols.values()) + " |"
        for i, lab in enumerate(labels)
        if lab not in PARA_LABELS
    ]
    return head + "\n" + "\n".join(rows)


def loop_judge(c, ids, src, rendered, draft, rounds, rnd):
    """Suggestions for the original draft; later rounds see every earlier set, its revision and result."""
    kind = "judge" if rnd == 1 else "judge_retry"
    texts = [("原文（人写）", src["text"]), ("初稿", draft)] + [
        (f"第{rd['feedback']['round']}轮修改稿", rd["revision"]["text"]) for rd in rounds if rd["revision"]
    ]
    messages = [
        {
            "role": "user",
            "content": fill(
                c,
                kind,
                original=src["text"],
                task=rendered,
                draft=draft,
                history=history(c, rounds),
                notebook=notebook(c)["text"],
                style=style_table(texts),
            ),
        }
    ]
    points = json.loads(app.one(c, "SELECT points FROM tasks WHERE id = ?", ids["task_id"])["points"] or "[]")
    tries = max(int(llm.setting("MAX_ROUNDS_B", "3")), int(llm.setting("LEAK_MAX_ROUNDS", "8")))
    for attempt in range(1, tries + 1):
        feedback, call_id = call(c, "JUDGE", kind, messages, "loop_judge", ids)
        pos = [feedback.find(lv) for lv in LEVELS]
        ok = all(x >= 0 for x in pos) and pos == sorted(pos)
        log(
            c, ids, "loop_judge", rnd, ok, f"{len(feedback)} chars" if ok else "levels missing or out of order", call_id
        )
        # The writer never sees the original, and neither will the trained policy: no wording of it may reach the suggestions.
        leaks = leaked_spans(feedback, draft, src["text"], points) if ok else []
        if leaks:
            log(c, ids, "leak", rnd, False, leaks, None)
        if ok and not leaks:
            return feedback
        if ok and attempt == tries:  # last resort: cut the clauses that still carry the original's wording
            cut = strip_leaks(feedback, leaks)
            log(c, ids, "leak_cut", rnd, True, leaks, None)
            return cut
        fix = (
            "请按【段落】【句子】【词语】三个层面、按这个顺序输出完整的修改建议，某个层面没有问题就写“无”。不要输出其他说明。"
            if not ok
            else "这份建议里出现了原文的措辞："
            + "；".join(f"“{x}”" for x in leaks)
            + "。修改者看不到原文，建议里不能引用、转述或暗示原文的句子、措辞和原文独有的景物细节；只能描述写法上的差别。"
            "请删去这些内容，改成不依赖原文的说法，输出完整的修改建议，不要输出其他说明。"
        )
        messages += [{"role": "assistant", "content": feedback}, {"role": "user", "content": fix}]
    raise RuntimeError(f"judge round {rnd}: suggestions never had the three levels")


NOTEBOOK_LOCK = threading.Lock()


def notebook(c):
    row = c.execute("SELECT * FROM notebook ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else {"text": "（暂无）", "judgement_id": 0}


def cases(c, rows):
    """New verdicts grouped by source: original and draft once, then each round's suggestions, revision and label."""
    out, last = [], None
    for r in rows:
        if r["source_id"] != last:
            out.append(
                f"=== 文章 {r['source_id']}（{prompts.REGISTER_NAMES[r['register']]}）\n【原文】\n{r['original']}\n\n【初稿】\n{r['draft']}"
            )
            last = r["source_id"]
        out.append(
            f"〔案例 #{r['revision_id']}〕\n【修改建议】\n{r['feedback']}\n\n"
            f"【修改稿】（初稿 {len(r['draft'])} 字，修改稿 {len(r['revision'])} 字，为初稿的 {len(r['revision']) * 100 // len(r['draft'])}%）\n{r['revision']}\n\n"
            f"【判定】{'通过' if r['label'] else '不通过'}"
        )
    return "\n\n".join(out)


def absorb(c):
    """Fold every loop verdict the notebook has not seen into it, in batches of about NOTEBOOK_BATCH_CHARS."""
    reviewer = llm.setting("REVIEWER", "researcher")
    rows = c.execute(
        """SELECT j.id, j.label, r.id AS revision_id, r.text AS revision, f.text AS feedback, d.text AS draft,
                               s.source_id, s.register, s.text AS original
                        FROM judgements j JOIN revisions r ON r.id = j.revision_id JOIN feedback f ON f.id = r.feedback_id
                        JOIN drafts d ON d.id = f.draft_id JOIN tasks t ON t.id = d.task_id JOIN sources s ON s.source_id = t.source_id
                        WHERE f.method = 'loop' AND j.reviewer = ? AND j.id > ? ORDER BY j.id""",
        (reviewer, notebook(c)["judgement_id"]),
    ).fetchall()
    budget, limit = int(llm.setting("NOTEBOOK_BATCH_CHARS", "60000")), llm.setting("NOTEBOOK_CHARS", "3000")
    batches, cur, size = [], [], 0
    for r in rows:
        n = len(r["revision"]) + len(r["feedback"]) + len(r["original"]) + len(r["draft"])
        if cur and size + n > budget:
            batches.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += n
    if cur:
        batches.append(cur)
    for batch in batches:
        content = fill(
            c,
            "notebook",
            notebook=notebook(c)["text"],
            cases=cases(c, sorted(batch, key=lambda r: (r["source_id"], r["id"]))),
            limit=limit,
        )
        text, call_id = call(c, "JUDGE", "notebook", [{"role": "user", "content": content}], "notebook", {})
        last = max(r["id"] for r in batch)
        c.execute("INSERT INTO notebook (text, judgement_id, call_id) VALUES (?, ?, ?)", (text, last, call_id))
        log(c, {}, "notebook", None, True, f"{len(batch)} verdicts, {len(text)} chars", call_id)
        print(time.strftime("%H:%M:%S"), f"notebook: absorbed {len(batch)} verdicts -> {len(text)} chars", flush=True)


def loop_step(source_id, cap):
    """Advance one source by at most one round. Returns its state afterwards."""
    c = app.conn()
    c.execute("PRAGMA busy_timeout = 30000")
    max_a = int(llm.setting("MAX_ROUNDS_A", "3"))
    src = app.one(c, "SELECT * FROM sources WHERE source_id = ?", source_id)
    ids = {"source_id": source_id}
    d = loop_draft(c, source_id)
    if d is None:
        task = app.confirm_task(app.generate_task(app.SourceIn(source_id=source_id))["id"])
        ids["task_id"] = task["id"]
        write(c, ids, task, task["rendered"], src, max_a)
        d = loop_draft(c, source_id)
    task = app.task_dict(app.one(c, "SELECT * FROM tasks WHERE id = ?", d["task_id"]))
    ids.update(task_id=task["id"], draft_id=d["id"])
    rounds = loop_rounds(c, d["id"])
    state, rnd = loop_state(rounds, cap)
    if state == "judge":
        with NOTEBOOK_LOCK:
            absorb(c)  # every verdict so far reaches the notebook before the judge writes this round
        feedback = loop_judge(c, ids, src, task["rendered"], d["text"], rounds, rnd)
        cur = c.execute(
            "INSERT INTO feedback (draft_id, method, author, text, round) VALUES (?, 'loop', ?, ?, ?)",
            (d["id"], llm.provider("JUDGE")["model"], feedback, rnd),
        )
        c.commit()
        ids["feedback_id"] = cur.lastrowid
    elif state == "revise":
        f = rounds[-1]["feedback"]
        feedback, ids["feedback_id"] = f["text"], f["id"]
    else:
        return state, rnd
    _, hidden = revise(c, ids, task, task["rendered"], d["text"], feedback, src, max_a)
    c.execute("UPDATE revisions SET hidden = ? WHERE id = ?", (hidden, ids["revision_id"]))
    c.commit()
    return loop_state(loop_rounds(c, d["id"]), cap)


def export_accepted(c, path):
    """One line per accepted source: task, original draft, the accepted suggestions and revision."""
    n = 0
    with open(path, "w", encoding="utf-8") as out:
        for s in c.execute("SELECT * FROM sources WHERE status = 'pilot' ORDER BY register, sample_rank").fetchall():
            d = loop_draft(c, s["source_id"])
            rounds = loop_rounds(c, d["id"]) if d else []
            if not rounds or rounds[-1]["label"] != 1:
                continue
            t = app.task_dict(app.one(c, "SELECT * FROM tasks WHERE id = ?", d["task_id"]))
            last = rounds[-1]
            out.write(
                json.dumps(
                    {
                        "source_id": s["source_id"],
                        "register": s["register"],
                        **{k: t[k] for k in ("topic", "purpose", "form", "length", "points")},
                        "draft": d["text"],
                        "feedback": last["feedback"]["text"],
                        "revision_id": last["revision"]["id"],
                        "revision": last["revision"]["text"],
                        "round": last["feedback"]["round"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            n += 1
    return n


def run_loop(ids, workers, cap, watch):
    """Advance every source that is not waiting on a verdict; with --watch, keep going as verdicts arrive."""
    last = None
    while True:
        states = {}
        with ThreadPoolExecutor(workers) as ex:
            futures = {ex.submit(loop_step, sid, cap): sid for sid in ids}
            for f in as_completed(futures):
                sid = futures[f]
                try:
                    state, rnd = f.result()
                except Exception as e:  # noqa: BLE001  keep going; the next pass retries this source
                    state, rnd = "error", None
                    print(f"{sid}: ERROR {getattr(e, 'detail', e)}", flush=True)
                states[sid] = (state, rnd)
        counts = {}
        for state, _ in states.values():
            counts[state] = counts.get(state, 0) + 1
        if counts != last:
            rounds = [r for _, r in states.values() if r]
            print(time.strftime("%H:%M:%S"), counts, f"max round {max(rounds, default=0)}", flush=True)
            last = counts
        if any(s in ("judge", "revise") for s, _ in states.values()):
            continue  # a revision that never reached review goes straight back to the judge
        if not watch or all(s in ("accepted", "dropped") for s, _ in states.values()):
            return
        time.sleep(watch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--register", choices=app.REGISTERS)
    ap.add_argument("--limit", type=int, help="per register")
    ap.add_argument("--source", nargs="+", help="only these source ids (with --rejudge)")
    ap.add_argument(
        "--rejudge",
        nargs="+",
        metavar="HIDDEN",
        help="rerun judge and reviser on the drafts of revisions with these hidden values ('none' = in review); "
        "a finished rerun sets the old revision's hidden = 'superseded'",
    )
    ap.add_argument(
        "--loop",
        action="store_true",
        help="judge loop: suggestions -> fresh revision -> human T/F, F back to the judge",
    )
    ap.add_argument(
        "--watch", type=float, metavar="SECONDS", help="with --loop: keep running, checking for new verdicts this often"
    )
    ap.add_argument("--export", metavar="PATH", help="write accepted loop triples as JSONL and exit")
    args = ap.parse_args()
    os.chdir(app.ROOT)
    llm.load_env()
    c = app.conn()
    app.db.init(c, prompts.DEFAULTS)  # new prompt kinds and columns without starting the workbench
    if args.export:
        print(f"{export_accepted(c, args.export)} accepted sources -> {args.export}")
        return
    if args.loop:
        rows = c.execute(
            "SELECT source_id, register FROM sources WHERE status = 'pilot' ORDER BY register, sample_rank"
        ).fetchall()
        ids, per = [], {}
        for r in rows:
            if (args.register in (None, r["register"])) and (not args.source or r["source_id"] in args.source):
                per[r["register"]] = per.get(r["register"], 0) + 1
                if args.limit is None or per[r["register"]] <= args.limit:
                    ids.append(r["source_id"])
        cap = int(llm.setting("MAX_ROUNDS_JUDGE", "200"))
        print(f"{len(ids)} sources, {args.workers} workers, cap {cap} rounds", flush=True)
        run_loop(ids, args.workers, cap, args.watch)
        return
    ids, reuse = [], {}
    if args.rejudge:
        want = [h for h in args.rejudge if h != "none"]
        rows = c.execute(
            f"""SELECT r.id AS rid, t.source_id, t.id AS tid, d.id AS did, d.text FROM revisions r
                             JOIN feedback f ON f.id = r.feedback_id JOIN drafts d ON d.id = f.draft_id JOIN tasks t ON t.id = d.task_id
                             JOIN sources s ON s.source_id = t.source_id
                             WHERE s.status = 'pilot' AND (s.register = ? OR ? IS NULL)
                               AND ({"r.hidden IS NULL" if "none" in args.rejudge else "0"} OR r.hidden IN ({",".join("?" * len(want)) or "NULL"}))""",
            (args.register, args.register, *want),
        ).fetchall()
        for r in rows:
            t = app.task_dict(app.one(c, "SELECT * FROM tasks WHERE id = ?", r["tid"]))
            if not args.source or r["source_id"] in args.source:
                reuse[r["source_id"]] = (t, {"id": r["did"], "text": r["text"]}, r["rid"])
        ids = list(reuse)[: args.limit]
    else:
        for reg in [args.register] if args.register else app.REGISTERS:
            rows = c.execute(
                "SELECT source_id FROM sources WHERE status = 'pilot' AND register = ? ORDER BY sample_rank", (reg,)
            ).fetchall()
            done = {
                r[0]
                for r in c.execute(
                    "SELECT DISTINCT source_id FROM steps WHERE step IN ('drop') OR revision_id IS NOT NULL"
                )
            }
            ids += [r[0] for r in rows if r[0] not in done][: args.limit]
    print(f"{len(ids)} sources, {args.workers} workers", flush=True)
    outcomes = {}
    with ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(run_source, sid, reuse[sid][:2] if sid in reuse else None): sid for sid in ids}
        for i, f in enumerate(as_completed(futures), 1):
            sid = futures[f]
            try:
                outcome, secs = f.result()
                if sid in reuse:  # the new revision replaces the old one in review
                    c.execute("UPDATE revisions SET hidden = 'superseded' WHERE id = ?", (reuse[sid][2],))
                    c.commit()
                print(f"[{i}/{len(ids)}] {sid}: {outcome} ({secs:.0f}s)", flush=True)
            except Dropped as e:
                outcome = f"dropped by {e}"
                print(f"[{i}/{len(ids)}] {sid}: {outcome}", flush=True)
            except Exception as e:  # noqa: BLE001  keep going; a rerun retries this source
                outcome = "error"
                print(f"[{i}/{len(ids)}] {sid}: ERROR {getattr(e, 'detail', e)}", flush=True)
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
    print("done:", outcomes, flush=True)


if __name__ == "__main__":
    main()
