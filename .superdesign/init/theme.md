# Theme — 工作台 (humanize-ai workbench)

Vanilla HTML/CSS/JS (FastAPI serves `workbench/static/`). No framework, no Tailwind, no component library. Chinese UI (zh-CN).

## Part 1 — Token summary (current, "稿纸 desk")

Light (`:root`):
- --paper #eef1ec (page bg), --sheet #f6f7f3 (cards/manuscript sheets), --wash #e5ebe5 (quiet panels, selection)
- --ink #3b4741 (text), --ink-soft #77847d (secondary text)
- --grid #c8d8cd (borders, 稿纸 rule), --grid-faint #e3ebe5 (row dividers)
- --green #5a8a72 (actions, current place), --moss #5f8a66 (pass)
- --zhu #b36a5e (verdicts/rejections/flags, 朱批 red), --zhu-wash #f0e2de
- --on-accent #f6f7f3

Dark (`prefers-color-scheme: dark`): paper #222926, sheet #28302c, wash #2d3632, ink #c3ccc6, ink-soft #8a968f, grid #3c4a43, grid-faint #313b36, green #8fb59f, zhu #c9907f, zhu-wash #3d302c, moss #94b69b.

Fonts: serif "Noto Serif SC" (Google Fonts) → Source Han Serif SC → Songti SC (reading text, titles); sans -apple-system / PingFang SC (UI).
Type: body 15px/1.6 sans; reading prose 17–18px serif, line-height 2–2.1; room title 26px serif 700; notes 13px ink-soft; meta 12.5px.
Radius 3px (controls), 2–6px (sheets), 10px (seal buttons). Shadows: almost none. Max content width 1360px, page padding 24px 28px.
Breakpoints: 860px (split/two-column → one column), 600px.

## Part 2 — Raw source

Full stylesheet: `workbench/static/style.css` (225 lines) — pass it whole as context.
