# Layouts

Single-page app shell in `workbench/static/index.html` (141 lines). Sections are `<section id=…>` toggled by `show(tab)` in `app.js`; hash routes `#/label`, `#/patterns`, `#/desk/<set>`, `#/stats`, `#/corpus`, `#/tasks`, `#/drafts`, `#/oracle`, `#/loop`, `#/pair`, `#/settings`.

## App shell
- Sticky top bar `.top`: brand "工作台" (serif, bold) + three "rooms" tabs 标注 / 进度 / 后台 (underline active) + `#busy` pulse indicator at right.
- `#subnav` (only in 后台 room): 语料, 写作任务, 初稿, Oracle 改写, 整篇判定, 整篇比较, 设置 — each with a count `<em>`.
- `<main>` max-width 1360px.
- Review screens (desk, patterns, loop, pair) add a fixed bottom action bar `.desk` with keyboard hints left and verdict buttons right.
- `#toast` bottom-left; `<dialog id="dlg">` for details.

Full source: `workbench/static/index.html`.
