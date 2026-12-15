# Routes (hash routes inside one page)

Room 标注 (labeling — the main daily use):
- `#/label` — list of labeling sets (`loadLabel`, app.js:662). Each row: title, one-line description, cell progress bar, "done/total", est. minutes left, 开始/继续 button.
- `#/patterns` — 写法归类 (`renderPattern`, app.js:809): one probe pattern group per screen; two cards "最典型的" / "随手抽的" with numbered short clauses; optional note input; bottom bar with 3 verdict buttons (keys 1/2/3) and ←/→ navigation.
- `#/desk/<set>` — 段落对比 (`loadDesk`, app.js:720): two versions of the same paragraph side by side (左/右), only one sentence differs; H toggles diff highlight; bottom bar with 左/平/右 seal buttons (keys 1, =, 2), ⌫ undo; 25-min break banner.

Room 进度: `#/stats` (`loadStats`, app.js:581) — tables: per-set progress, pipeline counts per register, review results.

Room 后台 (back office): `#/corpus`, `#/tasks` (list + source text + task form, 3 columns), `#/drafts`, `#/oracle`, `#/loop`, `#/pair`, `#/settings` (model status, prompt versions editor, call log).
