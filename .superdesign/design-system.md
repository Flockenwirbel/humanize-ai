# Design system — 工作台 (humanize-ai labeling workbench)

## Product context
A private, single-user labeling tool (Chinese UI, zh-CN) for a research project on making AI-written Chinese prose read as human-written. One reviewer uses it for long sessions on a laptop (1440×900), mostly by keyboard. The core job: read Chinese text closely and give a fast verdict.

Key screens:
- 段落对比 desk: two versions of the same paragraph (左 / 右), differing in one sentence. The reviewer picks 左边更好 / 差不多 / 右边更好 (keys 1 / = / 2), can toggle a character-level diff highlight (H) and undo (⌫). Progress "3 / 25" with an estimate of minutes left. A break reminder after 25 minutes.
- 写法归类: one group of short clauses per screen, verdict with 3 buttons.
- 标注 list: the sets waiting to be labeled, each with progress and a start button.
- 进度 (stats tables) and 后台 (back office: corpus, tasks, drafts, settings).

JTBD: read two paragraphs comfortably, see what differs, decide, move on — hundreds of times without fatigue.

## Visual direction: light, crisp editorial
Like a well-made reading app or a printed literary page. White paper, high-contrast ink, generous margins, one strong accent. Calm, precise, no decoration for its own sake.

### Color
- --paper #fbfaf7 (page)
- --surface #ffffff (reading cards)
- --ink #1a1a18 (primary text, ≥ 15:1 on paper)
- --ink-2 #55534e (secondary text; must stay ≥ 7:1 — never pale grey)
- --ink-3 #8a877f (tertiary meta only, never for instructions)
- --rule #e6e3dc (hairlines), --rule-strong #cfcbc1
- --accent #b4321e (朱 vermilion — the ONE accent: primary action, current place, verdict stamps)
- --accent-wash #f8e9e5
- --diff #fff1b8 (character diff highlight, like a highlighter pen)
- --ok #2f6b4f (done/pass, used sparingly)
No gradients, no other hues.

### Typography
- Reading text: "Noto Serif SC", "Source Han Serif SC", "Songti SC", serif — 19px, line-height 1.95, letter-spacing .02em, measure ≤ 32em.
- UI: -apple-system, "PingFang SC", "Hiragino Sans GB", sans-serif — 14–15px.
- Screen title: serif 22–24px, weight 600.
- Numbers: tabular-nums.
- Fonts will be bundled locally (the app must work offline).

### Space, shape, depth
- 8px grid; page side padding 40px; max content width 1280px.
- Radius 6px for cards and buttons, 4px for inputs/kbd.
- Cards: white surface + 1px --rule border; at most a very soft shadow (0 1px 2px rgb(0 0 0 / .04)).
- Hairline dividers instead of boxes wherever possible.

### Components
- Primary button: vermilion fill, white text. Secondary: white with --rule-strong border, ink text. Text button: ink-2, underline on hover.
- Verdict buttons on review screens are the strongest element on the page: large (≥ 56px tall), labeled in words, with their keyboard key shown in a kbd chip.
- kbd chip: 1px border, 4px radius, sans 12px.
- Progress: thin 4px bar (accent on rule), plus "12 / 25" and "约 9 分钟".

### Motion
Minimal: 150ms color/opacity transitions; a brief stamp/press feedback on verdict. Respect prefers-reduced-motion.

### Requirements
- All UI text in Simplified Chinese.
- Keyboard-first; every action shows its key.
- Contrast of every instruction/secondary text ≥ 7:1.
