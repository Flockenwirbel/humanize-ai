# Extractable components

## TopBar
- Source: `workbench/static/index.html:13:21` + style.css `.top`, `#rooms`
- Category: layout
- Description: sticky top bar — brand 工作台, room tabs 标注/进度/后台, busy indicator
- Extractable props: activeRoom (string, default "label")
- Hardcoded: labels, CSS

## ReviewActionBar
- Source: `workbench/static/app.js:738:751` + style.css `.desk`, `.seals`
- Category: layout
- Description: fixed bottom bar on review screens — keyboard hints left, verdict buttons right
- Extractable props: none (content differs per screen; keep inline)
