# Components

No component library. UI is rendered by template-string helpers in `workbench/static/app.js`.

`workbench/static/app.js:10:13` — `meta(items)`, `tag(cls, text)`: small grey metadata spans; status words with a colored dot (`.tag.pass/.fail/.pending/...`).
`workbench/static/app.js:16:34` — `prose(text)`: paragraphs with 2em indent in serif.
`workbench/static/app.js:657:661` — `cells(done,total)`: progress bar drawn as a strip of manuscript-paper cells; `minutesLeft`.

```js
function cells(done, total) {  // progress drawn as a strip of manuscript-paper cells
  const p = total ? done / total : 0;
  return `<span class="cells" role="img" aria-label="完成 ${done} / ${total}" style="--p:${p}"></span>`;
}
```

Buttons: default (bordered sheet), `.primary` (green fill), `.quiet` (green text link), `.danger` (red text), `.link`. `.seal` = 64px square verdict stamp (左/平/右) that animates "stamped" in 朱 red.
Index list `.index .row` (selected = left green border + wash bg). Sheets `.sheet`, `.sheet.manuscript`. Tables: hairline rows, tabular nums.
