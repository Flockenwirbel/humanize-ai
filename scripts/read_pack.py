"""Peer-reader pack for the blind single-text read (2026-12-16). One self-contained HTML file with the same 20 texts as /read
(data/arms/read/items.json), shuffled per reader, answers kept in the browser, results downloaded as a JSON file to send back.

usage: python scripts/read_pack.py build                 -> data/arms/read/pack/盲读.html
       python scripts/read_pack.py merge FILE.json ...   -> per reader and pooled pass rates by student (uses key.json)
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data/arms/read")

PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>盲读：这篇像真人写的吗？</title>
<style>
  body { font-family: -apple-system, "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; color: #222; background: #fafaf7; }
  .bar { display: flex; justify-content: space-between; color: #666; font-size: 14px; margin-bottom: 1rem; }
  .text { background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 1.4rem 1.6rem; font-size: 17px; line-height: 1.9; white-space: pre-wrap; }
  .intro { background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 1.2rem 1.6rem; line-height: 1.8; }
  .q { margin: 1.2rem 0 .6rem; font-size: 16px; }
  button { font-size: 16px; padding: .55rem 1.4rem; margin: 0 .6rem .4rem 0; border: 1px solid #888; border-radius: 5px; background: #fff; cursor: pointer; }
  button.on { background: #333; color: #fff; border-color: #333; }
  button.go { background: #2d6a4f; color: #fff; border-color: #2d6a4f; }
  button:disabled { background: #aaa; border-color: #aaa; color: #fff; cursor: default; }
  textarea, input { width: 100%; box-sizing: border-box; font-size: 15px; padding: .5rem; border: 1px solid #ccc; border-radius: 5px; }
  textarea { height: 4.5rem; margin-top: .6rem; }
  .hide { display: none; }
</style>
</head>
<body>
<div id="start" class="intro">
  <p><b>请帮忙读 20 篇短文。</b>每篇是一篇知乎回答或报纸副刊散文。有的可能是真人写的，有的可能是AI写的或改写的。</p>
  <p>请按平时读文章的感觉判断：<b>这篇读起来像真人写的吗？</b>不用查资料，不用逐句挑错；读完凭整体感觉选“像”或“不像”。备注可不填。</p>
  <p>大约需要 30–40 分钟，可以中途关掉，下次用同一个浏览器打开会接着读。读完后点“下载结果”，把下载的文件发回给我。</p>
  <p>怎么称呼你（只用来区分不同读者）：</p>
  <input id="who" placeholder="昵称">
  <p><button class="go" id="begin">开始</button></p>
</div>
<div id="main" class="hide">
  <div class="bar"><span id="reg"></span><span id="prog"></span></div>
  <div class="text" id="text"></div>
  <div class="q">这篇读起来像真人写的吗？</div>
  <div><button id="yes">像真人写的</button><button id="no">不像</button></div>
  <textarea id="note" placeholder="备注（可不填）：哪里让你觉得像或不像"></textarea>
  <p><button class="go" id="send" disabled>下一篇</button><button id="back">上一篇</button></p>
</div>
<div id="end" class="intro hide">
  <p><b>读完了，谢谢！</b>请点下面的按钮下载结果文件，然后把文件发回给我。</p>
  <p><button class="go" id="dl">下载结果</button><button id="review">回去修改</button></p>
</div>
<script>
const ITEMS = __ITEMS__;
const REG = { essay: "报纸副刊散文", zhihu: "知乎回答" };
const K = "blindread-v1";
const $ = (id) => document.getElementById(id);
let S = JSON.parse(localStorage.getItem(K) || "null");
function save() { localStorage.setItem(K, JSON.stringify(S)); }
function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function show(id) { ["start", "main", "end"].forEach((x) => $(x).classList.toggle("hide", x !== id)); }
function render() {
  if (S.pos >= ITEMS.length) { show("end"); return; }
  show("main");
  const it = ITEMS[S.order[S.pos]], a = S.ans[it.n] || {};
  $("reg").textContent = REG[it.register] || it.register;
  $("prog").textContent = `第 ${S.pos + 1} / ${ITEMS.length} 篇`;
  $("text").textContent = it.text;
  $("note").value = a.note || "";
  $("yes").classList.toggle("on", a.human === true);
  $("no").classList.toggle("on", a.human === false);
  $("send").disabled = a.human === undefined;
  $("back").disabled = S.pos === 0;
  window.scrollTo(0, 0);
}
function cur() { return ITEMS[S.order[S.pos]].n; }
function pick(v) { S.ans[cur()] = { ...(S.ans[cur()] || {}), human: v, note: $("note").value }; save(); render(); }
$("yes").onclick = () => pick(true);
$("no").onclick = () => pick(false);
$("note").oninput = () => { if (S.ans[cur()]) { S.ans[cur()].note = $("note").value; save(); } };
$("send").onclick = () => { S.pos++; save(); render(); };
$("back").onclick = () => { if (S.pos > 0) { S.pos--; save(); render(); } };
$("review").onclick = () => { S.pos = ITEMS.length - 1; save(); render(); };
$("begin").onclick = () => {
  const who = $("who").value.trim();
  if (!who) { $("who").focus(); return; }
  S = { who, order: shuffle(ITEMS.map((_, i) => i)), pos: 0, ans: {}, started: new Date().toISOString() };
  save(); render();
};
$("dl").onclick = () => {
  const out = { who: S.who, started: S.started, finished: new Date().toISOString(), order: S.order.map((i) => ITEMS[i].n),
    answers: ITEMS.map((it) => ({ n: it.n, ...(S.ans[it.n] || {}) })) };
  const url = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], { type: "application/json" }));
  const a = document.createElement("a"); a.href = url; a.download = `盲读结果_${S.who}.json`; a.click();
};
if (S) render(); else show("start");
</script>
</body>
</html>
"""


def build():
    items = json.load(open(f"{D}/items.json", encoding="utf-8"))
    os.makedirs(f"{D}/pack", exist_ok=True)
    out = f"{D}/pack/盲读.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)))
    print(out, len(items), "texts")


def merge(files):
    key = json.load(open(f"{D}/key.json", encoding="utf-8"))
    pool = {"K-r10": [0, 0], "SFT": [0, 0]}
    for p in files:
        r = json.load(open(p, encoding="utf-8"))
        per = {"K-r10": [0, 0], "SFT": [0, 0]}
        for a in r["answers"]:
            if "human" not in a:
                continue
            arm = key[a["n"]]["arm"]
            for t in (per, pool):
                t[arm][0] += a["human"]
                t[arm][1] += 1
        print(r["who"], "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in per.items()))
    print("pooled", "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in pool.items()))
    sol = {a: sum(x["usable"] for x in key if x["arm"] == a) for a in pool}
    print("Sol usable on the same texts", "  ".join(f"{k} {v}/10" for k, v in sol.items()))


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else merge(sys.argv[2:])
