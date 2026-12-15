const $ = (s) => document.querySelector(s);
const REG = { news: "新闻", zhihu: "知乎", essay: "副刊散文" };
const STATUS = {
  candidate: "候选",
  pilot: "pilot",
  rejected: "已剔除",
  pending: "待确认",
  confirmed: "已确认",
  superseded: "旧版本",
};
const state = { task: null, draft: null, oracle: null };

function esc(s) {
  return String(s ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
}
// Separate metadata items by spacing rather than joined strings.
function meta(items) {
  return `<span class="meta">${items
    .filter((x) => x !== null && x !== undefined && x !== "")
    .map((x) => `<span>${x}</span>`)
    .join("")}</span>`;
}
function tag(cls, text) {
  return `<span class="tag ${cls}">${text}</span>`;
}

// Text as paragraphs. Optional [start, end) span is marked as copied wording.
function prose(text, span) {
  const s = String(text ?? "");
  let out = "";
  let pos = 0;
  for (const para of s.split("\n")) {
    const a = pos,
      b = pos + para.length;
    pos = b + 1;
    if (!para.trim()) continue;
    let html = "";
    if (span) {
      const from = Math.max(span[0], a),
        to = Math.min(span[1], b);
      if (from < to) {
        html = esc(s.slice(a, from)) + `<mark>${esc(s.slice(from, to))}</mark>` + esc(s.slice(to, b));
      } else html = esc(para);
    } else html = esc(para);
    out += `<p>${html}</p>`;
  }
  return `<div class="prose">${out}</div>`;
}

let pending = 0;
async function api(path, body) {
  pending++;
  $("#busy").hidden = false;
  try {
    const res = await fetch(
      path,
      body === undefined
        ? {}
        : {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          },
    );
    const data = await res.json().catch(() => ({}));
    if (!res.ok)
      throw new Error(
        data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : res.statusText,
      );
    return data;
  } finally {
    if (--pending === 0) $("#busy").hidden = true;
  }
}

let toastTimer;
function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = err ? "err" : "";
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), err ? 9000 : 3000);
}
function fail(e) {
  toast(e.message, true);
}
function dialog(html) {
  $("#dlg-body").innerHTML = html;
  $("#dlg").showModal();
}

// --- rooms (标注 / 进度 / 后台), tabs and back-office counts ---------------------------------

const loaders = {
  label: loadLabel,
  desk: loadDesk,
  patterns: loadPatterns,
  subpatterns: loadSub,
  solflag: loadSolflag,
  corpus: loadCorpus,
  tasks: loadTasks,
  drafts: loadDrafts,
  oracle: loadOracle,
  loop: loadLoop,
  pair: loadPair,
  stats: loadStats,
  settings: loadSettings,
};
const ROOM = {
  label: "label",
  desk: "label",
  patterns: "label",
  subpatterns: "label",
  solflag: "label",
  loop: "back",
  pair: "back",
  stats: "progress",
  corpus: "back",
  tasks: "back",
  drafts: "back",
  oracle: "back",
  settings: "back",
};
const ROOM_HOME = { label: "label", progress: "stats", back: "corpus" };
let lastBack = "corpus";
function show(tab) {
  const room = ROOM[tab];
  if (room === "back") lastBack = tab;
  document.querySelectorAll("main > section").forEach((s) => (s.hidden = s.id !== tab));
  document.querySelectorAll("#rooms button").forEach((b) => b.classList.toggle("active", b.dataset.room === room));
  document.querySelectorAll("#subnav button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $("#subnav").hidden = room !== "back";
  document.body.classList.toggle(
    "reviewing",
    ["loop", "pair", "desk", "patterns", "subpatterns", "solflag"].includes(tab),
  );
  const hash = "#/" + (tab === "desk" ? `desk/${deskSet}` : tab); // "#/x" matches no element id, so the browser never jumps
  if (location.hash !== hash) history.replaceState(null, "", hash);
  window.scrollTo(0, 0);
  loaders[tab]().catch(fail);
  refreshCounts();
}
document
  .querySelectorAll("#rooms button")
  .forEach((b) => (b.onclick = () => show(b.dataset.room === "back" ? lastBack : ROOM_HOME[b.dataset.room])));
document.querySelectorAll("#subnav button").forEach((b) => (b.onclick = () => show(b.dataset.tab)));

async function refreshCounts() {
  try {
    const [st, s] = await Promise.all([api("/api/status"), api("/api/stats")]);
    const sum = (k) => Object.values(s.pipeline).reduce((a, p) => a + p[k], 0);
    const set = (k, v) => {
      const el = $(`[data-count="${k}"]`);
      if (el) el.textContent = v;
    };
    set("corpus", st.counts.pilot ? `${st.counts.pilot}` : `${st.counts.candidates} 候选`);
    set("tasks", `${sum("tasks_confirmed")}/${st.counts.pilot}`);
    set("drafts", sum("drafts") || "");
    set("oracle", sum("revisions") || "");
  } catch {
    /* counts are a convenience */
  }
}

// --- 一 corpus -------------------------------------------------------------------

let sources = [];
async function loadCorpus() {
  sources = await api("/api/sources");
  renderCorpus();
}
function renderCorpus() {
  const reg = $("#c-reg").value,
    st = $("#c-status").value;
  const counts = {};
  for (const s of sources) {
    counts[s.register] ??= { kept: 0, pilot: 0 };
    if (s.status !== "rejected") counts[s.register].kept++;
    if (s.status === "pilot") counts[s.register].pilot++;
  }
  $("#c-summary").innerHTML = Object.entries(counts)
    .map(([r, c]) => `${REG[r]}：未剔除 ${c.kept}，pilot ${c.pilot}`)
    .join("　");
  const rows = sources.filter((s) => (!reg || s.register === reg) && (!st || s.status === st));
  $("#c-list").innerHTML =
    rows
      .map(
        (s) => `
    <article class="entry ${s.status}">
      <div class="head">
        <span class="title">${esc(s.title)}</span>
        ${tag(s.status, STATUS[s.status])}
        <span class="grow"></span>
        ${
          s.status === "rejected"
            ? `<button class="quiet" data-restore="${esc(s.source_id)}">恢复</button>`
            : `<button class="danger" data-reject="${esc(s.source_id)}" ${s.task_count ? "disabled title='已有写作任务，不能剔除'" : ""}>剔除</button>`
        }
      </div>
      ${meta([REG[s.register], esc(s.category), esc(s.author), esc(s.date), `${s.chars} 字`, esc(s.source_id)])}
      ${s.reject_reason ? `<div class="reason">剔除原因：${esc(s.reject_reason)}</div>` : ""}
      <details><summary data-label="正文"></summary><div class="sheet">${prose(s.text)}</div></details>
    </article>`,
      )
      .join("") || `<p class="empty">没有文本。先运行 uv run scripts/fetch_corpus.py 抽样。</p>`;
}
$("#c-reg").onchange = $("#c-status").onchange = renderCorpus;
$("#c-list").onclick = async (e) => {
  const rej = e.target.dataset.reject,
    res = e.target.dataset.restore;
  if (!rej && !res) return;
  try {
    if (rej) {
      const reason = prompt("剔除原因（可留空）：");
      if (reason === null) return;
      await api(`/api/sources/${encodeURIComponent(rej)}/status`, { status: "rejected", reason });
      toast("已剔除");
    } else {
      await api(`/api/sources/${encodeURIComponent(res)}/status`, { status: "candidate" });
      toast("已恢复");
    }
    await loadCorpus();
    refreshCounts();
  } catch (err) {
    fail(err);
  }
};
$("#c-finalize").onclick = async () => {
  try {
    const r = await api("/api/finalize", { keep: +$("#c-keep").value });
    toast(
      `已确定 pilot：${Object.entries(r.per_register)
        .map(([k, v]) => `${REG[k]} ${v}`)
        .join("，")}；剔除 ${r.rejected} 篇`,
    );
    await loadCorpus();
    refreshCounts();
  } catch (e) {
    fail(e);
  }
};

// --- 二 tasks --------------------------------------------------------------------

let tasks = [];
async function loadTasks() {
  tasks = await api("/api/tasks");
  state.task ??= tasks[0]?.source_id ?? null;
  renderTaskList();
  if (state.task) renderTaskDetail();
}
function taskTag(t) {
  return t ? tag(t.status, `${STATUS[t.status]} v${t.version}`) : tag("", "无任务");
}
function renderTaskList() {
  const reg = $("#t-reg").value;
  $("#t-list").innerHTML =
    tasks
      .filter((s) => !reg || s.register === reg)
      .map(
        (s) => `
    <div class="row ${state.task === s.source_id ? "sel" : ""}" data-id="${esc(s.source_id)}" tabindex="0">
      <div class="t">${esc(s.title)}</div>
      ${meta([REG[s.register], taskTag(s.task)])}
    </div>`,
      )
      .join("") || `<p class="empty">还没有 pilot 文本。先在“语料”确定 pilot。</p>`;
}
$("#t-reg").onchange = renderTaskList;
function pick(listSel, key, render, parse = (x) => x) {
  const handler = (e) => {
    const row = e.target.closest(".row");
    if (!row) return;
    if (e.type === "keydown" && e.key !== "Enter") return;
    state[key] = parse(row.dataset.id);
    render();
  };
  $(listSel).addEventListener("click", handler);
  $(listSel).addEventListener("keydown", handler);
}
pick("#t-list", "task", () => {
  renderTaskList();
  renderTaskDetail();
});
function renderTaskDetail() {
  const s = tasks.find((x) => x.source_id === state.task);
  if (!s) return;
  const t = s.task;
  $("#t-detail").innerHTML = `
    <div class="cols">
      <div>
        <h3>原文 ${meta([esc(s.title), `${s.chars} 字`])}</h3>
        <div class="sheet scroll">${prose(s.text)}</div>
      </div>
      <div>
        <h3>写作任务 ${t ? taskTag(t) : ""} ${t?.origin === "edited" ? tag("", "人工修改") : ""}
          <span class="grow"></span>
          ${s.versions > 1 ? `<button class="quiet" id="t-hist">历史版本（${s.versions}）</button>` : ""}
          <button id="t-gen" class="${t ? "" : "primary"}">${t ? "重新生成任务" : "生成任务"}</button></h3>
        ${
          t
            ? `
          <label class="field"><span>主题</span><input id="f-topic" value="${esc(t.topic)}"></label>
          <label class="field"><span>写作目的</span><textarea id="f-purpose" rows="2">${esc(t.purpose)}</textarea></label>
          <label class="field"><span>文体/形式</span><input id="f-form" value="${esc(t.form)}"></label>
          <label class="field"><span>篇幅</span><input id="f-length" value="${esc(t.length)}"></label>
          <label class="field"><span>要点<small>每行一条</small></span><textarea id="f-points" rows="${Math.max(6, t.points.length + 1)}">${esc(t.points.join("\n"))}</textarea></label>
          <div class="toolbar"><span class="grow"></span>
            <button id="t-save">保存为新版本</button>
            <button id="t-confirm" class="primary" ${t.status === "confirmed" ? "disabled" : ""}>${t.status === "confirmed" ? "已确认" : "确认任务"}</button></div>
          <p class="note">要点在生成后已打乱顺序。确认后才能生成初稿；保存修改会新建版本，需要重新确认。</p>`
            : `<p class="empty">还没有任务。点“生成任务”。</p>`
        }
      </div>
    </div>`;
  $("#t-gen").onclick = () => genTask(s.source_id);
  if ($("#t-hist")) $("#t-hist").onclick = () => showHistory(s.source_id).catch(fail);
  if (t) {
    $("#t-save").onclick = async () => {
      try {
        await api(`/api/tasks/${t.id}/edit`, {
          topic: $("#f-topic").value,
          purpose: $("#f-purpose").value,
          form: $("#f-form").value,
          length: $("#f-length").value,
          points: $("#f-points").value.split("\n"),
        });
        toast("已保存为新版本");
        await loadTasks();
      } catch (e) {
        fail(e);
      }
    };
    $("#t-confirm").onclick = async () => {
      try {
        await api(`/api/tasks/${t.id}/confirm`, {});
        toast("已确认任务");
        await loadTasks();
        refreshCounts();
      } catch (e) {
        fail(e);
      }
    };
  }
}
async function genTask(id) {
  try {
    await api("/api/tasks/generate", { source_id: id });
    toast("已生成任务");
    await loadTasks();
  } catch (e) {
    fail(e);
  }
}
async function showHistory(id) {
  const hist = await api(`/api/tasks/history/${encodeURIComponent(id)}`);
  dialog(
    hist
      .map(
        (
          t,
        ) => `<h3>v${t.version} ${tag(t.status, STATUS[t.status])} ${meta([t.origin === "edited" ? "人工修改" : "模型生成", esc(t.created_at)])}</h3>
    <div class="sheet plain">${esc(t.rendered)}</div>`,
      )
      .join(""),
  );
}
$("#t-batch").onclick = async () => {
  const todo = tasks
    .filter((s) => !s.task && (!$("#t-reg").value || s.register === $("#t-reg").value))
    .slice(0, +$("#t-n").value);
  if (!todo.length) return toast("没有尚无任务的文本");
  let ok = 0;
  for (const [i, s] of todo.entries()) {
    toast(`正在生成任务 ${i + 1}/${todo.length}：${s.title}`);
    try {
      await api("/api/tasks/generate", { source_id: s.source_id });
      ok++;
    } catch (e) {
      fail(e);
    }
    await loadTasks();
  }
  toast(`已生成任务 ${ok}/${todo.length}`, ok < todo.length);
};

// --- 三 drafts -------------------------------------------------------------------

let draftTasks = [];
async function loadDrafts() {
  draftTasks = await api("/api/drafts");
  state.draft ??= draftTasks[0]?.id ?? null;
  renderDraftList();
  if (state.draft) renderDraftDetail();
}
function overlapTag(o) {
  if (!o) return "";
  return tag(
    o.flagged ? "flag" : "",
    `${o.n}-gram 重合 ${(o.ngram_share * 100).toFixed(1)}%，最长相同片段 ${o.longest_chars} 字${o.flagged ? "，疑似照搬" : ""}`,
  );
}
function factsTag(f) {
  if (!f) return "";
  const issues = [
    !f.section && "缺少事实来源",
    f.unsupported.length && `未注明来源：${f.unsupported.join("、")}`,
    f.unknown_urls.length && `${f.unknown_urls.length} 条链接不在搜索结果中`,
  ].filter(Boolean);
  return tag(
    f.flagged ? "flag" : "",
    `联网结果 ${f.searched} 条，事实 ${f.facts.length} 条${issues.length ? "，" + issues.join("，") : ""}`,
  );
}
function showFacts(d) {
  dialog(
    `<h3>事实来源</h3>${
      d.facts.facts.length
        ? `<ul>${d.facts.facts
            .map(
              (x) =>
                `<li>${esc(x.fact)}<br><small>${esc(x.url)}${d.facts.unknown_urls.includes(x.url) ? " " + tag("flag", "不在搜索结果中") : ""}</small></li>`,
            )
            .join("")}</ul>`
        : `<p class="empty">没有列出具体事实。</p>`
    }`,
  );
}
function renderDraftList() {
  $("#d-list").innerHTML =
    draftTasks
      .map(
        (t) => `
    <div class="row ${state.draft === t.id ? "sel" : ""}" data-id="${t.id}" tabindex="0">
      <div class="t">${esc(t.topic)}</div>
      ${meta([REG[t.register], t.drafts.length ? `初稿 ${t.drafts.length}` : "无初稿", t.drafts.some((d) => d.overlap?.flagged) ? tag("flag", "疑似照搬") : "", t.drafts.some((d) => d.facts?.flagged) ? tag("flag", "事实存疑") : ""])}
    </div>`,
      )
      .join("") || `<p class="empty">还没有已确认的任务。先在“写作任务”确认。</p>`;
}
pick(
  "#d-list",
  "draft",
  () => {
    renderDraftList();
    renderDraftDetail();
  },
  Number,
);
function renderDraftDetail() {
  const t = draftTasks.find((x) => x.id === state.draft);
  if (!t) return;
  $("#d-detail").innerHTML = `
    <h3>任务 v${t.version}<span class="grow"></span><button id="d-gen" class="primary">生成初稿</button></h3>
    <div class="sheet plain">${esc(t.rendered)}</div>
    ${t.drafts
      .map(
        (d, i) => `
      <h3>初稿 ${i + 1} ${meta([esc(d.model), `${[...d.text].length} 字`, esc(d.created_at)])} ${overlapTag(d.overlap)} ${factsTag(d.facts)}
        <span class="grow"></span>${d.facts ? `<button class="quiet" data-facts="${d.id}">事实来源</button>` : ""}<button class="quiet" data-src="${d.id}">对照原文</button></h3>
      <div class="sheet">${prose(d.text)}</div>`,
      )
      .join("")}`;
  $("#d-gen").onclick = async () => {
    try {
      await api("/api/drafts/generate", { task_id: t.id });
      toast("已生成初稿");
      await loadDrafts();
      refreshCounts();
    } catch (e) {
      fail(e);
    }
  };
  $("#d-detail")
    .querySelectorAll("[data-src]")
    .forEach((b) => (b.onclick = () => compareSource(t, +b.dataset.src).catch(fail)));
  $("#d-detail")
    .querySelectorAll("[data-facts]")
    .forEach((b) => (b.onclick = () => showFacts(t.drafts.find((x) => x.id === +b.dataset.facts))));
}
// Locate the longest shared span in raw text; whitespace was ignored when measuring.
function findSpan(text, longest) {
  if (!longest || longest.length < 8) return null;
  const re = new RegExp([...longest].map((c) => c.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("\\s*"));
  const m = text.match(re);
  return m ? [m.index, m.index + m[0].length] : null;
}
async function compareSource(t, draftId) {
  const src = await api(`/api/drafts/${draftId}/source`);
  const d = t.drafts.find((x) => x.id === draftId);
  const l = d.overlap?.longest;
  dialog(`<p class="note">波浪线标出初稿与原文最长的相同片段（${d.overlap?.longest_chars ?? 0} 字）。</p>
    <div class="cols"><div><h3>初稿</h3><div class="sheet scroll">${prose(d.text, findSpan(d.text, l))}</div></div>
    <div><h3>原文 ${meta([esc(src.title)])}</h3><div class="sheet scroll">${prose(src.text, findSpan(src.text, l))}</div></div></div>`);
}
$("#d-batch").onclick = async () => {
  const todo = draftTasks.filter((t) => !t.drafts.length);
  if (!todo.length) return toast("所有已确认的任务都有初稿了");
  let ok = 0;
  for (const [i, t] of todo.entries()) {
    toast(`正在生成初稿 ${i + 1}/${todo.length}：${t.topic}`);
    try {
      await api("/api/drafts/generate", { task_id: t.id });
      ok++;
    } catch (e) {
      fail(e);
    }
    await loadDrafts();
  }
  toast(`已生成初稿 ${ok}/${todo.length}`, ok < todo.length);
  refreshCounts();
};

// --- 四 oracle -------------------------------------------------------------------

let oracleDrafts = [];
async function loadOracle() {
  oracleDrafts = await api("/api/oracle");
  state.oracle ??= oracleDrafts[0]?.id ?? null;
  $("#o-list").innerHTML =
    oracleDrafts
      .map((d) => {
        const revs = d.feedback.flatMap((f) => f.revisions);
        return `<div class="row ${state.oracle === d.id ? "sel" : ""}" data-id="${d.id}" tabindex="0">
      <div class="t">${esc(d.topic)}</div>
      ${meta([REG[d.register], `初稿 #${d.id}`, d.feedback.length ? `建议 ${d.feedback.length}，改写 ${revs.length}` : "未写建议"])}</div>`;
      })
      .join("") || `<p class="empty">还没有初稿。先在“初稿”生成。</p>`;
  if (state.oracle) renderOracleDetail();
}
pick("#o-list", "oracle", () => loadOracle().catch(fail), Number);
function renderOracleDetail() {
  const d = oracleDrafts.find((x) => x.id === state.oracle);
  if (!d) return;
  const verdict = (r) =>
    r.label === null ? tag("", "未评审") : tag(r.label ? "pass" : "fail", r.label ? "1 可接受" : "0 不可接受");
  $("#o-detail").innerHTML = `
    <details><summary data-label="写作任务"></summary><div class="sheet plain">${esc(d.task.rendered)}</div></details>
    <h3>初稿 ${overlapTag(d.overlap)}</h3>
    <div class="sheet">${prose(d.text)}</div>
    <h3>修改建议</h3>
    <textarea id="o-text" rows="5" placeholder="写给生成器的修改建议，例如哪里读起来像机器写的、应该怎么改"></textarea>
    <div class="toolbar"><span class="grow"></span><button id="o-send" class="primary">提交建议并改写</button></div>
    ${d.feedback
      .map(
        (f, i) => `
      <h3>建议 ${i + 1} ${meta([esc(f.created_at)])}</h3>
      <div class="sheet plain">${esc(f.text)}</div>
      ${
        f.revisions
          .map(
            (r) =>
              `<h3>改写 #${r.id} ${verdict(r)} ${meta([esc(r.model)])}</h3><div class="sheet">${prose(r.text)}</div>`,
          )
          .join("") ||
        `<div class="toolbar"><span class="note">改写没有成功。</span><button data-retry="${f.id}">重试改写</button></div>`
      }`,
      )
      .join("")}`;
  $("#o-send").onclick = async () => {
    const text = $("#o-text").value.trim();
    if (!text) return toast("先写修改建议", true);
    try {
      await api("/api/feedback", { draft_id: d.id, text });
      toast("已改写，已加入评审队列");
      refreshCounts();
    } catch (e) {
      fail(e);
    }
    await loadOracle();
  };
  $("#o-detail")
    .querySelectorAll("[data-retry]")
    .forEach(
      (b) =>
        (b.onclick = async () => {
          try {
            await api("/api/revisions/generate", { feedback_id: +b.dataset.retry });
            toast("已改写，已加入评审队列");
          } catch (e) {
            fail(e);
          }
          await loadOracle();
        }),
    );
}

// --- verdict timer ---------------------------------------------------------------

let visibleMs = 0,
  shownAt = null;
function resetTimer() {
  visibleMs = 0;
  shownAt = document.hidden ? null : performance.now();
}
function elapsed() {
  return (visibleMs + (shownAt === null ? 0 : performance.now() - shownAt)) / 1000;
}
document.addEventListener("visibilitychange", () => {
  if (!loopItem && !pairItem) return;
  if (document.hidden && shownAt !== null) {
    visibleMs += performance.now() - shownAt;
    shownAt = null;
  } else if (!document.hidden && shownAt === null) shownAt = performance.now();
});

// --- 五 judge-loop verdicts ----------------------------------------------------------
// Only the revised text: no task, no draft, no round. 1 = reads as human-written, 0 = not.

let loopItem = null;
async function loadLoop() {
  const r = await api("/api/loop/next");
  loopItem = r.item;
  const p = r.progress;
  const count = `<span class="count">待判 ${p.pending}，已判 是 ${p.true} / 否 ${p.false}</span>`;
  if (!loopItem) {
    $("#l-item").innerHTML = `<div class="review-head"><h2 style="margin:0">判定</h2>${count}</div>
      <p class="empty">没有待判的文章。运行 <code>scripts/pipeline.py --loop --watch 30</code> 后，新一轮的修改稿会出现在这里。</p>`;
    return;
  }
  $("#l-item").innerHTML = `
    <div class="review-head"><h2 style="margin:0">判定</h2>${count}<span class="grow"></span>
      <span class="criterion">读起来像人写的，记 1；否则记 0。键盘 1 / 0。</span></div>
    <p class="note">选中文中不好的地方即可标记，可附一句说明；标记随时保存，判 0 / 1 前后都可以标。</p>
    <div class="sheet" id="l-sheet">${markedProse(loopItem.revision, loopItem.marks)}</div>
    <div id="l-marks"></div>
    <div class="desk"><div class="inner"><span class="grow"></span>
      <div class="verdicts">
        <button class="verdict" data-verdict="0"><kbd>0</kbd> 否</button>
        <button class="verdict" data-verdict="1"><kbd>1</kbd> 是，像人写的</button>
      </div>
    </div></div>`;
  resetTimer();
  $("#l-item")
    .querySelectorAll(".verdict[data-verdict]")
    .forEach((b) => (b.onclick = () => submitVerdict(+b.dataset.verdict)));
  bubble().hidden = true;
  $("#l-sheet").addEventListener("mouseup", () => pickSelection(loopCtx()));
  renderMarks(loopCtx());
}
// A mark target: the item ({revision_id, revision, marks}) and where its text and mark list are drawn.
const loopCtx = () => ({ item: loopItem, sheet: "#l-sheet", list: "#l-marks" });

// --- bad-span marks on the revision ---------------------------------------------------
// Paragraph <p data-a> holds the character offset of its first character in the revision text.

function markedProse(text, marks) {
  const s = String(text ?? "");
  let out = "",
    pos = 0;
  for (const para of s.split("\n")) {
    const a = pos,
      b = pos + para.length;
    pos = b + 1;
    if (!para.trim()) continue;
    const cuts = new Set([a, b]);
    for (const m of marks) {
      if (m.start > a && m.start < b) cuts.add(m.start);
      if (m.end > a && m.end < b) cuts.add(m.end);
    }
    const pts = [...cuts].sort((x, y) => x - y);
    let html = "";
    for (let i = 0; i < pts.length - 1; i++) {
      const [x, y] = [pts[i], pts[i + 1]];
      const m = marks.find((k) => k.start <= x && k.end >= y);
      html += m
        ? `<mark class="bad" data-mark="${m.id}" title="${esc(m.note || "")}">${esc(s.slice(x, y))}</mark>`
        : esc(s.slice(x, y));
    }
    out += `<p data-a="${a}">${html}</p>`;
  }
  return `<div class="prose">${out}</div>`;
}
function textOffset(node, offset) {
  const p = (node.nodeType === 1 ? node : node.parentElement).closest("p[data-a]");
  if (!p) return null;
  const r = document.createRange();
  r.setStart(p, 0);
  r.setEnd(node, offset);
  return +p.dataset.a + r.toString().length;
}
let picked = null,
  pickedCtx = null;
// One floating bubble under the selected text, kept on <body> so re-rendering the review does not drop it.
function bubble() {
  let b = $("#mark-bubble");
  if (!b) {
    b = document.createElement("div");
    b.id = "mark-bubble";
    b.className = "bubble";
    b.hidden = true;
    document.body.appendChild(b);
  }
  return b;
}
function pickSelection(ctx) {
  const sel = window.getSelection();
  const box = bubble();
  if (!sel.rangeCount || sel.isCollapsed) {
    box.hidden = true;
    picked = null;
    return;
  }
  const r = sel.getRangeAt(0);
  let start = textOffset(r.startContainer, r.startOffset),
    end = textOffset(r.endContainer, r.endOffset);
  if (start === null || end === null) return;
  if (start > end) [start, end] = [end, start];
  const text = ctx.item.revision;
  while (start < end && /\s/.test(text[start])) start++;
  while (end > start && /\s/.test(text[end - 1])) end--;
  if (start >= end) return;
  picked = { start, end };
  pickedCtx = ctx;
  box.innerHTML = `<span class="quote">「${esc(text.slice(start, end))}」</span>
    <input id="l-note" placeholder="哪里不好（可不填）" autocomplete="off">
    <button id="l-add" class="primary">标记</button><button id="l-cancel">取消</button>`;
  box.hidden = false;
  const rect = r.getClientRects()[r.getClientRects().length - 1] || r.getBoundingClientRect();
  const w = box.offsetWidth,
    vw = document.documentElement.clientWidth;
  const left = Math.min(Math.max(8, rect.left + rect.width / 2 - w / 2), vw - w - 8);
  box.style.left = `${left + window.scrollX}px`;
  box.style.top = `${rect.bottom + window.scrollY + 10}px`;
  box.style.setProperty("--tip", `${Math.min(Math.max(14, rect.left + rect.width / 2 - left), w - 14)}px`);
  $("#l-note").focus({ preventScroll: true });
  $("#l-add").onclick = addMark;
  $("#l-cancel").onclick = () => {
    picked = null;
    box.hidden = true;
    window.getSelection().removeAllRanges();
  };
  $("#l-note").onkeydown = (e) => {
    if (e.key === "Enter") addMark();
    if (e.key === "Escape") $("#l-cancel").click();
  };
}
async function addMark() {
  const ctx = pickedCtx;
  if (!picked || !ctx?.item) return;
  try {
    ctx.item.marks = await api("/api/marks", {
      revision_id: ctx.item.revision_id,
      ...picked,
      note: $("#l-note").value,
    });
    picked = null;
    bubble().hidden = true;
    window.getSelection().removeAllRanges();
    renderMarks(ctx);
  } catch (e) {
    fail(e);
  }
}
function renderMarks(ctx) {
  const item = ctx.item;
  $(ctx.sheet).innerHTML = markedProse(item.revision, item.marks);
  $(ctx.list).innerHTML = item.marks.length
    ? `<h3>已标记 ${item.marks.length} 处</h3><ol class="marks">
    ${item.marks
      .map(
        (m) => `<li><span class="quote">「${esc(m.quote)}」</span>${m.note ? ` ${esc(m.note)}` : ""}
      <button class="link" data-del="${m.id}" aria-label="删除这处标记">删除</button></li>`,
      )
      .join("")}</ol>`
    : "";
  $(ctx.list)
    .querySelectorAll("[data-del]")
    .forEach(
      (b) =>
        (b.onclick = async () => {
          try {
            item.marks = await api(`/api/marks/${b.dataset.del}/delete`, {});
            renderMarks(ctx);
          } catch (e) {
            fail(e);
          }
        }),
    );
}
async function submitVerdict(label) {
  if (!loopItem) return;
  const seal = $(`#l-item [data-verdict="${label}"]`);
  seal?.classList.add("stamped");
  const item = loopItem;
  loopItem = null;
  try {
    await api("/api/loop/verdict", { revision_id: item.revision_id, label, seconds: Math.round(elapsed() * 10) / 10 });
    toast(label === 1 ? "已记 1" : "已记 0");
    await new Promise((r) => setTimeout(r, 180));
    await loadLoop();
    refreshCounts();
    window.scrollTo({ top: 0 });
  } catch (e) {
    fail(e);
    loopItem = item;
    seal?.classList.remove("stamped");
  }
}
document.addEventListener("keydown", (e) => {
  if ($("#loop").hidden || !loopItem || e.target.matches("textarea, input")) return;
  if (e.key === "0" || e.key === "1") submitVerdict(+e.key);
});

// --- 六 pairwise: two versions of one text, blind; which reads more like a person wrote it ---

let pairItem = null;
const pairCtx = (side) => ({ item: pairItem[side], sheet: `#x-sheet-${side}`, list: `#x-marks-${side}` });
async function loadPair() {
  const r = await api("/api/pair/next");
  pairItem = r.item;
  const p = r.progress;
  const count = `<span class="count">待比 ${p.pending}，已比 ${p.better + p.same + p.worse}</span>`;
  if (!pairItem) {
    $("#x-item").innerHTML = `<div class="review-head"><h2 style="margin:0">比较</h2>${count}</div>
      <p class="empty">没有待比较的两稿。用 <code>scripts/queue_pairs.py</code> 加入。</p>`;
    return;
  }
  $("#x-item").innerHTML = `
    <div class="review-head"><h2 style="margin:0">比较</h2>${count}<span class="grow"></span>
      <span class="criterion">同一篇文章的两个版本。哪一篇读起来更像人写的？键盘 ← 甲 / ↓ 差不多 / → 乙。</span></div>
    <p class="note">两边都可以选中文字标记不好的地方，可附一句说明。</p>
    <div class="pair-grid">
      <div><h3>甲</h3><div class="sheet" id="x-sheet-left"></div><div id="x-marks-left"></div></div>
      <div><h3>乙</h3><div class="sheet" id="x-sheet-right"></div><div id="x-marks-right"></div></div>
    </div>
    <div class="desk"><div class="inner"><span class="grow"></span>
      <div class="verdicts">
        <button class="verdict" data-pick="left"><kbd>←</kbd> 甲更好</button>
        <button class="verdict mid" data-pick="same"><kbd>↓</kbd> 差不多</button>
        <button class="verdict" data-pick="right"><kbd>→</kbd> 乙更好</button>
      </div>
    </div></div>`;
  resetTimer();
  bubble().hidden = true;
  for (const side of ["left", "right"]) {
    $(`#x-sheet-${side}`).addEventListener("mouseup", () => pickSelection(pairCtx(side)));
    renderMarks(pairCtx(side));
  }
  $("#x-item")
    .querySelectorAll(".verdict[data-pick]")
    .forEach((b) => (b.onclick = () => submitPair(b.dataset.pick)));
}
async function submitPair(pick) {
  if (!pairItem) return;
  const seal = $(`#x-item [data-pick="${pick}"]`);
  seal?.classList.add("stamped");
  const item = pairItem;
  pairItem = null;
  try {
    await api("/api/pair/verdict", { id: item.id, pick, seconds: Math.round(elapsed() * 10) / 10 });
    toast({ left: "已记：甲更好", same: "已记：差不多", right: "已记：乙更好" }[pick]);
    await new Promise((r) => setTimeout(r, 180));
    await loadPair();
    refreshCounts();
    window.scrollTo({ top: 0 });
  } catch (e) {
    fail(e);
    pairItem = item;
    seal?.classList.remove("stamped");
  }
}
document.addEventListener("keydown", (e) => {
  if ($("#pair").hidden || !pairItem || e.target.matches("textarea, input")) return;
  const pick = { ArrowLeft: "left", ArrowDown: "same", ArrowRight: "right" }[e.key];
  if (pick) {
    e.preventDefault();
    submitPair(pick);
  }
});

// --- stats ---------------------------------------------------------------------

async function loadStats() {
  const [s, sets] = await Promise.all([api("/api/stats"), api("/api/pp/sets")]);
  const pct = (a, b) => (b ? ((100 * a) / b).toFixed(1) + "%" : "—");
  const total = s.by_register.reduce((a, r) => ({ judged: a.judged + r.judged, passed: a.passed + (r.passed || 0) }), {
    judged: 0,
    passed: 0,
  });
  const ppRows = sets
    .map(
      (x) => `<tr><td>${esc(x.title)}</td><td class="num">${x.done} / ${x.total}</td>
      <td class="num">${x.median_seconds ? x.median_seconds.toFixed(1) : "—"}</td>
      <td>${x.results ? x.results.map((r) => `${esc(r.kind)} ${r.n}`).join("，") : `<span class="meta">做完后显示</span>`}</td>
      <td class="num">${x.repeats ? `${x.repeats.agree} / ${x.repeats.n}` : "—"}</td></tr>`,
    )
    .join("");
  $("#s-body").innerHTML = `
    <h2>段落对比</h2>
    ${
      sets.length
        ? `<table><tr><th>组</th><th class="num">已完成</th><th class="num">中位耗时（秒）</th><th>哪一边更好</th><th class="num">重复题一致</th></tr>${ppRows}</table>
      <p class="note">结果只在一组全部做完后显示，免得影响后面的判断。重复题是同一对文字换了左右再出一次。</p>`
        : `<p class="note">还没有段落对。</p>`
    }
    <h2>流程进度</h2>
    <table><tr><th>文体</th><th class="num">pilot 文本</th><th class="num">已确认任务</th><th class="num">初稿</th><th class="num">疑似照搬</th><th class="num">改写</th></tr>
    ${Object.entries(s.pipeline)
      .map(
        ([r, p]) => `<tr><td>${REG[r]}</td><td class="num">${p.pilot}</td><td class="num">${p.tasks_confirmed}</td>
      <td class="num">${p.drafts}</td><td class="num">${p.drafts_flagged}</td><td class="num">${p.revisions}</td></tr>`,
      )
      .join("")}</table>
    <h2>评审结果</h2>
    <table><tr><th>文体</th><th class="num">已评</th><th class="num">记 1</th><th class="num">通过率</th><th class="num">平均耗时（秒）</th></tr>
    ${s.by_register
      .map(
        (r) => `<tr><td>${REG[r.register]}</td><td class="num">${r.judged}</td><td class="num">${r.passed || 0}</td>
      <td class="num">${pct(r.passed || 0, r.judged)}</td><td class="num">${r.mean_seconds?.toFixed(1) ?? "—"}</td></tr>`,
      )
      .join("")}
    <tr><th>合计</th><td class="num">${total.judged}</td><td class="num">${total.passed}</td><td class="num">${pct(total.passed, total.judged)}</td>
      <td class="num">中位数 ${s.median_seconds?.toFixed(1) ?? "—"}</td></tr></table>
    <p class="note">模型调用 ${s.calls.total} 次，失败 ${s.calls.failed} 次。评审耗时只计页面可见的时间。</p>`;
}

// --- settings --------------------------------------------------------------------

let promptRows = [];
async function loadSettings() {
  renderStatus(await api("/api/status"));
  promptRows = await api("/api/prompts");
  renderPromptVersions();
  const calls = await api("/api/calls");
  $("#calls").innerHTML = calls.length
    ? `<table><tr><th>#</th><th>用途</th><th>模型</th><th>提示词</th><th class="num">耗时</th><th class="num">tokens 入/出</th><th>错误</th><th>时间</th></tr>
    ${calls
      .map(
        (
          c,
        ) => `<tr class="click" data-call="${c.id}" tabindex="0"><td>${c.id}</td><td>${esc(c.role)}</td><td>${esc(c.model)}</td><td>${c.prompt_id ?? ""}</td>
      <td class="num">${c.latency_ms ? (c.latency_ms / 1000).toFixed(1) + " s" : ""}</td><td class="num">${c.prompt_tokens ?? ""}/${c.completion_tokens ?? ""}</td>
      <td>${c.error ? tag("fail", esc(c.error.slice(0, 70))) : ""}</td><td>${esc(c.created_at)}</td></tr>`,
      )
      .join("")}</table>`
    : `<p class="note">还没有模型调用。</p>`;
}
function renderStatus(st) {
  $("#p-status").innerHTML =
    `${st.env_exists ? "" : `<p class="note" style="color:var(--zhu)">没有找到 .env。把 .env.example 复制为 .env 并填写。</p>`}
    <table><tr><th>用途</th><th>服务</th><th>BASE_URL</th><th>模型</th><th>API Key</th><th></th></tr>
    ${st.providers
      .map(
        (
          p,
        ) => `<tr><td>${p.role}</td><td>${esc(p.provider)}</td><td>${esc(p.base_url)}</td><td>${esc(p.model)}</td><td>${esc(p.api_key)}</td>
      <td>${p.ready ? tag("pass", "已配置") : tag("fail", "未填完")}</td></tr>`,
      )
      .join("")}</table>
    <p class="note">评审者：${esc(st.reviewer)}。最长相同片段达到 ${st.overlap_flag_chars} 字时标为疑似照搬。</p>`;
}
function renderPromptVersions() {
  const kind = $("#pr-kind").value;
  const rows = promptRows.filter((p) => p.kind === kind);
  $("#pr-version").innerHTML = rows
    .map((p, i) => `<option value="${p.id}">v${p.version}${i === 0 ? "（当前）" : ""} ${esc(p.note || "")}</option>`)
    .join("");
  $("#pr-body").value = rows[0]?.body ?? "";
}
$("#pr-kind").onchange = renderPromptVersions;
$("#pr-version").onchange = () => {
  $("#pr-body").value = promptRows.find((p) => p.id === +$("#pr-version").value)?.body ?? "";
};
$("#pr-save").onclick = async () => {
  try {
    const r = await api("/api/prompts", {
      kind: $("#pr-kind").value,
      body: $("#pr-body").value,
      note: $("#pr-note").value,
    });
    toast(`已保存为 v${r.version}`);
    $("#pr-note").value = "";
    promptRows = await api("/api/prompts");
    renderPromptVersions();
  } catch (e) {
    fail(e);
  }
};
$("#p-reload").onclick = async () => {
  try {
    renderStatus(await api("/api/reload-env", {}));
    toast("已重新读取 .env");
  } catch (e) {
    fail(e);
  }
};
async function openCall(id) {
  const c = await api(`/api/calls/${id}`);
  const msgs = JSON.parse(c.messages || "[]");
  dialog(`<h3>调用 #${c.id} ${meta([esc(c.role), esc(c.model), c.latency_ms ? `${c.latency_ms} ms` : "", `tokens ${c.prompt_tokens ?? "?"}/${c.completion_tokens ?? "?"}`])}</h3>
    <p class="note">参数 ${esc(c.params)}</p>
    ${c.error ? `<p style="color:var(--zhu)">${esc(c.error)}</p>` : ""}
    <h3>输入</h3><pre>${esc(msgs.map((m) => m.content).join("\n\n---\n\n"))}</pre>
    <h3>回复</h3><pre>${esc(c.response || "（无）")}</pre>`);
}
$("#calls").addEventListener("click", (e) => {
  const r = e.target.closest("[data-call]");
  if (r) openCall(r.dataset.call).catch(fail);
});
$("#calls").addEventListener("keydown", (e) => {
  const r = e.target.closest("[data-call]");
  if (r && e.key === "Enter") openCall(r.dataset.call).catch(fail);
});

// --- 标注: the list of sets to label --------------------------------------------------

function cells(done, total) {
  // progress drawn as a strip of manuscript-paper cells
  const p = total ? done / total : 0;
  return `<span class="cells" role="img" aria-label="完成 ${done} / ${total}" style="--p:${p}"></span>`;
}
function minutesLeft(n, sec) {
  const m = Math.ceil((n * (sec || 20)) / 60);
  return n ? `约 ${m} 分钟` : "";
}
async function loadLabel() {
  const [sets, pat, sub, sf] = await Promise.all([
    api("/api/pp/sets"),
    api("/api/patterns").catch(() => null),
    api("/api/subpatterns").catch(() => null),
    api("/api/solflag").catch(() => null),
  ]);
  const rows = [];
  if (sf) {
    const done = sf.items.filter((g) => g.mark).length,
      total = sf.items.length;
    rows.push({
      title: "Sol 批评的句子",
      about:
        "Sol 给训练目标打低分时点名批评的句子。每句放在它所在的整段里（加粗），下面是 Sol 的原话。判断这句到底是不是毛病。",
      done,
      total,
      left: minutesLeft(total - done, 40),
      action: `<button class="${done < total ? "primary" : ""}" data-open="solflag">${done ? (done < total ? "继续" : "复看") : "开始"}</button>`,
    });
  }
  if (sub) {
    const done = sub.items.filter((g) => g.mark).length,
      total = sub.items.length;
    rows.push({
      title: "细分写法",
      about: "上次的每组写法再细分成几小组。每小组并排给出人写的文字和 DeepSeek 稿里的例句，以及两边各用了多少。",
      done,
      total,
      left: minutesLeft(total - done, 60),
      action: `<button class="${done < total ? "primary" : ""}" data-open="subpatterns">${done ? (done < total ? "继续" : "复看") : "开始"}</button>`,
    });
  }
  if (pat) {
    const done = pat.groups.filter((g) => g.mark).length,
      total = pat.groups.length;
    rows.push({
      title: "写法归类",
      about: "探针从人写的文字和 DeepSeek 稿里挑出的两类写法，每组一屏。判断每组该改、该学还是无所谓。",
      done,
      total,
      left: minutesLeft(total - done, 90),
      action: `<button class="${done < total ? "primary" : ""}" data-open="patterns">${done ? (done < total ? "继续" : "复看") : "开始"}</button>`,
    });
  }
  rows.push(
    ...sets.map((s) => ({
      title: s.title,
      about: s.about,
      done: s.done,
      total: s.total,
      left: minutesLeft(s.total - s.done, s.median_seconds),
      action:
        s.done < s.total
          ? `<button class="primary" data-open="desk:${esc(s.name)}">${s.done ? "继续" : "开始"}</button>`
          : `<button data-open="stats">看结果</button>`,
    })),
  );
  $("#sets").innerHTML = rows.length
    ? rows
        .map(
          (r) => `
    <div class="set${r.done === r.total ? " finished" : ""}">
      <div class="set-main"><h2>${esc(r.title)}</h2><p>${esc(r.about)}</p></div>
      <div class="set-progress">${cells(r.done, r.total)}<span class="count">${r.done} / ${r.total}</span><span class="left">${r.done === r.total ? "已完成" : r.left}</span></div>
      <div class="set-action">${r.action}</div>
    </div>`,
        )
        .join("")
    : `<p class="empty">现在没有要标注的内容。</p>`;
  $("#sets")
    .querySelectorAll("[data-open]")
    .forEach(
      (b) =>
        (b.onclick = () => {
          const [tab, name] = b.dataset.open.split(":");
          if (name) deskSet = name;
          show(tab);
        }),
    );
}

// --- 段落对比台: two versions of one paragraph; which has less AI smell ----------------------

let deskSet = "polish-check",
  deskItem = null,
  deskHi = false,
  deskBusy = false;
let workSec = 0,
  breakShown = false;
const BREAK_AFTER = 25 * 60;

function diffSpans(a, b) {
  // characters outside the longest common subsequence get marked on each side
  const n = a.length,
    m = b.length,
    L = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--) L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const keepA = new Uint8Array(n),
    keepB = new Uint8Array(m);
  for (let i = 0, j = 0; i < n && j < m;) {
    if (a[i] === b[j]) {
      keepA[i++] = 1;
      keepB[j++] = 1;
    } else if (L[i + 1][j] >= L[i][j + 1]) i++;
    else j++;
  }
  const paint = (s, keep) => {
    let out = "",
      open = false;
    for (let k = 0; k < s.length; k++) {
      if (!keep[k] && !open) {
        out += '<mark class="diff">';
        open = true;
      }
      if (keep[k] && open) {
        out += "</mark>";
        open = false;
      }
      out += esc(s[k]);
    }
    return out + (open ? "</mark>" : "");
  };
  return [paint(a, keepA), paint(b, keepB)];
}
function renderDeskText() {
  if (!deskItem) return;
  const [l, r] = deskHi ? diffSpans(deskItem.left, deskItem.right) : [esc(deskItem.left), esc(deskItem.right)];
  $("#k-left").innerHTML = l;
  $("#k-right").innerHTML = r;
  $("#k-hi").setAttribute("aria-pressed", deskHi);
}
async function loadDesk() {
  const r = await api(`/api/pp/next?set_name=${encodeURIComponent(deskSet)}`);
  deskItem = r.item;
  deskHi = false;
  deskBusy = false;
  const head = `<div class="desk-head">
      <button class="quiet" id="k-back">返回列表</button>
      <h1>${esc(r.title)}</h1>
      ${cells(r.done, r.total)}<span class="count">${r.done} / ${r.total}${r.done < r.total ? ` · ${minutesLeft(r.total - r.done)}` : ""}</span>
    </div>`;
  if (!deskItem) {
    $("#k-item").innerHTML = `${head}<p class="empty">这一组已经全部完成。结果在“进度”里。</p>`;
    $("#k-back").onclick = () => show("label");
    return;
  }
  $("#k-item").innerHTML = `${head}
    <div id="k-break" class="banner" hidden>已经连续标注 25 分钟。休息五分钟再继续，判断会更稳。<button class="quiet" id="k-break-ok">知道了</button></div>
    <p class="criterion">同一段文字的两个版本。哪一边读起来 AI 味更轻？只看用词和句式，不看内容。</p>
    <div class="pair-grid">
      <article class="sheet manuscript"><h3>左</h3><div class="prose-p" id="k-left"></div></article>
      <article class="sheet manuscript"><h3>右</h3><div class="prose-p" id="k-right"></div></article>
    </div>
    <div class="desk"><div class="inner">
      <div class="keys">
        <span><kbd>H</kbd> 标出不同的字 <button class="link" id="k-hi" aria-pressed="false">切换</button></span>
        <span><kbd>⌫</kbd> 撤回上一条 <button class="link" id="k-undo">撤回</button></span>
      </div>
      <div class="verdicts">
        <button class="verdict" data-pick="left"><kbd>1</kbd> 左边更好</button>
        <button class="verdict mid" data-pick="same"><kbd>=</kbd> 差不多</button>
        <button class="verdict" data-pick="right"><kbd>2</kbd> 右边更好</button>
      </div>
    </div></div>`;
  renderDeskText();
  resetTimer();
  $("#k-back").onclick = () => show("label");
  $("#k-hi").onclick = () => {
    deskHi = !deskHi;
    renderDeskText();
  };
  $("#k-undo").onclick = undoDesk;
  $("#k-item")
    .querySelectorAll(".verdict[data-pick]")
    .forEach((b) => (b.onclick = () => submitDesk(b.dataset.pick)));
  if (workSec >= BREAK_AFTER && !breakShown) {
    breakShown = true;
    $("#k-break").hidden = false;
    $("#k-break-ok").onclick = () => {
      $("#k-break").hidden = true;
      workSec = 0;
      breakShown = false;
    };
  }
}
async function submitDesk(pick) {
  if (!deskItem || deskBusy) return;
  deskBusy = true;
  const seal = $(`#k-item [data-pick="${pick}"]`);
  seal?.classList.add("stamped");
  const item = deskItem,
    sec = Math.round(elapsed() * 10) / 10;
  try {
    await api("/api/pp/verdict", { id: item.id, pick, seconds: sec, highlighted: deskHi });
    workSec += Math.min(sec, 120); // a pair left open for long counts as two minutes of work
    await new Promise((r) => setTimeout(r, 160));
    await loadDesk();
    window.scrollTo({ top: 0 });
  } catch (e) {
    fail(e);
    deskBusy = false;
    seal?.classList.remove("stamped");
  }
}
async function undoDesk() {
  if (deskBusy) return;
  try {
    await api("/api/pp/undo", { set_name: deskSet });
    toast("已撤回上一条，请重新判断");
    await loadDesk();
  } catch (e) {
    fail(e);
  }
}
document.addEventListener("keydown", (e) => {
  if ($("#desk").hidden || e.target.matches("textarea, input") || e.metaKey || e.ctrlKey) return;
  const pick = { 1: "left", 2: "right", "=": "same", 0: "same" }[e.key];
  if (pick) {
    e.preventDefault();
    submitDesk(pick);
  } else if (e.key === "h" || e.key === "H") {
    deskHi = !deskHi;
    renderDeskText();
  } else if (e.key === "Backspace") {
    e.preventDefault();
    undoDesk();
  }
});

// --- 写法归类: one probe pattern group per screen ------------------------------------------------

const PAT_SIDE = {
  deepseek_ward: {
    head: "这组写法在 DeepSeek 稿里特别多，人写的文字里几乎没有。",
    picks: [
      ["yes", "1", "是 AI 味，该改"],
      ["neutral", "2", "无所谓"],
      ["no", "3", "这样写没问题"],
    ],
  },
  human_ward: {
    head: "这组写法在人写的文字里特别多，DeepSeek 稿里几乎没有。",
    picks: [
      ["yes", "1", "是人味，值得学"],
      ["neutral", "2", "无所谓"],
      ["no", "3", "是毛病，别学"],
    ],
  },
};
let patGroups = [],
  patAt = 0;
async function loadPatterns() {
  patGroups = (await api("/api/patterns")).groups;
  const first = patGroups.findIndex((g) => !g.mark);
  patAt = first < 0 ? 0 : first;
  renderPattern();
}
function renderPattern() {
  const g = patGroups[patAt],
    side = PAT_SIDE[g.side],
    done = patGroups.filter((x) => x.mark).length;
  const list = (xs) => xs.map((x) => `<li>${esc(x)}</li>`).join("");
  $("#pat-item").innerHTML = `
    <div class="desk-head">
      <button class="quiet" id="pat-back">返回列表</button>
      <h1>写法归类</h1>${cells(done, patGroups.length)}<span class="count">第 ${patAt + 1} 组，共 ${patGroups.length} 组；已判 ${done}</span>
    </div>
    <p class="criterion">${side.head}出现在 ${g.texts} 篇里（散文 ${g.registers.essay}，知乎 ${g.registers.zhihu}）。只看一个个分句，它们原本都在完整的文章里。</p>
    <div class="pair-grid">
      <article class="sheet manuscript"><h3>最典型的</h3><ol class="clauses">${list(g.central)}</ol></article>
      <article class="sheet manuscript"><h3>随手抽的</h3><ol class="clauses">${list(g.random)}</ol></article>
    </div>
    <div class="toolbar"><input id="pat-note" class="grow" placeholder="备注（可选）：比如“只有堆在一起才难受”" value="${esc(g.note)}"></div>
    <div class="desk"><div class="inner">
      <div class="keys">
        <span><kbd>←</kbd><kbd>→</kbd> 上一组 / 下一组</span>
        <span>${g.mark ? `已判：${esc(side.picks.find((p) => p[0] === g.mark)[2])}` : "尚未判断"}</span>
      </div>
      <span class="grow"></span>
      <div class="pat-picks">${side.picks
        .map(
          ([v, k, t]) =>
            `<button class="${g.mark === v ? "primary" : ""}" data-mark="${v}"><kbd>${k}</kbd> ${esc(t)}</button>`,
        )
        .join("")}</div>
    </div></div>`;
  $("#pat-back").onclick = () => show("label");
  $("#pat-item")
    .querySelectorAll("[data-mark]")
    .forEach((b) => (b.onclick = () => markPattern(b.dataset.mark)));
}
async function markPattern(mark) {
  const g = patGroups[patAt];
  g.note = $("#pat-note").value.trim();
  try {
    await api("/api/patterns/mark", { side: g.side, idx: g.idx, mark, note: g.note });
    g.mark = mark;
    if (patAt < patGroups.length - 1) patAt++;
    else toast("全部判完了");
    renderPattern();
    window.scrollTo({ top: 0 });
  } catch (e) {
    fail(e);
  }
}
document.addEventListener("keydown", (e) => {
  if ($("#patterns").hidden || e.target.matches("textarea, input") || e.metaKey || e.ctrlKey) return;
  const g = patGroups[patAt];
  if (!g) return;
  const pick = PAT_SIDE[g.side].picks.find((p) => p[1] === e.key);
  if (pick) {
    e.preventDefault();
    markPattern(pick[0]);
  } else if (e.key === "ArrowRight" && patAt < patGroups.length - 1) {
    patAt++;
    renderPattern();
  } else if (e.key === "ArrowLeft" && patAt > 0) {
    patAt--;
    renderPattern();
  }
});

// --- 细分写法: sub-groups of the old groups, both sides side by side ------------------------------------

const SUB_PICKS = [
  ["ai", "1", "AI 味，该改"],
  ["human", "2", "人味，值得学"],
  ["neutral", "3", "无所谓"],
  ["mixed", "4", "混杂，再分"],
];
let subItems = [],
  subAt = 0;
async function loadSub() {
  subItems = (await api("/api/subpatterns")).items;
  const first = subItems.findIndex((g) => !g.mark);
  subAt = first < 0 ? 0 : first;
  renderSub();
}
function subSentence(x) {
  // the sentence with the clause in bold
  const i = x.sentence.indexOf(x.clause);
  const reg = x.register === "essay" ? "散文" : "知乎";
  const body =
    i < 0
      ? `<b>${esc(x.clause)}</b>`
      : `${esc(x.sentence.slice(0, i))}<b>${esc(x.clause)}</b>${esc(x.sentence.slice(i + x.clause.length))}`;
  return `<li>${body} <span class="muted">（${reg}）</span></li>`;
}
function renderSub() {
  const g = subItems[subAt],
    done = subItems.filter((x) => x.mark).length;
  const from = g.side === "deepseek_ward" ? "DeepSeek 一侧" : "人写一侧";
  const ratio = g.rate_human > 0 ? g.rate_ai / g.rate_human : Infinity;
  const lean = !isFinite(ratio)
    ? "只出现在 DeepSeek 稿里"
    : ratio >= 1
      ? `DeepSeek 稿里多 ${ratio.toFixed(1)} 倍`
      : `人写的文字里多 ${(1 / ratio).toFixed(1)} 倍`;
  const col = (xs, n, rate) =>
    xs.length ? `<ol class="clauses">${xs.map(subSentence).join("")}</ol>` : `<p class="muted">没有（${n} 处）</p>`;
  $("#sub-item").innerHTML = `
    <div class="desk-head">
      <button class="quiet" id="sub-back">返回列表</button>
      <h1>细分写法</h1>${cells(done, subItems.length)}<span class="count">第 ${subAt + 1} 小组，共 ${subItems.length} 小组；已判 ${done}</span>
    </div>
    <p class="criterion">来自上次${from}的第 ${g.group + 1} 组（上次判为：${esc(g.old_mark)}）。每千字出现：人写 ${g.rate_human}，DeepSeek ${g.rate_ai}——${lean}。加粗的是这一写法的分句，前后是它所在的整句。</p>
    <div class="pair-grid">
      <article class="sheet manuscript"><h3>人写的文字里（${g.n_human} 处）</h3>${col(g.examples.human, g.n_human)}</article>
      <article class="sheet manuscript"><h3>DeepSeek 稿里（${g.n_ai} 处）</h3>${col(g.examples.ai, g.n_ai)}</article>
    </div>
    <div class="toolbar"><input id="sub-note" class="grow" placeholder="备注（可选）：比如“左边的好，右边的空”" value="${esc(g.note)}"></div>
    <div class="desk"><div class="inner">
      <div class="keys">
        <span><kbd>←</kbd><kbd>→</kbd> 上一小组 / 下一小组</span>
        <span>${g.mark ? `已判：${esc(SUB_PICKS.find((p) => p[0] === g.mark)[2])}` : "尚未判断"}</span>
      </div>
      <span class="grow"></span>
      <div class="pat-picks">${SUB_PICKS.map(
        ([v, k, t]) =>
          `<button class="${g.mark === v ? "primary" : ""}" data-mark="${v}"><kbd>${k}</kbd> ${esc(t)}</button>`,
      ).join("")}</div>
    </div></div>`;
  $("#sub-back").onclick = () => show("label");
  $("#sub-item")
    .querySelectorAll("[data-mark]")
    .forEach((b) => (b.onclick = () => markSub(b.dataset.mark)));
}
async function markSub(mark) {
  const g = subItems[subAt];
  g.note = $("#sub-note").value.trim();
  try {
    await api("/api/subpatterns/mark", { side: "sub", idx: g.idx, mark, note: g.note });
    g.mark = mark;
    if (subAt < subItems.length - 1) subAt++;
    else toast("全部判完了");
    renderSub();
    window.scrollTo({ top: 0 });
  } catch (e) {
    fail(e);
  }
}
document.addEventListener("keydown", (e) => {
  if ($("#subpatterns").hidden || e.target.matches("textarea, input") || e.metaKey || e.ctrlKey) return;
  const g = subItems[subAt];
  if (!g) return;
  const pick = SUB_PICKS.find((p) => p[1] === e.key);
  if (pick) {
    e.preventDefault();
    markSub(pick[0]);
  } else if (e.key === "ArrowRight" && subAt < subItems.length - 1) {
    subAt++;
    renderSub();
  } else if (e.key === "ArrowLeft" && subAt > 0) {
    subAt--;
    renderSub();
  }
});

// --- Sol 批评的句子: one sentence in its paragraph + Sol's complaint; the user decides --------------------

const SF_PICKS = [
  ["fault", "1", "确实是毛病"],
  ["fine", "2", "没问题 / 写得好"],
  ["neutral", "3", "无所谓"],
];
let sfItems = [],
  sfAt = 0;
async function loadSolflag() {
  sfItems = (await api("/api/solflag")).items;
  const first = sfItems.findIndex((g) => !g.mark);
  sfAt = first < 0 ? 0 : first;
  renderSolflag();
}
function renderSolflag() {
  const g = sfItems[sfAt],
    done = sfItems.filter((x) => x.mark).length;
  const i = g.paragraph.indexOf(g.sentence);
  const para = `${esc(g.paragraph.slice(0, i))}<b>${esc(g.sentence)}</b>${esc(g.paragraph.slice(i + g.sentence.length))}`;
  $("#sf-item").innerHTML = `
    <div class="desk-head">
      <button class="quiet" id="sf-back">返回列表</button>
      <h1>Sol 批评的句子</h1>${cells(done, sfItems.length)}<span class="count">第 ${sfAt + 1} 句，共 ${sfItems.length} 句；已判 ${done}</span>
    </div>
    <p class="criterion">类别：${esc(g.cat)} · ${g.register === "essay" ? "副刊散文" : "知乎"} · 这篇 Sol 打 ${g.score} 分</p>
    <article class="sheet manuscript"><p>${para}</p></article>
    <p class="criterion">Sol 的原话：${esc(g.sol)}</p>
    <div class="toolbar"><input id="sf-note" class="grow" placeholder="备注（可选）" value="${esc(g.note)}"></div>
    <div class="desk"><div class="inner">
      <div class="keys">
        <span><kbd>←</kbd><kbd>→</kbd> 上一句 / 下一句</span>
        <span>${g.mark ? `已判：${esc(SF_PICKS.find((p) => p[0] === g.mark)[2])}` : "尚未判断"}</span>
      </div>
      <span class="grow"></span>
      <div class="pat-picks">${SF_PICKS.map(
        ([v, k, t]) =>
          `<button class="${g.mark === v ? "primary" : ""}" data-mark="${v}"><kbd>${k}</kbd> ${esc(t)}</button>`,
      ).join("")}</div>
    </div></div>`;
  $("#sf-back").onclick = () => show("label");
  $("#sf-item")
    .querySelectorAll("[data-mark]")
    .forEach((b) => (b.onclick = () => markSolflag(b.dataset.mark)));
}
async function markSolflag(mark) {
  const g = sfItems[sfAt];
  g.note = $("#sf-note").value.trim();
  try {
    await api("/api/solflag/mark", { side: "sol", idx: g.idx, mark, note: g.note });
    g.mark = mark;
    if (sfAt < sfItems.length - 1) sfAt++;
    else toast("全部判完了");
    renderSolflag();
    window.scrollTo({ top: 0 });
  } catch (e) {
    fail(e);
  }
}
document.addEventListener("keydown", (e) => {
  if ($("#solflag").hidden || e.target.matches("textarea, input") || e.metaKey || e.ctrlKey) return;
  const g = sfItems[sfAt];
  if (!g) return;
  const pick = SF_PICKS.find((p) => p[1] === e.key);
  if (pick) {
    e.preventDefault();
    markSolflag(pick[0]);
  } else if (e.key === "ArrowRight" && sfAt < sfItems.length - 1) {
    sfAt++;
    renderSolflag();
  } else if (e.key === "ArrowLeft" && sfAt > 0) {
    sfAt--;
    renderSolflag();
  }
});

const initial = location.hash.replace(/^#\/?/, "");
if (initial.startsWith("desk/")) {
  deskSet = decodeURIComponent(initial.slice(5));
  show("desk");
} else show(loaders[initial] ? initial : "label");
