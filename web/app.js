/* AuthPilot web UI. Plain JS, no build step. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

const FIELDS = [
  ["patient_name", "Patient"], ["dob", "Date of birth"], ["member_id", "Member ID"], ["payer_name", "Insurer"],
  ["provider_name", "Doctor"], ["provider_npi", "Doctor NPI"], ["cpt_code", "Procedure code"], ["icd10_codes", "Diagnosis codes"],
];
const SHORT = {
  member_id_missing: "No member ID", member_id_format: "Member ID unreadable", cpt_format: "Procedure code unreadable",
  payer_unknown: "Insurer unknown", member_id_payer_mismatch: "ID doesn't match insurer", policy_cpt_mismatch: "No matching policy",
  llm_decision_failed: "AI didn't respond", npi_checksum: "NPI invalid", icd_missing: "No diagnosis code", dob_format: "Birth date unreadable",
};
const REASONS = {
  member_id_missing: "No member ID could be found on the fax.",
  member_id_format: "The member ID couldn't be read reliably.",
  cpt_format: "The procedure code couldn't be read.",
  payer_unknown: "The insurance company couldn't be identified.",
  member_id_payer_mismatch: "The member ID doesn't belong to the named insurer.",
  policy_cpt_mismatch: "No policy matches the requested procedure.",
  llm_decision_failed: "The AI model didn't return an answer (often a rate limit).",
  npi_checksum: "The doctor's NPI number fails its check digit.",
  icd_missing: "No valid diagnosis code was found.",
  dob_format: "The date of birth couldn't be read.",
};
const CRITICAL = new Set(["member_id_missing", "member_id_format", "cpt_format", "payer_unknown", "member_id_payer_mismatch"]);
const SCAN = { clean: "clear scan", light: "slightly blurry scan", heavy: "very blurry scan" };
const DECISION = { MEETS_CRITERIA: "Ready to submit", MISSING_DOCUMENTATION: "Missing documentation", NO_PA_REQUIRED: "No prior authorization needed" };
const ICON = {
  read: '<svg viewBox="0 0 24 24"><path d="M6 3h9l4 4v14H6z"/><path d="M14 3v5h5M9 12h7M9 16h7"/></svg>',
  check: '<svg viewBox="0 0 24 24"><path d="M4 12l5 5L20 6"/></svg>',
  rules: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/></svg>',
  notes: '<svg viewBox="0 0 24 24"><path d="M9 6h11M9 12h11M9 18h11"/><path d="M4 6l1 1 2-2M4 12l1 1 2-2M4 18l1 1 2-2"/></svg>',
};
const PROGRESS = [["read", "Read fax"], ["check", "Fix errors"], ["rules", "Find rules"], ["notes", "Check notes"]];

const S = { meta: null, samples: [], doc: null, gold: null, words: [], run: {}, busy: false, outcomes: {} };

/* ---------------------------------------------------------------- boot */
init();
async function init() {
  S.meta = await (await fetch("/api/meta")).json();
  S.samples = S.meta.samples;
  const eng = $("#engine");
  const ai = S.meta.models.map((m) => `<option value="${esc(m)}">AI · ${esc(m.split("/").pop())}</option>`).join("");
  eng.innerHTML = ai + `<option value="rules">Rules only (no AI)</option>`;
  eng.value = S.meta.models.includes("openai/gpt-oss-20b") ? "openai/gpt-oss-20b" : S.meta.models[0] || "rules";
  renderList();
  const first = S.samples.find((s) => s.split === "test") || S.samples[0];
  select(first.id);
  const li = $(`.item[data-id="${first.id}"]`), list = $("#list");
  if (li) list.scrollTop = li.offsetTop - list.offsetTop - 8;
}

$$("button.nav").forEach((b) => b.addEventListener("click", () => {
  $$("button.nav").forEach((x) => x.classList.toggle("on", x === b));
  $$(".view").forEach((v) => (v.hidden = v.id !== `view-${b.dataset.view}`));
  if (b.dataset.view === "eval") loadEval();
}));
$("#runBtn").addEventListener("click", run);
$("#file").addEventListener("change", async (e) => {
  const f = e.target.files[0]; if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  const r = await fetch("/api/upload", { method: "POST", body: fd });
  if (!r.ok) return alert((await r.json()).detail || "Upload failed");
  const { id } = await r.json();
  S.samples.unshift({ id, upload: true, name: f.name });
  renderList(); select(id);
});

/* ---------------------------------------------------------------- referral list */
function renderList() {
  $("#list").innerHTML = S.samples.map((s) => `
    <li class="item ${s.id === S.doc ? "sel" : ""}" data-id="${s.id}" tabindex="0">
      <div>
        <div class="item-title">${esc(s.upload ? s.name : cap(s.procedure))}</div>
        <div class="item-sub">${s.upload ? "Your upload" : esc(s.payer_name)}</div>
      </div>
      ${S.outcomes[s.id] ? `<span class="dot" style="background:var(--${S.outcomes[s.id]})" title="Checked"></span>` : ""}
    </li>`).join("");
  $$(".item").forEach((li) => {
    li.addEventListener("click", () => select(li.dataset.id));
    li.addEventListener("keydown", (e) => e.key === "Enter" && select(li.dataset.id));
  });
}

async function select(id) {
  if (S.busy) return;
  S.doc = id; S.run = {}; S.words = [];
  const s = S.samples.find((x) => x.id === id);
  $$(".item").forEach((li) => li.classList.toggle("sel", li.dataset.id === id));
  $("#docName").textContent = s.upload ? s.name : `${cap(s.procedure)} referral`;
  $("#docSub").textContent = s.upload ? "Uploaded PDF" : `${s.payer_name} · ${SCAN[s.noise]}`;
  $("#pageImg").src = `/api/doc/${id}/page.png?dpi=130`;
  $("#overlay").innerHTML = "";
  $("#faxCaption").textContent = "";
  $("#result").hidden = true;
  $("#details").innerHTML = placeholderHTML();
  S.gold = s.upload ? null : await (await fetch(`/api/doc/${id}/gold`)).json();
}
function placeholderHTML(active = -1) {
  return `<div class="steps">${PROGRESS.map(([k, t], i) => `${i ? '<span class="arrow">→</span>' : ""}
    <div class="stepbox ${i < active ? "done" : i === active ? "now" : ""}"><span class="ico">${ICON[k]}</span>${t}</div>`).join("")}</div>`;
}
/* ---------------------------------------------------------------- run */
async function run() {
  if (S.busy || !S.doc) return;
  S.busy = true; S.run = {};
  $("#runBtn").disabled = true; $("#runBtn").textContent = "Checking…";
  $("#overlay").innerHTML = "";
  showProgress("read");
  const engine = $("#engine").value, ai = engine !== "rules";
  const fd = new FormData();
  fd.append("doc", S.doc);
  fd.append("extractor", ai ? "llm" : "rules");
  fd.append("decider", ai ? "llm" : "rules");
  if (ai) fd.append("model", engine);
  try {
    const res = await fetch("/api/run", { method: "POST", body: fd });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2);
        if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)));
      }
    }
  } catch (e) {
    onEvent({ stage: "error", message: e.message });
  }
  S.busy = false;
  $("#runBtn").disabled = false; $("#runBtn").textContent = "Check referral";
}

function showProgress(current) {
  $("#result").hidden = true;
  $("#details").innerHTML = placeholderHTML(PROGRESS.findIndex(([k]) => k === current));
}
function onEvent(ev) {
  S.run[ev.stage] = ev;
  if (ev.stage === "ocr") { S.words = ev.words; }
  if (ev.stage === "extract") { showProgress("check"); highlight(ev.raw); }
  if (ev.stage === "repair") { showProgress("rules"); highlight(ev.raw, ev.fields); }
  if (ev.stage === "policy") showProgress("notes");
  if (ev.stage === "done") renderResult(ev);
  if (ev.stage === "error") {
    const box = $("#result"); box.className = "result bad"; box.hidden = false;
    box.innerHTML = `<div class="verdict"><span class="badge">!</span><div><h2>Something went wrong</h2><p class="small">${esc(ev.message)}</p></div></div>`;
    $("#details").innerHTML = "";
  }
}

/* ---------------------------------------------------------------- result */
function renderResult(done) {
  const d = S.run.decide?.decision, pol = S.run.policy, rep = S.run.repair;
  const human = done.status !== "AUTO_COMPLETE";
  const crit = pol?.criteria || {};
  const payer = pol?.payer_name || rep?.fields?.payer_name || "this insurer";

  let cls, icon, title, body;
  if (human) {
    cls = "bad"; icon = "?"; title = "Needs review";
    const reasons = done.reasons.length ? done.reasons : ["llm_decision_failed"];
    body = `<div class="chips">${reasons.map((r) => `<span class="chip bad" title="${esc(REASONS[r] || r)}">${esc(SHORT[r] || r)}</span>`).join("")}</div>`;
  } else if (d.decision === "MEETS_CRITERIA") {
    const n = d.criteria.filter((c) => c.criterion_id.startsWith("C")).length;
    cls = "ok"; icon = "✓"; title = "Ready to submit"; body = `<p>All ${n} requirements met.</p>`;
  } else if (d.decision === "MISSING_DOCUMENTATION") {
    cls = "warn"; icon = "!"; title = `Missing ${d.missing.length} requirement${d.missing.length > 1 ? "s" : ""}`;
    body = `<ul>${d.missing.map((c) => `<li>${esc(crit[c] || c)}</li>`).join("")}</ul>`;
  } else {
    cls = "info"; icon = "→"; title = "No prior auth needed"; body = `<p>Not required by ${esc(payer)}.</p>`;
  }

  let answer = "";
  if (S.gold) {
    const right = d && d.decision === S.gold.decision && JSON.stringify([...(d.missing || [])].sort()) === JSON.stringify(S.gold.missing);
    const g = DECISION[S.gold.decision] + (S.gold.missing.length ? ` (${S.gold.missing.join(", ")})` : "");
    answer = human ? `<span class="pill warn" title="Correct answer: ${esc(g)}">Sent to a person · safe</span>`
           : right ? `<span class="pill ok">✓ Correct</span>`
                   : `<span class="pill bad" title="Correct answer: ${esc(g)}">✗ Wrong · answer: ${esc(g)}</span>`;
    S.outcomes[S.doc] = human ? "warn" : right ? "ok" : "bad";
    renderList();
  }
  const box = $("#result");
  box.className = `result ${cls}`; box.hidden = false;
  box.innerHTML = `<div class="verdict"><span class="badge">${icon}</span><div class="vbody"><div class="vhead"><h2>${title}</h2>${answer}</div>${body}</div></div>`;

  $("#details").innerHTML = requirementsPanel(d, pol, rep) + fieldsPanel(rep) + techPanel(done);
  $$(".fields tr[data-field]").forEach((r) => {
    r.addEventListener("mouseenter", () => focusField(r.dataset.field, true));
    r.addEventListener("mouseleave", () => focusField(r.dataset.field, false));
  });
  $("#faxCaption").textContent = "Yellow = what AuthPilot read";
}
const shortCrit = (t) => (t.length > 60 ? t.slice(0, 57) + "…" : t);

function requirementsPanel(d, pol, rep) {
  const head = (extra = "") => `<div class="phead"><h3>Requirements</h3><span class="muted">${esc(pol?.policy_id || "")}</span></div>${extra}`;
  if (!pol?.policy_id) return `<section class="panel">${head(`<p class="muted">No policy found.</p>`)}</section>`;
  if (!d) return `<section class="panel">${head(`<p class="muted">Couldn't be checked.</p>`)}</section>`;
  if (!d.pa_required) return `<section class="panel">${head(`<p class="muted">None: this procedure doesn't need prior auth.</p>`)}</section>`;
  const low = (rep?.fields?.clinical_note || "").toLowerCase();
  const rows = d.criteria.map((c) => {
    const waiver = c.criterion_id.startsWith("R");
    const text = pol.criteria[c.criterion_id] || c.criterion_id;
    const [k, ic, tip] = waiver ? (c.met ? ["y", "✓", "Exception documented"] : ["o", "–", "Exception not documented"])
                               : c.met ? ["y", "✓", "Documented"] : ["n", "✕", "Missing"];
    const found = c.evidence && low.includes(c.evidence.toLowerCase().trim().replace(/\.$/, ""));
    const tags = [c.evidence && !found ? "quote not in note" : "", !waiver && c.evidence && !c.met ? "contradicts verdict" : ""].filter(Boolean)
      .map((t) => `<span class="tag">${t}</span>`).join("");
    return `<div class="req ${waiver && !c.met ? "dim" : ""}"><span class="req-icon ${k}" title="${tip}">${ic}</span><div>
      <div class="req-text">${waiver ? '<span class="muted">Exception · </span>' : ""}${esc(text)}</div>
      ${c.evidence ? `<div class="quote">“${esc(c.evidence)}”</div>` : ""}${tags}</div></div>`;
  }).join("");
  return `<section class="panel">${head()}${rows}</section>`;
}
function markNote(note, crits) {
  const low = note.toLowerCase(), ranges = [];
  for (const c of crits || []) {
    if (!c.evidence) continue;
    const q = c.evidence.toLowerCase().trim().replace(/\.$/, "");
    const i = low.indexOf(q);
    if (i >= 0 && !ranges.some((r) => i < r[1] && i + q.length > r[0])) ranges.push([i, i + q.length]);
  }
  ranges.sort((a, b) => a[0] - b[0]);
  let out = "", p = 0;
  for (const [a, b] of ranges) { out += esc(note.slice(p, a)) + `<mark style="background:var(--mark)">${esc(note.slice(a, b))}</mark>`; p = b; }
  return out + esc(note.slice(p));
}

const show = (v) => (Array.isArray(v) ? v.join(", ") : v ?? "");
const has = (v) => (Array.isArray(v) ? v.length > 0 : v != null && v !== "");
const norm = (s) => String(s ?? "").toUpperCase().replace(/[^A-Z0-9]/g, "");

function fieldsPanel(rep) {
  if (!rep) return "";
  const g = S.gold?.fields;
  const rows = FIELDS.map(([k, label]) => {
    const raw = show(rep.raw[k]), val = show(rep.fields[k]);
    let cell = has(rep.fields[k]) ? esc(val) : `<span class="muted">—</span>`;
    if (raw && norm(raw) !== norm(val) && has(rep.fields[k])) cell += ` <span class="tag fixed" title="Scanned as: ${esc(raw)}">fixed</span>`;
    if (g) {
      const sorted = (v) => (Array.isArray(v) ? [...v].sort() : v);
      if (norm(show(sorted(g[k]))) !== norm(show(sorted(rep.fields[k])))) cell += ` <span class="tag" title="Should be: ${esc(show(g[k]))}">wrong</span>`;
    }
    return `<tr data-field="${k}"><td>${label}</td><td>${cell}</td></tr>`;
  }).join("");
  const chips = rep.issues.length ? `<div class="chips" style="margin-top:10px">${rep.issues.map((i) => `<span class="chip ${CRITICAL.has(i) ? "bad" : "warn"}" title="${esc(REASONS[i] || i)}">${esc(SHORT[i] || i)}</span>`).join("")}</div>` : "";
  return `<section class="panel"><div class="phead"><h3>From the fax</h3></div><table class="fields">${rows}</table>${chips}</section>`;
}
function techPanel(done) {
  const t = done.timings || {}, tot = Object.values(t).reduce((a, b) => a + b, 0);
  const ai = done.llm ? `<span>${done.llm.calls} AI calls</span><span>${(done.llm.input_tokens + done.llm.output_tokens).toLocaleString()} tokens</span><span>$${done.llm.cost_usd.toFixed(4)} at list price</span>` : `<span>No AI used</span>`;
  const err = done.llm?.errors?.length ? `<p class="err">${esc(done.llm.errors[0])}</p>` : "";
  const pol = S.run.policy;
  return `<details class="panel tech"><summary>Technical details</summary>
    <div class="kv"><span>Total ${tot.toFixed(1)} s</span>${Object.entries(t).map(([k, v]) => `<span>${k} ${v.toFixed(2)} s</span>`).join("")}</div>
    <div class="kv" style="margin-top:4px">${ai}</div>${err}
    ${S.run.repair?.fields?.clinical_note ? `<h4>Doctor's note</h4><pre>${esc(S.run.repair.fields.clinical_note)}</pre>` : ""}
    <h4>Text read from the fax (OCR)</h4><pre>${esc(S.run.ocr?.text || "")}</pre>
    ${pol?.sections ? `<h4>Full policy text · ${esc(pol.policy_id)}</h4><pre>${esc(pol.sections.map((s) => `${s.section}\n${s.text}`).join("\n\n"))}</pre>` : ""}
  </details>`;
}

/* fax highlights from OCR word boxes */
function highlight(raw, fixed) {
  const ov = $("#overlay"); ov.innerHTML = "";
  const W = S.words.map((w) => norm(w.t));
  FIELDS.forEach(([k]) => {
    const vals = [].concat(raw?.[k] ?? []).concat(fixed ? [].concat(fixed[k] ?? []) : []);
    for (const v of vals) {
      const toks = String(v).split(/\s+/).map(norm).filter(Boolean);
      if (!toks.length) continue;
      for (let i = 0; i + toks.length <= W.length; i++) {
        if (!toks.every((t, j) => W[i + j] === t)) continue;
        const ws = S.words.slice(i, i + toks.length), p = 0.003;
        const x = Math.min(...ws.map((w) => w.x)), y = Math.min(...ws.map((w) => w.y));
        const x2 = Math.max(...ws.map((w) => w.x + w.w)), y2 = Math.max(...ws.map((w) => w.y + w.h));
        ov.insertAdjacentHTML("beforeend", `<div class="hl" data-field="${k}" style="left:${(x - p) * 100}%;top:${(y - p) * 100}%;width:${(x2 - x + 2 * p) * 100}%;height:${(y2 - y + 2 * p) * 100}%"></div>`);
        break;
      }
    }
  });
}
function focusField(k, on) { $$(`#overlay .hl[data-field="${k}"]`).forEach((el) => el.classList.toggle("focus", on)); }

/* ---------------------------------------------------------------- evaluation */
let EV = null;
async function loadEval() {
  if (!EV) EV = await (await fetch("/api/evals")).json();
  const e = EV.e2e; if (!e) return;
  const base = e.rows.find((r) => r.config === e.base);
  const best = e.rows.find((r) => r.config === "llm/llm[openai/gpt-oss-20b]") || e.rows.filter((r) => r.config.startsWith("llm/llm"))[0];
  const ret = EV.retrieval || [];
  const r0 = ret.find((r) => r.config === "section/hybrid_rerank"), r1 = ret.find((r) => r.config === "section_ctx/hybrid_rerank");
  const pct = (x) => `${Math.round(x * 100)}%`;
  $("#kpis").innerHTML = (best ? `
    <div class="kpi"><div class="num"><span>${pct(base.task_completion.p)} →</span>${pct(best.task_completion.p)}</div>
      <p>Handled with no person</p></div>
    <div class="kpi"><div class="num"><span>${pct(base.unsafe_error.p)} →</span>${pct(best.unsafe_error.p)}</div>
      <p>Closed automatically but wrong</p></div>` : "") +
    (r0 && r1 ? `<div class="kpi"><div class="num"><span>${r0.mrr.toFixed(2)} →</span>${r1.mrr.toFixed(2)}</div>
      <p>Policy search quality (MRR)</p></div>` : "");
  drawCI("#chartTask", "Handled with no person", "higher is better", e, "task_completion");
  drawCI("#chartUnsafe", "Closed automatically but wrong", "lower is better", e, "unsafe_error");
  const pick = ["fixed/hybrid_rerank", "section/hybrid_rerank", "section_ctx/bm25", "section_ctx/dense", "section_ctx/hybrid_rerank"];
  const rname = { "fixed/hybrid_rerank": "Fixed-size chunks", "section/hybrid_rerank": "Sections", "section_ctx/bm25": "Labelled sections, keyword search", "section_ctx/dense": "Labelled sections, semantic search", "section_ctx/hybrid_rerank": "Labelled sections, both + re-ranking" };
  $("#retTable").innerHTML = table(["Approach", "MRR", "Top-1", "Top-5"], pick.map((c) => ret.find((r) => r.config === c)).filter(Boolean)
    .map((r) => ({ hi: r.config === "section_ctx/hybrid_rerank", cells: [rname[r.config], r.mrr.toFixed(2), pct(r["recall@1"]), pct(r["recall@5"])] })));
  $("#extTable").innerHTML = table(["Approach", "All fields right", "Member ID accuracy"], (EV.extraction || []).map((r) => ({
    hi: r.config === "rules_repair", cells: [r.config === "rules" ? "Pattern matching" : "Pattern matching + format fixes", pct(r.doc_exact), pct(r.member_id_f1)] })));
}
function table(head, rows) {
  return `<table><thead><tr>${head.map((h, i) => `<th class="${i ? "num" : ""}">${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr class="${r.hi ? "hi" : ""}">${r.cells.map((c, i) => `<td class="${i ? "num" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
function label(c) {
  const m = c.match(/\[(?:.*\/)?(.*)\]/), model = m ? m[1] : "";
  if (c.startsWith("llm/llm") || c.startsWith("rules/llm")) return model;
  return { "rules/rules-norepair": "Rules, no format fixes", "rules/rules": "Rules (baseline)", "rules/rules+key": "Rules + exact policy lookup", "rules/embed+key": "Rules + similarity matching" }[c] || c;
}
function tipName(c) {
  return c.startsWith("llm/llm") ? `AI does both · ${label(c)}` : c.startsWith("rules/llm") ? `Rules read, AI checks · ${label(c)}` : label(c);
}
function drawCI(sel, title, sub, e, metric) {
  const fig = $(sel);
  const groups = [["RULES ENGINE", (c) => c.startsWith("rules/") && !c.startsWith("rules/llm")], ["AI CHECKS RULES ONLY", (c) => c.startsWith("rules/llm")], ["AI DOES BOTH", (c) => c.startsWith("llm/llm")]];
  const items = [];
  groups.forEach(([g, f]) => { const rs = e.rows.filter((r) => f(r.config)); if (rs.length) { items.push({ group: g }); rs.forEach((r) => items.push(r)); } });
  const W = Math.max(400, (fig.clientWidth || 500) - 40), L = 190, R = 56, rowH = 24, top = 4, H = top + items.length * rowH + 26;
  const x = (v) => L + v * (W - L - R);
  const base = e.rows.find((r) => r.config === e.base)[metric].p;
  let y = top, svg = "";
  [0, .25, .5, .75, 1].forEach((t) => { svg += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 22}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${t * 100}%</text>`; });
  svg += `<line class="base" x1="${x(base)}" x2="${x(base)}" y1="${top}" y2="${H - 22}"/><text x="${W - R + 6}" y="${top + 12}" class="grp">p-value</text>`;
  items.forEach((it) => {
    const cy = y + rowH / 2;
    if (it.group) { svg += `<text x="0" y="${cy + 4}" class="grp">${it.group}</text>`; y += rowH; return; }
    const m = it[metric], p = m.p_vs_base == null ? "–" : m.p_vs_base < 0.01 ? "<.01" : m.p_vs_base.toFixed(2).replace(/^0/, "");
    svg += `<g class="row" data-tip="${esc(tipName(it.config))}|${m.k} of ${m.n} referrals (${pct(m.p)})|95% range ${pct(m.lo)} to ${pct(m.hi)}|${m.p_vs_base == null ? "Baseline" : `p = ${m.p_vs_base.toPrecision(2)} vs rules baseline`}">
      <rect class="hit" x="0" y="${y}" width="${W}" height="${rowH}"/>
      <text x="8" y="${cy + 4}" class="lbl">${esc(label(it.config))}</text>
      <line class="ci" x1="${x(m.lo)}" x2="${x(m.hi)}" y1="${cy}" y2="${cy}"/>
      <circle class="pt ${it.config === e.base ? "baseline" : ""}" cx="${x(m.p)}" cy="${cy}" r="5"/>
      <text x="${W - R + 6}" y="${cy + 4}">${p}</text></g>`;
    y += rowH;
  });
  fig.innerHTML = `<div class="phead"><h3>${title}</h3><span class="muted">${sub}</span></div>
    <div class="legend"><span><i class="lg-dot"></i>result</span><span><i class="lg-bar"></i>95% range</span><span><i class="lg-base"></i>rules baseline</span><span>p &lt; .05 = real difference</span></div>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}">${svg}</svg>`;
  const tip = $("#tip");
  $$(".row", fig).forEach((g) => {
    g.addEventListener("mousemove", (ev) => {
      tip.innerHTML = g.dataset.tip.split("|").map((s, i) => (i ? esc(s) : `<b>${esc(s)}</b>`)).join("<br>");
      tip.hidden = false;
      tip.style.left = `${Math.min(ev.clientX + 14, innerWidth - 290)}px`; tip.style.top = `${ev.clientY + 14}px`;
    });
    g.addEventListener("mouseleave", () => (tip.hidden = true));
  });
}
const pct = (x) => `${Math.round(x * 100)}%`;
let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => EV && !$("#view-eval").hidden && loadEval(), 150); });
