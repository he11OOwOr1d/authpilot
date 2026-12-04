/* AuthPilot · the fax desk. Vanilla JS, no build step. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const FIELDS = [
  ["patient_name", "Patient"], ["dob", "DOB"], ["member_id", "Member ID"], ["payer_name", "Payer"],
  ["provider_name", "Provider"], ["provider_npi", "NPI"], ["cpt_code", "CPT"], ["icd10_codes", "ICD-10"],
];
const CRITICAL = new Set(["member_id_missing", "member_id_format", "cpt_format", "payer_unknown", "member_id_payer_mismatch"]);
const ISSUE_TEXT = {
  member_id_missing: "member ID missing", member_id_format: "member ID malformed", cpt_format: "CPT unreadable",
  payer_unknown: "payer unknown", member_id_payer_mismatch: "ID ≠ payer", npi_checksum: "NPI fails Luhn",
  icd_missing: "no valid ICD-10", dob_format: "DOB unreadable", policy_cpt_mismatch: "policy ≠ CPT",
  llm_decision_failed: "LLM decision failed",
};
const STEPS = [
  ["ocr", "Scan", "Tesseract OCR"], ["extract", "Read", "field extraction"], ["repair", "Repair", "validate & fix"],
  ["policy", "Policy", "payer rules"], ["decide", "Criteria", "evidence check"], ["done", "Route", "decision"],
];

const S = { meta: null, samples: [], filter: "all", doc: null, engine: "rules", running: false,
            words: [], gold: null, run: {}, outcomes: {} };

/* ------------------------------------------------------------------ boot */
init();
async function init() {
  S.meta = await (await fetch("/api/meta")).json();
  S.samples = S.meta.samples;
  const sel = $("#model");
  sel.innerHTML = S.meta.models.length ? S.meta.models.map((m) => `<option>${esc(m)}</option>`).join("")
                                       : `<option>no LLM key</option>`;
  const def = S.meta.models.indexOf("openai/gpt-oss-20b");
  if (def >= 0) sel.selectedIndex = def;
  if (!S.meta.llm) $$("#engine button").forEach((b) => b.dataset.engine !== "rules" && (b.disabled = true, b.title = "Set GROQ_API_KEY or ANTHROPIC_API_KEY to enable"));
  syncModel();
  renderInbox();
  select(S.samples.find((s) => s.split === "test")?.id || S.samples[0].id);
  document.body.classList.toggle("key", $("#answerKey").checked);
}

/* ------------------------------------------------------------------ top controls */
$$(".tab").forEach((t) => t.addEventListener("click", () => {
  $$(".tab").forEach((x) => { x.classList.toggle("active", x === t); x.setAttribute("aria-selected", x === t); });
  $$(".view").forEach((v) => (v.hidden = v.id !== `view-${t.dataset.view}`));
  if (t.dataset.view === "lab") loadLab();
}));
$$("#engine button").forEach((b) => b.addEventListener("click", () => {
  if (b.disabled) return;
  S.engine = b.dataset.engine;
  $$("#engine button").forEach((x) => x.classList.toggle("on", x === b));
  syncModel();
}));
function syncModel() { $("#model").disabled = S.engine === "rules" || !S.meta.llm; }
$("#answerKey").addEventListener("change", (e) => document.body.classList.toggle("key", e.target.checked));
$("#runBtn").addEventListener("click", run);
document.addEventListener("keydown", (e) => {
  if ($("#view-desk").hidden || e.target.matches("input, select, textarea") || e.metaKey || e.ctrlKey) return;
  if (e.key === "r" || e.key === "R") { e.preventDefault(); run(); }
  if (["ArrowDown", "ArrowUp", "j", "k"].includes(e.key)) {
    e.preventDefault();
    const items = $$(".fax"), i = items.findIndex((x) => x.dataset.id === S.doc);
    const n = items[Math.max(0, Math.min(items.length - 1, i + (e.key === "ArrowDown" || e.key === "j" ? 1 : -1)))];
    if (n) { select(n.dataset.id); n.scrollIntoView({ block: "nearest" }); }
  }
});

/* ------------------------------------------------------------------ inbox */
$$("#noiseFilter .chip").forEach((c) => c.addEventListener("click", () => {
  S.filter = c.dataset.noise;
  $$("#noiseFilter .chip").forEach((x) => x.classList.toggle("on", x === c));
  renderInbox();
}));
function renderInbox() {
  const list = S.samples.filter((s) => S.filter === "all" || s.noise === S.filter || s.upload);
  $("#inboxCount").textContent = `${list.length}`;
  const lvl = { clean: 3, light: 2, heavy: 1 };
  $("#faxList").innerHTML = list.map((s) => `
    <li class="fax ${s.id === S.doc ? "sel" : ""}" data-id="${s.id}" tabindex="0">
      <img class="thumb" loading="lazy" src="/api/doc/${s.id}/page.png?dpi=40" alt="">
      <div style="min-width:0">
        <div class="fax-id">${s.upload ? "upload" : s.id}</div>
        <div class="fax-proc">${esc(s.upload ? s.name : s.procedure)}</div>
        <div class="fax-payer">${s.upload ? "your PDF" : `${esc(s.payer_name)} · CPT ${s.cpt}`}</div>
      </div>
      <div class="fax-right">
        ${s.upload ? "" : `<span class="bars" title="scan quality: ${s.noise}">${[1, 2, 3].map((i) => `<i class="${i <= lvl[s.noise] ? "on" : ""}"></i>`).join("")}</span>
        <span class="split">${s.split}</span>`}
        ${S.outcomes[s.id] ? `<span class="done-dot" style="background:var(--${S.outcomes[s.id]})" title="last run"></span>` : ""}
      </div>
    </li>`).join("");
  $$(".fax").forEach((li) => {
    li.addEventListener("click", () => select(li.dataset.id));
    li.addEventListener("keydown", (e) => e.key === "Enter" && select(li.dataset.id));
  });
}

/* upload */
const drop = $("#drop");
$("#file").addEventListener("change", (e) => e.target.files[0] && upload(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]));
async function upload(file) {
  const fd = new FormData(); fd.append("file", file);
  const r = await fetch("/api/upload", { method: "POST", body: fd });
  if (!r.ok) { alert((await r.json()).detail || "upload failed"); return; }
  const { id } = await r.json();
  S.samples.unshift({ id, upload: true, name: file.name });
  renderInbox(); select(id);
}

/* ------------------------------------------------------------------ select a document */
async function select(id) {
  if (S.running) return;
  S.doc = id; S.words = []; S.run = {};
  const s = S.samples.find((x) => x.id === id);
  $$(".fax").forEach((li) => li.classList.toggle("sel", li.dataset.id === id));
  $("#docId").textContent = s.upload ? s.name : id;
  $("#docMeta").textContent = s.upload ? "uploaded PDF" : `${s.procedure} · ${s.payer_name}`;
  $("#pageImg").src = `/api/doc/${id}/page.png?dpi=130`;
  $("#overlay").innerHTML = "";
  resetStamp();
  const now = new Date();
  $("#faxStrip").innerHTML = `<span>FAX · RECEIVED ${now.toTimeString().slice(0, 5)} · PG 1/1</span><span>${s.upload ? "SOURCE: UPLOAD" : `SCAN: ${s.noise.toUpperCase()} · FORM ${s.layout}`}</span>`;
  $("#trailEmpty").hidden = false; $("#steps").hidden = true;
  S.gold = s.upload ? null : await (await fetch(`/api/doc/${id}/gold`)).json();
}
function resetStamp() { const st = $("#stamp"); st.className = "stamp"; st.innerHTML = ""; }

/* ------------------------------------------------------------------ run the agent (SSE over fetch) */
async function run() {
  if (S.running || !S.doc) return;
  S.running = true; S.run = {};
  const btn = $("#runBtn"); btn.disabled = true; btn.classList.add("busy");
  $("#overlay").innerHTML = ""; resetStamp();
  $("#trailEmpty").hidden = true;
  const steps = $("#steps"); steps.hidden = false;
  steps.innerHTML = STEPS.map(([k, t, sub], i) => `
    <li class="step pending" id="step-${k}">
      <span class="step-dot">${String(i + 1).padStart(2, "0")}</span>
      <div class="step-head"><span class="step-title">${t}<small>${sub}</small></span><span class="time"></span></div>
      <div class="step-slot"></div>
    </li>`).join("");
  activate("ocr");
  $("#page").classList.add("scanning");

  const [extractor, decider] = { rules: ["rules", "rules"], hybrid: ["rules", "llm"], llm: ["llm", "llm"] }[S.engine];
  const fd = new FormData();
  fd.append("doc", S.doc); fd.append("extractor", extractor); fd.append("decider", decider);
  if (S.engine !== "rules") fd.append("model", $("#model").value);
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
        if (line.startsWith("data: ")) handle(JSON.parse(line.slice(6)));
      }
    }
  } catch (e) {
    handle({ stage: "error", message: e.message });
  }
  $("#page").classList.remove("scanning");
  S.running = false; btn.disabled = false; btn.classList.remove("busy");
}

function activate(key) {
  const el = $(`#step-${key}`); if (!el) return;
  el.classList.remove("pending"); el.classList.add("active");
}
function finish(key, html, cls = "ok", secs) {
  const el = $(`#step-${key}`);
  el.classList.remove("pending", "active"); el.classList.add(cls);
  if (secs != null) $(".time", el).textContent = fmtS(secs);
  $(".step-slot", el).innerHTML = `<div class="step-body">${html}</div>`;
  const nxt = STEPS[STEPS.findIndex(([k]) => k === key) + 1];
  if (nxt && cls !== "bad-stop") activate(nxt[0]);
  el.scrollIntoView({ block: "nearest", behavior: "smooth" });
}
const fmtS = (s) => (s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(1)} s`);

function handle(ev) {
  S.run[ev.stage] = ev;
  switch (ev.stage) {
    case "ocr": return onOcr(ev);
    case "extract": return onExtract(ev);
    case "repair": return onRepair(ev);
    case "policy": return onPolicy(ev);
    case "decide": return onDecide(ev);
    case "done": return onDone(ev);
    case "error": {
      const cur = $(".step.active") || $(".step.pending");
      if (cur) finish(cur.id.replace("step-", ""), `<div class="card err">${esc(ev.message)}</div>`, "bad");
      $$(".step.pending").forEach((x) => x.remove());
    }
  }
}

/* ---- 01 scan */
function onOcr(ev) {
  S.words = ev.words;
  $("#page").classList.remove("scanning");
  const chars = ev.text.replace(/\s/g, "").length;
  finish("ocr", `<div class="card">
      <div class="stats"><span><b>${ev.words.length}</b> words</span><span><b>${chars.toLocaleString()}</b> characters</span><span>300 dpi · psm 4</span></div>
      <details><summary>raw OCR text</summary><pre class="ocr">${esc(ev.text)}</pre></details>
    </div>`, "ok", ev.seconds);
}

/* ---- 02 read */
function onExtract(ev) {
  const errs = ev.llm_errors?.length ? `<p class="err">LLM: ${esc(ev.llm_errors[0].slice(0, 140))}</p>` : "";
  const n = FIELDS.filter(([k]) => hasVal(ev.raw[k])).length;
  finish("extract", `<div class="card"><div class="stats"><span><b>${n}/8</b> fields found</span><span>${S.engine === "llm" ? esc($("#model").value) : "regex extractor"}</span></div>${errs}</div>`,
    n === 8 && !errs ? "ok" : "warn", ev.seconds);
  highlight(ev.raw, null);
}
const hasVal = (v) => (Array.isArray(v) ? v.length > 0 : v != null && v !== "");
const show = (v) => (Array.isArray(v) ? v.join(", ") : v ?? "");

/* ---- 03 repair */
function onRepair(ev) {
  const g = S.gold?.fields;
  const rows = FIELDS.map(([k, label]) => {
    const raw = show(ev.raw[k]), fix = show(ev.fields[k]);
    let val;
    if (!hasVal(ev.fields[k]) && !hasVal(ev.raw[k])) val = `<span class="null">not found</span>`;
    else if (raw && raw !== fix) val = `<del>${esc(raw)}</del><span class="arrow">→</span><ins>${esc(fix) || "∅"}</ins>`;
    else val = esc(fix);
    let mark = "";
    if (g) {
      const ok = norm(show(Array.isArray(g[k]) ? [...g[k]].sort() : g[k])) === norm(show(Array.isArray(ev.fields[k]) ? [...ev.fields[k]].sort() : ev.fields[k]));
      mark = `<div class="verdict-mark keyonly ${ok ? "ok-mark" : "bad-mark"}" title="${ok ? "matches ground truth" : "ground truth: " + esc(show(g[k]))}">${ok ? "✓ match" : "✗ " + esc(show(g[k])).slice(0, 18)}</div>`;
    } else mark = `<div class="keyonly"></div>`;
    return `<div class="frow" data-field="${k}"><div class="flabel">${label}</div><div class="fval">${val}</div>${mark}</div>`;
  }).join("");
  const crit = ev.issues.filter((i) => CRITICAL.has(i));
  const chips = ev.issues.length
    ? ev.issues.map((i) => `<span class="issue ${CRITICAL.has(i) ? "crit" : ""}">${CRITICAL.has(i) ? "⚠ " : ""}${esc(ISSUE_TEXT[i] || i)}</span>`).join("")
    : `<span class="issue clean">✓ every field passes its format check</span>`;
  const fixes = FIELDS.filter(([k]) => show(ev.raw[k]) && show(ev.raw[k]) !== show(ev.fields[k])).length;
  finish("repair", `<div class="card">
      <div class="fields">${rows}</div>
      <div class="issues">${chips}</div>
      <p class="muted small" style="margin:8px 0 0">${fixes ? `${fixes} OCR repair${fixes > 1 ? "s" : ""} accepted because the result fits a known format.` : "No repairs needed."}${crit.length ? " Critical issues will send this case to a human." : ""}</p>
    </div>`, crit.length ? "bad" : ev.issues.length ? "warn" : "ok");
  highlight(ev.raw, ev.fields);
  $$(".frow").forEach((r) => {
    r.addEventListener("mouseenter", () => focusField(r.dataset.field, true));
    r.addEventListener("mouseleave", () => focusField(r.dataset.field, false));
  });
}
const norm = (s) => String(s ?? "").toUpperCase().replace(/[^A-Z0-9]/g, "");

/* page highlights: find each field's value as a run of OCR words */
function highlight(raw, fixed) {
  const ov = $("#overlay"); ov.innerHTML = "";
  const W = S.words.map((w) => norm(w.t));
  FIELDS.forEach(([k, label]) => {
    const vals = [].concat(raw?.[k] ?? []).concat(fixed ? [].concat(fixed[k] ?? []) : []);
    const repaired = fixed && show(raw?.[k]) && show(raw?.[k]) !== show(fixed[k]);
    const seen = new Set();
    for (const v of vals) {
      const toks = String(v).split(/\s+/).map(norm).filter(Boolean);
      if (!toks.length) continue;
      for (let i = 0; i + toks.length <= W.length; i++) {
        if (seen.has(i)) continue;
        if (toks.every((t, j) => W[i + j] === t || (toks.length === 1 && W[i + j].length > 3 && W[i + j] === t))) {
          const ws = S.words.slice(i, i + toks.length);
          const x = Math.min(...ws.map((w) => w.x)), y = Math.min(...ws.map((w) => w.y));
          const x2 = Math.max(...ws.map((w) => w.x + w.w)), y2 = Math.max(...ws.map((w) => w.y + w.h));
          const pad = 0.003;
          ov.insertAdjacentHTML("beforeend",
            `<div class="hl ${repaired ? "fixed" : ""}" data-field="${k}" style="left:${(x - pad) * 100}%;top:${(y - pad) * 100}%;width:${(x2 - x + 2 * pad) * 100}%;height:${(y2 - y + 2 * pad) * 100}%;animation-delay:${ov.children.length * 40}ms"></div>
             <span class="hl-tag" data-field="${k}" style="left:${(x - pad) * 100}%;top:${(y - pad) * 100}%">${label}${repaired ? " · repaired" : ""}</span>`);
          seen.add(i);
          break;
        }
      }
    }
  });
}
function focusField(k, on) {
  $$(`#overlay [data-field="${k}"]`).forEach((el) => el.classList.toggle(el.classList.contains("hl") ? "focus" : "show", on));
}

/* ---- 04 policy */
function onPolicy(ev) {
  if (!ev.policy_id) return finish("policy", `<div class="card err">No policy found for this payer and CPT code.</div>`, "bad", ev.seconds);
  const coding = ev.sections.find((s) => s.section === "Coding")?.text || "";
  const paReq = !/Prior authorization required: No/.test(coding);
  const crit = Object.entries(ev.criteria).map(([id, t]) => `<div class="crit" style="grid-template-columns:34px 1fr"><span class="cid ${id[0] === "R" ? "r" : ""}">${id}</span><span class="ctext">${esc(t)}</span></div>`).join("");
  const secs = ev.sections.map((s) => `<h5>${esc(s.section)}</h5><div>${esc(s.text)}</div>`).join("");
  finish("policy", `<div class="card">
      <div class="policy-id">${esc(ev.policy_id)}</div>
      <div class="policy-title">${esc(ev.title || "")}</div>
      <div class="kv"><span>Payer <b>${esc(ev.payer_name || "?")}</b></span><span>PA required <b>${paReq ? "yes" : "no"}</b></span>${ev.weeks ? `<span>Therapy threshold <b>${ev.weeks} weeks</b></span>` : ""}</div>
      ${paReq ? `<div style="margin-top:8px">${crit}</div>` : ""}
      <details class="policy-sec"><summary>full policy text</summary>${secs}</details>
    </div>`, "ok", ev.seconds);
}

/* ---- 05 criteria */
function onDecide(ev) {
  const d = ev.decision;
  if (!d) return finish("decide", `<div class="card err">The decision step failed (see Route). The case goes to a human.</div>`, "bad", ev.seconds);
  const pol = S.run.policy?.criteria || {};
  const note = S.run.repair?.fields?.clinical_note || "";
  let html = "";
  if (!d.pa_required) {
    html = `<div class="card"><p style="margin:0">This payer does not require prior authorization for this procedure, so no criteria need checking.</p></div>`;
  } else {
    const rows = d.criteria.map((c) => {
      const isR = c.criterion_id.startsWith("R");
      const found = c.evidence ? note.toLowerCase().includes(c.evidence.toLowerCase().trim().replace(/[.]$/, "")) : true;
      const contradict = !isR && c.evidence && !c.met;
      const ev_ = c.evidence ? `<span class="quote">${esc(c.evidence)}</span>${found ? "" : `<span class="issue" style="display:inline-block;margin-top:4px">quote not found verbatim in note</span>`}${contradict ? `<span class="issue crit" style="display:inline-block;margin-top:4px" title="The model cites evidence but marks the criterion unmet: a self-contradiction worth a human look">⚠ evidence cited but marked missing</span>` : ""}`
                             : `<span class="quote none">${c.met && !isR ? "duration parsed from the note" : "no supporting text in the note"}</span>`;
      const met = isR ? (c.met ? `<span class="met y">● waiver</span>` : `<span class="met w">○ not documented</span>`)
                      : (c.met ? `<span class="met y">✓ met</span>` : `<span class="met n">✗ missing</span>`);
      return `<div class="crit"><span class="cid ${isR ? "r" : ""}">${esc(c.criterion_id)}</span><span class="ctext">${esc(pol[c.criterion_id] || "")}${ev_}</span>${met}</div>`;
    }).join("");
    html = `<div class="card">${rows}${d.bypass_triggered ? `<p class="small" style="margin:6px 0 0;color:var(--blue)">A waiver (R) condition is documented, so all C criteria count as met.</p>` : ""}</div>`;
  }
  html += `<div class="card"><p class="label-sm">Clinical note · evidence highlighted</p><div class="note">${markNote(note, d.criteria)}</div></div>`;
  const miss = d.decision === "MISSING_DOCUMENTATION";
  finish("decide", html, miss ? "warn" : "ok", ev.seconds);
}
function markNote(note, crits) {
  if (!note) return `<span class="muted">No clinical note extracted.</span>`;
  const low = note.toLowerCase(), ranges = [];
  for (const c of crits || []) {
    if (!c.evidence) continue;
    const q = c.evidence.toLowerCase().trim().replace(/[.]$/, "");
    const i = low.indexOf(q);
    if (i >= 0 && !ranges.some((r) => i < r[1] && i + q.length > r[0])) ranges.push([i, i + q.length, c.criterion_id]);
  }
  ranges.sort((a, b) => a[0] - b[0]);
  let out = "", p = 0;
  for (const [a, b, id] of ranges) { out += esc(note.slice(p, a)) + `<mark>${esc(note.slice(a, b))}<sup>${id}</sup></mark>`; p = b; }
  return out + esc(note.slice(p));
}

/* ---- 06 route */
function onDone(ev) {
  const d = S.run.decide?.decision;
  const human = ev.status !== "AUTO_COMPLETE";
  let color, icon, title, sub, stamp;
  if (human) {
    color = "red"; icon = "!"; title = "Send to a human";
    sub = ev.reasons.length ? ev.reasons.map((r) => ISSUE_TEXT[r] || r).join(" · ") : "decision unavailable";
    stamp = `Human review<small>${esc(sub)}</small>`;
  } else if (d.decision === "MEETS_CRITERIA") {
    color = "green"; icon = "✓"; title = "Ready to submit"; sub = "every criterion is documented"; stamp = `Ready to submit<small>criteria met</small>`;
  } else if (d.decision === "MISSING_DOCUMENTATION") {
    color = "amber"; icon = "…"; title = `Request ${d.missing.join(", ")} from the clinic`; sub = "documentation missing before submission";
    stamp = `Docs missing<small>${esc(d.missing.join(" · "))}</small>`;
  } else {
    color = "blue"; icon = "→"; title = "No prior auth needed"; sub = "schedule the procedure"; stamp = `No PA needed<small>proceed</small>`;
  }
  const t = ev.timings, tot = Object.values(t).reduce((a, b) => a + b, 0) || 1, mx = Math.max(...Object.values(t)) || 1;
  const timing = Object.entries(t).map(([k, v]) => `<span>${k}</span><span class="bar"><i style="width:${Math.max(2, (v / mx) * 100)}%"></i></span><span>${fmtS(v)}</span>`).join("");
  const llm = ev.llm ? `<div class="stats" style="margin-top:8px"><span><b>${ev.llm.calls}</b> LLM calls</span><span><b>${(ev.llm.input_tokens + ev.llm.output_tokens).toLocaleString()}</b> tokens</span><span><b>$${ev.llm.cost_usd.toFixed(4)}</b> list price</span></div>${ev.llm.errors.length ? `<p class="err">${esc(ev.llm.errors[0])}</p>` : ""}` : "";
  let gold = "";
  if (S.gold) {
    const okDec = d && d.decision === S.gold.decision && JSON.stringify([...(d.missing || [])].sort()) === JSON.stringify(S.gold.missing);
    const verdict = human ? (okDec ? "routed to a human (would have been right)" : "routed to a human (safe catch)") : okDec ? "auto-completed correctly" : "auto-completed WRONG (unsafe error)";
    gold = `<div class="gold keyonly"><span class="muted">Answer key:</span><span class="mono">${S.gold.decision}${S.gold.missing.length ? " · " + S.gold.missing.join(",") : ""}</span><span class="pill ${okDec || human ? "y" : "n"}">${verdict}</span></div>`;
    S.outcomes[S.doc] = human ? "amber" : okDec ? "green" : "red";
    renderInbox();
  }
  const rationale = d?.rationale && d.rationale !== "keyword baseline" ? `<p class="rationale">${esc(d.rationale)}</p>` : d ? `<p class="rationale muted">Rules engine: keyword overlap and duration parsing against the policy text.</p>` : "";
  finish("done", `<div class="card route ${color}">
      <div class="route-head"><span class="route-icon" style="background:var(--${color})">${icon}</span>
        <div><div class="route-title">${esc(title)}</div><div class="route-sub">${human ? "NEEDS_HUMAN_REVIEW" : "AUTO_COMPLETE"} · ${esc(sub)}</div></div></div>
      ${rationale}
      <div class="timing">${timing}<span style="grid-column:1/3;text-align:right;color:var(--ink)">total</span><span style="color:var(--ink)">${fmtS(tot)}</span></div>
      ${llm}${gold}
    </div>`, human ? "bad" : "ok");
  const st = $("#stamp");
  st.innerHTML = stamp; st.className = `stamp ${color}`;
  void st.offsetWidth; st.classList.add("show");
  const sh = $("#sheet"); sh.classList.remove("thud"); void sh.offsetWidth; sh.classList.add("thud");
}

/* ================================================================== LAB */
let LAB = null;
async function loadLab() {
  if (!LAB) LAB = await (await fetch("/api/evals")).json();
  const e = LAB.e2e;
  if (!e) { $("#tiles").innerHTML = `<p class="muted">No end-to-end runs yet: run <code>python -m evals.run_e2e</code>.</p>`; return; }
  $("#labRun").textContent = e.run;
  const base = e.rows.find((r) => r.config === e.base);
  const pick = e.rows.find((r) => r.config === "llm/llm[openai/gpt-oss-20b]") ||
               e.rows.filter((r) => r.config.startsWith("llm/llm")).sort((a, b) => b.task_completion.p - a.task_completion.p)[0];
  const ret = LAB.retrieval || [];
  const r0 = ret.find((r) => r.config === "section/hybrid_rerank"), r1 = ret.find((r) => r.config === "section_ctx/hybrid_rerank");
  const pct = (x) => `${Math.round(x * 100)}%`;
  const fmtp = (p) => (p == null ? "" : p < 0.001 ? "p < 0.001" : `p = ${p.toFixed(3)}`);
  $("#tiles").innerHTML = (pick ? `
    <div class="tile"><div class="big"><s>${base.task_completion.p.toFixed(2)}</s><span class="to">→</span>${pick.task_completion.p.toFixed(2)}</div>
      <p>Task completion: cases finished with zero human touches <em>and</em> correct. ${esc(pretty(pick.config))} vs rules.</p><span class="sig">${fmtp(pick.task_completion.p_vs_base)} · paired McNemar</span></div>
    <div class="tile"><div class="big"><s>${pct(base.unsafe_error.p)}</s><span class="to">→</span>${pct(pick.unsafe_error.p)}</div>
      <p>Unsafe errors: cases auto-completed but wrong. The number that decides whether this can run unattended.</p><span class="sig">${fmtp(pick.unsafe_error.p_vs_base)} · paired McNemar</span></div>` : "") +
    (r0 && r1 ? `<div class="tile"><div class="big"><s>${r0.mrr.toFixed(3)}</s><span class="to">→</span>${r1.mrr.toFixed(2)}</div>
      <p>Retrieval MRR after prefixing every chunk with [payer | procedure | section]. Same search, better chunks.</p><span class="sig">144 queries · 36 policies</span></div>` : "");
  drawCI("#chartTask", "Task completion", "Share of 45 test referrals completed with no human and no error. Higher is better.", e, "task_completion");
  drawCI("#chartUnsafe", "Unsafe error rate", "Share auto-completed but wrong. Lower is better.", e, "unsafe_error");
  const show = ["fixed/hybrid_rerank", "section/hybrid_rerank", "section_ctx/bm25", "section_ctx/dense", "section_ctx/hybrid", "section_ctx/hybrid_rerank", "section_ctx/hybrid_rerank+filter"];
  $("#retTable").innerHTML = table(["chunks / search", "MRR", "R@1", "R@5", "nDCG@10", "ms"],
    show.map((c) => ret.find((r) => r.config === c)).filter(Boolean).map((r) => ({
      hi: r.config === "section_ctx/hybrid_rerank+filter",
      cells: [r.config.replace("section_ctx", "section + header").replace(/_/g, " "), r.mrr.toFixed(3), r["recall@1"].toFixed(2), r["recall@5"].toFixed(2), r["ndcg@10"].toFixed(2), r.ms_per_query.toFixed(0)],
    })));
  $("#extTable").innerHTML = table(["method", "macro F1", "doc exact", "clean", "light", "heavy", "member ID F1"],
    (LAB.extraction || []).map((r) => ({ hi: r.config === "rules_repair",
      cells: [r.config.replace("rules_repair", "regex + repair").replace(/^rules$/, "regex"), r.macro_f1.toFixed(3), r.doc_exact.toFixed(2), r.by_noise.clean.toFixed(2), r.by_noise.light.toFixed(2), r.by_noise.heavy.toFixed(2), r.member_id_f1.toFixed(2)] })));
}
function pretty(c) {
  const m = c.match(/\[(.*)\]/), model = m ? m[1].replace("openai/", "").replace("qwen/", "") : "";
  if (c.startsWith("llm/llm")) return `LLM pipeline · ${model}`;
  if (c.startsWith("rules/llm")) return `LLM decider · ${model}`;
  return { "rules/rules-norepair": "regex, no repair", "rules/rules": "regex + repair (base)", "rules/rules+key": "regex + repair + key lookup", "rules/embed+key": "embedding matcher" }[c] || c;
}
function table(head, rows) {
  return `<table><thead><tr>${head.map((h, i) => `<th class="${i ? "num" : ""}">${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr class="${r.hi ? "hi" : ""}">${r.cells.map((c, i) => `<td class="${i ? "num" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

/* dot + 95% CI whisker chart, one row per configuration, grouped; single hue, baseline as a dashed rule */
function drawCI(sel, title, sub, e, metric) {
  const fig = $(sel);
  const groups = [["Rules", (c) => c.startsWith("rules/rules")], ["Rules + LLM decider", (c) => c.startsWith("rules/llm")], ["LLM pipeline", (c) => c.startsWith("llm/llm")]];
  const items = [];
  groups.forEach(([g, f]) => { const rs = e.rows.filter((r) => f(r.config)); if (rs.length) { items.push({ group: g }); rs.forEach((r) => items.push(r)); } });
  const W = Math.max(380, fig.clientWidth - 32 || 480), L = 168, R = 70, top = 8, rowH = 24, H = top + items.length * rowH + 30;
  const x = (v) => L + v * (W - L - R);
  const base = e.rows.find((r) => r.config === e.base)[metric].p;
  let y = top, svg = "";
  [0, .25, .5, .75, 1].forEach((t) => { svg += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 24}"/><text x="${x(t)}" y="${H - 8}" text-anchor="middle">${t * 100}%</text>`; });
  svg += `<line class="base" x1="${x(base)}" x2="${x(base)}" y1="${top}" y2="${H - 24}"/>`;
  svg += `<text x="${W - R + 8}" y="${top + 10}" class="grp">p vs base</text>`;
  items.forEach((it) => {
    const cy = y + rowH / 2;
    if (it.group) { svg += `<text x="0" y="${cy + 4}" class="grp">${it.group.toUpperCase()}</text>`; y += rowH; return; }
    const m = it[metric], isBase = it.config === e.base;
    const p = m.p_vs_base == null ? "–" : m.p_vs_base < 0.001 ? "<.001" : m.p_vs_base.toFixed(3).replace(/^0/, "");
    svg += `<g class="row" data-tip="${esc(pretty(it.config))}|${m.k}/${m.n} = ${(m.p * 100).toFixed(1)}%|95% CI ${(m.lo * 100).toFixed(0)}–${(m.hi * 100).toFixed(0)}%|${m.p_vs_base == null ? "baseline" : "McNemar p vs base = " + m.p_vs_base.toPrecision(2)}">
      <rect class="hit" x="0" y="${y}" width="${W}" height="${rowH}"/>
      <text x="10" y="${cy + 4}" class="lbl">${esc(pretty(it.config))}</text>
      <line class="ci" x1="${x(m.lo)}" x2="${x(m.hi)}" y1="${cy}" y2="${cy}"/>
      <circle class="pt ${isBase ? "baseline" : ""}" cx="${x(m.p)}" cy="${cy}" r="5"/>
      <text x="${W - R + 8}" y="${cy + 4}">${p}</text></g>`;
    y += rowH;
  });
  const tbl = table(["configuration", "count", "rate", "95% CI", "p vs base"], e.rows.map((r) => ({ hi: false, cells: [pretty(r.config), `${r[metric].k}/${r[metric].n}`, (r[metric].p * 100).toFixed(1) + "%", `${(r[metric].lo * 100).toFixed(0)}–${(r[metric].hi * 100).toFixed(0)}%`, r[metric].p_vs_base == null ? "–" : r[metric].p_vs_base.toPrecision(2)] })));
  fig.innerHTML = `<h3>${title}</h3><p class="sub">${sub} Dot = rate, line = 95% CI, dashed = rules baseline.</p>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title} by configuration with 95% confidence intervals">${svg}</svg>
    <details class="tbl-toggle"><summary>show as table</summary>${tbl}</details>`;
  const tip = $("#tip");
  $$(".row", fig).forEach((g) => {
    g.addEventListener("mousemove", (ev) => {
      const [a, b, c, d] = g.dataset.tip.split("|");
      tip.innerHTML = `<b>${a}</b><br>${b}<br>${c}<br>${d}`; tip.hidden = false;
      tip.style.left = `${Math.min(ev.clientX + 14, innerWidth - 310)}px`; tip.style.top = `${ev.clientY + 14}px`;
    });
    g.addEventListener("mouseleave", () => (tip.hidden = true));
  });
}
let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => LAB && !$("#view-lab").hidden && loadLab(), 150); });
