const $ = (id) => document.getElementById(id);
const form = $("prediction-form"), result = $("result"), emptyState = $("empty-state"),
      errorBox = $("error-box"), predictButton = $("predict-btn");

const REQUIRED = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"];
const KEYS = ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear"];
const ID_COLUMNS = ["Machine ID", "machine_id", "Product ID"];
const HISTORY_KEY = "pm_history_v1", THR_KEY = "pm_threshold", API_KEY_STORE = "pm_api_key";

// Safe storage wrappers (storage can be blocked, e.g. in private mode).
const store = {
  get(k, session = false) { try { return (session ? sessionStorage : localStorage).getItem(k); } catch { return null; } },
  set(k, v, session = false) { try { (session ? sessionStorage : localStorage).setItem(k, v); } catch { /* ignore */ } },
  del(k, session = false) { try { (session ? sessionStorage : localStorage).removeItem(k); } catch { /* ignore */ } },
};
let apiKey = store.get(API_KEY_STORE, true) || "";
let customThr = Number(store.get(THR_KEY)) || null;
let metricsData = null;

const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };

// Real rows from the AI4I 2020 dataset (held-out test split).
const PRESETS = {
  healthy: { machine_type: "L", air_temperature: 301.0, process_temperature: 312.3, rotational_speed: 1488, torque: 42.6, tool_wear: 107 },
  hdf:     { machine_type: "L", air_temperature: 303.3, process_temperature: 311.3, rotational_speed: 1350, torque: 48.1, tool_wear: 32 },
  pwf:     { machine_type: "M", air_temperature: 301.7, process_temperature: 309.8, rotational_speed: 1284, torque: 68.2, tool_wear: 111 },
  osf:     { machine_type: "L", air_temperature: 298.0, process_temperature: 308.3, rotational_speed: 1362, torque: 56.8, tool_wear: 216 },
  wear:    { machine_type: "M", air_temperature: 299.7, process_temperature: 309.3, rotational_speed: 1399, torque: 41.9, tool_wear: 221 },
};
document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => {
  for (const [k, v] of Object.entries(PRESETS[b.dataset.preset])) form.elements[k].value = v;
  form.requestSubmit();
}));

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  result.classList.add("hidden");
  emptyState.classList.add("hidden");
}

/* ---------- API helpers ---------- */
async function request(path, body) {
  const headers = { "Content-Type": "application/json" };
  if (apiKey) headers["X-API-Key"] = apiKey;
  const response = await fetch(path, body === undefined ? { headers } : { method: "POST", headers, body: JSON.stringify(body) });
  let data = {};
  try { data = await response.json(); } catch { /* non-JSON error */ }
  if (response.status === 401) { $("key-bar").classList.remove("hidden"); throw new Error("An API key is required. Enter it at the top of the page."); }
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}
const api = (path, body) => request(path, body);

$("save-key").addEventListener("click", () => {
  apiKey = $("api-key").value.trim(); store.set(API_KEY_STORE, apiKey, true);
  $("key-bar").classList.add("hidden"); loadPerf();
});

/* ---------- custom threshold banner ---------- */
function renderThrBanner() {
  const b = $("thr-banner");
  if (!customThr) { b.classList.add("hidden"); return; }
  b.classList.remove("hidden"); b.innerHTML = "";
  b.append(el("span", "", `Custom alert threshold active: ${(customThr * 100).toFixed(1)}% estimated risk (instead of the model default).`));
  const btn = el("button", "secondary", "Reset"); btn.type = "button";
  btn.addEventListener("click", () => setCustomThr(null)); b.appendChild(btn);
}
function setCustomThr(v) {
  customThr = v; if (v) store.set(THR_KEY, String(v)); else store.del(THR_KEY);
  renderThrBanner(); updateCost();
}

/* ---------- single prediction ---------- */
function fillList(ul, items, build) { ul.innerHTML = ""; items.forEach((it) => ul.appendChild(build(it))); }

function renderResult(data) {
  errorBox.classList.add("hidden"); emptyState.classList.add("hidden"); result.classList.remove("hidden");
  const pct = Math.max(0, Math.min(100, Number(data.failure_probability) * 100));
  $("probability").textContent = pct < 10 ? pct.toFixed(1) : pct.toFixed(0);
  $("risk-pill").textContent = `${data.risk_level} risk`;
  $("risk-pill").className = `risk-pill ${data.risk_level.toLowerCase()}`;
  $("prediction-label").textContent = data.prediction_label;
  $("advice").textContent = data.advice;
  const fill = $("meter-fill");
  fill.style.width = `${pct}%`;
  fill.style.background = data.risk_level === "High" ? "var(--danger)" : data.risk_level === "Moderate" ? "var(--warn)" : "var(--accent)";
  $("meter-thr").style.left = `${data.threshold * 100}%`;
  $("thr-label").textContent = `alert threshold ${(data.threshold * 100).toFixed(data.threshold < 0.1 ? 1 : 0)}%`;

  const modes = data.failure_modes || [];
  $("modes-box").classList.toggle("hidden", !modes.length);
  fillList($("modes"), modes, (m) => {
    const li = el("li", m.probability >= 0.5 ? "high" : "");
    const b = el("b", "", m.label); b.appendChild(el("span", "pct", `${Math.round(m.probability * 100)}%`));
    li.append(b, document.createTextNode(m.action)); return li;
  });

  const drivers = data.drivers || [];
  $("drivers-box").classList.toggle("hidden", !drivers.length);
  fillList($("drivers"), drivers, (d) => {
    const li = el("li", d.direction === "raises" ? "up" : "down");
    li.appendChild(el("span", "", d.feature));
    li.appendChild(el("b", "", `${d.effect_points > 0 ? "+" : ""}${d.effect_points} pts · ${d.direction} risk`)); return li;
  });

  fillList($("warnings"), data.warnings || [], (w) => el("li", "", w));
  const ind = data.indicators || [];
  if (!ind.length) {
    fillList($("indicators"), [1], () => el("li", "ok", "No documented failure condition is close to being triggered by these readings."));
  } else {
    fillList($("indicators"), ind, (i) => { const li = el("li", i.severity); li.appendChild(el("b", "", i.title)); li.appendChild(document.createTextNode(i.detail)); return li; });
  }
  $("result-foot").textContent = `Model: ${data.model} · product type ${data.type_assumed ? "assumed M" : data.machine_type}` + (data.machine_id ? ` · ${data.machine_id}` : "") + (data.custom_threshold ? " · custom threshold" : "");
}

async function predict(values) {
  predictButton.disabled = true; predictButton.textContent = "Analyzing…";
  try {
    const data = await api("/api/predict", values);
    renderResult(data);
    if (data.alert) $("result-foot").textContent += ` · alert: ${data.alert}`;
    addHistory(data, values);
  } catch (err) { showError(err.message); }
  finally { predictButton.disabled = false; predictButton.innerHTML = 'Analyze machine <span>→</span>'; }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const values = Object.fromEntries(new FormData(form).entries());
  for (const k of KEYS) values[k] = Number(values[k]);
  if (!values.machine_id) delete values.machine_id;
  if (customThr) values.threshold = customThr;
  if ($("notify").checked) values.notify = true;
  predict(values);
});
form.addEventListener("reset", () => {
  result.classList.add("hidden"); errorBox.classList.add("hidden"); emptyState.classList.remove("hidden");
});

/* ---------- history & trend ---------- */
function loadHistory() { try { return JSON.parse(store.get(HISTORY_KEY) || "[]"); } catch { return []; } }
function saveHistory(h) { store.set(HISTORY_KEY, JSON.stringify(h.slice(-300))); }
function addHistory(data, values) {
  const h = loadHistory();
  h.push({ ts: Date.now(), id: values.machine_id || "", type: data.machine_type, p: data.failure_probability, risk: data.risk_level, thr: data.threshold });
  saveHistory(h); renderHistory();
}
const riskColor = (r) => ({ High: "#ff7d89", Moderate: "#f4c66d", Low: "#73e0c0" })[r] || "#73e0c0";

function renderHistory() {
  const h = loadHistory(), sel = $("history-machine"), keep = sel.value || "__all";
  const ids = [...new Set(h.map((x) => x.id).filter(Boolean))];
  sel.innerHTML = ""; [["__all", "All machines"], ...ids.map((i) => [i, i])].forEach(([v, t]) => { const o = el("option", "", t); o.value = v; sel.appendChild(o); });
  sel.value = [...sel.options].some((o) => o.value === keep) ? keep : "__all";
  const rows = h.filter((x) => sel.value === "__all" || x.id === sel.value);
  const has = rows.length > 0;
  $("history-empty").classList.toggle("hidden", has);
  $("trend").classList.toggle("hidden", !has); $("history-table-wrap").classList.toggle("hidden", !has);
  if (!has) return;
  const tbody = document.querySelector("#history-table tbody"); tbody.innerHTML = "";
  [...rows].reverse().slice(0, 15).forEach((r) => {
    const tr = el("tr");
    [new Date(r.ts).toLocaleString(), r.id || "-", r.type, (r.p * 100).toFixed(1) + "%"].forEach((v) => tr.appendChild(el("td", "", v)));
    const td = el("td"); td.appendChild(el("span", `tag ${r.risk}`, r.risk)); tr.appendChild(td); tbody.appendChild(tr);
  });
  drawTrend(rows);
}

function drawTrend(rows) {
  const c = $("trend"), dpr = window.devicePixelRatio || 1, W = c.clientWidth || 600, H = 220;
  c.width = W * dpr; c.height = H * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  const L = 44, R = 14, T = 14, B = 26, pw = W - L - R, ph = H - T - B;
  const maxP = Math.max(0.1, ...rows.map((r) => r.p), rows[rows.length - 1].thr) * 1.1;
  const y = (v) => T + ph - (v / maxP) * ph;
  const x = (i) => L + (rows.length === 1 ? pw / 2 : (i / (rows.length - 1)) * pw);
  g.font = "10px 'DM Sans', sans-serif"; g.fillStyle = "#9aa8c2"; g.strokeStyle = "#26334e"; g.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const v = (maxP / 4) * k; g.beginPath(); g.moveTo(L, y(v)); g.lineTo(W - R, y(v)); g.stroke();
    g.fillText((v * 100).toFixed(0) + "%", 6, y(v) + 3);
  }
  const thr = rows[rows.length - 1].thr;
  g.strokeStyle = "#ffffff99"; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(L, y(thr)); g.lineTo(W - R, y(thr)); g.stroke(); g.setLineDash([]);
  g.fillStyle = "#ffffffb0"; g.fillText("alert threshold", W - R - 74, y(thr) - 4);
  g.strokeStyle = "#8da9ff"; g.lineWidth = 2; g.beginPath();
  rows.forEach((r, i) => (i ? g.lineTo(x(i), y(r.p)) : g.moveTo(x(i), y(r.p)))); g.stroke();
  rows.forEach((r, i) => { g.fillStyle = riskColor(r.risk); g.beginPath(); g.arc(x(i), y(r.p), 4.5, 0, 7); g.fill(); });
  g.fillStyle = "#9aa8c2"; g.fillText("oldest", L, H - 8); g.fillText("latest", W - R - 28, H - 8);
}
$("history-machine").addEventListener("change", renderHistory);
window.addEventListener("resize", () => { if (!$("trend").classList.contains("hidden")) renderHistory(); });
$("history-clear").addEventListener("click", () => { if (confirm("Delete all saved predictions from this browser?")) { store.del(HISTORY_KEY); renderHistory(); } });
$("history-export").addEventListener("click", () => {
  const h = loadHistory(); if (!h.length) return;
  const csv = ["time,machine_id,type,probability,risk,threshold"].concat(h.map((r) => [new Date(r.ts).toISOString(), csvCell(r.id), r.type, r.p, r.risk, r.thr].join(","))).join("\n");
  download("prediction_history.csv", csv);
});
function download(name, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" })); a.download = name; a.click(); URL.revokeObjectURL(a.href);
}

/* ---------- CSV batch ---------- */
function parseCSVLine(line) {
  const out = []; let cur = "", quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"' && line[i + 1] === '"' && quoted) { cur += '"'; i++; }
    else if (ch === '"') quoted = !quoted;
    else if (ch === "," && !quoted) { out.push(cur.trim()); cur = ""; }
    else cur += ch;
  }
  out.push(cur.trim()); return out;
}
function csvCell(v) { const s = String(v ?? ""); return /^[=+\-@]/.test(s) ? `"'${s.replace(/"/g, '""')}"` : /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; }
let lastBatch = [];

function renderDrift(d) {
  const box = $("drift-box"); box.className = "drift"; box.innerHTML = "";
  if (!d || d.status === "n/a") { box.classList.add("hidden"); return; }
  box.classList.add(d.status);
  box.appendChild(el("b", "", `Data drift check: ${d.status === "ok" ? "looks normal" : d.status === "watch" ? "minor differences" : "clear drift"}`));
  box.appendChild(document.createTextNode(d.note));
  if (d.status !== "ok") {
    const t = el("table"); const head = el("tr"); ["Reading", "Training mean", "This batch", "Shift (σ)", "Out of range"].forEach((h) => head.appendChild(el("th", "", h))); t.appendChild(head);
    d.features.filter((f) => f.status !== "ok").forEach((f) => { const tr = el("tr"); [f.feature, f.train_mean, f.batch_mean, f.shift_std, f.out_of_range_pct + "%"].forEach((v) => tr.appendChild(el("td", "", v))); t.appendChild(tr); });
    box.appendChild(t);
  }
}

function renderBatch(data, inputRows) {
  $("batch-section").classList.remove("hidden");
  const s = data.summary;
  $("batch-summary").innerHTML = "";
  [["Rows analyzed", s.total, ""], ["Flagged as failure", s.flagged, "high"], ["High risk", s.high, "high"], ["Moderate", s.moderate, "mod"], ["Low", s.low, "low"]]
    .forEach(([label, n, cls]) => { const d = el("div", `chip ${cls}`); d.append(el("b", "", n), document.createTextNode(label)); $("batch-summary").appendChild(d); });
  renderDrift(data.drift);
  const tbody = document.querySelector("#batch-table tbody"); tbody.innerHTML = "";
  [...data.results].sort((a, b) => b.failure_probability - a.failure_probability).forEach((r) => {
    const tr = el("tr");
    const why = (r.indicators || []).filter((i) => i.severity === "high").map((i) => i.title).join(", ") || ((r.indicators || [])[0]?.title ?? "-");
    const cause = r.failure_modes?.[0]?.label ?? "-";
    [r.row, r.machine_id || "-", r.machine_type + (r.type_assumed ? "*" : ""), (r.failure_probability * 100).toFixed(1) + "%"].forEach((v) => tr.appendChild(el("td", "", v)));
    const tdRisk = el("td"); tdRisk.appendChild(el("span", `tag ${r.risk_level}`, r.risk_level)); tr.appendChild(tdRisk);
    tr.appendChild(el("td", "", cause)); tr.appendChild(el("td", "why", why));
    tbody.appendChild(tr);
  });
  $("batch-note").textContent = "Sorted by highest failure probability. * = product type not in CSV, assumed M. Alert threshold: " + (data.threshold * 100).toFixed(data.threshold < 0.1 ? 1 : 0) + "%." + (data.alert ? ` Alert: ${data.alert}.` : "");
  lastBatch = data.results.map((r, i) => ({ ...inputRows[i], ...r, likely_cause: r.failure_modes?.[0]?.label ?? "" }));
  $("batch-section").scrollIntoView({ behavior: "smooth", block: "start" });
}

$("download-csv").addEventListener("click", () => {
  if (!lastBatch.length) return;
  const cols = ["row", "machine_id", ...KEYS, "machine_type", "failure_probability", "risk_level", "prediction_label", "likely_cause"];
  download("predictions.csv", [cols.join(",")].concat(lastBatch.map((r) => cols.map((c) => csvCell(r[c])).join(","))).join("\n"));
});

$("csv-upload").addEventListener("change", async (event) => {
  const file = event.target.files[0]; if (!file) return;
  try {
    const lines = (await file.text()).split(/\r?\n/).filter((x) => x.trim());
    if (lines.length < 2) throw new Error("The CSV must contain a header and at least one data row.");
    const headers = parseCSVLine(lines[0]).map((h) => h.replace(/^\uFEFF/, ""));
    const idx = REQUIRED.map((h) => headers.indexOf(h));
    const missing = REQUIRED.filter((h, i) => idx[i] < 0);
    if (missing.length) throw new Error("CSV is missing columns: " + missing.join(", "));
    const typeIdx = headers.findIndex((h) => h.toLowerCase() === "type");
    const idIdx = ID_COLUMNS.map((c) => headers.indexOf(c)).find((i) => i >= 0) ?? -1;
    const rows = lines.slice(1).map(parseCSVLine).filter((r) => r.length >= headers.length);
    if (!rows.length) throw new Error("No valid data rows were found.");
    if (rows.length > 500) throw new Error("Please upload at most 500 rows at a time.");
    const payload = rows.map((r) => {
      const o = {}; KEYS.forEach((k, i) => (o[k] = Number(r[idx[i]])));
      if (typeIdx >= 0 && r[typeIdx]) o.machine_type = r[typeIdx];
      if (idIdx >= 0 && r[idIdx]) o.machine_id = r[idIdx];
      return o;
    });
    $("batch-note").textContent = "Analyzing…";
    const body = { rows: payload };
    if (customThr) body.threshold = customThr;
    if ($("notify").checked) body.notify = true;
    renderBatch(await api("/api/predict_batch", body), payload);
  } catch (err) { showError(err.message); }
  finally { event.target.value = ""; }
});

/* ---------- model performance + cost calculator ---------- */
const PERF = [
  ["recall", "Failure recall", "Share of real failures the model catches."],
  ["precision", "Failure precision", "Share of alerts that are real failures."],
  ["f2", "F2-score", "Like F1 but weighs recall twice as much."],
  ["f1", "Failure F1-score", "Balance between precision and recall."],
  ["roc_auc", "ROC-AUC", "How well failures are ranked above healthy runs."],
  ["accuracy", "Accuracy", "Misleading here: a model that never predicts failure already scores ~96.6%."],
];
const MODE_NAMES = { TWF: "Tool wear", HDF: "Heat dissipation", PWF: "Power", OSF: "Overstrain" };
const pc = (x, d = 1) => (x * 100).toFixed(d) + "%";

async function loadPerf() {
  try {
    const d = await api("/api/metrics"); metricsData = d;
    const m = d.metrics, h = m.headline, rb = m.robustness, base = m.baseline, t = m.targets;
    $("perf-meta").textContent = `v${d.version} · ${m.test_rows} test rows`;
    const grid = $("perf-grid"); grid.innerHTML = "";
    PERF.forEach(([k, name, why]) => {
      const card = el("div", "metric");
      const mean = rb ? rb[k].mean : h[k], rng = t[k];
      const sub = `${why} ` + (rb ? `Average over ${rb.n} splits: ${pc(mean)} ± ${(rb[k].std * 100).toFixed(1)}. ` : "") + (k !== "accuracy" ? `Baseline: ${pc(base[k])}.` : "");
      card.append(el("div", "m-name", name), el("div", "m-val", pc(h[k], 2)), el("div", "m-sub", sub));
      if (rng) { const ok = mean >= rng[0]; card.appendChild(el("span", "m-badge" + (ok ? "" : " near"), `target ${(rng[0] * 100).toFixed(0)}–${(rng[1] * 100).toFixed(0)}% · ${ok ? "met on average" : "slightly below"}`)); }
      grid.appendChild(card);
    });
    $("perf-note").textContent = `Headline numbers: one held-out 20% split at alert threshold ${pc(d.threshold, 0)} estimated risk (tuned on training data only). Probabilities are calibrated (Brier score ${m["improved_at_0.5"].brier.toFixed(4)} → ${h.brier.toFixed(4)}; lower is better). Remaining misses are tool-wear and random failures that look identical to healthy runs in this synthetic dataset.`;
    const tb = document.querySelector("#modes-table tbody"); tb.innerHTML = "";
    Object.entries(m.modes || {}).forEach(([k, v]) => { const tr = el("tr"); [MODE_NAMES[k] || k, pc(v.recall, 0), pc(v.precision, 0), v.support_test].forEach((x) => tr.appendChild(el("td", "", x))); tb.appendChild(tr); });
    if (d.cost) { if (!$("cost-fn").value) { $("cost-fn").value = d.cost.cost_fn; $("cost-fp").value = d.cost.cost_fp; } updateCost(); }
    const last = (d.registry || []).slice(-1)[0];
    $("registry-note").textContent = last ? `Model v${d.version} trained ${new Date(d.trained_at || last.trained_at).toLocaleDateString()} · scikit-learn ${last.sklearn} · data fingerprint ${last.dataset_sha256} · ${d.registry.length} registry entr${d.registry.length === 1 ? "y" : "ies"}.` : "";
  } catch (e) {
    $("perf-meta").textContent = "unavailable";
    $("perf-note").textContent = "Metrics appear once the model is trained: " + e.message;
  }
}

let costBest = null;
function updateCost() {
  const d = metricsData; if (!d || !d.threshold_table) return;
  const cfn = Number($("cost-fn").value) || 0, cfp = Number($("cost-fp").value) || 0, n = d.table_rows;
  const per1000 = (r) => ((r.fn * cfn + r.fp * cfp) / n) * 1000;
  let best = d.threshold_table[0];
  d.threshold_table.forEach((r) => { if (per1000(r) < per1000(best) - 1e-9) best = r; });
  const active = customThr ?? d.threshold;
  const cur = d.threshold_table.reduce((a, r) => (Math.abs(r.t - active) < Math.abs(a.t - active) ? r : a));
  const none = { fn: d.threshold_table[0].tp + d.threshold_table[0].fn, fp: 0 };
  costBest = best.t;
  const out = $("cost-out"); out.innerHTML = "";
  const line = (html) => { const p = el("div"); p.innerHTML = html; out.appendChild(p); };
  line(`Cheapest alert threshold: <b>${pc(best.t, 1)}</b> → about <b>${Math.round(per1000(best)).toLocaleString()}</b> per 1000 machines`);
  line(`Active threshold (${pc(cur.t, 1)}): ${Math.round(per1000(cur)).toLocaleString()} per 1000 machines`);
  line(`No monitoring at all: ${Math.round(per1000(none)).toLocaleString()} per 1000 machines`);
}
["cost-fn", "cost-fp"].forEach((id) => $(id).addEventListener("input", updateCost));
$("cost-apply").addEventListener("click", () => { if (costBest) setCustomThr(costBest); });
$("cost-reset").addEventListener("click", () => setCustomThr(null));

/* ---------- report (print) ---------- */
$("print-btn").addEventListener("click", () => window.print());
window.addEventListener("beforeprint", () => {
  const d = metricsData;
  $("print-meta").textContent = `Predictive Maintenance AI report · generated ${new Date().toLocaleString()}` + (d ? ` · model v${d.version} · alert threshold ${pc(customThr ?? d.threshold, 1)}` : "");
});

/* ---------- start ---------- */
(async () => {
  renderThrBanner(); renderHistory();
  try {
    const h = await (await fetch("/api/health")).json();
    if (h.auth_required && !apiKey) $("key-bar").classList.remove("hidden");
  } catch { /* server unreachable: errors surface on first request */ }
  loadPerf();
})();
