// View "About the model": the rule behind every decision and the test results, all read from /results.
import { t, $, el, api, pct, num, failure } from "./ui.js";

const TIERS = ["low", "medium", "high"];
let results = null, failed = null, stage = "1";

async function load() {
  failed = null;
  try { results = await api("/results"); } catch (e) { failed = e; }
  draw();
}

function table(head, rows) {
  return el("div", { className: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ...head.map(h => el("th", { scope: "col", textContent: h })))),
    el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map(c => el("td", { textContent: c })))))));
}
/** A figure: the finding as its title, the chart, how to read it, the same numbers as a table. */
function figure(title, note, chart, numbers) {
  return el("figure", { className: "chart" }, el("h3", { textContent: title }), chart, el("figcaption", { textContent: note }),
    numbers ? el("details", {}, el("summary", { textContent: t().m.numbers }), numbers) : null);
}
/** Horizontal bars from zero; `strong` marks the one the title talks about. */
function bars(rows, top, format) {
  return el("div", { className: "bars" }, ...rows.flatMap(({ name, value, strong }) => {
    const fill = el("i", { className: strong === false ? "quiet" : "" });
    fill.style.width = `${100 * value / top}%`;
    return [el("span", { className: "name", textContent: name }), el("span", { className: "track" }, fill, el("b", { textContent: format(value) }))];
  }));
}
/** Dots on a scale from 0.5 to 1: ROC-AUC has no meaningful zero, so bars would mislead. */
function dots(rows) {
  const X = v => 200 * (v - .5);
  return el("div", { className: "bars dots" }, ...rows.flatMap(({ name, value, strong }) => {
    const dot = el("i", { className: strong ? "" : "quiet" }), label = el("b", { textContent: num(value, 3) });
    dot.style.left = label.style.left = `${X(value)}%`;
    return [el("span", { className: "name", textContent: name }), el("span", { className: "track" }, dot, label)];
  }), el("span"), el("span", { className: "scale" }, ...[.5, .6, .7, .8, .9, 1].map(v => el("span", { textContent: num(v, 1) }))));
}
/** Two whole bars cut by risk tier: incidents and breaches. */
function shares(tiers) {
  const M = t().m, by = Object.fromEntries(tiers.map(x => [x.tier, x]));
  const line = (name, key) => [el("span", { className: "name", textContent: name }), el("span", { className: "stack" }, ...TIERS.map(k => {
    const v = pct(by[k][key]), part = el("i", { className: k }, el("b", { textContent: `${v}%` }));
    part.style.width = `${100 * by[k][key]}%`;
    return part;
  }))];
  return el("div", {}, el("div", { className: "bars" }, ...line(M.focusRows[0], "share"), ...line(M.focusRows[1], "share_of_breaches")),
    el("p", { className: "legend" }, ...TIERS.map(k => el("span", {}, el("i", { className: k }), M.tiers[k]))));
}
function calibration(points) {
  const M = t().m, W = 420, H = 310, l = 44, b = 40, X = v => l + v * (W - l - 12), top = 28, Y = v => (H - b) - v * (H - b - top);
  const NS = "http://www.w3.org/2000/svg";
  const s = (tag, attrs, text) => { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (text) n.textContent = text; return n; };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "calibration", role: "group", "aria-label": M.cal });
  for (const v of [0, .25, .5, .75, 1]) svg.append(s("line", { x1: X(0), x2: X(1), y1: Y(v), y2: Y(v), class: "grid" }),
    s("text", { x: l - 8, y: Y(v) + 4, "text-anchor": "end" }, `${pct(v)}%`), s("text", { x: X(v), y: H - b + 18, "text-anchor": v === 1 ? "end" : "middle" }, `${pct(v)}%`));
  svg.append(s("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), class: "ideal" }),
    s("polyline", { points: points.map(p => `${X(p.mean_predicted)},${Y(p.observed_rate)}`).join(" "), class: "line" }),
    s("text", { x: X(1), y: H - 4, "text-anchor": "end" }, M.calX), s("text", { x: X(0), y: 14 }, M.calY));
  const out = el("p", { className: "readout", textContent: M.calHint });
  for (const p of points) {
    const label = M.calPoint(pct(p.mean_predicted), pct(p.observed_rate), num(p.tickets)), g = s("g", { tabindex: 0, role: "img", "aria-label": label, class: "point" });
    g.append(s("circle", { cx: X(p.mean_predicted), cy: Y(p.observed_rate), r: 14, class: "hit" }), s("circle", { cx: X(p.mean_predicted), cy: Y(p.observed_rate), r: 5 }));
    g.onpointerenter = g.onfocus = () => { out.textContent = label; };
    svg.append(g);
  }
  return el("div", {}, svg, out);
}

export function draw() {
  const box = $("model-body"), M = t().m;
  if (failed) { box.replaceChildren(failure(load, failed)); return; }
  if (!results) return;
  const s = results.stages[stage], tier = Object.fromEntries(s.tiers.map(x => [x.tier, x])), P = results.log.breach_by_priority, r = s.replay;
  $("model-intro").textContent = M.intro(num(s.test_tickets));

  const rule = el("section", { className: "rule" }, el("h2", { textContent: M.todo }), el("div", { className: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, ...M.todoCols.map(c => el("th", { scope: "col", textContent: c })))),
    el("tbody", {}, ...TIERS.map(k => el("tr", {}, el("td", {}, el("span", { className: `state tier-${k}`, textContent: M.todoRows[k][0] })), el("td", { className: "wrap-cell", textContent: M.todoRows[k][1] }),
      el("td", { textContent: `${pct(tier[k].share)}%` }), el("td", {}, el("b", { textContent: `${pct(tier[k].breach_rate)}%` }))))))),
    el("p", { textContent: M.priority(num(100 * P["1 - Critical"]), num(100 * P["2 - High"], 1)) }));

  const classifiers = Object.entries(s.classifiers), regressors = Object.entries(s.regressors), ours = s.regressors["LightGBM quantile"], simple = s.regressors["per-category median"];
  const importance = Object.entries(s.importance).slice(0, 8), actions = Object.entries(r.action_counts).filter(([k]) => k !== "keep"), hours = x => num(x, 1);
  const grid = el("div", { className: "charts" },
    figure(M.focus(pct(tier.high.share), pct(tier.high.share_of_breaches)), M.focusNote, shares(s.tiers),
      table([M.todoCols[0], ...M.focusRows], TIERS.map(k => [M.tiers[k], `${pct(tier[k].share)}%`, `${pct(tier[k].share_of_breaches)}%`]))),
    figure(M.time(num(ours.median_ae_hours), num(simple.median_ae_hours)), M.timeNote(pct(ours.coverage_q10_q90)),
      bars(regressors.map(([k, v]) => ({ name: M.models[k], value: v.median_ae_hours, strong: k === "LightGBM quantile" })), 55, hours)),
    figure(M.roc, M.rocNote, dots(classifiers.map(([k, v]) => ({ name: k === s.chosen ? `${M.models[k]}, ${M.used}` : M.models[k], value: v.roc_auc, strong: k === s.chosen }))),
      table(["", "ROC-AUC", "PR-AUC", "F1", "Brier"], classifiers.map(([k, v]) => [M.models[k], ...["roc_auc", "pr_auc", "f1", "brier"].map(m => num(v[m], 3))]))),
    figure(M.cal, M.calNote, calibration(s.calibration),
      table([M.calX, M.calY, t().q.tickets.many ?? t().q.tickets.other], s.calibration.map(p => [`${pct(p.mean_predicted)}%`, `${pct(p.observed_rate)}%`, num(p.tickets)]))),
    figure(M.imp, M.impNote, bars(importance.map(([k, v]) => ({ name: t().factor[k], value: v })), importance[0][1] * 1.3, x => num(x, 2))),
    figure(M.skill, M.skillNote, bars(results.skill_levels.map(x => ({ name: M.level(x.level), value: x.breach_rate })), .56, x => `${pct(x)}%`)),
    figure(M.replay(pct(r.share_with_lowering_action)), M.replayNote(num(r.tickets_replayed), pct(r.mean_drop_in_risk_when_action), pct(r.share_escalated)),
      bars(actions.map(([k, v]) => ({ name: M.actions[k], value: v })), actions[0][1] * 1.35, x => num(x))),
    el("section", { className: "chart limits" }, el("h3", { textContent: M.limits }), el("ul", {}, ...M.limitList.map(x => el("li", { textContent: x })))));
  box.replaceChildren(rule, grid);
}
export function open() { if (!results) load(); }

for (const radio of document.querySelectorAll('[name="model-stage"]')) radio.onchange = () => { stage = radio.value; draw(); };
