// Tab "Current incidents": everything that was added, the riskiest first, and the selected one with its advice.
import { t, lang, $, el, api, pct, dur, hoursBetween, localTime, failure } from "./ui.js";
import { OPTIONS } from "./options.js";
import { drawAnswer, kindOf } from "./answer.js";
import { showTeam } from "./team.js";

let data = null, failed = null, selected = null, answer = null, answerFailed = null, picked = null, resolvedOpen = false, busy = false, request = 0;
const all = () => [...data.open, ...data.resolved];
const item = () => data && all().find(i => i.ticket.number === selected);
const visible = () => !$("tab-current").hidden;

export async function read() {
  try { data = await api(`/incidents?at=${localTime()}`); failed = null; } catch (e) { failed = e; }
  drawCount();
}
/** Reads the list again: after a change, and every time the tab is opened (the time spent has grown). */
async function load() {
  await read();
  if (data && !item()) selected = data.open[0]?.ticket.number ?? null;
  drawList();
  await loadAnswer();
}
async function loadAnswer() {
  const id = ++request, now = item();
  answer = null; answerFailed = null; picked = null;
  if (now && !now.resolved_at) {
    $("current-detail").setAttribute("aria-busy", "true");
    try { const got = await api("/recommend", now.ticket); if (id !== request) return; answer = got; }
    catch (e) { if (id !== request) return; answerFailed = e; }
  }
  $("current-detail").removeAttribute("aria-busy");
  drawDetail(); team(true);
}
function team(reload = false) {
  if (!visible()) return;
  const now = item(), open = now && !now.resolved_at;
  showTeam({ at: localTime(), category: open ? now.ticket.category : null, picked: picked?.agent_id, owner: open ? now.ticket.assigned_to : null,
    advised: now?.settled ? null : answer?.actions.find(a => kindOf(a) === "main")?.agent_id,
    onPick: a => { picked = a; drawDetail(); team(); } }, reload);
}

async function change(path, body) {
  if (busy) return;
  busy = true; $("current-error").textContent = ""; drawDetail();
  try { await api(`/incidents/${encodeURIComponent(selected)}/${path}`, { ...body, at: localTime() }); }
  catch (e) { $("current-error").textContent = e.status === 409 ? t().errBusy : e.status ? t().c.failed : t().errDown; }
  busy = false;
  await load();
}
const give = (agent, role = "main", advised = false) => change("assign", { agent_id: agent, role, advised });

// ---------------------------------------------------------------------------
function drawCount() {
  $("open-count").textContent = data?.open.length || "";
}
function drawList() {
  const C = t().c, box = $("current-list"), focused = box.contains(document.activeElement);
  $("tab-current").classList.toggle("nothing", !failed && !!data && !all().length);
  if (failed) { box.replaceChildren(failure(() => load(), failed)); return; }
  if (!data) return;
  if (!all().length) {
    box.replaceChildren(el("div", { className: "panel empty" }, el("h2", { textContent: C.none }), el("p", { textContent: C.noneText }),
      el("a", { className: "assign", href: "#new", textContent: C.first })));
    return;
  }
  const row = i => {
    const x = i.ticket, urgent = /^[12]/.test(x.priority), done = !!i.resolved_at;
    const b = el("button", { type: "button", className: "ticket saved", onclick: () => { selected = x.number; drawList(); loadAnswer().then(() => { if (innerWidth <= 980) $("current-detail").scrollIntoView(); }); } },
      el("span", { className: "what" }, el("b", { textContent: x.number }), el("span", { textContent: x.category }), urgent ? el("span", { className: "urgent", textContent: x.priority.slice(4) }) : null),
      done ? el("span", { className: "risk" }, el("span", { textContent: C.solvedIn(dur(hoursBetween(x.opened_at, i.resolved_at))) }))
        : el("span", { className: "risk" }, el("b", { className: `tone-${i.risk_tier}`, textContent: `${pct(i.breach_probability)}%` }), el("span", { textContent: t().q.spent(dur(Math.max(0, hoursBetween(x.opened_at, localTime())))) })),
      el("span", { className: "who", textContent: x.assigned_to ?? t().noAgent }));
    b.setAttribute("aria-current", String(x.number === selected));
    return el("li", {}, b);
  };
  const list = items => el("ul", { className: "tickets" }, ...items.map(row));
  const fold = el("details", { className: "resolved", open: resolvedOpen || !!item()?.resolved_at }, el("summary", { textContent: C.resolved(data.resolved.length) }), list(data.resolved));
  fold.ontoggle = () => { resolvedOpen = fold.open; };
  box.replaceChildren(data.open.length ? list(data.open) : el("p", { className: "panel", textContent: C.allSolved }), data.resolved.length ? fold : "");
  if (focused) box.querySelector('[aria-current="true"]')?.focus({ preventScroll: true });
}

/** Advice about a second and a third agent, without the ones who have already joined. */
function openActions(now) {
  const support = answer.actions.filter(a => kindOf(a) === "support"), taken = [now.ticket.assigned_to, ...now.helpers];
  const names = support.filter(a => !taken.includes(a.agent_id)), left = support.slice(now.helpers.length, now.helpers.length + names.length);
  const rest = answer.actions.filter(a => kindOf(a) !== "support" && !(kindOf(a) === "main" && (now.settled || taken.includes(a.agent_id))));
  return [...rest, ...left.map((a, i) => ({ ...names[i], action: a.action }))];
}
function history(now) {
  const C = t().c, when = x => new Date(x).toLocaleString(lang, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  return el("section", {}, el("h3", { textContent: C.history }), el("ol", { className: "history" }, ...[...now.log].reverse().map(e =>
    el("li", {}, el("time", { textContent: when(e.at) }), el("span", { textContent: e.event === "state" ? C.event.state(C.states[e.state], e.made_sla) : C.event[e.event](e.agent) })))));
}
function drawDetail() {
  const box = $("current-detail"), C = t().c, now = item();
  box.hidden = !now;
  if (!now) return;
  const x = now.ticket, done = !!now.resolved_at, opened = new Date(x.opened_at).toLocaleString(lang, { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" });
  const facts = [x.category, x.priority.slice(4), C.opened(opened), x.assigned_to ? [x.assigned_to, x.assignment_group].filter(Boolean).join(", ") : t().noAgent, now.helpers.length ? C.helpers(now.helpers.join(", ")) : null].filter(Boolean);
  const head = el("div", { className: "incident-head" }, el("h2", { textContent: x.number }), el("p", { className: "facts" }, ...facts.map(f => el("span", { textContent: f }))));
  if (done) {
    box.replaceChildren(head, el("p", { className: "lead", textContent: `${C.solvedLong(dur(hoursBetween(x.opened_at, now.resolved_at)))} ${now.made_sla == null ? C.noOutcome : C.outcome(now.made_sla)}` }),
      el("button", { type: "button", className: "ghost", textContent: C.reopen, disabled: busy, onclick: () => change("state", { state: "Active" }) }), history(now));
    return;
  }
  const state = el("select", { disabled: busy, onchange: e => change("state", { state: e.target.value }) }, ...OPTIONS.incident_state.map(s => new Option(C.states[s], s)));
  state.value = x.incident_state;
  head.firstChild.after(el("div", { className: "incident-tools" }, el("label", { className: "field" }, el("span", { textContent: t().state }), state),
    ...[[C.solve, true], [C.solveLate, false]].map(([text, ok]) =>
      el("button", { type: "button", className: "ghost", textContent: text, disabled: busy, onclick: () => change("state", { state: "Resolved", made_sla: ok }) }))));
  const choice = picked && picked.agent_id !== x.assigned_to ? el("div", { className: "choice" }, el("span", { textContent: C.picked(picked.agent_id) }),
    el("button", { type: "button", className: "assign", textContent: x.assigned_to ? C.move : C.give, disabled: busy, onclick: () => give(picked.agent_id) })) : "";
  if (answerFailed) { box.replaceChildren(head, failure(loadAnswer, answerFailed)); return; }
  if (!answer) { box.replaceChildren(head); return; }
  const controls = a => {
    const kind = kindOf(a);
    return kind && el("button", { type: "button", className: kind === "main" ? "assign" : "assign second", disabled: busy,
      textContent: (kind === "support" ? t().q.join : x.assigned_to ? t().q.assign : C.giveTo)(a.agent_id), onclick: () => give(a.agent_id, kind, kind === "main") });
  };
  box.replaceChildren(head, choice, drawAnswer({ data: { ...answer, actions: openActions(now) }, body: x, settled: now.settled }, controls,
    x.stage === 1 && x.assigned_to ? el("p", { className: "note after", textContent: C.first1h }) : null), history(now), el("p", { className: "note", textContent: C.note }));
}

export function draw() { drawCount(); drawList(); drawDetail(); }
export function open() { load(); }
/** The incident to show when the tab opens. */
export function choose(number) { selected = number; }
