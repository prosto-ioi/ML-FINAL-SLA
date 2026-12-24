// View "Queue": the incidents of one day, the riskiest first, and the decision for the selected one.
import { t, lang, $, el, api, freeAgents, pct, dur, count, hoursBetween, failure } from "./ui.js";
import { drawAnswer, kindOf } from "./answer.js";

const TIERS = ["high", "medium", "low"];
let queue = null, failed = null, selected = null, detail = null, detailFailed = null, outcome = false, lowOpen = false, busy = false, request = 0;
// number -> { answer, steps: [{ kind, agent, from, risk, load }] }: what the dispatcher confirmed since the
// service started. The answer is kept, so a confirmed incident does not get new advice when the load changes.
let done = {};
let storageKey = null;

const save = () => { try { sessionStorage.setItem(storageKey, JSON.stringify(done)); } catch { /* lost on reload */ } };
const mainOf = number => done[number]?.steps.find(x => x.kind === "main");
const itemOf = number => queue.tickets.find(i => i.ticket.number === number);

async function load() {
  failed = null;
  try {
    const [data, health] = await Promise.all([api("/queue"), api("/health")]);
    queue = data;
    // the load of the agents starts afresh with the service, and so do the confirmations
    storageKey = `sla-done-${health.started_at}`;
    try { done = JSON.parse(sessionStorage.getItem(storageKey)) ?? {}; } catch { done = {}; }
    draw();
    select(queue.tickets[0].ticket.number);
  } catch (e) { failed = e; draw(); }
}

async function select(number, focus = false) {
  const id = ++request;
  selected = number; detailFailed = null;
  drawList();
  $("detail").setAttribute("aria-busy", "true");
  try {
    const body = itemOf(number).ticket;
    const [data, free] = await Promise.all([done[number]?.answer ?? api("/recommend", body), freeAgents(body)]);
    if (id !== request) return;
    detail = { data, body, free };
  } catch (e) { if (id !== request) return; detail = null; detailFailed = e; }
  $("detail").removeAttribute("aria-busy");
  drawDetail();
  if (focus && matchMedia("(max-width: 980px)").matches) { $("detail").scrollIntoView(); $("detail").focus({ preventScroll: true }); }
  else $("detail").scrollTop = 0;
}

const changeLoad = (agent, event) => api(`/agents/${encodeURIComponent(agent)}/load`, { event });

/** The incident moves: one more for the new agent, one less for the old one. */
async function confirm(action) {
  const number = selected, from = kindOf(action) === "main" ? itemOf(number).ticket.assigned_to : null;
  await change(async () => {
    const load = await changeLoad(action.agent_id, "assigned");
    const step = { kind: kindOf(action), agent: action.agent_id, risk: action.risk_after, load: [load.active_tickets, load.capacity] };
    (done[number] ??= { answer: detail.data, steps: [] }).steps.push(step);
    const old = from && (await api("/agents")).find(a => a.agent_id === from);
    if (old?.active_tickets > 0) { await changeLoad(from, "released"); step.from = from; }
  });
}
async function undo(number, steps = [...done[number].steps]) {
  for (const step of steps.reverse()) {
    await changeLoad(step.agent, "released");
    if (step.from) await changeLoad(step.from, "assigned");
    done[number].steps = done[number].steps.filter(x => x !== step);
  }
  if (!done[number].steps.length) delete done[number];
}
async function change(work) {
  if (busy) return;
  const inDetail = $("detail").contains(document.activeElement);
  busy = true; $("queue-error").textContent = ""; drawDetail();
  try { await work(); if (detail) detail.free = await freeAgents(detail.body); } catch { $("queue-error").textContent = t().q.failed; }
  busy = false; save(); drawSummary(); drawList(); drawDetail();
  if (inDetail) $("detail").querySelector(".confirmed button, .assign")?.focus({ preventScroll: true });
}

// ---------------------------------------------------------------------------
function drawSummary() {
  const Q = t().q, moved = queue.tickets.filter(i => mainOf(i.ticket.number)), mean = f => pct(moved.reduce((s, i) => s + f(i), 0) / moved.length);
  $("queue-moved").hidden = !Object.keys(done).length;
  $("queue-moved").replaceChildren(
    el("span", { textContent: moved.length ? Q.moved(moved.length, mean(i => i.breach_probability), mean(i => mainOf(i.ticket.number).risk)) : "" }),
    el("button", { type: "button", className: "ghost", textContent: Q.undoAll, disabled: busy, onclick: () => change(async () => { for (const n of Object.keys(done)) await undo(n); }) }));
}

function row(item) {
  const Q = t().q, { ticket: x, actual } = item, move = mainOf(x.number), p = pct(item.breach_probability), after = move && pct(move.risk);
  const meter = el("span", { className: "meter" }, el("i", { className: item.risk_tier }));
  meter.firstChild.style.width = `${Math.max(p, 1)}%`;
  const urgent = /^[12]/.test(x.priority);
  const b = el("button", { type: "button", className: "ticket", onclick: () => select(x.number, true) },
    el("span", { className: "risk" }, el("b", { textContent: `${p}%` }), move ? el("span", { className: "after", textContent: `→ ${after}%` }) : null, meter),
    el("span", { className: "what" }, el("b", { textContent: x.number }), el("span", { className: urgent ? "urgent" : "", textContent: urgent ? x.priority.slice(4) : x.category })),
    el("span", { className: "who" }, el("b", { textContent: move ? move.agent : x.assigned_to ?? Q.nobody }), el("span", { textContent: move ? (x.assigned_to ? Q.was(x.assigned_to) : Q.nobody) : x.assignment_group })),
    el("span", { className: "when" }, el("b", { textContent: hoursBetween(x.opened_at, x.event_at) < item.resolution_hours.q50 ? dur(item.resolution_hours.q50) : Q.upTo(dur(item.resolution_hours.q90)) }), el("span", { textContent: Q.spent(dur(hoursBetween(x.opened_at, x.event_at))) })),
    outcome ? el("span", { className: `outcome ${actual.breach ? "bad" : "good"}`, textContent: (actual.breach ? Q.broke : Q.kept)(actual.hours == null ? "" : dur(actual.hours)) }) : null);
  b.setAttribute("aria-current", String(x.number === selected));
  return el("li", {}, b);
}

function drawList() {
  const Q = t().q, focused = $("queue-list").contains(document.activeElement);
  $("queue-list").replaceChildren(...TIERS.map(tier => {
    const items = queue.tickets.filter(i => i.risk_tier === tier), [name, advice] = Q.tier[tier];
    if (!items.length) return "";
    const rows = el("ul", { className: "tickets" }, ...items.map(row));
    const head = el("div", { className: `tier-head ${tier}` }, el("h2", { textContent: `${name}: ${count(items.length, Q.tickets)}` }),
      el("p", { textContent: outcome ? `${advice}; ${Q.brokeOf(items.filter(i => i.actual.breach).length, items.length)}` : advice }));
    // incidents that need nothing stay folded: the dispatcher's attention goes to the first two groups
    if (tier === "low") {
      const fold = el("details", { open: lowOpen }, el("summary", { textContent: Q.showLow(count(items.length, Q.tickets)) }), rows);
      fold.ontoggle = () => { lowOpen = fold.open; };
      return el("section", { className: "tier" }, head, fold);
    }
    const cols = el("div", { className: "cols" }, ...Q.cols.map(c => el("span", { textContent: c })));
    cols.setAttribute("aria-hidden", "true");
    return el("section", { className: "tier" }, head, cols, rows);
  }));
  // the rows are new elements: keyboard users stay on the incident they chose
  if (focused) $("queue-list").querySelector('[aria-current="true"]')?.focus({ preventScroll: true });
}

function drawDetail() {
  const box = $("detail"), Q = t().q;
  if (detailFailed) { box.replaceChildren(failure(() => select(selected), detailFailed)); return; }
  if (!detail || detail.body.number !== selected) return;
  const steps = done[selected]?.steps ?? [];
  const controls = a => {
    const kind = kindOf(a);
    if (!kind) return null;
    const step = steps.find(x => x.kind === kind && (kind === "main" || x.agent === a.agent_id));
    if (step) return el("p", { className: "confirmed" }, el("span", { textContent: (kind === "main" ? Q.assigned : Q.joined)(step.agent, ...step.load) }),
      el("button", { type: "button", className: "ghost", textContent: Q.undo, disabled: busy, onclick: () => { const n = selected; change(() => undo(n, [step])); } }));
    return el("button", { type: "button", className: kind === "main" ? "assign" : "assign second", textContent: (kind === "main" ? Q.assign : Q.join)(a.agent_id), disabled: busy, onclick: () => confirm(a) });
  };
  const back = el("a", { className: "back", href: "#queue", textContent: Q.back, onclick: e => { e.preventDefault(); $("queue-list").querySelector('[aria-current="true"]')?.focus(); } });
  const hasControls = detail.data.actions.some(kindOf);
  const name = el("p", { className: "number", textContent: detail.body.number });
  box.replaceChildren(back, name, drawAnswer(detail, controls), hasControls ? el("p", { className: "note", textContent: Q.note }) : "");
}

export function draw() {
  $("queue-body").hidden = !queue;
  $("queue-failure").replaceChildren(failed ? failure(load, failed) : "");
  if (!queue) return;
  const day = new Date(`${queue.day}T12:00`).toLocaleDateString(lang, { weekday: "long", day: "numeric", month: "long", year: "numeric" }).replace(/\s*г\.$/, "");
  $("queue-intro").textContent = t().q.intro(day[0].toUpperCase() + day.slice(1), queue.tickets.length);
  drawSummary(); drawList(); drawDetail();
}
export function open() { if (!queue) load(); }

$("outcome").onchange = e => { outcome = e.target.checked; drawList(); };
