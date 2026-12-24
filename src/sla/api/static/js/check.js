// View "Incidents", tab "New incident": the form, the two answers, and the button that saves the incident.
import { t, $, el, api, localTime } from "./ui.js";
import { OPTIONS, lists, loadLists } from "./options.js";
import { combo } from "./combo.js";
import { drawAnswer, mainAction } from "./answer.js";
import * as current from "./current.js";
import * as panel from "./team.js";

// Priority follows from impact and urgency, in the log without exceptions. Choosing a priority sets its usual pair.
const PRIORITY = { "1 - High": ["1 - Critical", "2 - High", "3 - Moderate"], "2 - Medium": ["2 - High", "3 - Moderate", "4 - Low"], "3 - Low": ["3 - Moderate", "4 - Low", "4 - Low"] };   // impact -> by urgency
const LEVELS = { "1 - Critical": ["1 - High", "1 - High"], "2 - High": ["2 - Medium", "1 - High"], "3 - Moderate": ["2 - Medium", "2 - Medium"], "4 - Low": ["3 - Low", "3 - Low"] };
const form = $("form"), f = form.elements;
let last = null, stale = false, saving = false, request = 0;
let free = [];            // agents who can be chosen at the moment of the form
let autoTeam = false;     // the team came with the chosen agent and leaves with them
let ownTimes = false;     // until the user sets a time, the form follows the clock
let ownOpened = false;    // until the user sets the opening time, it stays 5 minutes before the assignment

function fillSelects() {
  for (const [name, values] of Object.entries(OPTIONS)) {
    const s = f[name];
    if (!s) continue;
    const old = s.value;
    s.replaceChildren(...(/^(priority|impact|urgency)$/.test(name) ? [] : [new Option(t().none, "")]), ...values.map(v => new Option(v, v)));
    s.value = old;
  }
  fillAgents();
}
function fillAgents(value = f.assigned_to.value) {
  f.assigned_to.replaceChildren(new Option(t().noAgent, ""), ...free.map(a => new Option(a.agent_id, a.agent_id)));
  f.assigned_to.value = free.some(a => a.agent_id === value) ? value : "";
  fillTeams();
}
/** With an agent only their own teams can be chosen; most agents have one, then there is nothing to choose. */
function fillTeams() {
  const s = f.assignment_group, old = s.value, agent = free.find(a => a.agent_id === f.assigned_to.value);
  const teams = agent ? agent.teams ?? [agent.team_id] : OPTIONS.assignment_group;
  s.replaceChildren(...(agent ? [] : [new Option(t().none, "")]), ...teams.map(v => new Option(v, v)));
  s.value = teams.includes(old) ? old : agent ? agent.team_id : "";
  s.disabled = !!agent && teams.length === 1;
  s.title = s.disabled ? t().teamFixed(agent.agent_id) : "";
  if (agent && s.value !== old) autoTeam = true;
}
function setLevels() { [f.impact.value, f.urgency.value] = LEVELS[f.priority.value]; }
function setTimes() {
  f.event_at.value = localTime();
  setOpened(); checkDates();
}
const setOpened = () => { f.opened_at.value = localTime(new Date(new Date(f.event_at.value) - 5 * 6e4)); };   // 5 min: median time to assignment in the log
/** Not in the future, not older than 30 days (99.9% of incidents in the log get an agent sooner), opened before assigned. */
function checkDates() {
  const L = t(), now = localTime(), oldest = localTime(new Date(Date.now() - 30 * 864e5)), opened = f.opened_at.value, at = f.event_at.value || now;
  f.opened_at.min = oldest; f.opened_at.max = f.event_at.max = now; f.event_at.min = opened || oldest;
  const [wrong, text] = !opened ? [f.opened_at, L.errOpened] : at > now ? [f.event_at, L.errFuture] : opened > now ? [f.opened_at, L.errFuture]
    : at < oldest ? [f.event_at, L.errAncient] : opened < oldest ? [f.opened_at, L.errAncient] : opened > at ? [f.opened_at, L.errEvent] : [null, ""];
  for (const e of [f.opened_at, f.event_at]) e.setAttribute("aria-invalid", String(e === wrong));
  $("date-error").textContent = text;
  return wrong;
}
function newIncident() {
  form.reset(); fillHints();
  f.priority.value = "3 - Moderate"; setLevels();
  f.contact_type.value = "Phone";
  ownTimes = ownOpened = false; setTimes();
  request++; last = null; stale = false; autoTeam = false;
  $("error").textContent = ""; form.querySelector(".go").disabled = false; $("result").removeAttribute("aria-busy");
  drawResult();
}

// Fields with a list of values. "57" is enough for "Category 57"; the two spaces of "Opened by  17" come from the log.
const WORDS = { category: "Category ", subcategory: "Subcategory ", u_symptom: "Symptom ", location: "Location ", caller_id: "Caller ", opened_by: "Opened by  " };
const full = (name, value) => /^\s*\d+\s*$/.test(value) ? WORDS[name] + value.trim() : value;
/** The values that occur in the log together with another chosen field, and the name of that field: [values, field]. */
function narrowed(name) {
  const category = lists.by_category?.[full("category", f.category.value)];
  const symptoms = category?.symptoms_of?.[full("subcategory", f.subcategory.value)];
  if (name === "u_symptom" && symptoms?.length) return [symptoms, "subcategory"];
  if (category && (name === "subcategory" || name === "u_symptom")) return [category[name], "category"];
  const places = lists.places?.[full("caller_id", f.caller_id.value)];
  return name === "location" && places?.length ? [places, "caller_id"] : null;
}
const valuesOf = name => narrowed(name)?.[0] ?? lists[name] ?? [];
const chosen = name => { const by = narrowed(name)?.[1]; return by && full(by, f[by].value); };
function fillHints() {
  for (const name of Object.keys(WORDS)) {
    const example = valuesOf(name)[0]?.[0].replace(/\D/g, "");
    f[name].placeholder = example ? t().eg(example) : "";
  }
  f.number.placeholder = t().autoNumber;
}
function readForm() {
  const b = { stage: 1 };
  for (const e of form.elements) if (e.name && e.value.trim() !== "") b[e.name] = e.value;   // no trim: "Opened by  17" has two spaces in the log
  for (const name of Object.keys(WORDS)) if (b[name]) b[name] = full(name, b[name]);
  if (/^\s*\d{1,7}\s*$/.test(b.number)) b.number = `INC${b.number.trim().padStart(7, "0")}`;
  if (b.number) b.number = b.number.trim().toUpperCase();
  return b;
}
/** Another category, subcategory or caller: a value that never occurs with it is cleared, the place becomes the caller's usual one. */
function tidy() {
  for (const name of ["subcategory", "u_symptom", "location"]) {
    const known = narrowed(name)?.[0];
    if (!known || known.some(([v]) => v === full(name, f[name].value))) continue;
    f[name].value = name === "location" ? known[0][0] : "";
  }
  fillHints();
}

// ---------------------------------------------------------------------------
function team(reload = false) {
  if ($("tab-new").hidden) return;
  const body = readForm();
  panel.showTeam({ at: body.event_at || localTime(), category: body.category, picked: body.assigned_to,
    advised: last && !stale ? mainAction(last.data)?.agent_id : null, onPick: pick, onLoad: setFree }, reload);
}
function setFree(agents) {
  const chosen = f.assigned_to.value;
  free = agents.sort((a, b) => parseInt(a.agent_id.replace(/\D/g, ""), 10) - parseInt(b.agent_id.replace(/\D/g, ""), 10));
  fillAgents();
  if (chosen && !f.assigned_to.value) { pick(null); $("error").textContent = t().gone(chosen); }
}
function pick(agent) {
  $("error").textContent = "";
  f.assigned_to.value = agent?.agent_id ?? "";
  if (!agent && autoTeam) { f.assignment_group.value = ""; autoTeam = false; }
  fillTeams();
  outdated(); team();
}
function outdated() { if (last && !stale) { stale = true; drawResult(); } }

async function check() {
  const body = readForm(), id = ++request;
  $("error").textContent = "";
  if (!body.category) { $("error").textContent = t().errCategory; f.category.focus(); return; }
  const wrong = checkDates();
  if (wrong) { wrong.focus(); return; }
  if (body.number && !/^INC\d{7}$/.test(body.number)) { $("error").textContent = t().errNumber; f.number.focus(); return; }
  const button = form.querySelector(".go");
  button.disabled = true; $("result").setAttribute("aria-busy", "true");
  try {
    const data = await api("/recommend", body);
    if (id !== request) return;
    last = { data, body }; stale = false; drawResult(); team(true);
    if (innerWidth <= 980) $("result").scrollIntoView({ block: "start" });
  } catch (e) {
    if (id === request) $("error").textContent = explain(e);
  } finally {
    if (id === request) { button.disabled = false; $("result").removeAttribute("aria-busy"); }
  }
}
/** Saves the checked incident; ``agent`` is the advised one, the chosen one or nobody. */
async function add(agent, group, advised) {
  if (saving) return;
  saving = true; $("error").textContent = ""; drawResult();
  const { assigned_to, assignment_group, ...body } = last.body;
  try {
    const saved = await api("/incidents", { ...body, ...(agent && { assigned_to: agent }), ...(group && { assignment_group: group }), advised });
    newIncident();
    current.choose(saved.ticket.number);
    location.hash = "#current";
  } catch (e) {
    $("error").textContent = explain(e);
    if (e.status === 409) team(true);
  }
  saving = false; drawResult();
}
function explain({ status, data }) {
  const L = t();
  if (!status || data.detail === "Not Found") return status ? L.errOld : L.errDown;
  if (status === 409) return /number/.test(data.detail) ? L.errTaken : L.errBusy;
  if (!Array.isArray(data.detail)) return L.degraded;
  if (data.detail.some(x => x.msg.includes("in the future"))) return L.errFuture;
  if (data.detail.some(x => x.msg.includes("event_at must"))) return L.errEvent;
  return L.errOther([...new Set(data.detail.map(x => f[x.loc.at(-1)]?.closest?.("label")?.firstElementChild.textContent ?? x.loc.at(-1)))].join(", "));
}

/** Before the first check: what the service does at each level of risk. */
function rules() {
  const tiers = [["low", "0–20%"], ["medium", "20–40%"], ["high", "40–100%"]];
  return el("section", { className: "rules" }, el("h3", { textContent: t().rules }), el("div", { className: "scale-bar" }, ...tiers.map(([k]) => el("i", { className: k }))),
    el("ul", {}, ...tiers.map(([k, range]) => { const [name, advice] = t().q.tier[k]; return el("li", { className: k }, el("b", { textContent: range }), el("span", { textContent: `${name}: ${advice}` })); })));
}

function drawResult() {
  const box = $("result");
  box.replaceChildren();
  box.classList.toggle("stale", !!last && stale);
  if (!last) { box.append(el("div", { className: "empty" }, el("h2", { textContent: t().empty }), el("p", { textContent: t().emptyText })), rules()); return; }
  if (stale) box.append(el("p", { className: "notice", textContent: t().stale }));
  const { assigned_to: chosen, assignment_group: group } = last.body, advice = mainAction(last.data);
  const button = (text, cls, agent, to, advised) => el("button", { type: "button", className: `assign ${cls}`, textContent: text, disabled: stale || saving, onclick: () => add(agent, to, advised) });
  // the advised agent keeps the chosen team if they work in it, the same rule as in decision.py
  const adviceTeam = advice && (group && advice.action !== "move to another team" ? group : advice.team_id);
  const buttons = el("div", { className: "add-line" },
    advice ? button(t().add(advice.agent_id), "", advice.agent_id, adviceTeam, true) : null,
    button(chosen ? t().add(chosen) : t().addNobody, advice ? "second" : "", chosen, group, false));
  const unknown = lists.category && !lists.category.some(([v]) => v === last.body.category);
  if (unknown) box.append(el("p", { className: "notice", textContent: t().unknownCategory(last.body.category) }));
  box.append(drawAnswer(last, () => null, buttons));
}

form.onsubmit = e => { e.preventDefault(); check(); };
form.oninput = e => {
  const name = e.target.name;
  if (name === "assigned_to") { pick(free.find(a => a.agent_id === f.assigned_to.value) ?? null); return; }
  if (name === "priority") setLevels();
  if (name === "impact" || name === "urgency") f.priority.value = PRIORITY[f.impact.value][OPTIONS.urgency.indexOf(f.urgency.value)];
  if (name === "assignment_group") autoTeam = false;
  if (name === "opened_at" || name === "event_at") {
    ownTimes = true;
    if (name === "opened_at") ownOpened = true; else if (!ownOpened && f.event_at.value) setOpened();
    checkDates();
  }
  outdated();
  if (/^(category|subcategory|caller_id)$/.test(name)) fillHints();
  if (name === "category" || (name === "event_at" && checkDates() !== f.event_at)) team();
};
form.onchange = e => { if (/^(category|subcategory|caller_id)$/.test(e.target.name)) tidy(); };
for (const name of Object.keys(WORDS)) combo(f[name], () => valuesOf(name), () => chosen(name) ?? t().fromLog,
  () => chosen(name) ? t().notWith(chosen(name)) : name === "caller_id" ? t().notInTop : t().notInLog);
fillSelects(); newIncident();

export function draw() {
  $("error").textContent = "";
  fillHints(); fillSelects(); checkDates(); drawResult(); current.draw(); panel.draw();
}
export function open(tab) {
  $("tab-new").hidden = tab !== "new"; $("tab-current").hidden = tab !== "current";
  for (const a of document.querySelectorAll(".tabs a")) if (a.hash === `#${tab}`) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  if (tab === "current") { current.open(); return; }
  if (!ownTimes && !last) setTimes();
  loadLists().then(fillHints);
  team(true); current.read();
}
