// View "Agents": who is on shift, how busy they are and how good they are in a category.
import { t, $, el, api, localTime, failure } from "./ui.js";
import { OPTIONS, lists, loadLists } from "./options.js";
import { days, strip } from "./shift.js";

const ORDER = ["on shift", "busy", "on a break", "off shift"];
const form = $("agents-form");
let agents = null, failed = null, request = 0;

function fillSelects() {
  const A = t().a, fill = (name, first, values) => {
    const s = form.elements[name], old = s.value;
    s.replaceChildren(new Option(first, ""), ...values.map(v => new Option(v, v)));
    s.value = old;
  };
  fill("team", A.all, OPTIONS.assignment_group);
  fill("category", A.noCategory, (lists.category ?? []).map(([v]) => v).sort((a, b) => a.localeCompare(b, "en", { numeric: true })));
}

async function load() {
  const id = ++request, q = new URLSearchParams();
  for (const name of ["at", "team", "category"]) if (form.elements[name].value) q.set(name, form.elements[name].value);
  $("agents-body").setAttribute("aria-busy", "true");
  try { const data = await api(`/agents?${q}`); if (id !== request) return; agents = data; failed = null; }
  catch (e) { if (id !== request) return; failed = e; }
  $("agents-body").removeAttribute("aria-busy");
  draw();
}

function loadCell(a) {
  const bar = el("span", { className: "meter load" }, el("i"));
  bar.firstChild.style.width = `${Math.min(100, 100 * a.active_tickets / a.capacity)}%`;
  return el("td", { className: "load-cell" }, el("span", { textContent: t().of(a.active_tickets, a.capacity) }), bar);
}

export function draw() {
  fillSelects();
  const box = $("agents-body"), A = t().a;
  if (failed) { box.replaceChildren(failure(load, failed)); return; }
  if (!agents) return;
  if (!agents.length) { box.replaceChildren(el("p", { textContent: A.none })); return; }
  const category = form.elements.category.value, at = new Date(form.elements.at.value || Date.now());
  const rows = [...agents].sort((a, b) => ORDER.indexOf(a.status) - ORDER.indexOf(b.status)
    || (category ? (b.skill_level ?? 0) - (a.skill_level ?? 0) : 0) || a.active_tickets - b.active_tickets);
  const on = agents.filter(a => a.status !== "off shift").length, free = agents.filter(a => a.status === "on shift").length;
  const cols = category ? A.cols : A.cols.slice(0, -1);
  box.replaceChildren(el("p", { className: "lead", textContent: A.summary(on, agents.length, free) }),
    el("div", { className: "scroll" }, el("table", { className: "agents" },
      el("thead", {}, el("tr", {}, ...cols.map(c => el("th", { scope: "col", textContent: c })))),
      el("tbody", {}, ...rows.map(a => el("tr", { className: a.status === "off shift" ? "off" : "" },
        el("td", {}, el("b", { textContent: a.agent_id })), el("td", { textContent: a.team_id }),
        el("td", {}, el("span", { className: `state ${a.status.replaceAll(" ", "-")}`, textContent: A.status[a.status] })),
        loadCell(a), el("td", { className: "shift-cell" }, el("span", { textContent: a.shift.replace("-", "–") }), strip(a, at)), el("td", { textContent: days(a.work_days) }),
        category ? el("td", { textContent: a.skill_level ? t().of(a.skill_level, 5) : A.noSkill }) : null))))));
}
/** Every time: the load may have changed in another view. */
export function open() {
  if (!form.elements.at.value) form.elements.at.value = localTime();
  loadLists().then(fillSelects);
  load();
}

form.oninput = load;
form.onsubmit = e => e.preventDefault();
