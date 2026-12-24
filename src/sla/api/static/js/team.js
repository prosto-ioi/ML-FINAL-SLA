// The panel of agents on the left: schedule, who is at work, who is free. Only free agents can be chosen.
import { t, lang, $, el, api, failure } from "./ui.js";
import { days, strip, awayReason } from "./shift.js";

// at: "2026-12-24T22:05", category: skills are shown for it, picked / advised / owner: agent ids,
// onPick(agent) after a click, onLoad(free agents) after every answer of the service
let view = null, agents = null, failed = null, request = 0, shownAdvice = null;
const open = { busy: false, off: false };

/** Asks the service again only when the moment or the category changes, or when the load may have changed. */
export async function showTeam(next, reload = false) {
  const same = view && agents && !reload && next.at === view.at && next.category === view.category;
  view = next;
  if (same) { draw(); return; }
  const id = ++request, q = new URLSearchParams({ at: view.at });
  if (view.category) q.set("category", view.category);
  try { const data = await api(`/agents?${q}`); if (id !== request) return; agents = data; failed = null; }
  catch (e) { if (id !== request) return; failed = e; }
  draw();
  if (!failed) view.onLoad?.(agents.filter(a => a.status === "on shift"));
}

function row(a, at) {
  const W = t().w, free = a.status === "on shift", picked = a.agent_id === view.picked;
  const side = !free ? (a.status === "off shift" ? awayReason(a, at) : t().a.status[a.status]) : view.category ? (a.skill_level ? W.skill(a.skill_level) : W.noSkill) : "";
  const mark = a.agent_id === view.advised ? W.advised : a.agent_id === view.owner ? W.owner : null;
  const can = free && a.agent_id !== view.owner;   // the incident is already theirs
  const card = el(can ? "button" : "div", { className: `person ${free ? "free" : a.status.replaceAll(" ", "-")}` },
    el("span", { className: "badge", textContent: a.agent_id.replace(/\D/g, "") }),
    el("span", { className: "name" }, el("b", { textContent: a.agent_id }), el("span", { textContent: a.team_id }), mark ? el("em", { textContent: mark }) : null),
    el("span", { className: "count", textContent: t().of(a.active_tickets, a.capacity) }),
    strip(a, at),
    el("span", { className: "hours" }, el("span", { textContent: `${a.shift.replace("-", "–")}, ${days(a.work_days)}` }), el("span", { textContent: side })));
  if (can) {
    card.type = "button"; card.dataset.agent = a.agent_id;
    card.setAttribute("aria-pressed", String(picked));
    card.onclick = () => { if (small.matches && !picked) $("team").open = false; view.onPick(picked ? null : a); };
  }
  return el("li", {}, card);
}

const small = matchMedia("(max-width: 980px)");
const fit = () => { $("team").open = !small.matches; };
small.onchange = fit; fit();
$("team").firstElementChild.onclick = e => { if (!small.matches) e.preventDefault(); };   // on a wide screen it is always open

export function draw() {
  const box = $("team-body");
  if (failed) { box.replaceChildren(failure(() => showTeam(view, true), failed)); return; }
  if (!agents) return;
  const W = t().w, at = new Date(view.at), isNow = Math.abs(at - Date.now()) < 15 * 6e4;
  const focused = box.contains(document.activeElement) ? document.activeElement.dataset.agent : null, scroll = box.scrollTop;
  const sorted = [...agents].sort((a, b) => (a.agent_id !== view.advised) - (b.agent_id !== view.advised) || (a.agent_id !== view.owner) - (b.agent_id !== view.owner)
    || (view.category ? (b.skill_level ?? 0) - (a.skill_level ?? 0) : 0) || a.active_tickets - b.active_tickets);
  const group = f => sorted.filter(f), list = items => el("ul", { className: "people" }, ...items.map(a => row(a, at)));
  const free = group(a => a.status === "on shift"), busy = group(a => a.status === "busy" || a.status === "on a break"), off = group(a => a.status === "off shift");

  $("team-title").textContent = isNow ? W.now : W.then;
  $("team-when").textContent = `${at.toLocaleString(lang, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}. ${W.summary(free.length + busy.length, agents.length)}`;
  const fold = (key, title, items) => {
    if (!items.length) return "";
    const d = el("details", { open: open[key] }, el("summary", { textContent: title }), list(items));
    d.ontoggle = () => { open[key] = d.open; };
    return d;
  };
  box.replaceChildren(
    el("p", { className: "group" }, el("b", { textContent: W.free(free.length) }), el("span", { textContent: free.length ? W.load : "" })),
    free.length ? list(free) : el("p", { className: "note", textContent: W.nobody }),
    fold("busy", W.busy(busy.length), busy), fold("off", W.off(off.length), off), el("p", { className: "note", textContent: W.note }));
  box.scrollTop = view.advised && view.advised !== shownAdvice ? 0 : scroll;   // new advice stands at the top of the list
  shownAdvice = view.advised;
  if (focused) box.querySelector(`[data-agent="${focused}"]`)?.focus({ preventScroll: true });
}
