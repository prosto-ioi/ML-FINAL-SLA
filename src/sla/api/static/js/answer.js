// The answer of the service for one incident: the two answers, risk, time, reasons, free agents.
// Used by the form, by the saved incidents and by the queue.
import { t, lang, el, pct, dur, hoursBetween } from "./ui.js";

const TICK_HOURS = [0, 1, 4, 24, 72, 168, 720, 2160];
const MAIN = new Set(["reassign", "move to another team", "suggest a better agent"]);
const SUPPORT = new Set(["add a supporting agent", "add a third agent"]);

export const kindOf = a => !a.agent_id ? null : MAIN.has(a.action) ? "main" : SUPPORT.has(a.action) ? "support" : null;
export const mainAction = data => data.actions.find(a => kindOf(a) === "main" && a.gain > 0);

function pin(x, text, cls = "") {
  const p = el("div", { className: `pin ${cls} ${x > (innerWidth <= 620 ? 55 : 72) ? "left" : ""}` }, el("span", { textContent: text }));
  p.style.left = `${x}%`;
  return p;
}
function ruler(ticks, bands, pins, label) {
  const bar = el("div", { className: "bar" });
  for (const [a, b, cls] of bands) {
    const i = el("i", { className: cls });
    i.style.left = `${a}%`; i.style.width = `${Math.max(b - a, .6)}%`;
    bar.append(i);
  }
  const marks = ticks.map(([x, text], i) => {
    const n = el("span", { className: `tick ${i === 0 ? "edge" : ""} ${x > 96 ? "last" : ""} ${text === t().ticks[4] ? "wide" : ""}`, textContent: text });
    n.style.left = `${x}%`;
    return n;
  });
  const r = el("div", { className: "ruler" }, bar, ...marks, ...pins);
  r.setAttribute("role", "img"); r.setAttribute("aria-label", label);
  return r;
}

/**
 * The two answers: is there a risk, should the incident go to someone else.
 * data: answer of /recommend, body: the incident, free: agents who can take it (left out next to the panel of agents).
 * controls(action) returns the button (or the confirmation) under a suggestion.
 * after: a block right under the two answers.
 * settled: the agent was advised a moment ago, so another transfer is not suggested.
 */
export function drawAnswer({ data: d, body, free, settled }, controls = () => null, after = null) {
  const L = t(), p = pct(d.breach_probability), main = mainAction(d), agent = body.assigned_to;
  const escalate = d.actions.some(a => a.action === "escalate");
  const out = el("div", { className: "answer" });
  const section = (title, ...kids) => out.append(el("section", {}, el("h3", { textContent: title }), ...kids));

  // 1. the two answers
  let move, why;
  if (settled) {
    move = L.no; why = L.settled(agent);
  } else if (main) {
    move = !agent ? main.agent_id : d.risk_tier === "high" ? L.yes(main.agent_id) : L.maybe(main.agent_id);
    const where = main.action === "move to another team" ? L.actWhy[main.action].replace("{t}", main.team_id) : agent ? L.actWhy.reassign : main.team_id;
    const drop = L.drop(p, pct(main.risk_after)) + (d.risk_tier === "high" && main.risk_after > .4 ? L.stillHigh : "");
    why = [where, L.skill(main.skill_level, main.active_tickets), drop].join("; ") + ".";
  } else if (d.risk_tier === "low") {
    move = agent ? L.no : L.anyone; why = agent ? L.stays(agent) : L.anyoneWhy;
  } else {
    move = escalate ? L.lead2 : agent ? L.no : L.noOne; why = escalate ? L.actWhy.escalate : L.actWhy.keepMed;
  }
  const cell = (question, answer, tone, text, control) => el("div", { className: tone.replace("tone", "tint") }, el("h2", { textContent: question }),
    el("p", { className: `verdict ${tone}`, textContent: answer }), el("p", { textContent: text }), control);
  out.append(el("div", { className: "answers" },
    cell(L.askRisk, L.verdict[d.risk_tier], `tone-${d.risk_tier}`, L.lead(p) + (agent ? "" : ` ${L.rough}`)),
    cell(agent ? L.askMove : L.askAssign, move, "", why, main ? controls(main) : null)));
  if (after) out.append(after);

  // the other suggestions
  const rest = d.actions.filter(a => a !== main && a.action !== "keep" && (a.action !== "escalate" || d.risk_tier === "low"));
  if (rest.length) section(L.todo, el("ol", { className: "actions" }, ...rest.map(a => {
    const parts = [(L.actWhy[a.action] ?? a.reason).replace("{t}", a.team_id)];
    if (a.skill_level) parts.push(L.skill(a.skill_level, a.active_tickets));
    return el("li", {}, el("strong", { textContent: (L.act[a.action] ?? a.action).replace("{a}", a.agent_id) }),
      el("span", { textContent: parts.length > 1 ? parts.join("; ") + "." : parts[0] }), controls(a));
  })));

  // 2. risk ruler
  const pins = [pin(p, L.pinNow(p))];
  if (main) {
    const x = pct(main.risk_after), q = pin(x, L.pinAfter(x), "soft");
    q.classList.toggle("left", x > 16);
    pins.unshift(q);
  }
  const risk = ruler([[0, "0"], [20, "20%"], [40, "40%"], [100, "100%"]], [[0, 20, "low"], [20, 40, "medium"], [40, 100, "high"]], pins, L.lead(p));
  risk.classList.toggle("two", !!main);
  section(L.risk, risk, el("p", { className: "note", textContent: L.riskScale }));

  // 3. time ruler, log scale because incidents take from minutes to months
  const h = d.resolution_hours, top = Math.max(720, h.q90 * 1.15), X = v => Math.min(100, 100 * Math.log1p(v) / Math.log1p(top));
  // The interval counts from the opening. The hours that have passed are cut off: the incident is still open,
  // so it cannot end inside them (on the test period the share inside the interval stays 74%).
  const spent = body.event_at ? Math.max(0, hoursBetween(body.opened_at, body.event_at)) : 0;
  const [a, m, b, s] = [h.q10, h.q50, h.q90, spent].map(dur), cut = spent > h.q10;
  const text = (spent >= h.q90 ? L.timeOver(s, b) : spent >= h.q50 ? L.timeLate(s, m, b) : cut ? L.timeCut(s, m, b) : L.timeText(a, m, b) + (d.stage === 2 ? ` ${L.timeSpent(s)}` : ""))
    .replaceAll("..", ".");   // "дн." at the end of a sentence
  const middle = spent < h.q50 ? pin(X(h.q50), L.median(m)) : null, now = cut ? pin(X(spent), L.spent(s), !middle ? "" : X(spent) > 30 ? "soft left" : "soft") : null;
  const ticks = TICK_HOURS.map((v, i) => [X(v), L.ticks[i], v]).filter(k => k[2] <= top);
  const time = ruler(ticks, spent < h.q90 ? [[X(Math.max(h.q10, spent)), X(h.q90), "time"]] : [], [now, middle].filter(Boolean), text);
  time.classList.toggle("two", !!(now && middle));
  section(L.time, el("p", { textContent: text }), time,
    el("p", { className: "note", textContent: L.timeNote }));

  // 4. why
  const dl = el("dl", { className: "factors" });
  for (const f of d.top_factors) {
    const up = f.shap > 0, opened = new Date(body.opened_at);
    const value = f.feature.endsWith("_level") ? body[f.feature.replace("_level", "")]
      : f.feature === "open_month" ? opened.toLocaleString(lang, { month: "long" })
      : f.feature === "open_weekday" ? opened.toLocaleString(lang, { weekday: "long" })
      : f.feature === "hours_spent" ? dur(spent)
      : /^[\d.]+ h$/.test(f.value) ? dur(parseFloat(f.value)) : f.value;
    dl.append(el("dt", { textContent: L.factor[f.feature] ?? f.name }), el("dd", { textContent: value }),
      el("dd", { className: `end ${up ? "up" : "down"}`, textContent: up ? L.up : L.down }));
  }
  section(L.why, dl);

  // 5. who is free
  if (!free) return out;
  if (!free.length) { section(L.free, el("p", { textContent: L.freeNone })); return out; }
  const picks = new Set(d.actions.map(a => a.agent_id));
  const rows = [...free].sort((a, b) => picks.has(b.agent_id) - picks.has(a.agent_id) || b.skill_level - a.skill_level || a.active_tickets - b.active_tickets).slice(0, 10);
  section(L.free, el("p", { className: "note", textContent: L.freeNote }), el("div", { className: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, ...L.cols.map(c => el("th", { scope: "col", textContent: c })))),
    el("tbody", {}, ...rows.map(a => el("tr", { className: picks.has(a.agent_id) ? "pick" : "" },
      ...[a.agent_id, a.team_id, a.skill_level, a.shift, L.of(a.active_tickets, a.capacity)].map(v => el("td", { textContent: v }))))))));
  return out;
}
