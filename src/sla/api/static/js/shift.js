// The schedule of an agent: working days in words and the shift of one day on a 24-hour strip.
import { t, el } from "./ui.js";

/** "0,1,2,3,4" -> "пн–пт" */
export function days(text) {
  const A = t().a, d = text.split(",").map(Number);
  if (d.length === 7) return A.daily;
  const runs = [];
  for (const x of d) { const r = runs.at(-1); if (r && x === r[1] + 1) r[1] = x; else runs.push([x, x]); }
  return runs.map(([a, b]) => a === b ? A.days[a] : `${A.days[a]}–${A.days[b]}`).join(", ");
}

/** Hours of the day of ``at`` when the agent works. A night shift that began yesterday ends this morning. */
function windows(agent, at) {
  const [start, end] = agent.shift.split("-").map(x => parseInt(x, 10)), night = end <= start;
  const works = agent.work_days.split(",").map(Number), today = (at.getDay() + 6) % 7, yesterday = (today + 6) % 7;
  return [night && end > 0 && works.includes(yesterday) ? [0, end] : null, works.includes(today) ? [start, night ? 24 : end] : null].filter(Boolean);
}
const hourOf = at => at.getHours() + at.getMinutes() / 60;

export function strip(agent, at) {
  const box = el("span", { className: "strip" }), place = (cls, a, b) => {
    const i = el("i", { className: cls });
    i.style.left = `${a / 24 * 100}%`; if (b != null) i.style.width = `${(b - a) / 24 * 100}%`;
    box.append(i);
  };
  for (const [a, b] of windows(agent, at)) place("work", a, b);
  place("now", hourOf(at));
  box.setAttribute("aria-hidden", "true");   // the hours stand next to it in words
  return box;
}
/** Why an agent is not at work: comes later today, has finished, has a day off. */
export function awayReason(agent, at) {
  const W = t().w, today = windows(agent, at), later = today.find(([a]) => a > hourOf(at));
  return later ? W.starts(`${String(later[0]).padStart(2, "0")}:00`) : today.length ? W.ended : W.dayOff;
}
