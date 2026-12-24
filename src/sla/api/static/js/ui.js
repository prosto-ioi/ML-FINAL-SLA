// Shared helpers: language, requests, elements and number formats.
import { T } from "./text.js";

export let lang = "ru";
try { lang = localStorage.getItem("sla-lang") === "en" ? "en" : "ru"; } catch { /* storage is blocked: Russian */ }

export function setLang(next) {
  lang = next;
  try { localStorage.setItem("sla-lang", next); } catch { /* the choice lasts until reload */ }
}
export const t = () => T[lang];
export const $ = id => document.getElementById(id);

/** el("p", { className: "note", textContent: "…" }, ...children) */
export function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids.filter(k => k != null));
  return node;
}

export async function api(path, body) {
  const options = body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, options);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(`${path}: ${r.status}`), { status: r.status, data });
  return data;
}

/** Free qualified agents for an incident, the same rule as in decision.py. */
export async function freeAgents(ticket) {
  const q = new URLSearchParams({ category: ticket.category || "-" });
  if (ticket.event_at) q.set("at", ticket.event_at);
  const all = await api(`/agents?${q}`);
  return all.filter(a => a.status === "on shift" && a.skill_level >= 3 && a.active_tickets < a.capacity && a.agent_id !== ticket.assigned_to);
}

export const pct = p => Math.round(p * 100);
export const num = (x, digits = 0) => x.toLocaleString(lang, { minimumFractionDigits: digits, maximumFractionDigits: digits });
export const count = (n, forms) => `${num(n)} ${forms[new Intl.PluralRules(lang).select(n)] ?? forms.other ?? forms.many}`;

/** 0.4 -> "24 мин", 31 -> "31 ч", 190 -> "7,9 дн." */
export function dur(h) {
  const u = t().unit, f = x => x.toLocaleString(lang, { maximumFractionDigits: x < 10 ? 1 : 0 });
  return h < 1 ? `${Math.round(h * 60)}\u00a0${u.m}` : h < 48 ? `${f(h)}\u00a0${u.h}` : `${f(h / 24)}\u00a0${u.d}`;
}
/** The browser's clock in the form of <input type=datetime-local>: "2026-12-24T22:05". */
export const localTime = (d = new Date()) => new Date(d - d.getTimezoneOffset() * 6e4).toISOString().slice(0, 16);
export const hoursBetween = (from, to) => (new Date(to) - new Date(from)) / 36e5;

/** What a view shows instead of data. error.status is missing if nothing answered; 404 means the running service is older than the page. */
export function failure(retry, error) {
  const text = error?.status === 404 ? t().errOld : error?.status ? t().errService : t().errDown;
  return el("div", { className: "failure", role: "alert" }, el("p", { textContent: text }),
    el("button", { type: "button", className: "ghost", textContent: t().retry, onclick: retry }));
}
