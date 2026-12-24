// Start of the page: the address after # opens a view (#new and #current are two tabs of one view), one language switch.
import { t, lang, setLang, $, api } from "./ui.js";
import * as check from "./check.js";
import * as queue from "./queue.js";
import * as agents from "./agents.js";
import * as model from "./model.js";

const VIEWS = { check, queue, agents, model };
const TABS = { new: "check", current: "check" };
let health = null;

const address = () => { const h = location.hash.slice(1); return TABS[h] || (VIEWS[h] && h !== "check") ? h : "new"; };
const viewName = () => TABS[address()] ?? address();

function show() {
  const name = viewName();
  for (const key of Object.keys(VIEWS)) {
    $(`view-${key}`).hidden = key !== name;
    const link = document.querySelector(`nav a[data-view="${key}"]`);
    if (key === name) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  document.title = `${t().nav[name]} · ${t().brand}`;
  VIEWS[name].open(address());
}
/** data-t="a.team" -> T[lang].a.team */
function drawAll() {
  document.documentElement.lang = lang;
  for (const n of document.querySelectorAll("[data-t]")) n.textContent = n.dataset.t.split(".").reduce((o, k) => o[k], t());
  $("lang").textContent = t().other;
  $("service").textContent = health === null ? t().loading : health ? t().ready : t().degraded;
  $("service").classList.toggle("bad", health === false);
  for (const v of Object.values(VIEWS)) v.draw();
  document.title = `${t().nav[viewName()]} · ${t().brand}`;
}

$("lang").onclick = () => { setLang(lang === "ru" ? "en" : "ru"); drawAll(); };
addEventListener("hashchange", () => { show(); scrollTo(0, 0); });
// a page left open for a while catches up with the clock
document.addEventListener("visibilitychange", () => { if (!document.hidden && viewName() === "check") VIEWS.check.open(address()); });
drawAll();
show();
api("/health").then(h => { health = h.status === "ok"; }).catch(() => { health = false; }).finally(drawAll);
