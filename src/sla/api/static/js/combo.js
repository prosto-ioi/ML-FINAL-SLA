// A text field with a list of real values: it opens on click, gets shorter while typing, and any other value may be typed.
import { t, el, num } from "./ui.js";

const digits = s => s.replace(/\D/g, "");
let counter = 0;

/** options() -> [["Category 26", 1849], …], the most frequent first; title() -> the line above them, missing() -> the line if nothing matches. */
export function combo(input, options, title, missing) {
  const field = input.closest(".field"), list = el("ul", { className: "options", id: `options-${++counter}`, hidden: true });
  const label = field.firstElementChild;
  label.id = `label-${counter}`;
  field.classList.add("combo"); field.append(list);
  input.autocomplete = "off";
  for (const [k, v] of Object.entries({ role: "combobox", "aria-expanded": "false", "aria-autocomplete": "list", "aria-controls": list.id, "aria-labelledby": label.id })) input.setAttribute(k, v);
  list.setAttribute("role", "listbox"); list.setAttribute("aria-labelledby", label.id);
  let typed = false, active = -1;

  function matches() {
    const q = typed ? input.value.trim().toLowerCase() : "";
    if (!q) return options();
    const number = digits(q);
    return options().filter(([v]) => number ? digits(v).startsWith(number) : v.toLowerCase().includes(q))
      .sort(([a], [b]) => (digits(b) === number) - (digits(a) === number));   // "17" -> 17 first, then 174, 175
  }
  function draw() {
    const found = matches();
    list.replaceChildren(...(found.length ? [el("li", { className: "head", role: "presentation" }, el("span", { textContent: title() }), el("span", { textContent: t().w.load }))] : []),
      ...found.map(([value, n], i) => {
        const li = el("li", { id: `${list.id}-${i}`, onclick: () => choose(value) }, el("span", { textContent: value }), el("span", { textContent: num(n) }));
        li.setAttribute("role", "option"); li.setAttribute("aria-selected", String(value === input.value)); li.dataset.value = value;
        return li;
      }));
    if (!found.length) list.append(el("li", { className: "head", textContent: missing() }));
    mark(-1);
  }
  function mark(i) {
    const items = list.querySelectorAll('[role="option"]');
    items[active]?.classList.remove("active");
    active = items.length ? Math.max(-1, Math.min(i, items.length - 1)) : -1;
    items[active]?.classList.add("active"); items[active]?.scrollIntoView({ block: "nearest" });
    if (active >= 0) input.setAttribute("aria-activedescendant", items[active].id); else input.removeAttribute("aria-activedescendant");
  }
  function open() {
    if (!list.hidden || !options().length) return;
    typed = false; list.hidden = false; input.setAttribute("aria-expanded", "true"); draw(); list.scrollTop = 0; list.scrollIntoView({ block: "nearest" });
  }
  function close() { list.hidden = true; input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); }
  function choose(value) {
    input.value = value;
    for (const kind of ["input", "change"]) input.dispatchEvent(new Event(kind, { bubbles: true }));
    close();
  }
  input.addEventListener("click", open);
  input.addEventListener("focus", () => { if (input.matches(":focus-visible")) open(); });
  input.addEventListener("blur", close);
  input.addEventListener("input", e => { if (!e.isTrusted) return; open(); typed = true; if (!list.hidden) draw(); });
  input.addEventListener("keydown", e => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); if (list.hidden) open(); else mark(active + (e.key === "ArrowDown" ? 1 : -1)); }
    else if (e.key === "Enter" && !list.hidden && active >= 0) { e.preventDefault(); choose(list.querySelectorAll('[role="option"]')[active].dataset.value); }
    else if (e.key === "Enter") close();
    else if (e.key === "Escape" && !list.hidden) { e.preventDefault(); close(); }
  });
  list.addEventListener("mousedown", e => e.preventDefault());   // the field keeps the focus
  list.addEventListener("click", e => e.preventDefault());       // the label around the list must not reopen it
}
