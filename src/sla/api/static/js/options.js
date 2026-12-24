// Values of the lists in the forms.
import { api } from "./ui.js";

export const OPTIONS = {
  priority: ["1 - Critical", "2 - High", "3 - Moderate", "4 - Low"], impact: ["1 - High", "2 - Medium", "3 - Low"], urgency: ["1 - High", "2 - Medium", "3 - Low"],
  incident_state: ["New", "Active", "Awaiting User Info", "Awaiting Vendor", "Awaiting Problem", "Awaiting Evidence"],
  contact_type: ["Phone", "Email", "Self service", "IVR", "Direct opening"],
  assignment_group: Array.from({ length: 24 }, (_, i) => `Team ${i + 1}`),
};

/** Values of the log with their number of incidents, from /form-lists. Empty until they are loaded. */
export let lists = {};
let loading = null;
export const loadLists = () => loading ??= api("/form-lists").then(x => { lists = x; }).catch(() => { loading = null; });
