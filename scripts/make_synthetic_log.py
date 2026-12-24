"""Write a small SYNTHETIC event log with the same 36 columns as the UCI file.

FOR TESTS ONLY. The numbers in it are random and mean nothing; they are never
used for any result in the report. The file lets the test suite and CI run the
whole pipeline (cleaning -> models -> decision layer -> API) without the real
44 MB dataset.

Usage:
    python scripts/make_synthetic_log.py --incidents 1500 --out tests/data/synthetic_log.csv
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "number", "incident_state", "active", "reassignment_count", "reopen_count", "sys_mod_count",
    "made_sla", "caller_id", "opened_by", "opened_at", "sys_created_by", "sys_created_at",
    "sys_updated_by", "sys_updated_at", "contact_type", "location", "category", "subcategory",
    "u_symptom", "cmdb_ci", "impact", "urgency", "priority", "assignment_group", "assigned_to",
    "knowledge", "u_priority_confirmation", "notify", "problem_id", "rfc", "vendor", "caused_by",
    "closed_code", "resolved_by", "resolved_at", "closed_at",
]
LEVELS = {1: "1 - High", 2: "2 - Medium", 3: "3 - Low"}
PRIORITY = {1: "1 - Critical", 2: "2 - High", 3: "3 - Moderate", 4: "4 - Low"}
SLA_HOURS = {1: 2.0, 2: 6.0, 3: 48.0, 4: 120.0}


def fmt(ts: datetime) -> str:
    return f"{ts.day}/{ts.month}/{ts.year} {ts.hour:02d}:{ts.minute:02d}"


def make_log(n_incidents: int = 1500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_groups, n_agents, n_cats = 12, 40, 15
    agent_group = rng.integers(0, n_groups, n_agents)
    agent_skill = rng.normal(0, 0.6, n_agents)
    cat_difficulty = rng.normal(0, 0.5, n_cats)
    start = datetime(2016, 2, 29, 0, 0)
    rows = []
    for i in range(n_incidents):
        # most incidents in March-May, a thin tail until February 2017
        if rng.random() < 0.985:
            opened = start + timedelta(minutes=float(rng.uniform(0, 95 * 24 * 60)))
        else:
            opened = start + timedelta(minutes=float(rng.uniform(95 * 24 * 60, 350 * 24 * 60)))
        cat = int(rng.integers(0, n_cats))
        impact, urgency = int(rng.choice([1, 2, 3], p=[0.05, 0.9, 0.05])), int(rng.choice([1, 2, 3], p=[0.05, 0.9, 0.05]))
        prio = int(min(4, max(1, round((impact + urgency) / 2 + rng.choice([0, 1], p=[0.4, 0.6])))))
        agent = int(rng.integers(0, n_agents))
        group = int(agent_group[agent])
        log_h = 2.8 + cat_difficulty[cat] - agent_skill[agent] + rng.normal(0, 1.3)
        hours = float(np.expm1(max(log_h, 0.05)))
        made_sla = hours <= SLA_HOURS[prio]
        resolved = opened + timedelta(hours=hours)
        closed = resolved + timedelta(days=5)
        n_ev = int(rng.integers(2, 12))
        times = sorted(opened + timedelta(hours=float(t)) for t in rng.uniform(0, hours, n_ev - 2))
        times = [opened + timedelta(minutes=5)] + times + [resolved]
        reassign = 0
        cur_agent = None
        cur_group = None
        number = f"INC{i + 45:07d}"
        caller = f"Caller {int(rng.integers(1, 800))}"
        opened_by = f"Opened by  {int(rng.integers(1, 60))}"
        location = f"Location {int(rng.integers(1, 60))}"
        sub = f"Subcategory {cat * 5 + int(rng.integers(0, 5))}"
        symptom = f"Symptom {int(rng.integers(1, 120))}"
        contact = rng.choice(["Phone", "Email", "Self service", "IVR", "Direct opening"], p=[0.9, 0.04, 0.04, 0.01, 0.01])
        for k, ts in enumerate(times):
            if k == 0:
                state = "New"
            elif k == len(times) - 1:
                state = "Resolved"
            else:
                state = rng.choice(["Active", "Awaiting User Info", "Awaiting Vendor"], p=[0.8, 0.15, 0.05])
            if k >= 1 and cur_agent is None:
                cur_agent, cur_group = agent, group
            elif k >= 2 and rng.random() < 0.08:
                cur_agent = int(rng.integers(0, n_agents))
                cur_group = int(agent_group[cur_agent])
                reassign += 1
            sla_ok_now = made_sla or (ts - opened).total_seconds() / 3600 <= SLA_HOURS[prio]
            rows.append({
                "number": number, "incident_state": state, "active": "true" if state != "Resolved" else "false",
                "reassignment_count": reassign, "reopen_count": 0, "sys_mod_count": k,
                "made_sla": "true" if sla_ok_now else "false", "caller_id": caller, "opened_by": opened_by,
                "opened_at": fmt(opened), "sys_created_by": "?", "sys_created_at": "?",
                "sys_updated_by": f"Updated by {int(rng.integers(1, 900))}", "sys_updated_at": fmt(ts),
                "contact_type": contact, "location": location, "category": f"Category {cat + 20}",
                "subcategory": sub, "u_symptom": symptom, "cmdb_ci": "?", "impact": LEVELS[impact],
                "urgency": LEVELS[urgency], "priority": PRIORITY[prio],
                "assignment_group": f"Group {cur_group + 50}" if cur_group is not None else "?",
                "assigned_to": f"Resolver {cur_agent + 10}" if cur_agent is not None else "?",
                "knowledge": "false", "u_priority_confirmation": "false", "notify": "Do Not Notify",
                "problem_id": "?", "rfc": "?", "vendor": "?", "caused_by": "?", "closed_code": "code 5",
                "resolved_by": f"Resolved by {agent + 10}", "resolved_at": fmt(resolved), "closed_at": fmt(closed),
            })
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incidents", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("tests/data/synthetic_log.csv"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = make_log(args.incidents, args.seed)
    df.to_csv(args.out, index=False)
    print(f"synthetic log: {len(df)} events, {df['number'].nunique()} incidents -> {args.out}")


if __name__ == "__main__":
    main()
