"""Check of the monthly retraining on real data.

The UCI log is cut in two by opening time. The first part is the past: the working models
are trained on it. The second part is fed to the service's database as incidents closed on the
page. Then ``sla.retrain`` runs exactly as it would in production.

Nothing in data/, models/ or reports/ is changed, except reports/metrics/retraining.json.

    python scripts/simulate_retraining.py                      # ~4 min on 2 CPU cores
    python scripts/simulate_retraining.py --cut 2016-04-15
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["number", "opened_at", "category", "subcategory", "u_symptom", "location", "contact_type", "caller_id", "opened_by",
          "assignment_group", "assigned_to", "priority", "impact", "urgency", "incident_state", "reassignment_count",
          "reopen_count", "sys_mod_count"]


def as_saved_incidents(log: pd.DataFrame) -> list[dict]:
    """Incidents of a cleaned event log in the form the service saves them."""
    log = log[log["resolved_at"].notna() & log["made_sla"].notna()].copy()
    for col in ("opened_at", "sys_updated_at", "resolved_at"):
        log[col] = log[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
    docs = []
    for number, g in log.groupby("number", sort=False):
        history = [{**{k: v for k, v in zip(FIELDS, row) if not pd.isna(v)}, "at": at}
                   for row, at in zip(g[FIELDS].astype(object).itertuples(index=False, name=None), g["sys_updated_at"])]
        docs.append({"number": number, "ticket": {k: v for k, v in history[-1].items() if k != "at"}, "helpers": [],
                     "resolved_at": g["resolved_at"].iloc[-1], "made_sla": bool(g["made_sla"].iloc[-1]), "advised_at": None,
                     "log": [{"at": h["at"], "event": "state", "state": h["incident_state"]} for h in history],
                     "history": history})
    return docs


def fill_store(docs: list[dict]) -> None:
    from sla import config
    from sla.incidents import IncidentStore

    IncidentStore()  # creates the table
    with sqlite3.connect(config.INCIDENTS_DB) as con:
        con.executemany("INSERT INTO incidents VALUES (?, ?)", [(d["number"], json.dumps(d)) for d in docs])
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cut", default="2016-04-15", help="incidents opened from this day on are the new ones")
    args = parser.parse_args()
    raw_path = Path(os.environ.get("SLA_RAW_LOG", ROOT / "data" / "incident_event_log_processed.csv"))
    with tempfile.TemporaryDirectory(prefix="sla_simulation_") as tmp:
        t = Path(tmp)
        os.environ.update(SLA_RAW_LOG=str(t / "past.csv"), SLA_PROCESSED_DIR=str(t / "processed"), SLA_MODELS_DIR=str(t / "models"),
                          SLA_REPORTS_DIR=str(t / "reports"), SLA_WORKFORCE_DB=str(t / "models" / "workforce.sqlite"),
                          SLA_INCIDENTS_DB=str(t / "app" / "incidents.sqlite"), SLA_SERVICE_URL="http://localhost:1")
        os.environ.pop("MLFLOW_TRACKING_URI", None)
        from sla import retrain
        from sla.data import load_clean_log

        raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
        new = pd.to_datetime(raw["opened_at"], format="%d/%m/%Y %H:%M") >= args.cut
        raw[~new].to_csv(t / "past.csv", index=False)
        subprocess.run([sys.executable, "-m", "sla.pipeline", *retrain.STEPS], check=True)

        clean = load_clean_log(raw_path)
        docs = as_saved_incidents(clean[clean["opened_at"] >= args.cut])
        fill_store(docs)
        print(f"past: {raw[~new]['number'].nunique()} incidents, new: {len(docs)}", flush=True)

        outcome = retrain.retrain(now=datetime(2017, 6, 1))
        run = retrain.connect().search_runs([retrain.mlflow.get_experiment_by_name(retrain.NAME).experiment_id],
                                            "tags.kind = 'retraining'")[0]
        result = {"cut": args.cut, "past_incidents": int(raw[~new]["number"].nunique()), "new_incidents": len(docs), "outcome": outcome,
                  "compared_on": int(run.data.params["compared_on_incidents"]), "metrics": dict(sorted(run.data.metrics.items()))}
        (ROOT / "reports" / "metrics" / "retraining.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
