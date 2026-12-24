"""Incidents entered on the web page (SQLite, one JSON document per incident).

The file lives outside models/, so it survives restarts and retraining. The
service scores a saved incident like any other request. ``to_events`` turns the
closed ones into rows of the event log: the new data for retrain.py.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import config

FIRST_NUMBER = 200001  # above every number of the log (the last one is INC0121064)


def iso(at: datetime) -> str:
    return at.isoformat(timespec="seconds")


class IncidentStore:
    def __init__(self, path: Path | str = config.INCIDENTS_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS incidents (number TEXT PRIMARY KEY, doc TEXT NOT NULL)")

    def _run(self, sql: str, params=()) -> list:
        with closing(sqlite3.connect(self.path)) as con, con:
            return con.execute(sql, params).fetchall()

    def all(self) -> list[dict]:
        return [json.loads(doc) for (doc,) in self._run("SELECT doc FROM incidents ORDER BY rowid")]

    def get(self, number: str) -> dict:
        rows = self._run("SELECT doc FROM incidents WHERE number = ?", (number,))
        if not rows:
            raise KeyError(number)
        return json.loads(rows[0][0])

    def add(self, doc: dict) -> None:
        """Raises sqlite3.IntegrityError if the number is taken."""
        self._run("INSERT INTO incidents VALUES (?, ?)", (doc["number"], json.dumps(doc)))

    def save(self, doc: dict) -> None:
        self._run("UPDATE incidents SET doc = ? WHERE number = ?", (json.dumps(doc), doc["number"]))

    def next_number(self) -> str:
        taken = {n for (n,) in self._run("SELECT number FROM incidents")}
        n = FIRST_NUMBER
        while f"INC{n:07d}" in taken:
            n += 1
        return f"INC{n:07d}"


# ---------------------------------------------------------------------------
# What happens to an incident. ``ticket`` keeps the fields of the request.
# ---------------------------------------------------------------------------
def new_incident(number: str, ticket: dict, at: datetime, advised: bool = False) -> dict:
    ticket = {k: v for k, v in ticket.items() if v is not None and k not in ("stage", "event_at", "assigned_at")}
    ticket.update(number=number, incident_state="New")
    if ticket.get("assigned_to"):
        ticket["assigned_at"] = iso(at)
    return {"number": number, "ticket": ticket, "helpers": [], "resolved_at": None, "made_sla": None,
            "advised_at": iso(at) if advised else None,
            "log": [{"at": iso(at), "event": "added", "agent": ticket.get("assigned_to")}],
            "history": [{**ticket, "at": iso(at)}]}


def _remember(doc: dict, at: datetime) -> None:
    """The fields of the ticket after every change, like one row of the event log."""
    doc.setdefault("history", []).append({**doc["ticket"], "at": iso(at)})


def agents_of(doc: dict) -> list[str]:
    """Everyone who has this incident in their load."""
    if doc["resolved_at"]:
        return []
    return [a for a in [doc["ticket"].get("assigned_to"), *doc["helpers"]] if a]


def moment(doc: dict, at: datetime) -> datetime:
    """The clock of an incident never runs backwards."""
    return max(at, datetime.fromisoformat(doc["log"][-1]["at"]))


def assign(doc: dict, agent: str, team: str, at: datetime, advised: bool = False) -> None:
    t = doc["ticket"]
    if t.get("assigned_to"):
        t["reassignment_count"] = t.get("reassignment_count", 0) + 1
        event = "moved"
    else:
        t["assigned_at"] = iso(at)
        event = "assigned"
    t.update(assigned_to=agent, assignment_group=team, sys_mod_count=t.get("sys_mod_count", 0) + 1)
    doc["helpers"] = [h for h in doc["helpers"] if h != agent]
    doc["advised_at"] = iso(at) if advised else None
    doc["log"].append({"at": iso(at), "event": event, "agent": agent})
    _remember(doc, at)


def join(doc: dict, agent: str, at: datetime) -> None:
    doc["helpers"].append(agent)
    doc["ticket"]["sys_mod_count"] = doc["ticket"].get("sys_mod_count", 0) + 1
    doc["log"].append({"at": iso(at), "event": "joined", "agent": agent})
    _remember(doc, at)


def set_state(doc: dict, state: str, at: datetime, made_sla: bool | None = None) -> None:
    t = doc["ticket"]
    if doc["resolved_at"]:
        t["reopen_count"] = t.get("reopen_count", 0) + 1
    doc["resolved_at"] = iso(at) if state == "Resolved" else None
    doc["made_sla"] = made_sla if state == "Resolved" else None
    doc["advised_at"] = None
    t.update(incident_state=state, sys_mod_count=t.get("sys_mod_count", 0) + 1)
    doc["log"].append({"at": iso(at), "event": "state", "state": state, "made_sla": doc["made_sla"]})
    _remember(doc, at)


def is_settled(doc: dict, at: datetime) -> bool:
    """The agent was advised by the service within the last hour and nothing has changed since.

    The decision layer looks inside the team first, so right after a transfer it could
    already prefer somebody from another team. Two transfers in a row help nobody.
    """
    since = doc["advised_at"]
    return bool(since) and moment(doc, at) - datetime.fromisoformat(since) < timedelta(hours=config.FIRST_FORECAST_HOURS)


def request_of(doc: dict, at: datetime) -> dict:
    """The request that describes the incident at ``at``.

    Right after the assignment the forecast made for it (stage 1) stays in force:
    the stage 2 model was trained on tickets that already have a history. It takes
    over after FIRST_FORECAST_HOURS or as soon as the state or the agent changes.
    """
    t, at = doc["ticket"], moment(doc, at)
    first = {**t, "stage": 1, "event_at": t.get("assigned_at") or iso(at)}
    if not t.get("assigned_at"):
        return first
    untouched = t["incident_state"] == "New" and not t.get("reassignment_count")
    fresh = at - datetime.fromisoformat(t["assigned_at"]) < timedelta(hours=config.FIRST_FORECAST_HOURS)
    return first if untouched and fresh else {**t, "stage": 2, "event_at": iso(at)}


# ---------------------------------------------------------------------------
# New data for the models
# ---------------------------------------------------------------------------
def to_events(docs: list[dict], opened_before: datetime) -> pd.DataFrame:
    """Closed incidents as rows of the cleaned event log (see data.clean_log).

    Only incidents opened before ``opened_before``: among the recent ones only the quick
    ones are closed, and a model trained on them would promise too much.
    """
    rows = []
    for doc in docs:
        # an incident saved by an older version has no complete history: one row per line of its log
        whole = len(doc.get("history", [])) == len(doc["log"])
        if doc["resolved_at"] and doc.get("made_sla") is not None and whole:
            for i, row in enumerate(doc["history"]):
                rows.append({**row, "sys_updated_at": row["at"], "event_idx": i,
                             "resolved_at": doc["resolved_at"], "made_sla": doc["made_sla"]})
    if not rows:
        return pd.DataFrame(columns=["number"])
    df = pd.DataFrame(rows).drop(columns="at")
    for col in ("opened_at", "sys_updated_at", "resolved_at"):
        df[col] = pd.to_datetime(df[col], format="ISO8601")
    for col in ("reassignment_count", "reopen_count", "sys_mod_count"):
        df[col] = (df[col] if col in df else pd.Series(0, index=df.index)).fillna(0).astype(int)
    df["made_sla"] = df["made_sla"].astype("boolean")
    return df[df["opened_at"] < opened_before].reset_index(drop=True)
