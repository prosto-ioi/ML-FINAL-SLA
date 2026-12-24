"""Incidents entered on the web page (SQLite, one JSON document per incident).

The file lives outside models/, so it survives restarts and retraining. The
models never read it: a saved incident is turned into the same request as any
other and scored by the same code.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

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
    return {"number": number, "ticket": ticket, "helpers": [], "resolved_at": None,
            "advised_at": iso(at) if advised else None,
            "log": [{"at": iso(at), "event": "added", "agent": ticket.get("assigned_to")}]}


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


def join(doc: dict, agent: str, at: datetime) -> None:
    doc["helpers"].append(agent)
    doc["ticket"]["sys_mod_count"] = doc["ticket"].get("sys_mod_count", 0) + 1
    doc["log"].append({"at": iso(at), "event": "joined", "agent": agent})


def set_state(doc: dict, state: str, at: datetime) -> None:
    t = doc["ticket"]
    if doc["resolved_at"]:
        t["reopen_count"] = t.get("reopen_count", 0) + 1
    doc["resolved_at"] = iso(at) if state == "Resolved" else None
    doc["advised_at"] = None
    t.update(incident_state=state, sys_mod_count=t.get("sys_mod_count", 0) + 1)
    doc["log"].append({"at": iso(at), "event": "state", "state": state})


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
