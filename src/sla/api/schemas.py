"""Request and response models of the API (Pydantic)."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Annotated, Literal

import pandas as pd
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from ..features import SNAPSHOT_COLUMNS

# The values of the log. Anything else ("4 - Critical") would be read as a wrong level.
Priority = Literal["1 - Critical", "2 - High", "3 - Moderate", "4 - Low"]
Level = Literal["1 - High", "2 - Medium", "3 - Low"]


def _local(at: datetime) -> datetime:
    """A time with an offset ("...Z", "...+05:00") becomes local: the log and the shifts have no time zone."""
    return at.astimezone().replace(tzinfo=None) if at.tzinfo else at


LocalTime = Annotated[datetime, AfterValidator(_local)]


class TicketIn(BaseModel):
    """A ticket at the moment of the request (stage 1: being assigned, stage 2: in progress)."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "number": "INC0030924", "stage": 2,
        "opened_at": "2016-05-18T15:49:00", "assigned_at": "2016-05-18T15:54:00", "event_at": "2016-05-19T22:37:00",
        "category": "Category 57", "subcategory": "Subcategory 170", "u_symptom": "Symptom 566",
        "location": "Location 54", "contact_type": "Phone", "caller_id": "Caller 4688", "opened_by": "Opened by  17",
        "priority": "3 - Moderate", "impact": "2 - Medium", "urgency": "2 - Medium",
        "assignment_group": "Team 1", "assigned_to": "Agent 17",
        "incident_state": "New", "reassignment_count": 2, "reopen_count": 0, "sys_mod_count": 2,
    }})

    number: str = Field("INC-NEW", description="incident id, echoed back")
    stage: Literal[1, 2] = Field(1, description="1 = at assignment, 2 = in progress")
    opened_at: LocalTime
    assigned_at: LocalTime | None = Field(None, description="first assignment; stage 1 defaults to event_at")
    event_at: LocalTime | None = Field(None, description="moment of the request; defaults to now")

    category: str | None = None
    subcategory: str | None = None
    u_symptom: str | None = None
    location: str | None = None
    contact_type: str | None = "Phone"
    caller_id: str | None = None
    opened_by: str | None = None
    assignment_group: str | None = None
    assigned_to: str | None = None
    priority: Priority = "3 - Moderate"
    impact: Level = "2 - Medium"
    urgency: Level = "2 - Medium"

    incident_state: str | None = Field(None, description="stage 2 only")
    reassignment_count: int = Field(0, ge=0)
    reopen_count: int = Field(0, ge=0)
    sys_mod_count: int = Field(0, ge=0)

    @model_validator(mode="after")
    def _times(self):
        if self.event_at is None:  # now, but not before the ticket itself: a container may run in another time zone
            self.event_at = max(t for t in (datetime.now(), self.opened_at, self.assigned_at) if t is not None)
        if self.stage == 1 and self.assigned_at is None:
            self.assigned_at = self.event_at
        if self.event_at < self.opened_at:
            raise ValueError("event_at must not be earlier than opened_at")
        if self.assigned_at is not None and self.assigned_at < self.opened_at:
            raise ValueError("assigned_at must not be earlier than opened_at")
        if self.assigned_at is not None and self.assigned_at > self.event_at:
            raise ValueError("assigned_at must not be later than event_at")
        return self

    def to_snapshot(self) -> pd.DataFrame:
        row = self.model_dump()
        row["incident_state"] = row["incident_state"] or ("Active" if self.stage == 2 else "New")
        return pd.DataFrame([{c: row.get(c) for c in SNAPSHOT_COLUMNS}])


class Factor(BaseModel):
    feature: str
    name: str
    value: str
    direction: str
    shap: float


class Interval(BaseModel):
    q10: float
    q50: float
    q90: float


class PredictionOut(BaseModel):
    number: str
    stage: int
    breach_probability: float = Field(..., ge=0, le=1)
    risk_tier: Literal["low", "medium", "high"]
    resolution_hours: Interval
    top_factors: list[Factor]
    model: str


class Action(BaseModel):
    action: str
    reason: str
    agent_id: str | None = None
    team_id: str | None = None
    skill_level: int | None = None
    status: str | None = None
    active_tickets: int | None = None
    risk_after: float | None = None
    gain: float | None = None


class RecommendationOut(PredictionOut):
    candidates_found: int
    actions: list[Action]


class AgentOut(BaseModel):
    agent_id: str
    team_id: str
    teams: list[str] = Field(..., description="every team the agent works in, the main one first")
    shift: str
    work_days: str
    status: str
    active_tickets: int
    capacity: int
    skill_level: int | None = None


class LoadIn(BaseModel):
    event: Literal["assigned", "released"]


class LoadOut(BaseModel):
    agent_id: str
    active_tickets: int
    capacity: int
    status: str


class Outcome(BaseModel):
    """What the log says about the ticket afterwards. Never an input of the models."""

    breach: bool
    hours: float | None = None


class QueueItem(BaseModel):
    ticket: dict
    breach_probability: float = Field(..., ge=0, le=1)
    risk_tier: Literal["low", "medium", "high"]
    resolution_hours: Interval
    actual: Outcome


class QueueOut(BaseModel):
    day: str
    tickets: list[QueueItem]


class IncidentIn(TicketIn):
    advised: bool = Field(False, description="the agent is the one the service suggested")

    @model_validator(mode="after")
    def _not_in_future(self):
        # the page sends the user's local time, a container runs in UTC: allow for the time zones
        if self.event_at > datetime.now() + timedelta(hours=14):
            raise ValueError("event_at must not be in the future")
        return self


class AssignIn(BaseModel):
    agent_id: str
    role: Literal["main", "support"] = "main"
    advised: bool = False
    at: LocalTime


class StateIn(BaseModel):
    state: Literal["New", "Active", "Awaiting User Info", "Awaiting Vendor", "Awaiting Problem",
                   "Awaiting Evidence", "Resolved"]
    at: LocalTime
    made_sla: bool | None = Field(None, description="was the deadline met; required for Resolved, the models learn from it")

    @model_validator(mode="after")
    def _outcome(self):
        if (self.state == "Resolved") != (self.made_sla is not None):
            raise ValueError("made_sla is required for Resolved and only for it")
        return self


class SavedIncident(BaseModel):
    """An incident entered on the page. ``ticket`` is a ready body for /recommend."""

    ticket: dict
    breach_probability: float | None = None  # None once resolved
    risk_tier: Literal["low", "medium", "high"] | None = None
    resolution_hours: Interval | None = None
    helpers: list[str]
    settled: bool  # the advice was followed less than an hour ago: no new transfer is suggested
    resolved_at: datetime | None
    made_sla: bool | None
    log: list[dict]


class IncidentsOut(BaseModel):
    open: list[SavedIncident]
    resolved: list[SavedIncident]


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    started_at: datetime
    models_loaded: dict[str, str]
    workforce_db: bool


def payload_from_snapshot(row: pd.Series) -> dict:
    """JSON body for /predict or /recommend built from a row of a stage table.

    Used by the tests, the demo notebook and the replay examples.
    """
    body = {}
    for col in SNAPSHOT_COLUMNS:
        v = row.get(col)
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            continue
        if isinstance(v, pd.Timestamp):
            v = v.isoformat()
        elif hasattr(v, "item"):
            v = v.item()
        body[col] = v
    for col in ("reassignment_count", "reopen_count", "sys_mod_count", "stage"):
        if col in body:
            body[col] = int(body[col])
    return body
