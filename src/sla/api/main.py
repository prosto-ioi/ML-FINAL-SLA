"""FastAPI service.

Start-up (once): load the classifier and quantile models of both stages, the
encoders inside them and the workforce database. Every request: validate ->
build features (same code as training) -> predict -> decide -> one JSON answer.
A ticket sent to /predict or /recommend is not stored. Two things are kept:
* the load of the agents, in a copy of the workforce database made at start-up,
  so every start begins from the file in models/;
* the incidents added on the web page (incidents.py). They survive a restart,
  and the open ones are added to the load of their agents again.

Run:  uvicorn sla.api.main:app --host 0.0.0.0 --port 8000
Page: http://localhost:8000      API docs: http://localhost:8000/docs
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__, config, incidents
from ..decision import Recommender, candidate_team
from ..evaluate import risk_tier
from ..features import build_features
from ..workforce import Workforce, status_label, on_shift
from .schemas import (AgentOut, AssignIn, HealthOut, IncidentIn, IncidentsOut, LoadIn, LoadOut, LocalTime, PredictionOut,
                      QueueOut, RecommendationOut, SavedIncident, StateIn, TicketIn)

STATIC = Path(__file__).parent / "static"
STATE: dict = {}
CHANGES = threading.Lock()  # one change of a saved incident at a time


def _working_copy(db: Path, folder: str) -> Path:
    """The load changes while the service runs; the database built by the pipeline must not."""
    return Path(shutil.copy(db, folder))


def score(items: list[dict], breach: dict, quant: dict) -> list[dict]:
    """Risk and time interval of every item["ticket"], the riskiest first: one model call per stage."""
    items = [dict(i) for i in items]
    for stage in {TicketIn(**i["ticket"]).stage for i in items}:
        part = [i for i in items if TicketIn(**i["ticket"]).stage == stage]
        X = build_features(pd.concat([TicketIn(**i["ticket"]).to_snapshot() for i in part], ignore_index=True), stage)
        p, q = breach[stage].predict_proba(X), quant[stage].predict_hours(X)
        for item, prob, tier, hours in zip(part, p, risk_tier(p), q.to_dict("records")):
            item.update(breach_probability=round(float(prob), 4), risk_tier=str(tier),
                        resolution_hours={k: round(float(hours[k]), 1) for k in ("q10", "q50", "q90")})
    return sorted(items, key=lambda i: -i["breach_probability"])


def clear_state() -> None:
    if "workforce_dir" in STATE:
        STATE["workforce_dir"].cleanup()
    STATE.clear()


def load_state() -> None:
    """Load models and the workforce database. Missing parts leave the service degraded.

    The new state replaces the old one at the very end, so requests are answered during a reload.
    """
    previous, folder = STATE.get("workforce_dir"), tempfile.TemporaryDirectory(prefix="sla_workforce_")
    breach, quant, names = {}, {}, {}
    for stage in config.STAGES:
        d = config.MODELS_DIR / f"stage{stage}"
        try:
            breach[stage] = joblib.load(d / "breach_model.joblib")
            quant[stage] = joblib.load(d / "quantile_model.joblib")
            names[str(stage)] = breach[stage].name
        except FileNotFoundError:
            names[str(stage)] = "missing"
    wf = Workforce(_working_copy(config.WORKFORCE_DB, folder.name)) if config.WORKFORCE_DB.exists() else None
    ready = len(breach) == len(config.STAGES)
    queue = json.loads(config.QUEUE_FILE.read_text(encoding="utf-8")) if config.QUEUE_FILE.exists() else None
    info_path = config.MODELS_DIR / "model_info.json"
    store = incidents.IncidentStore()
    if wf is not None:  # the open incidents of the page are part of the load
        known = set(wf.agents["agent_id"])
        for agent in (a for doc in store.all() for a in incidents.agents_of(doc) if a in known):
            wf.change_load(agent, +1)
    STATE.update(
        workforce_dir=folder, breach=breach, quantile=quant, names=names, workforce=wf, started_at=datetime.now(),
        queue={"day": queue["day"], "tickets": score(queue["tickets"], breach, quant)} if ready and queue else None,
        incidents=store,
        lists=json.loads(config.FORM_LISTS_FILE.read_text(encoding="utf-8")) if config.FORM_LISTS_FILE.exists() else None,
        info=json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {},
        recommender=Recommender(breach, quant, wf) if ready else None,
    )
    if previous:
        previous.cleanup()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_state()
    yield
    clear_state()


app = FastAPI(
    title="SLA-breach prediction service",
    description="Breach probability, resolution-time interval, risk factors and preventive actions "
                "for IT service desk incidents.",
    version=__version__,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _recommender() -> Recommender:
    rec = STATE.get("recommender")
    if rec is None:
        raise HTTPException(503, "models are not loaded - run `python -m sla.pipeline all` first")
    return rec


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    """Web interface: static files that call the endpoints below."""
    return FileResponse(STATIC / "index.html")


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    ok = STATE.get("recommender") is not None and STATE.get("workforce") is not None
    return HealthOut(status="ok" if ok else "degraded", version=__version__, started_at=STATE["started_at"],
                     models_loaded=STATE.get("names", {}), workforce_db=STATE.get("workforce") is not None)


@app.post("/predict", response_model=PredictionOut)
def predict(ticket: TicketIn) -> dict:
    rec = _recommender()
    out = rec.predict(ticket.to_snapshot(), ticket.stage)
    return {"number": ticket.number, "model": STATE["names"][str(ticket.stage)], **out}


@app.post("/recommend", response_model=RecommendationOut)
def recommend(ticket: TicketIn) -> dict:
    rec = _recommender()
    if STATE.get("workforce") is None:
        raise HTTPException(503, "workforce database is not loaded")
    out = rec.recommend(ticket.to_snapshot(), ticket.stage, now=ticket.event_at)
    return {"number": ticket.number, "model": STATE["names"][str(ticket.stage)], **out}


@app.get("/queue", response_model=QueueOut, include_in_schema=False)
def queue() -> dict:
    """For the web page only. Demo queue: real test incidents of one day, the riskiest first."""
    if not STATE.get("queue"):
        raise HTTPException(503, "queue sample not found - run `python -m sla.pipeline queue`")
    return STATE["queue"]


# ---------------------------------------------------------------------------
# Incidents entered on the web page. For the page only, like /queue and /results.
# Times come from the browser: the container may run in another time zone.
# ---------------------------------------------------------------------------
def _free_agent(agent_id: str, at: datetime) -> pd.DataFrame:
    """The agent's row of the workforce table, if an incident can be given to them at ``at``."""
    staff = STATE["workforce"].snapshot(at)
    row = staff[staff["agent_id"] == agent_id]
    if row.empty:
        raise HTTPException(404, f"unknown agent {agent_id}")
    if row["status"].iloc[0] != "on shift":
        raise HTTPException(409, f"agent is not free: {agent_id} is {row['status'].iloc[0]}")
    return row


def _saved(number: str) -> dict:
    try:
        return STATE["incidents"].get(number)
    except KeyError:
        raise HTTPException(404, f"unknown incident {number}")


def _sync_load(before: list[str], after: list[str]) -> None:
    known = set(STATE["workforce"].agents["agent_id"])
    for agent in known & (set(after) - set(before)):
        STATE["workforce"].change_load(agent, +1)
    for agent in known & (set(before) - set(after)):
        STATE["workforce"].change_load(agent, -1)


def _describe(doc: dict, at: datetime) -> dict:
    return {"ticket": incidents.request_of(doc, at), "settled": incidents.is_settled(doc, at),
            **{k: doc.get(k) for k in ("helpers", "resolved_at", "made_sla", "log")}}


def _ready() -> None:
    _recommender()
    if STATE.get("workforce") is None:
        raise HTTPException(503, "workforce database is not loaded")


@app.get("/incidents", response_model=IncidentsOut, include_in_schema=False)
def saved_incidents(at: LocalTime) -> dict:
    """Open incidents with their risk at ``at``, the riskiest first, and the resolved ones."""
    _ready()
    docs = STATE["incidents"].all()
    done = sorted((d for d in docs if d["resolved_at"]), key=lambda d: d["resolved_at"], reverse=True)
    return {"open": score([_describe(d, at) for d in docs if not d["resolved_at"]], STATE["breach"], STATE["quantile"]),
            "resolved": [_describe(d, at) for d in done]}


@app.post("/incidents", response_model=SavedIncident, status_code=201, include_in_schema=False)
def add_incident(ticket: IncidentIn) -> dict:
    _ready()
    with CHANGES:
        body = ticket.model_dump(mode="json", exclude={"advised"})
        if ticket.assigned_to:
            row = _free_agent(ticket.assigned_to, ticket.event_at)
            body["assignment_group"] = str(candidate_team(row, ticket.assignment_group)[0])  # one of the agent's teams
        number = ticket.number if "number" in ticket.model_fields_set else STATE["incidents"].next_number()
        doc = incidents.new_incident(number, body, ticket.event_at, ticket.advised)
        try:
            STATE["incidents"].add(doc)
        except sqlite3.IntegrityError:
            raise HTTPException(409, f"number is taken: {number}")
        _sync_load([], incidents.agents_of(doc))
    return _describe(doc, ticket.event_at)


@app.post("/incidents/{number}/assign", response_model=SavedIncident, include_in_schema=False)
def assign_incident(number: str, body: AssignIn) -> dict:
    """Give the incident to an agent (role main) or add one more agent to it (role support)."""
    _ready()
    with CHANGES:
        doc = _saved(number)
        at, before = incidents.moment(doc, body.at), incidents.agents_of(doc)
        if doc["resolved_at"]:
            raise HTTPException(409, "incident is resolved")
        if body.agent_id == doc["ticket"].get("assigned_to") or (body.role == "support" and body.agent_id in before):
            raise HTTPException(409, f"agent already works on it: {body.agent_id}")
        row = _free_agent(body.agent_id, at)
        if body.role == "main":
            team = str(candidate_team(row, doc["ticket"].get("assignment_group"))[0])
            incidents.assign(doc, body.agent_id, team, at, body.advised)
        else:
            incidents.join(doc, body.agent_id, at)
        STATE["incidents"].save(doc)
        _sync_load(before, incidents.agents_of(doc))
    return _describe(doc, at)


@app.post("/incidents/{number}/state", response_model=SavedIncident, include_in_schema=False)
def change_state(number: str, body: StateIn) -> dict:
    """Resolved (with the outcome) releases the agents; any other state of a resolved incident reopens it."""
    _ready()
    with CHANGES:
        doc = _saved(number)
        at, before = incidents.moment(doc, body.at), incidents.agents_of(doc)
        if body.state != doc["ticket"]["incident_state"]:
            incidents.set_state(doc, body.state, at, body.made_sla)
            STATE["incidents"].save(doc)
            _sync_load(before, incidents.agents_of(doc))
    return _describe(doc, at)


@app.post("/reload", include_in_schema=False)
def reload() -> dict:
    """For retrain.py only. Read the files in models/ again: new models without a restart."""
    with CHANGES:
        load_state()
    return {"trained_at": STATE["info"].get("trained_at")}


@app.get("/form-lists", include_in_schema=False)
def form_lists() -> dict:
    """For the web page only. Values offered in the form, the most frequent first."""
    if not STATE.get("lists"):
        raise HTTPException(503, "form lists not found - run `python -m sla.pipeline lists`")
    return STATE["lists"]


@app.get("/agents", response_model=list[AgentOut])
def agents(team: str | None = Query(None, description="e.g. Team 1"),
           category: str | None = Query(None, description="adds the skill level in this category"),
           at: LocalTime | None = Query(None, description="moment for the shift status; default now")) -> list[dict]:
    wf: Workforce | None = STATE.get("workforce")
    if wf is None:
        raise HTTPException(503, "workforce database is not loaded")
    df = wf.directory(at or datetime.now(), team=team, category=category)
    if category:
        df = df.sort_values(["skill_level", "free_capacity"], ascending=False, na_position="last")
    return [
        {"agent_id": r.agent_id, "team_id": r.team_id,
         "teams": sorted(r.teams.split(","), key=lambda t: (t != r.team_id, len(t), t)),
         "shift": f"{int(r.shift_start):02d}:00-{(int(r.shift_start) + int(r.shift_hours)) % 24:02d}:00",
         "work_days": r.work_days, "status": r.status, "active_tickets": int(r.active_tickets),
         "capacity": int(r.capacity),
         "skill_level": None if not category or r.skill_level is None or r.skill_level != r.skill_level
         else int(r.skill_level)}
        for r in df.itertuples()
    ]


@app.post("/agents/{agent_id}/load", response_model=LoadOut)
def change_load(agent_id: str, body: LoadIn) -> dict:
    wf: Workforce | None = STATE.get("workforce")
    if wf is None:
        raise HTTPException(503, "workforce database is not loaded")
    try:
        res = wf.change_load(agent_id, +1 if body.event == "assigned" else -1)
    except KeyError:
        raise HTTPException(404, f"unknown agent {agent_id}")
    a = wf.agents.set_index("agent_id").loc[agent_id]
    st = wf.status_table().set_index("agent_id").loc[agent_id]
    now = datetime.now()
    res["status"] = status_label(on_shift(now, int(a["shift_start"]), int(a["shift_hours"]), a["work_days"]),
                                 bool(st["on_break"]), res["active_tickets"], res["capacity"])
    return res


@app.get("/model-info")
def model_info() -> dict:
    if not STATE.get("info"):
        raise HTTPException(503, "model_info.json not found - train the models first")
    return STATE["info"]


@app.get("/results", include_in_schema=False)
def results() -> dict:
    """For the web page only. Test metrics written by the pipeline (reports/metrics)."""
    names = {"stage1": "stage1_metrics.json", "stage2": "stage2_metrics.json", "replay": "replay.json",
             "skills": "skills_workforce.json", "data": "data_summary.json"}
    files = {k: config.METRICS_DIR / f for k, f in names.items()}
    missing = [f.name for f in files.values() if not f.exists()]
    if missing:
        raise HTTPException(503, f"metrics not found ({', '.join(missing)}) - run `python -m sla.pipeline all`")
    m = {k: json.loads(f.read_text(encoding="utf-8")) for k, f in files.items()}
    stages = {}
    for stage in map(str, config.STAGES):
        s = m[f"stage{stage}"]
        stages[stage] = {
            "chosen": s["chosen_classifier"],
            "classifiers": {n: {k: c["test"][k] for k in ("roc_auc", "pr_auc", "f1", "brier")}
                            for n, c in s["classifiers"].items()},
            "regressors": {n: {k: r["test"][k] for k in ("median_ae_hours", "coverage_q10_q90", "pinball_mean")}
                           for n, r in s["regressors"].items()},
            "tiers": s["tiers"], "calibration": s["calibration"], "importance": s["shap_importance"],
            "test_tickets": s["classifiers"][s["chosen_classifier"]]["test"]["n"],
            "replay": m["replay"][stage],
        }
    return {"stages": stages, "skill_levels": m["skills"]["levels_test"],
            "log": {"incidents": m["data"]["log"]["incidents"], "breach_rate": m["data"]["breach_rate"],
                    "breach_by_priority": {k: v["mean"] for k, v in m["data"]["breach_by_priority"].items()}}}
