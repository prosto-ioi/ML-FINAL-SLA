"""FastAPI service.

Start-up (once): load the classifier and quantile models of both stages, the
encoders inside them and the workforce database. Every request: validate ->
build features (same code as training) -> predict -> decide -> one JSON answer.
Nothing about the ticket is stored, except the load of the agent it is
assigned to (POST /agents/{id}/load).

Run:  uvicorn sla.api.main:app --host 0.0.0.0 --port 8000
Page: http://localhost:8000      API docs: http://localhost:8000/docs
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from .. import __version__, config
from ..decision import Recommender
from ..workforce import Workforce, status_label, on_shift
from .schemas import AgentOut, HealthOut, LoadIn, LoadOut, PredictionOut, RecommendationOut, TicketIn

STATE: dict = {}


def load_state() -> None:
    """Load models and the workforce database. Missing parts leave the service degraded."""
    STATE.clear()
    breach, quant, names = {}, {}, {}
    for stage in config.STAGES:
        d = config.MODELS_DIR / f"stage{stage}"
        try:
            breach[stage] = joblib.load(d / "breach_model.joblib")
            quant[stage] = joblib.load(d / "quantile_model.joblib")
            names[str(stage)] = breach[stage].name
        except FileNotFoundError:
            names[str(stage)] = "missing"
    wf = Workforce(config.WORKFORCE_DB) if config.WORKFORCE_DB.exists() else None
    info_path = config.MODELS_DIR / "model_info.json"
    STATE.update(
        breach=breach, quantile=quant, names=names, workforce=wf,
        info=json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {},
        recommender=Recommender(breach, quant, wf) if len(breach) == len(config.STAGES) else None,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_state()
    yield
    STATE.clear()


app = FastAPI(
    title="SLA-breach prediction service",
    description="Breach probability, resolution-time interval, risk factors and preventive actions "
                "for IT service desk incidents.",
    version=__version__,
    lifespan=lifespan,
)


def _recommender() -> Recommender:
    rec = STATE.get("recommender")
    if rec is None:
        raise HTTPException(503, "models are not loaded - run `python -m sla.pipeline all` first")
    return rec


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    """Web page for the dispatcher: one static file that calls the endpoints below."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    ok = STATE.get("recommender") is not None and STATE.get("workforce") is not None
    return HealthOut(status="ok" if ok else "degraded", version=__version__,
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


@app.get("/agents", response_model=list[AgentOut])
def agents(team: str | None = Query(None, description="e.g. Team 1"),
           category: str | None = Query(None, description="adds the skill level in this category"),
           at: datetime | None = Query(None, description="moment for the shift status; default now")) -> list[dict]:
    wf: Workforce | None = STATE.get("workforce")
    if wf is None:
        raise HTTPException(503, "workforce database is not loaded")
    df = wf.directory(at or datetime.now(), team=team, category=category)
    if category:
        df = df.sort_values(["skill_level", "free_capacity"], ascending=False, na_position="last")
    return [
        {"agent_id": r.agent_id, "team_id": r.team_id,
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
