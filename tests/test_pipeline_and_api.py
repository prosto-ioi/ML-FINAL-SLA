"""The whole offline pipeline and every API endpoint, on the synthetic log."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sla import config


def test_artifacts_exist(pipeline_done):
    for stage in config.STAGES:
        d = config.MODELS_DIR / f"stage{stage}"
        assert (d / "breach_model.joblib").exists()
        assert (d / "quantile_model.joblib").exists()
    assert config.WORKFORCE_DB.exists()
    info = json.loads((config.MODELS_DIR / "model_info.json").read_text())
    assert set(info["stages"]) == {"1", "2"}


def test_metrics_are_sane(pipeline_done):
    for stage in config.STAGES:
        m = json.loads((config.METRICS_DIR / f"stage{stage}_metrics.json").read_text())
        chosen = m["chosen_classifier"]
        assert chosen in ("LightGBM", "CatBoost")
        assert 0.5 <= m["classifiers"][chosen]["test"]["roc_auc"] <= 1
        q = m["regressors"]["LightGBM quantile"]["test"]
        assert 0 <= q["coverage_q10_q90"] <= 1


def test_replay(pipeline_done):
    from sla import pipeline

    out = pipeline.replay()
    for stage in config.STAGES:
        s = out[stage]
        assert s["tickets_replayed"] >= 0
        if s["tickets_replayed"]:
            assert 0 <= s["share_with_free_candidate"] <= 1


@pytest.fixture(scope="module")
def client(pipeline_done):
    from sla.api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def ticket(pipeline_done):
    from sla.api.schemas import payload_from_snapshot

    t = pd.read_parquet(config.PROCESSED_DIR / "stage2.parquet")
    return payload_from_snapshot(t[t["split"] == "test"].iloc[0])


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["workforce_db"]
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]


def test_predict(client, ticket):
    r = client.post("/predict", json=ticket)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["breach_probability"] <= 1
    q = body["resolution_hours"]
    assert q["q10"] <= q["q50"] <= q["q90"]
    assert len(body["top_factors"]) == 3


def test_recommend(client, ticket):
    r = client.post("/recommend", json=ticket)
    assert r.status_code == 200
    assert len(r.json()["actions"]) >= 1


def test_stage1_request(client, ticket):
    body = {k: v for k, v in ticket.items() if k not in ("incident_state", "reassignment_count", "sys_mod_count")}
    body["stage"] = 1
    assert client.post("/predict", json=body).status_code == 200


def test_bad_input_is_rejected(client, ticket):
    assert client.post("/predict", json={**ticket, "priority": "urgent"}).status_code == 422
    assert client.post("/predict", json={**ticket, "event_at": "2000-01-01T00:00:00"}).status_code == 422
    assert client.post("/predict", json={"stage": 1}).status_code == 422
    late = {**ticket, "stage": 2, "assigned_at": "2030-01-01T00:00:00"}
    assert client.post("/predict", json=late).status_code == 422


def test_unknown_values_do_not_break_the_service(client, ticket):
    """A category, agent or team never seen in training must not crash the service."""
    new = {**ticket, "category": "Category 9999", "priority": "1 - Critical",
           "assigned_to": "Agent 999", "assignment_group": "Team 999"}
    for body in (new, {k: v for k, v in new.items() if k != "category"}):
        r = client.post("/recommend", json=body)
        assert r.status_code == 200, r.text
        r = r.json()
        assert r["candidates_found"] == 0
        # nobody has a skill level in an unknown category -> escalate
        assert any(a["action"] == "escalate" for a in r["actions"])


def test_agents_and_load(client):
    agents = client.get("/agents").json()
    assert len(agents) > 0
    aid = agents[0]["agent_id"]
    before = agents[0]["active_tickets"]
    r = client.post(f"/agents/{aid}/load", json={"event": "assigned"}).json()
    assert r["active_tickets"] == before + 1
    client.post(f"/agents/{aid}/load", json={"event": "released"})
    assert client.post("/agents/nobody/load", json={"event": "assigned"}).status_code == 404


def test_model_info(client):
    assert client.get("/model-info").status_code == 200
