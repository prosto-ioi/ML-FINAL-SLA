"""The whole offline pipeline and every API endpoint, on the synthetic log."""
import json
from datetime import datetime, timedelta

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
    # a ticketing system may send an offset, or have a clock that runs ahead of the container
    ahead = (datetime.now() + timedelta(hours=5)).isoformat(timespec="seconds")
    for times in ({"opened_at": "2016-05-18T15:49:00Z"}, {"opened_at": ahead},
                  {"opened_at": "2016-05-18T15:49:00Z", "event_at": "2016-05-19T15:54:00"}):
        r = client.post("/recommend", json={"category": body["category"], "assigned_to": body["assigned_to"], **times})
        assert r.status_code == 200, r.text


def test_bad_input_is_rejected(client, ticket):
    for wrong in ({"priority": "urgent"}, {"priority": "4 - Critical"}, {"impact": "4 - Low"}):  # only the levels of the log
        assert client.post("/predict", json={**ticket, **wrong}).status_code == 422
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


def test_queue(client):
    """The queue is sorted by risk, and every row repeats what /recommend says about the ticket."""
    q = client.get("/queue").json()
    risks = [t["breach_probability"] for t in q["tickets"]]
    assert 0 < len(risks) <= config.QUEUE_SIZE and risks == sorted(risks, reverse=True)
    for item in (q["tickets"][0], q["tickets"][-1]):
        # the outcome is next to the ticket, never in it
        assert not {"breach", "resolution_hours", "made_sla"} & set(item["ticket"])
        answer = client.post("/recommend", json=item["ticket"]).json()
        assert answer["breach_probability"] == pytest.approx(item["breach_probability"], abs=1e-3)
        assert answer["risk_tier"] == item["risk_tier"]


def test_load_changes_do_not_reach_the_built_database(client):
    built = config.WORKFORCE_DB.read_bytes()
    aid = client.get("/agents").json()[0]["agent_id"]
    client.post(f"/agents/{aid}/load", json={"event": "assigned"})
    assert config.WORKFORCE_DB.read_bytes() == built
    client.post(f"/agents/{aid}/load", json={"event": "released"})


def test_form_lists(client):
    """The form offers only values the models have seen, the most frequent first."""
    lists = client.get("/form-lists").json()
    t = pd.read_parquet(config.PROCESSED_DIR / "stage1.parquet")
    known = t[t["split"] != "test"]
    assert {v for v, _ in lists["category"]} == set(known["category"].dropna())
    counts = [n for _, n in lists["category"]]
    assert counts == sorted(counts, reverse=True) and counts[0] == known["category"].value_counts().iloc[0]
    top = lists["category"][0][0]
    in_top = known.loc[known["category"] == top, "subcategory"].dropna()
    assert {v for v, _ in lists["by_category"][top]["subcategory"]} == set(in_top)
    sub = lists["by_category"][top]["subcategory"][0][0]
    in_sub = known.loc[(known["category"] == top) & (known["subcategory"] == sub), "u_symptom"].dropna()
    assert {v for v, _ in lists["by_category"][top]["symptoms_of"][sub]} == set(in_sub)
    caller = lists["caller_id"][0][0]
    assert {v for v, _ in lists["places"][caller]} == set(known.loc[known["caller_id"] == caller, "location"].dropna())


def _loads(client):
    return {a["agent_id"]: a["active_tickets"] for a in client.get("/agents").json()}


def _free(client, at, *skip):
    return next(a["agent_id"] for a in client.get("/agents", params={"at": at}).json()
                if a["status"] == "on shift" and a["agent_id"] not in skip)


def test_saved_incident(client):
    """Add -> transfer -> second agent -> resolve -> reopen; the load follows, a restart loses nothing."""
    at, later = "2026-12-23T11:00:00", "2026-12-23T15:00:00"
    base = _loads(client)
    first = _free(client, at)
    body = {"stage": 1, "opened_at": "2026-12-23T10:55:00", "event_at": at, "category": "Category 1",
            "assigned_to": first}
    r = client.post("/incidents", json=body)
    assert r.status_code == 201, r.text
    assert r.json()["ticket"]["assignment_group"]  # no team given: the main team of the agent
    number = r.json()["ticket"]["number"]
    assert _loads(client)[first] == base[first] + 1
    assert client.post("/incidents", json={**body, "number": number}).status_code == 409

    # the forecast made at the assignment holds for an hour, then the stage 2 model takes over
    def risk(when):
        item = client.get("/incidents", params={"at": when}).json()["open"][0]
        answer = client.post("/recommend", json=item["ticket"])
        assert answer.status_code == 200, answer.text
        assert answer.json()["breach_probability"] == pytest.approx(item["breach_probability"], abs=1e-3)
        return item
    assert risk("2026-12-23T11:30:00")["ticket"]["stage"] == 1
    assert risk("2026-12-23T12:30:00")["ticket"]["stage"] == 2

    second = _free(client, later, first)
    moved = client.post(f"/incidents/{number}/assign", json={"agent_id": second, "advised": True, "at": later}).json()
    assert moved["settled"] and not risk("2026-12-23T16:30:00")["settled"]  # followed advice holds for an hour
    assert moved["ticket"]["assigned_to"] == second and moved["ticket"]["reassignment_count"] == 1
    helper = _free(client, later, first, second)
    client.post(f"/incidents/{number}/assign", json={"agent_id": helper, "role": "support", "at": later})
    assert client.post(f"/incidents/{number}/assign", json={"agent_id": second, "at": later}).status_code == 409
    busy = {**base, second: base[second] + 1, helper: base[helper] + 1}
    assert _loads(client) == busy

    from sla.api.main import load_state

    load_state()  # a restart: the incident is still here and still in the load
    saved = client.get("/incidents", params={"at": later}).json()["open"]
    assert [i["ticket"]["number"] for i in saved] == [number] and _loads(client) == busy

    state = lambda s, ok=None: client.post(f"/incidents/{number}/state",  # noqa: E731
                                           json={"state": s, "at": later, "made_sla": ok})
    assert state("Resolved").status_code == 422  # the outcome is what the models learn from
    done = state("Resolved", False).json()
    assert done["resolved_at"] and done["made_sla"] is False and _loads(client) == base
    assert client.post(f"/incidents/{number}/assign", json={"agent_id": first, "at": later}).status_code == 409
    assert state("Active").json()["ticket"]["reopen_count"] == 1 and _loads(client) == busy
    state("Resolved", True)
    lists = client.get("/incidents", params={"at": later}).json()
    assert not lists["open"] and [i["ticket"]["number"] for i in lists["resolved"]] == [number]


def test_only_free_agents_get_incidents(client):
    at = "2026-12-23T11:00:00"
    away = next(a["agent_id"] for a in client.get("/agents", params={"at": at}).json() if a["status"] != "on shift")
    body = {"stage": 1, "opened_at": at, "event_at": at, "category": "Category 1"}
    before = client.get("/incidents", params={"at": at}).json()
    assert client.post("/incidents", json={**body, "assigned_to": away}).status_code == 409
    assert client.post("/incidents", json={**body, "assigned_to": "Agent 999"}).status_code == 404
    assert client.get("/incidents", params={"at": at}).json() == before
    assert client.post("/incidents/INC-NONE/state", json={"state": "Active", "at": at}).status_code == 404


def test_team_and_time_of_a_saved_incident(client):
    """An incident goes to one of the agent's own teams and cannot be assigned in the future."""
    at = "2026-12-23T11:00:00"
    agent = next(a for a in client.get("/agents", params={"at": at}).json() if a["status"] == "on shift")
    assert agent["teams"][0] == agent["team_id"]
    body = {"stage": 1, "opened_at": at, "event_at": at, "category": "Category 1", "assigned_to": agent["agent_id"]}
    saved = client.post("/incidents", json={**body, "assignment_group": "Team of others"}).json()["ticket"]
    assert saved["assignment_group"] == agent["team_id"]
    client.post(f"/incidents/{saved['number']}/state", json={"state": "Resolved", "at": at, "made_sla": True})
    future = client.post("/incidents", json={**body, "event_at": "2099-01-01T10:00:00"})
    assert future.status_code == 422 and "future" in future.text


def test_results(client):
    from sla import pipeline

    pipeline.replay()
    r = client.get("/results").json()
    for stage in map(str, config.STAGES):
        s = r["stages"][stage]
        assert s["chosen"] in s["classifiers"]
        assert sum(t["share"] for t in s["tiers"]) == pytest.approx(1)


def test_page_files_are_served(client):
    """Every script, style and picture the page asks for exists, including the modules imported by modules."""
    import re

    todo = re.findall(r'(?:src|href)="(/static/[^"]+)"', client.get("/").text)
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        r = client.get(f)
        assert r.status_code == 200, f
        if f.endswith(".js"):
            todo += [f"/static/js/{name}" for name in re.findall(r'from "\./([^"]+)"', r.text)]
    from sla.api.main import STATIC

    shipped = {f"/static/{p.relative_to(STATIC).as_posix()}" for p in STATIC.rglob("*") if p.is_file()}
    assert seen == shipped - {"/static/index.html"}  # and nothing lies there unused
