"""Monthly retraining: closed incidents become training data, the better models go to work."""
import json
import sqlite3
from datetime import datetime, timedelta

import pandas as pd
import pytest

pytest.importorskip("mlflow", reason="pip install -r requirements-mlops.txt")

from make_synthetic_log import make_log  # noqa: E402
from simulate_retraining import as_saved_incidents, fill_store  # noqa: E402

from sla import config, incidents, retrain  # noqa: E402
from sla.data import clean_log as clean  # noqa: E402
from sla.features import SNAPSHOT_COLUMNS, stage_snapshots  # noqa: E402


@pytest.fixture(scope="module")
def new_log():
    """Incidents of a later year, under numbers the main log does not have."""
    raw = make_log(n_incidents=600, seed=2)
    raw["number"] = "INC9" + raw["number"].str[4:]
    for col in ("opened_at", "sys_updated_at", "resolved_at", "closed_at"):
        raw[col] = raw[col].str.replace("/2017 ", "/2018 ").str.replace("/2016 ", "/2017 ")
    return clean(raw.replace("?", pd.NA))


def test_saved_incident_gives_the_same_training_row(new_log):
    events = incidents.to_events(as_saved_incidents(new_log), datetime(2030, 1, 1))
    assert events["number"].nunique() == new_log["number"].nunique()
    for stage in config.STAGES:
        a, b = (stage_snapshots(x, stage).sort_values("number").reset_index(drop=True) for x in (new_log, events))
        pd.testing.assert_frame_equal(a, b[SNAPSHOT_COLUMNS], check_dtype=False)


def test_only_finished_incidents_with_an_outcome_are_used():
    at = datetime(2026, 1, 10, 11)
    ticket = {"opened_at": "2026-01-10T10:55:00", "category": "Category 1", "priority": "3 - Moderate", "assigned_to": "Agent 1"}

    def doc(state=None, made_sla=None):
        d = incidents.new_incident("INC1", ticket, at)
        incidents.assign(d, "Agent 2", "Team 1", at + timedelta(hours=1))
        if state:
            incidents.set_state(d, state, at + timedelta(hours=2), made_sla)
        return d

    late = datetime(2026, 3, 1)
    events = incidents.to_events([doc("Resolved", False)], late)
    assert events["assigned_to"].tolist() == ["Agent 1", "Agent 2", "Agent 2"] and not events["made_sla"].any()
    assert events["reassignment_count"].tolist() == [0, 1, 1]
    reopened = doc("Resolved", True)
    incidents.set_state(reopened, "Active", at + timedelta(hours=3))
    before_the_update = {**doc("Resolved", True), "history": []}
    assert incidents.to_events([doc(), doc("Active"), reopened, before_the_update], late).empty
    assert incidents.to_events([doc("Resolved", True)], datetime(2026, 1, 1)).empty  # too recent


def test_better_means_ranking_and_time():
    base = {"roc_auc": 0.85, "pinball_mean": 0.30}
    assert retrain.is_better({"roc_auc": 0.86, "pinball_mean": 0.30}, base)
    assert not retrain.is_better(base, base)
    assert not retrain.is_better({"roc_auc": 0.851, "pinball_mean": 0.30}, base)  # as much as two trainings on the same data differ
    assert not retrain.is_better({"roc_auc": 0.86, "pinball_mean": 0.33}, base)


def test_retraining(pipeline_done, new_log, monkeypatch):
    monkeypatch.setattr(config, "SERVICE_URL", "http://localhost:1")  # no service is running
    trained_at = lambda: json.loads((config.MODELS_DIR / "model_info.json").read_text())["trained_at"]  # noqa: E731
    before, now = trained_at(), datetime(2019, 1, 1)
    assert retrain.retrain(now=now) == "skipped"
    docs = as_saved_incidents(new_log)
    fill_store(docs)
    try:
        # "any new model wins" makes the test independent of random metrics
        monkeypatch.setattr(retrain, "is_better", lambda new, current: True)
        assert retrain.retrain(now=now) == "replaced"
        client = retrain.connect()
        assert str(client.get_model_version_by_alias(retrain.NAME, retrain.WORKING).version) == "2" and trained_at() != before
        monkeypatch.setattr(retrain, "is_better", lambda new, current: False)
        assert retrain.retrain(force=True, now=now) == "kept"  # stored as version 3, but not in use
        assert str(client.get_model_version_by_alias(retrain.NAME, retrain.WORKING).version) == "2"
        run = client.search_runs([client.get_experiment_by_name(retrain.NAME).experiment_id], "tags.outcome = 'replaced'")[0]
        assert {"new_roc_auc", "current_roc_auc", "new_pinball_mean"} <= set(run.data.metrics)
    finally:
        with sqlite3.connect(config.INCIDENTS_DB) as con:
            con.executemany("DELETE FROM incidents WHERE number = ?", [(d["number"],) for d in docs])
        con.close()
        retrain.put_to_work(retrain.connect(), "1")  # going back is one command
    assert trained_at() == before


def test_service_reads_new_models_without_a_restart(pipeline_done):
    from fastapi.testclient import TestClient

    from sla.api.main import app

    with TestClient(app) as client:
        info_file = config.MODELS_DIR / "model_info.json"
        old = info_file.read_text()
        try:
            info_file.write_text(json.dumps({**json.loads(old), "trained_at": "2030-01-01T00:00:00"}))
            assert client.get("/model-info").json()["trained_at"] != "2030-01-01T00:00:00"
            assert client.post("/reload").json()["trained_at"] == "2030-01-01T00:00:00"
            assert client.get("/health").json()["status"] == "ok"
        finally:
            info_file.write_text(old)
