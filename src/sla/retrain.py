"""Monthly retraining: closed incidents -> new models -> comparison -> MLflow -> service.

    python -m sla.retrain             # one run now
    python -m sla.retrain --force     # the same, even with only a few new incidents
    python -m sla.retrain --monthly   # stays up and runs once in every calendar month
    python -m sla.retrain --use 3     # put version 3 to work, for example to go back

The new models are trained by the same pipeline in a temporary folder and compared with
the working ones on the same latest incidents, which neither has seen. They go to work
only if they are better. Every version stays in MLflow with its data and metrics.

MLflow is found with MLFLOW_TRACKING_URI; without it a local database in data/app/ is used.
Needs requirements-mlops.txt.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow  # noqa: E402  (reads the two settings above)
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from . import config, incidents  # noqa: E402
from .evaluate import classification_metrics, quantile_metrics  # noqa: E402
from .features import build_features  # noqa: E402

NAME, WORKING = "sla-models", "production"  # the registered model and the alias of the version in use
STEPS = ["prepare", "train", "workforce", "replay", "queue", "lists"]  # everything the service reads


def _log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def connect() -> MlflowClient:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        folder = config.INCIDENTS_DB.parent
        folder.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
        if mlflow.get_experiment_by_name(NAME) is None:
            mlflow.create_experiment(NAME, artifact_location=(folder / "mlartifacts").as_uri())
    mlflow.set_experiment(NAME)
    return MlflowClient()


# ---------------------------------------------------------------------------
# Versions: models/ and reports/metrics/ travel together, the page shows both
# ---------------------------------------------------------------------------
def _info(models: Path) -> dict:
    return json.loads((models / "model_info.json").read_text(encoding="utf-8"))


def register(client: MlflowClient, models: Path, metrics: Path, page_incidents: int) -> str:
    """Store the files in the active run as a new version."""
    run_id = mlflow.active_run().info.run_id
    for folder, name in ((models, "models"), (metrics, "metrics")):
        mlflow.log_artifacts(str(folder), f"bundle/{name}")
    try:
        client.create_registered_model(NAME)
    except MlflowException:
        pass  # exists already
    tags = {"trained_at": _info(models)["trained_at"], "page_incidents": str(page_incidents)}
    source = f"{mlflow.active_run().info.artifact_uri}/bundle"
    return client.create_model_version(NAME, source, run_id, tags=tags).version


def working_version(client: MlflowClient):
    """The version in use. The first run, or models trained by hand, are registered here."""
    try:
        v = client.get_model_version_by_alias(NAME, WORKING)
        if v.tags.get("trained_at") == _info(config.MODELS_DIR)["trained_at"]:
            return v
    except MlflowException:
        pass
    with mlflow.start_run(run_name="models found in the service", tags={"kind": "found"}):
        number = register(client, config.MODELS_DIR, config.METRICS_DIR, 0)
    client.set_registered_model_alias(NAME, WORKING, number)
    return client.get_model_version_by_alias(NAME, WORKING)


def put_to_work(client: MlflowClient, number: str) -> None:
    """Copy the files of a version to the service and ask it to read them."""
    v = client.get_model_version(NAME, number)
    with tempfile.TemporaryDirectory(prefix="sla_version_") as tmp:
        bundle = Path(mlflow.artifacts.download_artifacts(run_id=v.run_id, artifact_path="bundle", dst_path=tmp))
        for name, target in (("models", config.MODELS_DIR), ("metrics", config.METRICS_DIR)):
            for f in (p for p in (bundle / name).rglob("*") if p.is_file()):
                to = target / f.relative_to(bundle / name)
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, f"{to}.new")
                os.replace(f"{to}.new", to)  # the service never sees half a file
    client.set_registered_model_alias(NAME, WORKING, number)
    try:
        urllib.request.urlopen(urllib.request.Request(f"{config.SERVICE_URL}/reload", method="POST"), timeout=120)
        _log(f"version {number} is in use")
    except OSError:
        _log(f"version {number} is ready; the service is not running and will read it at the next start")


# ---------------------------------------------------------------------------
# One retraining
# ---------------------------------------------------------------------------
def train(folder: Path, new_events: pd.DataFrame) -> None:
    new_events.to_parquet(folder / "new_events.parquet", index=False)
    env = {**os.environ, "SLA_NEW_EVENTS": str(folder / "new_events.parquet"),
           "SLA_PROCESSED_DIR": str(folder / "processed"), "SLA_REPORTS_DIR": str(folder / "reports"),
           "SLA_MODELS_DIR": str(folder / "models"), "SLA_WORKFORCE_DB": str(folder / "models" / "workforce.sqlite")}
    subprocess.run([sys.executable, "-m", "sla.pipeline", *STEPS], env=env, check=True)


def compare(folder: Path) -> tuple[dict, dict, int]:
    """Both sets of models on the incidents opened after the training period of either."""
    start = max(pd.Timestamp(_info(m)["cutoff"]) for m in (folder / "models", config.MODELS_DIR))
    result = {}
    for who, models in (("new", folder / "models"), ("current", config.MODELS_DIR)):
        scores = []
        for stage in config.STAGES:
            t = pd.read_parquet(folder / "processed" / f"stage{stage}.parquet")
            t = t[t["opened_at"] > start]
            X, timed = build_features(t, stage), t["log_hours"].notna().to_numpy()
            p = joblib.load(models / f"stage{stage}" / "breach_model.joblib").predict_proba(X)
            q = joblib.load(models / f"stage{stage}" / "quantile_model.joblib").predict_log(X[timed])
            m = {**classification_metrics(t["breach"], p, 0.5), **quantile_metrics(t["log_hours"].to_numpy()[timed], q)}
            scores.append({k: m[k] for k in ("roc_auc", "brier", "pinball_mean", "coverage_q10_q90")})
        result[who] = pd.DataFrame(scores).mean().to_dict()  # the mean of both stages
    return result["new"], result["current"], len(t)


def is_better(new: dict, current: dict) -> bool:
    """Ranks risky incidents clearly better and forecasts the time at least as well (1% is noise)."""
    return (new["roc_auc"] >= current["roc_auc"] + config.RETRAIN_MIN_GAIN
            and new["pinball_mean"] <= current["pinball_mean"] * 1.01)


def retrain(force: bool = False, now: datetime | None = None) -> str:
    """Returns the outcome: skipped, kept (the current models are better) or replaced."""
    now, client = now or datetime.now(), connect()
    current = working_version(client)
    events = incidents.to_events(incidents.IncidentStore().all(), now - timedelta(days=config.RETRAIN_LAG_DAYS))
    total = int(events["number"].nunique())
    added = total - int(current.tags.get("page_incidents", 0))
    with mlflow.start_run(run_name=f"retraining {now:%Y-%m}", tags={"kind": "retraining"}):
        mlflow.log_params({"current_version": current.version, "new_incidents": added, "forced": force})
        if added < config.RETRAIN_MIN_NEW and not force:
            outcome = "skipped"
            _log(f"{added} new closed incidents, at least {config.RETRAIN_MIN_NEW} are needed: nothing to do")
        else:
            with tempfile.TemporaryDirectory(prefix="sla_retrain_") as tmp:
                folder = Path(tmp)
                train(folder, events)
                new, old, n = compare(folder)
                mlflow.log_param("compared_on_incidents", n)
                mlflow.log_metrics({f"{who}_{k}": v for who, m in (("new", new), ("current", old)) for k, v in m.items()})
                number = register(client, folder / "models", folder / "reports" / "metrics", total)
                outcome = "replaced" if is_better(new, old) else "kept"
                _log(f"on {n} latest incidents: ROC-AUC {old['roc_auc']:.3f} -> {new['roc_auc']:.3f}, "
                     f"time error (pinball) {old['pinball_mean']:.3f} -> {new['pinball_mean']:.3f}: {outcome}")
            if outcome == "replaced":
                put_to_work(client, number)
        mlflow.set_tag("outcome", outcome)
    return outcome


def monthly() -> None:
    """Why not cron: a computer that was off on the 1st still gets its run, on the next check."""
    while True:
        try:
            client, month = connect(), datetime.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            done = client.search_runs([client.get_experiment_by_name(NAME).experiment_id], "tags.kind = 'retraining' "
                                      f"and attributes.status = 'FINISHED' and attributes.start_time >= {int(month.timestamp() * 1000)}")
            if not done:
                retrain()
        except Exception:  # a failed run must not stop the next ones
            traceback.print_exc()
        time.sleep(6 * 3600)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain the models on the closed incidents")
    parser.add_argument("--force", action="store_true", help="run even with few new incidents")
    parser.add_argument("--monthly", action="store_true", help="stay up and run once a month")
    parser.add_argument("--use", metavar="VERSION", help="put this version to work instead of training")
    args = parser.parse_args()
    if args.use:
        put_to_work(connect(), args.use)
    elif args.monthly:
        monthly()
    else:
        retrain(args.force)


if __name__ == "__main__":
    main()
