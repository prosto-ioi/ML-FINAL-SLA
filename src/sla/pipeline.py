"""End-to-end offline pipeline.

    python -m sla.pipeline prepare    # clean log -> stage tables + split
    python -m sla.pipeline train      # M1 + M2 per stage, baselines, SHAP, metrics
    python -m sla.pipeline workforce  # skill levels + SQLite workforce database
    python -m sla.pipeline replay     # decision layer on risky test tickets
    python -m sla.pipeline queue      # sample of test tickets for the queue of the web page
    python -m sla.pipeline figures    # all report figures
    python -m sla.pipeline all        # everything above, in order

Artifacts: data/processed/*.parquet, models/stage{1,2}/*.joblib,
models/workforce.sqlite, models/model_info.json, models/queue_sample.json, reports/metrics/*.json,
reports/figures/*.png.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from . import config
from .data import StepLog, describe_log, load_clean_log
from .evaluate import (best_f1_threshold, calibration_table, classification_metrics, quantile_metrics,
                       tier_table)
from .explain import global_importance, importance_stability
from .features import build_features, build_stage_tables, feature_columns, incident_targets, split_summary, time_split
from .models import BASELINES, CANDIDATES, CLASSIFIERS, REGRESSORS
from .skills import breach_rate_by_level, skill_table
from .workforce import Workforce, build_workforce_db


def _dirs() -> None:
    for d in (config.PROCESSED_DIR, config.MODELS_DIR, config.FIGURES_DIR, config.METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _save_json(obj, name: str) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        return str(o)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)) and not np.isfinite(o):
            return None
        return o

    (config.METRICS_DIR / name).write_text(json.dumps(clean(obj), indent=2, default=default), encoding="utf-8")


def _load_json(name: str) -> dict:
    return json.loads((config.METRICS_DIR / name).read_text(encoding="utf-8"))


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. prepare
# ---------------------------------------------------------------------------
def prepare() -> dict:
    _dirs()
    steps = StepLog()
    log = load_clean_log(log=steps)
    if config.NEW_EVENTS:
        log = pd.concat([log, pd.read_parquet(config.NEW_EVENTS)], ignore_index=True)
        steps.add("add closed incidents of the service", log)
    targets = incident_targets(log)
    split = time_split(targets)
    steps.add("incident table", targets.reset_index(), note="one row per incident, labels")
    tables = build_stage_tables(log, targets, split)
    for stage, t in tables.items():
        steps.add(f"stage {stage} table", t, note="incidents with an agent while open; past events only")

    log.to_parquet(config.PROCESSED_DIR / "events_clean.parquet", index=False)
    targets.assign(split=split).to_parquet(config.PROCESSED_DIR / "incidents.parquet")
    for stage, t in tables.items():
        t.to_parquet(config.PROCESSED_DIR / f"stage{stage}.parquet", index=False)
    steps.to_frame().to_csv(config.METRICS_DIR / "data_steps.csv", index=False)

    summ = split_summary(targets, split)
    train_period = targets[split.isin(["train", "valid"])]
    test = targets[split == "test"]
    monthly = targets["opened_at"].dt.to_period("M").astype(str).value_counts().sort_index()
    info = {
        "log": describe_log(log),
        "breach_rate": float(targets["breach"].mean()),
        "resolution_hours": {
            "median": float(targets["resolution_hours"].median()),
            "mean": float(targets["resolution_hours"].mean()),
            "p90": float(targets["resolution_hours"].quantile(0.9)),
            "p99": float(targets["resolution_hours"].quantile(0.99)),
            "missing": int(targets["resolution_hours"].isna().sum()),
        },
        "breach_by_priority": targets.groupby("final_priority")["breach"].agg(["mean", "size"]).to_dict("index"),
        "split": {k: {kk: (str(vv) if isinstance(vv, pd.Timestamp) else vv) for kk, vv in v.items()}
                  for k, v in summ.to_dict("index").items()},
        "train_period_incidents": int(len(train_period)),
        "test_incidents": int(len(test)),
        "cutoff": str(train_period["opened_at"].max()),
        "test_opened_after_june": int((test["opened_at"] >= "2016-06-01").sum()),
        "monthly_incidents": monthly.to_dict(),
        "steps": steps.rows,
    }
    _save_json(info, "data_summary.json")
    _log(f"prepare: {info['log']['events']} events, {info['log']['incidents']} incidents, "
         f"breach rate {info['breach_rate']:.3f}, cutoff {info['cutoff']}")
    return info


def load_tables() -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    incidents = pd.read_parquet(config.PROCESSED_DIR / "incidents.parquet")
    tables = {s: pd.read_parquet(config.PROCESSED_DIR / f"stage{s}.parquet") for s in config.STAGES}
    return incidents, tables


# ---------------------------------------------------------------------------
# 2. train
# ---------------------------------------------------------------------------
def train_stage(table: pd.DataFrame, stage: int) -> dict:
    cat_cols, num_cols = feature_columns(stage)
    X = build_features(table, stage)
    y = table["breach"].to_numpy()
    part = table["split"].to_numpy()
    fit_m, val_m, test_m = part == "train", part == "valid", part == "test"
    full_m = fit_m | val_m

    res = {"stage": stage, "classifiers": {}, "regressors": {}}
    fitted, valid_pred = {}, {}

    # ---- M1: fit on train part, early stopping and selection on the validation part
    for name, cls in CLASSIFIERS.items():
        t0 = time.time()
        model = cls(cat_cols, num_cols)
        model.fit(X[fit_m], y[fit_m], X[val_m], y[val_m])
        valid_pred[name] = model.predict_proba(X[val_m])
        res["classifiers"][name] = {"valid": classification_metrics(y[val_m], valid_pred[name], 0.5),
                                    "best_iteration": model.best_iteration_}
        fitted[name] = model
        _log(f"stage {stage} | {name:20s} valid ROC-AUC {res['classifiers'][name]['valid']['roc_auc']:.4f} "
             f"({time.time() - t0:.0f}s)")

    # Deployed model: the gradient boosting model with the best validation ROC-AUC
    # (SHAP TreeExplainer needs a tree model; logistic regression is a reference).
    boosted = [n for n in CANDIDATES if CLASSIFIERS[n].explainable]
    chosen = max(boosted, key=lambda n: res["classifiers"][n]["valid"]["roc_auc"])
    threshold = best_f1_threshold(y[val_m], valid_pred[chosen])
    res["chosen_classifier"] = chosen
    res["f1_threshold"] = threshold

    # ---- refit on the whole training period, score the test period
    test_pred = {}
    for name, model in fitted.items():
        model.refit_full(X[full_m], y[full_m])
        test_pred[name] = model.predict_proba(X[test_m])
        thr = best_f1_threshold(y[val_m], valid_pred[name]) if name not in BASELINES else threshold
        res["classifiers"][name]["test"] = classification_metrics(y[test_m], test_pred[name], thr)
        res["classifiers"][name]["final_iterations"] = getattr(model, "final_iterations_", None)
        _log(f"stage {stage} | {name:20s} test  ROC-AUC {res['classifiers'][name]['test']['roc_auc']:.4f} "
             f"PR-AUC {res['classifiers'][name]['test']['pr_auc']:.4f}")
    best = fitted[chosen]
    res["calibration"] = calibration_table(y[test_m], test_pred[chosen]).to_dict("records")
    res["tiers"] = tier_table(y[test_m], test_pred[chosen]).reset_index().to_dict("records")

    # ---- M2: resolution time quantiles on log(1 + hours)
    has_t = table["log_hours"].notna().to_numpy()
    yl = table["log_hours"].to_numpy()
    q_fitted, q_test = {}, {}
    for name, cls in REGRESSORS.items():
        m = cls(cat_cols, num_cols)
        m.fit(X[fit_m & has_t], yl[fit_m & has_t], X[val_m & has_t], yl[val_m & has_t])
        res["regressors"][name] = {"valid": quantile_metrics(yl[val_m & has_t], m.predict_log(X[val_m & has_t]))}
        m.refit_full(X[full_m & has_t], yl[full_m & has_t])
        q_test[name] = m.predict_log(X[test_m & has_t])
        res["regressors"][name]["test"] = quantile_metrics(yl[test_m & has_t], q_test[name])
        q_fitted[name] = m
        _log(f"stage {stage} | {name:20s} test pinball {res['regressors'][name]['test']['pinball_mean']:.4f} "
             f"coverage {res['regressors'][name]['test']['coverage_q10_q90']:.3f}")
    qmodel = q_fitted["LightGBM quantile"]

    # ---- SHAP on a sample of test tickets
    Xtest = X[test_m]
    sample = Xtest.sample(min(2000, len(Xtest)), random_state=config.RANDOM_STATE)
    contrib, base = best.contributions(sample)
    imp = global_importance(contrib)
    res["shap_importance"] = imp.to_dict()
    res["shap_base_value"] = base
    res["shap_stability"] = importance_stability(best, Xtest)

    # ---- save
    out = config.MODELS_DIR / f"stage{stage}"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, out / "breach_model.joblib")
    joblib.dump(qmodel, out / "quantile_model.joblib")
    joblib.dump({"cat_cols": cat_cols, "num_cols": num_cols, "threshold": threshold}, out / "features.joblib")

    preds = pd.DataFrame({"number": table.loc[test_m, "number"].to_numpy(), "breach": y[test_m]})
    for name, pr in test_pred.items():
        preds[f"p_{name}"] = pr
    qp = pd.DataFrame(index=table.index[test_m])
    for name, dfq in q_test.items():
        for c in dfq.columns:
            qp.loc[dfq.index, f"{name}|{c}"] = dfq[c]
    preds = pd.concat([preds, qp.reset_index(drop=True)], axis=1)
    preds["log_hours"] = table.loc[test_m, "log_hours"].to_numpy()
    preds.to_parquet(config.PROCESSED_DIR / f"test_predictions_stage{stage}.parquet", index=False)
    contrib.assign(number=table.loc[sample.index, "number"].to_numpy()).to_parquet(
        config.PROCESSED_DIR / f"shap_sample_stage{stage}.parquet", index=False)
    return res


def train() -> dict:
    _dirs()
    incidents, tables = load_tables()
    results = {}
    for stage in config.STAGES:
        results[stage] = train_stage(tables[stage], stage)
        _save_json(results[stage], f"stage{stage}_metrics.json")

    # Stage comparison on the same test incidents
    chosen1, chosen2 = results[1]["chosen_classifier"], results[2]["chosen_classifier"]
    cmp = {
        "roc_auc_stage1": results[1]["classifiers"][chosen1]["test"]["roc_auc"],
        "roc_auc_stage2": results[2]["classifiers"][chosen2]["test"]["roc_auc"],
        "mae_hours_stage1": results[1]["regressors"]["LightGBM quantile"]["test"]["mae_hours"],
        "mae_hours_stage2": results[2]["regressors"]["LightGBM quantile"]["test"]["mae_hours"],
        "mae_log_stage1": results[1]["regressors"]["LightGBM quantile"]["test"]["mae_log"],
        "mae_log_stage2": results[2]["regressors"]["LightGBM quantile"]["test"]["mae_log"],
    }
    cmp["roc_auc_diff"] = cmp["roc_auc_stage2"] - cmp["roc_auc_stage1"]
    cmp["mae_log_diff"] = cmp["mae_log_stage2"] - cmp["mae_log_stage1"]
    _save_json(cmp, "stage_comparison.json")

    info = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "training_period": "first 80% of incidents by opening time",
        "cutoff": str(incidents.loc[incidents["split"] != "test", "opened_at"].max()),
        "stages": {},
    }
    for stage in config.STAGES:
        r = results[stage]
        c = r["chosen_classifier"]
        cat_cols, num_cols = feature_columns(stage)
        info["stages"][str(stage)] = {
            "breach_model": c,
            "quantile_model": "LightGBM quantile",
            "features": cat_cols + num_cols,
            "f1_threshold": r["f1_threshold"],
            "test_metrics": {k: r["classifiers"][c]["test"][k] for k in ("roc_auc", "pr_auc", "f1", "brier")},
            "test_quantile_metrics": {k: r["regressors"]["LightGBM quantile"]["test"][k]
                                      for k in ("pinball_mean", "mae_hours", "coverage_q10_q90")},
        }
    (config.MODELS_DIR / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# 3. workforce
# ---------------------------------------------------------------------------
def workforce() -> dict:
    _dirs()
    incidents = pd.read_parquet(config.PROCESSED_DIR / "incidents.parquet")
    events = pd.read_parquet(config.PROCESSED_DIR / "events_clean.parquet")
    train_ids = incidents.index[incidents["split"] != "test"]
    train_inc = incidents.loc[train_ids]
    test_inc = incidents[incidents["split"] == "test"]
    sk = skill_table(train_inc)
    sk.to_parquet(config.PROCESSED_DIR / "skills.parquet", index=False)
    train_events = events[events["number"].isin(train_ids)]
    path = build_workforce_db(train_events, sk)
    wf = Workforce(path)
    check = {
        "levels_train": breach_rate_by_level(sk, train_inc).reset_index().to_dict("records"),
        "levels_test": breach_rate_by_level(sk, test_inc).reset_index().to_dict("records"),
        "pairs_total": int(len(sk)),
        "pairs_with_10_tickets": int((sk["n"] >= config.MIN_TICKETS_FOR_SKILL_CHECK).sum()),
        "teams": int(len(wf.teams)),
        "agents": int(len(wf.agents)),
        "skill_rows_in_db": int(len(wf.skills)),
        "agents_share_of_train_tickets": float(
            train_inc["final_assigned_to"].isin(wf.agents["agent_id"]).mean()),
    }
    _save_json(check, "skills_workforce.json")
    _log(f"workforce: {check['teams']} teams, {check['agents']} agents, {check['skill_rows_in_db']} skill rows")
    return check


# ---------------------------------------------------------------------------
# 4. replay
# ---------------------------------------------------------------------------
def load_models(stage: int):
    d = config.MODELS_DIR / f"stage{stage}"
    return joblib.load(d / "breach_model.joblib"), joblib.load(d / "quantile_model.joblib")


def replay() -> dict:
    from .decision import replay as run_replay

    _, tables = load_tables()
    wf = Workforce(config.WORKFORCE_DB)
    out = {}
    for stage in config.STAGES:
        bm, qm = load_models(stage)
        test = tables[stage][tables[stage]["split"] == "test"].reset_index(drop=True)
        t0 = time.time()
        res, summary = run_replay(bm, qm, wf, test, stage)
        res.to_parquet(config.PROCESSED_DIR / f"replay_stage{stage}.parquet", index=False)
        out[stage] = summary
        _log(f"replay stage {stage}: {summary.get('tickets_replayed', 0)} tickets, "
             f"with lowering action {summary.get('share_with_lowering_action', 0):.3f} ({time.time() - t0:.0f}s)")
    _save_json(out, "replay.json")
    return out


# ---------------------------------------------------------------------------
# 5. queue of the web page
# ---------------------------------------------------------------------------
def queue() -> dict:
    """Random test tickets of one working day, as the dispatcher's queue would hold them.

    Every ticket is taken at the moment of its snapshot (assignment or update),
    the same rows the test metrics are computed on. The outcome is stored next
    to the ticket, not in it: the page shows it on request, the models never see it.
    """
    from .api.schemas import payload_from_snapshot

    _, tables = load_tables()
    test = pd.concat([tables[s] for s in reversed(config.STAGES)], ignore_index=True)
    test = test[(test["split"] == "test") & test["event_at"].dt.hour.between(config.QUEUE_HOURS[0],
                                                                           config.QUEUE_HOURS[1] - 1)]
    days = test["event_at"].dt.strftime("%Y-%m-%d")
    day = config.QUEUE_DAY if (days == config.QUEUE_DAY).any() else days.value_counts().index[0]
    # a ticket that was assigned and updated on this day is kept once, at its update (stage 2)
    rows = test[days == day].drop_duplicates("number")
    rows = rows.sample(min(config.QUEUE_SIZE, len(rows)), random_state=config.RANDOM_STATE).sort_values("event_at")
    out = {
        "day": day,
        "tickets": [{
            "ticket": payload_from_snapshot(r),
            "actual": {"breach": bool(r["breach"]),
                       "hours": None if pd.isna(r["resolution_hours"]) else round(float(r["resolution_hours"]), 1)},
        } for _, r in rows.iterrows()],
    }
    config.QUEUE_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    _log(f"queue: {len(out['tickets'])} test tickets of {day}")
    return out


# ---------------------------------------------------------------------------
# 6. lists of the form
# ---------------------------------------------------------------------------
def lists() -> dict:
    """What can be entered in the form: values of the training period with their number of incidents.

    The most frequent come first. Values that depend on another field are also given per value of it:
    subcategories and symptoms of a category, symptoms of a subcategory, places of a caller.
    """
    _, tables = load_tables()
    known = tables[1][tables[1]["split"] != "test"]

    def count(values: pd.Series, top: int | None = None) -> list:
        pairs = [[str(v), int(n)] for v, n in values.value_counts().items()]
        return sorted(pairs, key=lambda p: (-p[1], len(p[0]), p[0]))[:top]

    out = {c: count(known[c]) for c in ("category", "subcategory", "u_symptom", "location", "opened_by")}
    out["caller_id"] = count(known["caller_id"], config.FORM_CALLERS)
    out["by_category"] = {
        str(c): {**{f: count(g[f]) for f in ("subcategory", "u_symptom")},
                 "symptoms_of": {str(s): count(v) for s, v in g.groupby("subcategory", observed=True)["u_symptom"]}}
        for c, g in known.groupby("category", observed=True)}
    callers = known[known["caller_id"].isin([v for v, _ in out["caller_id"]])]
    out["places"] = {str(c): count(v) for c, v in callers.groupby("caller_id", observed=True)["location"]}
    config.FORM_LISTS_FILE.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    _log(f"lists: {len(out['category'])} categories, {len(out['subcategory'])} subcategories")
    return out


# ---------------------------------------------------------------------------
def figures() -> None:
    from .plots import make_all_figures

    make_all_figures()


STEPS = {"prepare": prepare, "train": train, "workforce": workforce, "replay": replay, "queue": queue,
         "lists": lists, "figures": figures}


def main() -> None:
    parser = argparse.ArgumentParser(description="SLA-breach prediction pipeline")
    parser.add_argument("step", choices=list(STEPS) + ["all"], nargs="+")
    args = parser.parse_args()
    steps = list(STEPS) if "all" in args.step else args.step
    for s in steps:
        t0 = time.time()
        _log(f"=== {s} ===")
        STEPS[s]()
        _log(f"=== {s} done in {time.time() - t0:.0f}s ===")


if __name__ == "__main__":
    main()
