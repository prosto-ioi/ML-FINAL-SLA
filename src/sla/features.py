"""From an event log to one row per incident and stage.

The models need one row per incident at the moment of prediction, built only
from what was known at that moment.

* Stage 1 - the ticket is being assigned: the first event with an agent,
  while the ticket is still open.
* Stage 2 - the ticket is in progress: one event between the assignment and
  the resolution, chosen at random with a fixed seed (the moment a team lead
  could look at the queue).

``snapshot`` tables keep the raw fields of that event. ``build_features`` turns
a snapshot into model features; the API calls the same function on a ticket
sent over HTTP, so training and serving share one piece of code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import level_from_label, to_float_hours

MISSING = "__missing__"

SNAPSHOT_COLUMNS = [
    "number",
    "stage",
    "opened_at",
    "event_at",
    "assigned_at",
    "category",
    "subcategory",
    "u_symptom",
    "location",
    "contact_type",
    "caller_id",
    "opened_by",
    "assignment_group",
    "assigned_to",
    "priority",
    "impact",
    "urgency",
    "incident_state",
    "reassignment_count",
    "reopen_count",
    "sys_mod_count",
]


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def incident_targets(log: pd.DataFrame) -> pd.DataFrame:
    """One row per incident with the outcome. Used as labels only."""
    g = log.groupby("number", sort=True)
    last = g.tail(1).set_index("number")
    out = pd.DataFrame(index=last.index)
    out["opened_at"] = g["opened_at"].min()
    out["made_sla"] = last["made_sla"].astype(bool)
    out["breach"] = (~out["made_sla"]).astype(int)
    resolved = g["resolved_at"].max()
    hours = to_float_hours(resolved - out["opened_at"])
    out["resolution_hours"] = hours.where(hours >= 0)
    out["log_hours"] = np.log1p(out["resolution_hours"])
    # Final owner of the ticket: used for the skill statistics, never as a feature.
    for col in ["category", "assignment_group", "assigned_to", "priority"]:
        out[f"final_{col}"] = g[col].agg(lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan)
    out["final_priority_level"] = level_from_label(out["final_priority"])
    out["n_events"] = g.size()
    return out


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------
def _stage1_index(log: pd.DataFrame) -> pd.Series:
    """Row index of the assignment event: the first event with an agent while the ticket is open.

    Why only open events: an agent who first appears together with the
    "Resolved" state was assigned and finished in one step - there is no moment
    to predict at, and keeping such rows would teach the model that "no agent
    yet" means "low risk", which never happens in the service. These incidents
    are left out of the stage tables (they still count in the skill statistics).
    """
    open_ = ~log["incident_state"].isin(config.FINISHED_STATES)
    return log[log["assigned_to"].notna() & open_].groupby("number")["event_idx"].min().astype(int)


def _take(log: pd.DataFrame, chosen: pd.Series) -> pd.DataFrame:
    """Rows of ``log`` whose (number, event_idx) is in ``chosen``."""
    key = pd.DataFrame({"number": chosen.index, "event_idx": chosen.to_numpy()})
    return log.merge(key, on=["number", "event_idx"], how="inner")


def stage_snapshots(log: pd.DataFrame, stage: int, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Raw fields of every incident at the moment of the given stage."""
    s1 = _stage1_index(log)
    s1_rows = _take(log, s1).set_index("number")
    assigned_at = s1_rows["sys_updated_at"]

    if stage == 1:
        rows = s1_rows.copy()
    elif stage == 2:
        after = log["event_idx"].to_numpy() >= s1.reindex(log["number"]).to_numpy()
        open_ = ~log["incident_state"].isin(config.FINISHED_STATES).to_numpy()
        cand = log.loc[after & open_, ["number", "event_idx"]].copy()
        cand["rank"] = cand.groupby("number").cumcount()
        sizes = cand.groupby("number").size()
        rng = np.random.default_rng(seed)
        pick = pd.Series(np.floor(rng.random(len(sizes)) * sizes.to_numpy()).astype(int), index=sizes.index)
        cand = cand[cand["rank"].to_numpy() == pick.reindex(cand["number"]).to_numpy()]
        # The service is called on every update, so a uniformly drawn update
        # matches what it will see in production.
        chosen = cand.set_index("number")["event_idx"]
        chosen = chosen.reindex(s1.index).fillna(s1).astype(int)
        rows = _take(log, chosen).set_index("number")
    else:
        raise ValueError(f"unknown stage {stage}")

    snap = pd.DataFrame(index=rows.index)
    snap["stage"] = stage
    snap["opened_at"] = rows["opened_at"]
    snap["event_at"] = rows["sys_updated_at"]
    snap["assigned_at"] = assigned_at.reindex(rows.index)
    for col in SNAPSHOT_COLUMNS[5:]:
        snap[col] = rows[col]
    snap = snap.reset_index()
    return snap[SNAPSHOT_COLUMNS]


# ---------------------------------------------------------------------------
# Features (shared by training and serving)
# ---------------------------------------------------------------------------
def feature_columns(stage: int) -> tuple[list[str], list[str]]:
    """Categorical and numeric feature names for a stage."""
    cat = list(config.CAT_FEATURES_BASE)
    num = list(config.NUM_FEATURES_BASE)
    if stage == 2:
        cat += config.CAT_FEATURES_STAGE2
        num += config.NUM_FEATURES_STAGE2
    return cat, num


def build_features(snap: pd.DataFrame, stage: int) -> pd.DataFrame:
    """Turn raw snapshot fields into model features. Same code online and offline."""
    cat_cols, num_cols = feature_columns(stage)
    X = pd.DataFrame(index=snap.index)
    for col in cat_cols:
        X[col] = snap[col].astype("object").where(snap[col].notna(), MISSING).astype(str)

    opened = pd.to_datetime(snap["opened_at"])
    X["open_hour"] = opened.dt.hour.astype(float)
    X["open_weekday"] = opened.dt.weekday.astype(float)
    X["open_month"] = opened.dt.month.astype(float)
    X["open_is_weekend"] = (opened.dt.weekday >= 5).astype(float)
    assigned = pd.to_datetime(snap["assigned_at"])
    X["hours_to_assignment"] = to_float_hours(assigned - opened).clip(lower=0)
    X["priority_level"] = level_from_label(snap["priority"]).astype(float)
    X["impact_level"] = level_from_label(snap["impact"]).astype(float)
    X["urgency_level"] = level_from_label(snap["urgency"]).astype(float)

    if stage == 2:
        for col in ["reassignment_count", "reopen_count", "sys_mod_count"]:
            X[col] = pd.to_numeric(snap[col], errors="coerce").astype(float)
        event = pd.to_datetime(snap["event_at"])
        X["hours_spent"] = to_float_hours(event - opened).clip(lower=0)
    return X[cat_cols + num_cols]


# ---------------------------------------------------------------------------
# Time split
# ---------------------------------------------------------------------------
def time_split(targets: pd.DataFrame, test_share: float = config.TEST_SHARE,
               valid_share: float = config.VALID_SHARE_OF_TRAIN) -> pd.Series:
    """Label every incident as train, valid or test by opening time.

    The first 80% of incidents are the training period (its last 15% is the
    validation part used for early stopping and choices); the last 20% are the
    test set. All events of an incident stay on the same side.
    """
    order = targets.sort_values(["opened_at"], kind="mergesort").index
    n = len(order)
    n_test = int(round(n * test_share))
    n_train = n - n_test
    n_valid = int(round(n_train * valid_share))
    split = pd.Series("train", index=order, name="split")
    split.iloc[n_train - n_valid : n_train] = "valid"
    split.iloc[n_train:] = "test"
    return split.reindex(targets.index)


def split_summary(targets: pd.DataFrame, split: pd.Series) -> pd.DataFrame:
    df = targets.assign(split=split)
    return (
        df.groupby("split")
        .agg(incidents=("breach", "size"), breach_rate=("breach", "mean"),
             opened_from=("opened_at", "min"), opened_to=("opened_at", "max"),
             median_hours=("resolution_hours", "median"))
        .reindex(["train", "valid", "test"])
    )


def build_stage_tables(log: pd.DataFrame, targets: pd.DataFrame, split: pd.Series) -> dict[int, pd.DataFrame]:
    """Snapshot + labels + split for both stages."""
    tables = {}
    for stage in config.STAGES:
        snap = stage_snapshots(log, stage)
        snap = snap.merge(
            targets[["breach", "resolution_hours", "log_hours"]], left_on="number", right_index=True, how="left"
        )
        snap["split"] = split.reindex(snap["number"]).to_numpy()
        tables[stage] = snap
    return tables
