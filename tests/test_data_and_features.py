"""Cleaning rules, absence of leakage and the time split."""
import numpy as np
import pandas as pd

from sla import config
from sla.features import (build_features, feature_columns, incident_targets, stage_snapshots, time_split)


def test_cleaning_rules(raw_log, clean_log):
    for col in config.EMPTY_COLUMNS:
        assert col not in clean_log.columns
    assert (clean_log == "?").sum().sum() == 0, '"?" must be read as missing'
    for col in ("opened_at", "sys_updated_at", "resolved_at"):
        assert pd.api.types.is_datetime64_any_dtype(clean_log[col])
    # events of every incident are in time order
    diffs = clean_log.groupby("number")["sys_updated_at"].diff().dropna()
    assert (diffs >= pd.Timedelta(0)).all()
    assert clean_log["number"].nunique() == raw_log["number"].nunique()


def test_targets(clean_log):
    t = incident_targets(clean_log)
    assert set(t["breach"].unique()) <= {0, 1}
    assert (t["resolution_hours"].dropna() >= 0).all()
    assert len(t) == clean_log["number"].nunique()


def test_no_final_results_in_features():
    for stage in config.STAGES:
        cat, num = feature_columns(stage)
        assert not set(cat + num) & set(config.LEAKY_COLUMNS)
        assert not set(cat + num) & set(config.EMPTY_COLUMNS)


def test_snapshots_use_past_events_only(clean_log):
    targets = incident_targets(clean_log)
    last_update = clean_log.groupby("number")["sys_updated_at"].max()
    open_agent = clean_log[clean_log["assigned_to"].notna()
                           & ~clean_log["incident_state"].isin(config.FINISHED_STATES)]["number"].unique()
    for stage in config.STAGES:
        snap = stage_snapshots(clean_log, stage).set_index("number")
        # exactly the incidents that had an agent while open
        assert set(snap.index) == set(open_agent) and set(snap.index) <= set(targets.index)
        assert (snap["event_at"] <= last_update.reindex(snap.index)).all()
        # counters are those of the snapshot event, not the final ones
        final_mods = clean_log.groupby("number")["sys_mod_count"].max()
        assert (snap["sys_mod_count"] <= final_mods.reindex(snap.index)).all()
    s1 = stage_snapshots(clean_log, 1).set_index("number")
    s2 = stage_snapshots(clean_log, 2).set_index("number")
    assert (s2["event_at"] >= s1["event_at"].reindex(s2.index)).all(), "stage 2 comes after stage 1"


def test_snapshots_are_taken_while_open(clean_log):
    for stage in config.STAGES:
        snap = stage_snapshots(clean_log, stage)
        assert not snap["incident_state"].isin(config.FINISHED_STATES).any()
        assert snap.loc[snap["stage"] == 1, "assigned_to"].notna().all()


def test_time_split(clean_log):
    t = incident_targets(clean_log)
    split = time_split(t)
    assert abs((split == "test").mean() - config.TEST_SHARE) < 0.01
    train_max = t.loc[split != "test", "opened_at"].max()
    test_min = t.loc[split == "test", "opened_at"].min()
    assert test_min >= train_max, "test incidents are opened later than training ones"
    assert split.index.is_unique  # every incident on exactly one side


def test_build_features_same_for_one_row(clean_log):
    snap = stage_snapshots(clean_log, 2)
    full = build_features(snap, 2)
    one = build_features(snap.iloc[[7]], 2)
    pd.testing.assert_frame_equal(full.iloc[[7]], one)
    assert np.isfinite(full["hours_spent"]).all()
