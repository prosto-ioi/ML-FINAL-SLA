"""Reading and cleaning the incident event log.

One cleaning step, as in the methodology:
* "?" is read as a missing value;
* five columns that are 98-100% empty are dropped;
* dates in the dd/mm/yyyy hh:mm format are parsed;
* events of every incident are put in time order.

Every step records how many rows and incidents enter and leave it, so the
report can show the full data trail.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import config


@dataclass
class StepLog:
    """Row and incident counts for every data step."""

    rows: list[dict] = field(default_factory=list)

    def add(self, step: str, df: pd.DataFrame, id_col: str = "number", note: str = "") -> None:
        self.rows.append(
            {
                "step": step,
                "rows": int(len(df)),
                "incidents": int(df[id_col].nunique()) if id_col in df else int(len(df)),
                "note": note,
            }
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def read_raw_log(path: Path | str | None = None) -> pd.DataFrame:
    """Read the event log, with "?" turned into NaN."""
    path = Path(path or config.RAW_LOG)
    if not path.exists():
        raise FileNotFoundError(
            f"Event log not found at {path}. It is part of the repository "
            "(data/incident_event_log_processed.csv) - see data/raw/README.md."
        )
    return pd.read_csv(path, na_values=[config.MISSING_TOKEN], keep_default_na=True, low_memory=False)


def _to_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    mapped = s.astype("string").str.strip().str.lower().map({"true": True, "false": False})
    return mapped.astype("boolean")


def clean_log(raw: pd.DataFrame, log: StepLog | None = None) -> pd.DataFrame:
    """Apply the cleaning rules and return the event log in time order."""
    log = log if log is not None else StepLog()
    df = raw.copy()
    log.add("read csv", df, note=f"{df.shape[1]} columns")

    present = [c for c in config.EMPTY_COLUMNS if c in df.columns]
    df = df.drop(columns=present)
    log.add("drop empty columns", df, note=", ".join(present))

    df = apply_workforce_maps(df)
    log.add("map groups and resolvers", df,
            note=f"{df['assignment_group'].nunique()} teams, {df['assigned_to'].nunique()} agents")

    for col in config.DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format=config.DATE_FORMAT, errors="coerce")
    for col in ["active", "made_sla", "knowledge", "u_priority_confirmation"]:
        if col in df.columns:
            df[col] = _to_bool(df[col])

    before = len(df)
    df = df.dropna(subset=["number", "opened_at", "sys_updated_at"])
    log.add("parse dates", df, note=f"{before - len(df)} rows without a valid date removed")

    df = df.sort_values(["number", "sys_updated_at", "sys_mod_count"], kind="mergesort").reset_index(drop=True)
    df["event_idx"] = df.groupby("number").cumcount()
    log.add("sort events in time", df)
    return df


def apply_workforce_maps(df: pd.DataFrame) -> pd.DataFrame:
    """Group -> Team and Resolver -> Agent with our two mapping tables.

    Why: 78 groups and 234 resolvers are too many and too sparse for skill
    statistics and for a workforce database; the maps keep every busy group and
    resolver and pool the rare ones. Values missing from a map are kept as is, so our
    processed log, which has the teams and agents already, passes through unchanged.
    """
    df = df.copy()
    for path, col, src, dst in [(config.GROUP_MAP, "assignment_group", "original_group", "new_group"),
                                (config.RESOLVER_MAP, "assigned_to", "original_resolver", "new_resolver")]:
        if Path(path).exists():
            m = pd.read_csv(path).set_index(src)[dst]
            df[col] = df[col].map(m).fillna(df[col])
    return df


def level_from_label(s: pd.Series) -> pd.Series:
    """'3 - Moderate' -> 3. Lower number means more urgent."""
    return pd.to_numeric(s.astype("string").str.extract(r"^\s*(\d+)")[0], errors="coerce")


def missing_share(df: pd.DataFrame) -> pd.Series:
    """Share of missing values per column, sorted."""
    return df.isna().mean().sort_values(ascending=False)


def load_clean_log(path: Path | str | None = None, log: StepLog | None = None) -> pd.DataFrame:
    return clean_log(read_raw_log(path), log)


def describe_log(df: pd.DataFrame) -> dict:
    """Headline numbers of the cleaned log, used in the report."""
    per_incident = df.groupby("number")
    first = per_incident["opened_at"].min()
    return {
        "events": int(len(df)),
        "incidents": int(df["number"].nunique()),
        "events_per_incident": float(len(df) / max(df["number"].nunique(), 1)),
        "opened_from": str(first.min()),
        "opened_to": str(first.max()),
        "columns_after_cleaning": int(df.shape[1] - 1),  # minus event_idx
        "categories": int(df["category"].nunique()),
        "subcategories": int(df["subcategory"].nunique()),
        "symptoms": int(df["u_symptom"].nunique()),
        "locations": int(df["location"].nunique()),
        "callers": int(df["caller_id"].nunique()),
        "groups": int(df["assignment_group"].nunique()),
        "agents": int(df["assigned_to"].nunique()),
    }


def to_float_hours(delta: pd.Series) -> pd.Series:
    return delta.dt.total_seconds() / 3600.0


__all__ = [
    "StepLog",
    "read_raw_log",
    "clean_log",
    "load_clean_log",
    "level_from_label",
    "missing_share",
    "apply_workforce_maps",
    "describe_log",
    "to_float_hours",
]
