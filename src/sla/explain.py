"""SHAP explanations: global importance, their stability and top-3 factors per ticket."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config

# Words a dispatcher understands, used in the API answer and the report.
DISPLAY_NAMES = {
    "category": "category",
    "subcategory": "subcategory",
    "u_symptom": "symptom",
    "location": "location",
    "contact_type": "channel",
    "caller_id": "caller",
    "opened_by": "opened by",
    "assignment_group": "team",
    "assigned_to": "agent",
    "incident_state": "current state",
    "open_hour": "hour opened",
    "open_weekday": "weekday opened",
    "open_month": "month opened",
    "open_is_weekend": "opened at the weekend",
    "hours_to_assignment": "time to assignment",
    "priority_level": "priority",
    "impact_level": "impact",
    "urgency_level": "urgency",
    "reassignment_count": "reassignments so far",
    "reopen_count": "reopenings so far",
    "sys_mod_count": "updates so far",
    "hours_spent": "time already spent",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def global_importance(contrib: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value per feature, largest first."""
    return contrib.abs().mean().sort_values(ascending=False)


def importance_stability(model, X: pd.DataFrame, n: int = 1000, seed: int = config.RANDOM_STATE) -> dict:
    """Compare global importance on two disjoint random samples of tickets."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n = min(n, len(X) // 2)
    a, _ = model.contributions(X.iloc[idx[:n]])
    b, _ = model.contributions(X.iloc[idx[n : 2 * n]])
    ia, ib = global_importance(a), global_importance(b)
    rho = spearmanr(ia, ib.reindex(ia.index)).statistic
    top5 = len(set(ia.index[:5]) & set(ib.index[:5]))
    return {"spearman_rank_corr": float(rho), "top5_overlap": int(top5), "sample_size": int(n)}


def _format_value(feature: str, value) -> str:
    if isinstance(value, str):
        return value
    if pd.isna(value):
        return "unknown"
    if feature == "open_weekday":
        return WEEKDAYS[int(value)]
    if feature in {"hours_to_assignment", "hours_spent"}:
        return f"{value:.1f} h"
    if feature == "open_is_weekend":
        return "yes" if value else "no"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}"


def top_factors(contrib_row: pd.Series, x_row: pd.Series, k: int = 3) -> list[dict]:
    """The k features that move this ticket's risk the most."""
    order = contrib_row.abs().sort_values(ascending=False).index[:k]
    return [
        {
            "feature": f,
            "name": DISPLAY_NAMES.get(f, f),
            "value": _format_value(f, x_row[f]),
            "direction": "increases risk" if contrib_row[f] > 0 else "decreases risk",
            "shap": round(float(contrib_row[f]), 4),
        }
        for f in order
    ]
