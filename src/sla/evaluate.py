"""Metrics for the breach classifier, the quantile models and the risk tiers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def best_f1_threshold(y, p) -> float:
    """Threshold that maximises F1 - chosen on the validation part only."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    if len(thr) == 0:
        return 0.5
    return float(thr[int(np.nanargmax(f1[:-1]))])


def classification_metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p >= threshold).astype(int)
    single_class = len(np.unique(y)) < 2
    return {
        "roc_auc": float("nan") if single_class else float(roc_auc_score(y, p)),
        "pr_auc": float("nan") if single_class else float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "threshold": float(threshold),
        "base_rate": float(y.mean()),
        "n": int(len(y)),
    }


def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, n_bins + 1), include_lowest=True)
    out = df.groupby("bin", observed=True).agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"),
                                               tickets=("y", "size"))
    return out.reset_index(drop=True)


def risk_tier(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.where(p < config.RISK_MEDIUM, "low", np.where(p <= config.RISK_HIGH, "medium", "high"))


def tier_table(y, p) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "tier": risk_tier(p)})
    out = df.groupby("tier").agg(tickets=("y", "size"), breach_rate=("y", "mean"))
    out["share"] = out["tickets"] / out["tickets"].sum()
    out["share_of_breaches"] = df.groupby("tier")["y"].sum() / max(df["y"].sum(), 1)
    return out.reindex(["low", "medium", "high"]).fillna(0)


# ---------------------------------------------------------------------------
# Quantile regression
# ---------------------------------------------------------------------------
def pinball(y, q_pred, q: float) -> float:
    diff = np.asarray(y) - np.asarray(q_pred)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def quantile_metrics(y_log, pred_log: pd.DataFrame, quantiles=config.QUANTILES) -> dict:
    y_log = np.asarray(y_log, dtype=float)
    y_h = np.expm1(y_log)
    names = [f"q{int(round(q * 100)):02d}" for q in quantiles]
    lo, mid, hi = (pred_log[n].to_numpy() for n in names)
    out = {f"pinball_{n}": pinball(y_log, pred_log[n], q) for n, q in zip(names, quantiles)}
    out["pinball_mean"] = float(np.mean([out[f"pinball_{n}"] for n in names]))
    out["mae_log"] = float(np.mean(np.abs(y_log - mid)))
    out["mae_hours"] = float(np.mean(np.abs(y_h - np.expm1(mid))))
    out["median_ae_hours"] = float(np.median(np.abs(y_h - np.expm1(mid))))
    out["coverage_q10_q90"] = float(np.mean((y_log >= lo) & (y_log <= hi)))
    out["median_width_hours"] = float(np.median(np.expm1(hi) - np.expm1(lo)))
    out["n"] = int(len(y_log))
    return out
