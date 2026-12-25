"""Report figures. Every figure reads the saved metrics and parquet files,
so ``python -m sla.pipeline figures`` can be re-run without retraining."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import config  # noqa: E402
from .explain import DISPLAY_NAMES  # noqa: E402

# Validated categorical order (blue, orange, aqua), chart inks and status colours.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY = "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TIER_COLORS = {"low": "#0aac23", "medium": "#fbb315", "high": "#dc3c3d"}
MODEL_COLORS = {"per-category rate": GRAY, "logistic regression": AQUA, "LightGBM": BLUE, "CatBoost": ORANGE}
STAGE_COLORS = {1: BLUE, 2: ORANGE}


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 220, "font.size": 9.5, "font.family": "DejaVu Sans",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "legend.fontsize": 8.5, "lines.linewidth": 2.0,
    })


def _save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _metrics(name: str) -> dict:
    return json.loads((config.METRICS_DIR / name).read_text(encoding="utf-8"))


def _bar_labels(ax, bars, fmt="{:.0%}", inside=False, color=INK):
    for b in bars:
        v = b.get_height()
        if np.isnan(v):
            continue
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=color)


def _group_labels(ax, bars, fmt="{:.2f}", size=7.2):
    """Value labels for grouped bars: rotated, inside the bar top when it is tall enough."""
    ymax = ax.get_ylim()[1]
    for b in bars:
        v = b.get_height()
        if np.isnan(v):
            continue
        x = b.get_x() + b.get_width() / 2
        if v > 0.22 * ymax:
            ax.annotate(fmt.format(v), (x, v), xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                        rotation=90, fontsize=size, color="white", fontweight="bold")
        else:
            ax.annotate(fmt.format(v), (x, v), xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", rotation=90, fontsize=size, color=INK)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def fig_monthly_split() -> None:
    inc = pd.read_parquet(config.PROCESSED_DIR / "incidents.parquet")
    month = inc["opened_at"].dt.to_period("M")
    tab = pd.crosstab(month, inc["split"].replace({"valid": "train"}))
    full = pd.period_range(month.min(), month.max(), freq="M")
    tab = tab.reindex(full, fill_value=0)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(tab))
    tr = tab.get("train", pd.Series(0, index=tab.index)).to_numpy()
    te = tab.get("test", pd.Series(0, index=tab.index)).to_numpy()
    ax.bar(x, tr, color=BLUE, width=0.62, label="train period (first 80%)")
    ax.bar(x, te, bottom=tr, color=ORANGE, width=0.62, label="test (last 20%)",
           edgecolor="white", linewidth=1.0)
    for i, (a, b) in enumerate(zip(tr, te)):
        if a + b > 0:
            ax.annotate(f"{a + b:,}", (i, a + b), xytext=(0, 2), textcoords="offset points", ha="center",
                        fontsize=7.5, color=INK2)
    ax.set_xticks(x, [p.strftime("%b %y") for p in tab.index], rotation=0, fontsize=7.5)
    ax.set_ylim(0, (tr + te).max() * 1.18)
    ax.set_ylabel("incidents opened")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Incidents opened per month and the time split")
    _save(fig, "fig_monthly_split.png")


def fig_resolution_hours() -> None:
    inc = pd.read_parquet(config.PROCESSED_DIR / "incidents.parquet")
    h = inc["resolution_hours"].dropna()
    h = h[h > 0]
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    bins = np.logspace(np.log10(max(h.min(), 0.01)), np.log10(h.max()), 45)
    ax.hist(h, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    for q, lab in [(0.5, "median"), (0.9, "90th pct")]:
        v = h.quantile(q)
        ax.axvline(v, color=INK, lw=1, ls="--")
        ax.annotate(f"{lab}\n{v:,.0f} h", (v, ax.get_ylim()[1] * 0.97), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=INK, va="top", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.set_xlabel("hours from opening to resolution (log scale)")
    ax.set_ylabel("incidents")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("Resolution time is heavy-tailed")
    _save(fig, "fig_resolution_hours.png")


def fig_breach_by_priority() -> None:
    inc = pd.read_parquet(config.PROCESSED_DIR / "incidents.parquet")
    g = inc.groupby("final_priority")["breach"].agg(["mean", "size"]).sort_index()
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    bars = ax.bar(range(len(g)), g["mean"], color=BLUE, width=0.55)
    _bar_labels(ax, bars)
    ax.set_xticks(range(len(g)), [f"{p}\nn={n:,}" for p, n in zip(g.index, g["size"])], fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("share of incidents that miss the SLA")
    ax.grid(axis="x", visible=False)
    ax.set_title("SLA breach rate by priority")
    _save(fig, "fig_breach_by_priority.png")


def fig_data_overview() -> None:
    """The three facts about the data that shape the project, side by side for the report."""
    inc = pd.read_parquet(config.PROCESSED_DIR / "incidents.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.35]})

    ax = axes[0]
    g = inc.groupby("final_priority")["breach"].mean().sort_index()
    bars = ax.bar(range(len(g)), g, color=BLUE, width=0.6)
    _bar_labels(ax, bars, "{:.1%}")
    ax.set_xticks(range(len(g)), [p.split(" - ")[1] for p in g.index])
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Missed SLA by priority")

    ax = axes[1]
    month = inc["opened_at"].dt.strftime("%b")
    g = inc[inc["opened_at"] < "2016-06-01"].groupby(month)["breach"].agg(["mean", "size"]).reindex(["Mar", "Apr", "May"])
    ax.plot(range(3), g["mean"], color=ORANGE, marker="o", ms=6)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.annotate(f"{m:.0%}", (i, m), xytext=(5, 6), textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xticks(range(3), [f"{m}\n{n:,}" for m, n in zip(g.index, g["size"])])
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Missed SLA by month opened, 2016")

    ax = axes[2]
    h = inc["resolution_hours"].dropna()
    edges, names = [0, 1, 4, 24, 72, 168, 720, np.inf], ["<1 h", "1-4 h", "4-24 h", "1-3 d", "3-7 d", "1-4 wk", ">1 mo"]
    share = pd.cut(h, edges, labels=names, right=False).value_counts(normalize=True).reindex(names)
    bars = ax.bar(range(len(names)), share, color=BLUE, width=0.75)
    _bar_labels(ax, bars)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, share.max() * 1.2)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("Time to resolution, share of incidents")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, "fig_data_overview.png")


# ---------------------------------------------------------------------------
# M1
# ---------------------------------------------------------------------------
def captured(y, score, shares) -> np.ndarray:
    """Share of all breaches found by checking the riskiest ``shares`` of the tickets."""
    order = np.lexsort((np.random.default_rng(config.RANDOM_STATE).random(len(y)), -np.asarray(score)))
    found = np.concatenate([[0], np.cumsum(np.asarray(y)[order])]) / np.sum(y)
    return found[np.round(np.asarray(shares) * len(y)).astype(int)]


def fig_model_comparison() -> None:
    names = ["global rate", "per-category rate", "logistic regression", "LightGBM", "CatBoost"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=False)
    for ax, metric, title in zip(axes, ["roc_auc", "pr_auc"], ["ROC-AUC on the test period", "PR-AUC on the test period"]):
        x = np.arange(len(names))
        w = 0.36
        for k, stage in enumerate(config.STAGES):
            m = _metrics(f"stage{stage}_metrics.json")["classifiers"]
            vals = [m[n]["test"][metric] for n in names]
            ax.set_ylim(0, 1.18)
            ax.set_yticks(np.linspace(0, 1, 6))
            bars = ax.bar(x + (k - 0.5) * w, vals, w * 0.92, color=STAGE_COLORS[stage], label=f"stage {stage}")
            _group_labels(ax, bars, "{:.3f}")
        ax.set_xticks(x, ["global\nrate", "per-cat.\nrate", "logistic\nregr.", "LightGBM", "CatBoost"], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].legend(loc="upper left", ncol=2)
    fig.tight_layout()
    _save(fig, "fig_model_comparison.png")


def fig_roc_pr_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for ax, stage in zip(axes, config.STAGES):
        p = pd.read_parquet(config.PROCESSED_DIR / f"test_predictions_stage{stage}.parquet")
        for name, col in MODEL_COLORS.items():
            fpr, tpr, _ = roc_curve(p["breach"], p[f"p_{name}"])
            auc = np.trapezoid(tpr, fpr)
            ax.plot(fpr, tpr, color=col, lw=1.6 if name in ("LightGBM", "CatBoost") else 1.2,
                    ls="--" if name == "per-category rate" else "-", label=f"{name}  {auc:.3f}")
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=":")
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.set_title(f"ROC curves, stage {stage}")
        ax.legend(loc="lower right", title="model  ROC-AUC", title_fontsize=8)
        ax.set_aspect("equal")
    fig.tight_layout()
    _save(fig, "fig_roc_curves.png")


def fig_calibration_and_tiers() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.0), gridspec_kw={"width_ratios": [1, 1.2, 1.1]})
    ax = axes[0]
    for stage in config.STAGES:
        m = _metrics(f"stage{stage}_metrics.json")
        cal = pd.DataFrame(m["calibration"])
        cal = cal[cal["tickets"] >= 20]
        ax.plot(cal["mean_predicted"], cal["observed_rate"], marker="o", ms=4.5, color=STAGE_COLORS[stage],
                label=f"stage {stage} ({m['chosen_classifier']})")
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=":", label="perfect calibration")
    ax.set_xlabel("predicted breach probability")
    ax.set_ylabel("observed breach rate")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Calibration on the test period")
    ax.legend(loc="upper left", fontsize=7.5)

    ax = axes[1]
    tiers = ["low", "medium", "high"]
    w = 0.36
    ax.set_ylim(0, 1.0)
    shares = {}
    for k, stage in enumerate(config.STAGES):
        t = pd.DataFrame(_metrics(f"stage{stage}_metrics.json")["tiers"]).set_index("tier").reindex(tiers)
        bars = ax.bar(np.arange(3) + (k - 0.5) * w, t["breach_rate"], w * 0.92, color=STAGE_COLORS[stage],
                      label=f"stage {stage}")
        _group_labels(ax, bars, "{:.0%}")
        shares[stage] = t["share"].to_numpy()
    labels = [f"{name}\ntickets: {shares[1][i]:.0%} | {shares[2][i]:.0%}"
              for i, name in enumerate(["low (<20%)", "medium (20-40%)", "high (>40%)"])]
    ax.set_xticks(range(3), labels, fontsize=7.2)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("observed breach rate")
    ax.grid(axis="x", visible=False)
    ax.set_title("Risk tiers on the test period")
    ax.legend(loc="upper left")

    ax = axes[2]
    p = pd.read_parquet(config.PROCESSED_DIR / "test_predictions_stage1.parquet")
    high = float(pd.DataFrame(_metrics("stage1_metrics.json")["tiers"]).set_index("tier").loc["high", "share"])
    x = np.linspace(0, 1, 101)
    for name, col, ls in (("CatBoost", ORANGE, "-"), ("per-category rate", GRAY, "--")):
        ax.plot(x, captured(p["breach"], p[f"p_{name}"], x), color=col, ls=ls, label=name)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=":", label="random order")
    top = captured(p["breach"], p["p_CatBoost"], [high])[0]
    ax.plot([high, high, 0], [0, top, top], color=INK, lw=0.8)
    ax.annotate(f"{high:.0%} of tickets,\n{top:.0%} of breaches", (high, top), xytext=(8, -26), textcoords="offset points",
                fontsize=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.set_xlabel("share of tickets checked, the riskiest first")
    ax.set_ylabel("share of breaches found")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Breaches found, stage 1")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    _save(fig, "fig_calibration_tiers.png")


def fig_shap_importance(top: int = 10) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax, stage in zip(axes, config.STAGES):
        m = _metrics(f"stage{stage}_metrics.json")
        imp = pd.Series(m["shap_importance"]).sort_values(ascending=False).head(top)[::-1]
        ax.barh([DISPLAY_NAMES.get(i, i) for i in imp.index], imp.to_numpy(), color=STAGE_COLORS[stage], height=0.6)
        for y, v in enumerate(imp.to_numpy()):
            ax.annotate(f"{v:.2f}", (v, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5,
                        color=INK)
        ax.set_xlabel("mean |SHAP value| (log-odds)")
        ax.grid(axis="y", visible=False)
        st = m["shap_stability"]
        ax.set_title(f"Stage {stage}: {m['chosen_classifier']}  (rank corr. {st['spearman_rank_corr']:.2f})",
                     fontsize=9.5)
        ax.set_xlim(0, imp.max() * 1.22)
    fig.tight_layout()
    _save(fig, "fig_shap_importance.png")


# ---------------------------------------------------------------------------
# M2
# ---------------------------------------------------------------------------
def fig_quantiles(stage: int = 1, n: int = 70) -> None:
    p = pd.read_parquet(config.PROCESSED_DIR / f"test_predictions_stage{stage}.parquet").dropna(subset=["log_hours"])
    pref = "LightGBM quantile|"
    s = p.sample(min(n, len(p)), random_state=config.RANDOM_STATE).sort_values(pref + "q50")
    lo, mid, hi = (np.expm1(s[pref + q]) for q in ("q10", "q50", "q90"))
    y = np.expm1(s["log_hours"])
    inside = (y >= lo) & (y <= hi)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = np.arange(len(s))
    ax.vlines(x, lo, hi, color="#b6d5f8", lw=3.2, label="Q10-Q90 interval")
    ax.scatter(x, mid, s=10, color=BLUE, zorder=3, label="Q50")
    ax.scatter(x[inside.to_numpy()], y[inside.to_numpy()], s=13, color=INK, marker="x", lw=1, zorder=4,
               label="actual, inside")
    ax.scatter(x[~inside.to_numpy()], y[~inside.to_numpy()], s=16, color=ORANGE, marker="x", lw=1.3, zorder=4,
               label="actual, outside")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks([])
    ax.set_xlabel(f"{len(s)} random test tickets, sorted by predicted median")
    ax.set_ylabel("hours to resolution (log)")
    ax.set_title(f"Predicted intervals, stage {stage}")
    ax.legend(loc="upper left", fontsize=7, ncol=2)

    ax = axes[1]
    names = ["global median", "per-category median", "LightGBM quantile"]
    w = 0.36
    allv = {st: [_metrics(f"stage{st}_metrics.json")["regressors"][nm]["test"]["pinball_mean"] for nm in names]
            for st in config.STAGES}
    ax.set_ylim(0, max(max(v) for v in allv.values()) * 1.3)
    for k, st in enumerate(config.STAGES):
        bars = ax.bar(np.arange(3) + (k - 0.5) * w, allv[st], w * 0.92, color=STAGE_COLORS[st], label=f"stage {st}")
        _group_labels(ax, bars, "{:.3f}")
    ax.set_xticks(range(3), ["global\nquantiles", "per-category\nquantiles", "LightGBM\nquantile"], fontsize=8)
    ax.set_ylabel("mean pinball loss (log hours)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Pinball loss, lower is better")
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "fig_quantiles.png")


# ---------------------------------------------------------------------------
# Decision layer
# ---------------------------------------------------------------------------
def fig_skill_levels() -> None:
    m = _metrics("skills_workforce.json")
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    w = 0.36
    ax.set_ylim(0, 1.0)
    for k, (key, lab, col) in enumerate([("levels_train", "training period", BLUE), ("levels_test", "test period", ORANGE)]):
        t = pd.DataFrame(m[key]).set_index("level").reindex(range(1, 6))
        bars = ax.bar(np.arange(5) + (k - 0.5) * w, t["breach_rate"].astype(float), w * 0.92, color=col, label=lab)
        _group_labels(ax, bars, "{:.0%}")
    ax.set_xticks(range(5), [f"level {i}" for i in range(1, 6)])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("share of tickets that missed the SLA")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Breach rate by skill level (pairs with 10+ tickets)")
    _save(fig, "fig_skill_levels.png")


def fig_replay() -> None:
    r = _metrics("replay.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    counts = pd.Series(r["1"]["action_counts"]).sort_values()
    total = r["1"]["tickets_replayed"]
    ax.barh(counts.index, counts / total, color=BLUE, height=0.6)
    for y, v in enumerate(counts / total):
        ax.annotate(f"{v:.0%}", (v, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, (counts / total).max() * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of risky test tickets (stage 1)")
    ax.set_title("Actions suggested in the replay")

    ax = axes[1]
    keys = [("share_with_free_candidate", "has a free\ncandidate"), ("share_with_lowering_action", "action lowers\nthe risk"),
            ("share_escalated", "escalated")]
    w = 0.36
    ax.set_ylim(0, 1.3)
    ax.set_yticks(np.linspace(0, 1, 6))
    for k, st in enumerate(config.STAGES):
        vals = [r[str(st)].get(kk, np.nan) for kk, _ in keys]
        bars = ax.bar(np.arange(3) + (k - 0.5) * w, vals, w * 0.92, color=STAGE_COLORS[st], label=f"stage {st}")
        _group_labels(ax, bars, "{:.0%}")
    ax.set_xticks(range(3), [lab for _, lab in keys], fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2)
    ax.set_title("Replay outcome")
    fig.tight_layout()
    _save(fig, "fig_replay.png")


FIGURES = [fig_monthly_split, fig_resolution_hours, fig_breach_by_priority, fig_data_overview, fig_model_comparison,
           fig_roc_pr_curves, fig_calibration_and_tiers, fig_shap_importance, fig_quantiles, fig_skill_levels, fig_replay]


def make_all_figures() -> None:
    _style()
    for f in FIGURES:
        f()
        print(f"figure: {f.__name__}")
