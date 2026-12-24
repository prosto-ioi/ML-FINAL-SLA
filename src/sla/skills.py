"""Skill level of every agent in every ticket category.

Not a model - a statistic of the training period. For agent a and category c:

    skill rate = (b + m * p_c) / (n + m)

n - tickets of the agent in the category, b - how many of them missed the SLA,
p_c - breach rate of the category, m = 10. A few lucky tickets do not make an
expert: with small n the rate stays close to the category average.
Agents are ranked inside each category and the rank becomes a level from 1 to
5, where 5 is the best (lowest smoothed breach rate).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

MIN_AGENTS_FOR_RANKING = 5  # smaller categories get the neutral level 3


def skill_table(targets: pd.DataFrame, m: int = config.SKILL_SMOOTHING_M,
                n_levels: int = config.SKILL_LEVELS) -> pd.DataFrame:
    """Skill rate and level per (agent, category) from labelled tickets of the training period."""
    df = targets.dropna(subset=["final_assigned_to", "final_category"])
    p_c = df.groupby("final_category")["breach"].mean().rename("category_rate")
    g = (
        df.groupby(["final_assigned_to", "final_category"])["breach"]
        .agg(n="size", b="sum")
        .reset_index()
        .rename(columns={"final_assigned_to": "agent_id", "final_category": "category"})
    )
    g = g.merge(p_c, left_on="category", right_index=True)
    g["skill_rate"] = (g["b"] + m * g["category_rate"]) / (g["n"] + m)
    # Rank inside the category: the highest breach rate gets the smallest percentile -> level 1.
    pct = g.groupby("category")["skill_rate"].rank(method="average", ascending=False, pct=True)
    g["level"] = np.ceil(pct * n_levels).clip(1, n_levels).astype(int)
    agents_in_cat = g.groupby("category")["agent_id"].transform("size")
    g.loc[agents_in_cat < MIN_AGENTS_FOR_RANKING, "level"] = 3
    return g[["agent_id", "category", "n", "b", "category_rate", "skill_rate", "level"]]


def breach_rate_by_level(skills: pd.DataFrame, targets: pd.DataFrame,
                         min_train_tickets: int = config.MIN_TICKETS_FOR_SKILL_CHECK) -> pd.DataFrame:
    """Breach rate of tickets grouped by the level of their (agent, category) pair.

    Levels always come from the training period; ``targets`` can be the
    training period itself or the test period (the real check).
    """
    pairs = skills[skills["n"] >= min_train_tickets][["agent_id", "category", "level"]]
    df = targets.dropna(subset=["final_assigned_to", "final_category"]).merge(
        pairs, left_on=["final_assigned_to", "final_category"], right_on=["agent_id", "category"], how="inner"
    )
    df["pair"] = df["agent_id"].astype(str) + " | " + df["category"].astype(str)
    out = df.groupby("level").agg(tickets=("breach", "size"), breach_rate=("breach", "mean"),
                                  pairs=("pair", "nunique"))
    return out.reindex(range(1, config.SKILL_LEVELS + 1))
