"""Decision layer: from a prediction to an action.

No extra model. The breach classifier is asked the same question several
times, each time with a different agent, and the answers where the risk falls
are kept (what-if scoring).

    1 risk tier   probability vs 20% and 40%; priority checked
    2 candidates  on shift now, free capacity, skill level 3 or higher
    3 what-if     classifier re-run with every candidate (team and agent replaced)
    4 ranking     the lowest risk after the change first, then the lower load
    5 action      reassign, move to another team, add an agent, hand over or escalate;
                  the ticket's own team goes first: another team is suggested only if
                  nobody in the own one lowers the risk by at least 2 points

What-if scoring shows an association, not a proven effect: the result is a
suggestion and the dispatcher decides.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import config
from .data import level_from_label
from .evaluate import risk_tier
from .features import build_features
from .workforce import Workforce, on_shift, shift_end, simulate_loads


# ---------------------------------------------------------------------------
# Steps 2-4
# ---------------------------------------------------------------------------
def find_candidates(staff: pd.DataFrame, category: str, current_agent, levels: dict) -> pd.DataFrame:
    """Agents on shift, with free capacity and skill level >= 3 in the category."""
    df = staff[(staff["status"] == "on shift") & (staff["free_capacity"] > 0) & (staff["agent_id"] != current_agent)]
    df = df.assign(skill_level=[levels.get((a, category)) for a in df["agent_id"]])
    df = df[df["skill_level"].fillna(0) >= config.MIN_SKILL_LEVEL]
    return df[["agent_id", "team_id", "teams", "skill_level", "status", "active_tickets",
               "free_capacity"]].reset_index(drop=True)


def in_team(cands: pd.DataFrame, team) -> np.ndarray:
    """True for candidates who are members of ``team`` (``teams`` lists all their teams)."""
    teams = cands["teams"] if "teams" in cands else cands["team_id"]
    return np.array([team in str(t).split(",") for t in teams], dtype=bool)


def candidate_team(cands: pd.DataFrame, current_team) -> np.ndarray:
    """Team the ticket would be in: the current one if the candidate belongs to it, else the main team."""
    return np.where(in_team(cands, current_team), current_team, cands["team_id"].to_numpy())


def what_if_snapshots(snap_row: pd.DataFrame, cands: pd.DataFrame) -> pd.DataFrame:
    """Copies of the ticket with the team and the agent replaced by each candidate."""
    if len(cands) == 0:  # nobody qualified (e.g. a new category): nothing to re-score
        return snap_row.iloc[0:0]
    rows = pd.concat([snap_row] * len(cands), ignore_index=True)
    rows["assigned_to"] = cands["agent_id"].to_numpy()
    rows["assignment_group"] = candidate_team(cands, snap_row["assignment_group"].iloc[0])
    return rows


def score_snapshots(model, snaps: pd.DataFrame, stage: int) -> np.ndarray:
    if len(snaps) == 0:
        return np.array([])
    return model.predict_proba(build_features(snaps, stage))


def rank_candidates(cands: pd.DataFrame, risk_after: np.ndarray, p_now: float) -> pd.DataFrame:
    out = cands.assign(risk_after=risk_after, gain=p_now - np.asarray(risk_after, dtype=float))
    return out.sort_values(["risk_after", "active_tickets"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 5
# ---------------------------------------------------------------------------
def _action(kind: str, reason: str, row=None, p_now: float | None = None) -> dict:
    a = {"action": kind, "reason": reason, "agent_id": None, "team_id": None, "skill_level": None,
         "status": None, "active_tickets": None, "risk_after": None, "gain": None}
    if row is not None:
        a.update({
            "agent_id": row["agent_id"],
            "team_id": row["team_id"],
            "skill_level": None if pd.isna(row.get("skill_level")) else int(row["skill_level"]),
            "status": row.get("status"),
            "active_tickets": None if pd.isna(row.get("active_tickets")) else int(row["active_tickets"]),
        })
        if "risk_after" in row and not pd.isna(row["risk_after"]):
            a["risk_after"] = round(float(row["risk_after"]), 4)
            a["gain"] = round(float(p_now - row["risk_after"]), 4)
    return a


def _hand_over(ctx: dict, staff: pd.DataFrame, levels: dict) -> dict | None:
    """If the agent's shift ends before the predicted median resolution, find the next shift."""
    me = staff[staff["agent_id"] == ctx["current_agent"]]
    if me.empty or ctx.get("q50_hours") is None:
        return None
    r = me.iloc[0]
    end = shift_end(ctx["now"], int(r["shift_start"]), int(r["shift_hours"]), r["work_days"])
    # M2 predicts the time from opening, so the clock starts at opened_at, not now.
    expected_done = ctx["opened_at"] + timedelta(hours=float(ctx["q50_hours"]))
    # Only when the rest of the work fits into one next shift: a multi-day ticket
    # simply continues with the same agent tomorrow.
    if end is None or expected_done <= end or expected_done - end > timedelta(hours=int(r["shift_hours"])):
        return None
    best, best_cov = None, 0
    for o in staff.itertuples():
        if o.agent_id == ctx["current_agent"]:
            continue
        lvl = levels.get((o.agent_id, ctx["category"]))
        if lvl is None or lvl < config.MIN_SKILL_LEVEL:
            continue
        # hours of the next shift of this agent that fall in [end, expected_done]
        cov = sum(on_shift(end + timedelta(hours=h), int(o.shift_start), int(o.shift_hours), o.work_days)
                  for h in range(0, int(min((expected_done - end).total_seconds() // 3600, 24)) + 1))
        if cov > best_cov or (cov == best_cov and best is not None and lvl > best["skill_level"]):
            best, best_cov = {"agent_id": o.agent_id, "team_id": o.team_id, "skill_level": lvl,
                              "status": o.status, "active_tickets": o.active_tickets}, cov
    if best is None or best_cov == 0:
        return None
    return _action("hand over to the next shift",
                   f"the shift of {ctx['current_agent']} ends at {end:%H:%M}, before the expected resolution; "
                   f"{best['agent_id']} covers {best_cov} h of the remaining time", best)


def choose_actions(ctx: dict, ranked: pd.DataFrame, staff: pd.DataFrame | None = None,
                   levels: dict | None = None) -> list[dict]:
    """Turn a prediction and the ranked candidates into recommended actions.

    ctx: probability, tier, priority_level, category, current_agent, current_team, q50_hours, opened_at, now
    """
    p, tier = ctx["probability"], ctx["tier"]
    high_priority = ctx.get("priority_level") in config.HIGH_PRIORITY_LEVELS
    actions: list[dict] = []
    if tier == "low" and not high_priority:
        return actions

    better = ranked[ranked["gain"] >= config.MIN_GAIN]
    main = None
    if tier in ("medium", "high"):
        team = ctx.get("current_team")
        team_known = isinstance(team, str) and team != ""
        # Without a known team every free agent counts as "same team": the ticket is simply assigned.
        same = better[in_team(better, team)] if team_known else better
        if len(same):
            main = same.iloc[0]
            kind = "reassign" if tier == "high" else "suggest a better agent"
            actions.append(_action(kind, f"{tier} risk; {main['agent_id']} has skill {int(main['skill_level'])} "
                                         f"in {ctx['category']} and is free", main, p))
        elif len(better):
            main = better.iloc[0]
            actions.append(_action("move to another team", f"{tier} risk and no better free agent in "
                                   f"{ctx.get('current_team')}; best free agent is in {main['team_id']}", main, p))
        if tier == "high":
            if len(ranked) == 0:
                actions.append(_action("escalate", "high risk and no free agent with skill 3 or higher"))
            elif main is None:
                actions.append(_action("escalate", "high risk and no free agent lowers it"))
            else:
                actions.append(_action("inform team lead", "high risk; reassignment suggested"))

    if high_priority:
        used = {a["agent_id"] for a in actions if a["agent_id"]}
        support = ranked[~ranked["agent_id"].isin(used | {ctx.get("current_agent")})]
        if len(support):
            actions.append(_action("add a supporting agent", "priority High or Critical: two agents from the start",
                                   support.iloc[0], p))
            risk_with_main = float(main["risk_after"]) if main is not None else p
            if risk_with_main > config.RISK_HIGH and len(support) > 1:
                actions.append(_action("add a third agent", "risk stays above 40% with two agents",
                                       support.iloc[1], p))
        elif not any(a["action"] == "escalate" for a in actions):
            actions.append(_action("escalate", "priority High or Critical and no free agent with skill 3 or higher"))

    if staff is not None and levels is not None and tier != "low":
        h = _hand_over(ctx, staff, levels)
        if h is not None:
            actions.append(h)
    return actions


# ---------------------------------------------------------------------------
# Online use
# ---------------------------------------------------------------------------
class Recommender:
    """Prediction + decision for one ticket. Used by the API."""

    def __init__(self, breach_models: dict, quantile_models: dict, workforce: Workforce | None):
        self.breach_models = breach_models
        self.quantile_models = quantile_models
        self.workforce = workforce

    def predict(self, snap: pd.DataFrame, stage: int, with_factors: bool = True) -> dict:
        from .explain import top_factors

        model = self.breach_models[stage]
        X = build_features(snap, stage)
        p = float(model.predict_proba(X)[0])
        q = self.quantile_models[stage].predict_hours(X).iloc[0]
        out = {
            "stage": stage,
            "breach_probability": round(p, 4),
            "risk_tier": str(risk_tier([p])[0]),
            "resolution_hours": {"q10": round(float(q["q10"]), 1), "q50": round(float(q["q50"]), 1),
                                 "q90": round(float(q["q90"]), 1)},
            "top_factors": [],
        }
        if with_factors and getattr(model, "explainable", False):
            contrib, _ = model.contributions(X)
            out["top_factors"] = top_factors(contrib.iloc[0], X.iloc[0], k=3)
        return out

    def recommend(self, snap: pd.DataFrame, stage: int, now: datetime | None = None) -> dict:
        pred = self.predict(snap, stage)
        row = snap.iloc[0]
        now = now or pd.Timestamp(row["event_at"]).to_pydatetime()
        ctx = {
            "probability": pred["breach_probability"], "tier": pred["risk_tier"],
            "priority_level": int(level_from_label(pd.Series([row["priority"]])).iloc[0])
            if pd.notna(row["priority"]) else None,
            "category": row["category"], "current_agent": row["assigned_to"], "current_team": row["assignment_group"],
            "q50_hours": pred["resolution_hours"]["q50"], "now": now,
            "opened_at": pd.Timestamp(snap["opened_at"].iloc[0]).to_pydatetime(),
        }
        actions, n_cands = [], 0
        needs_layer = pred["breach_probability"] >= config.RISK_MEDIUM or ctx["priority_level"] in config.HIGH_PRIORITY_LEVELS
        if self.workforce is not None and needs_layer:
            staff = self.workforce.snapshot(now)
            levels = self.workforce._level
            cands = find_candidates(staff, row["category"], row["assigned_to"], levels)
            n_cands = len(cands)
            risk = score_snapshots(self.breach_models[stage], what_if_snapshots(snap.iloc[[0]], cands), stage)
            ranked = rank_candidates(cands, risk, pred["breach_probability"])
            actions = choose_actions(ctx, ranked, staff, levels)
        pred["candidates_found"] = n_cands
        pred["actions"] = actions if actions else [_action("keep", "risk is low or no action lowers it")]
        return pred


# ---------------------------------------------------------------------------
# Offline replay of the test period
# ---------------------------------------------------------------------------
def replay(breach_model, quantile_model, workforce: Workforce, table: pd.DataFrame, stage: int,
           min_risk: float = config.RISK_MEDIUM, seed: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, dict]:
    """Run the decision layer on every risky test ticket against the workforce database.

    The log cannot show what would have happened with another agent, so the
    result is a predicted risk reduction, not a measured one.
    """
    X = build_features(table, stage)
    p = breach_model.predict_proba(X)
    q50 = quantile_model.predict_hours(X)["q50"].to_numpy()
    risky = np.flatnonzero(p >= min_risk)
    agent_ids = workforce.agents["agent_id"].tolist()
    loads, breaks = simulate_loads(agent_ids, len(risky), seed)
    levels = workforce._level

    per_ticket, staffs, cand_frames = [], {}, []
    for j, i in enumerate(risky):
        row = table.iloc[i]
        now = pd.Timestamp(row["event_at"]).to_pydatetime()
        override = pd.DataFrame({"agent_id": agent_ids, "active_tickets": loads[j], "on_break": breaks[j].astype(int)})
        staff = workforce.snapshot(now, override)
        staffs[j] = staff
        cands = find_candidates(staff, row["category"], row["assigned_to"], levels)
        cands["ticket"] = j
        cand_frames.append(cands)
    cand_all = pd.concat(cand_frames, ignore_index=True) if cand_frames else pd.DataFrame(columns=["ticket"])
    if len(cand_all):
        snaps = table.iloc[risky[cand_all["ticket"].to_numpy()]].reset_index(drop=True).copy()
        snaps["assigned_to"] = cand_all["agent_id"].to_numpy()
        snaps["assignment_group"] = [t if t in str(ts).split(",") else main for t, ts, main in
                                     zip(snaps["assignment_group"], cand_all["teams"], cand_all["team_id"])]
        cand_all["risk_after"] = score_snapshots(breach_model, snaps, stage)

    by_ticket = dict(tuple(cand_all.groupby("ticket"))) if len(cand_all) else {}
    for j, i in enumerate(risky):
        row = table.iloc[i]
        cands = by_ticket.get(j, pd.DataFrame(columns=["agent_id", "team_id", "teams", "skill_level", "status",
                                                       "active_tickets", "free_capacity", "risk_after"]))
        ranked = rank_candidates(cands.drop(columns=["ticket"], errors="ignore"),
                                 cands["risk_after"].to_numpy() if len(cands) else np.array([]), float(p[i]))
        ctx = {
            "probability": float(p[i]), "tier": str(risk_tier([p[i]])[0]),
            "priority_level": level_from_label(pd.Series([row["priority"]])).iloc[0],
            "category": row["category"], "current_agent": row["assigned_to"],
            "current_team": row["assignment_group"], "q50_hours": float(q50[i]),
            "now": pd.Timestamp(row["event_at"]).to_pydatetime(),
            "opened_at": pd.Timestamp(row["opened_at"]).to_pydatetime(),
        }
        actions = choose_actions(ctx, ranked, staffs[j], levels)
        gains = [a["gain"] for a in actions if a["gain"] is not None and a["action"] in
                 ("reassign", "suggest a better agent", "move to another team")]
        per_ticket.append({
            "number": row["number"], "probability": float(p[i]), "tier": ctx["tier"],
            "priority_level": ctx["priority_level"], "breach": row.get("breach"),
            "candidates": len(cands), "best_risk_after": float(ranked["risk_after"].min()) if len(ranked) else np.nan,
            "drop_in_risk": max(gains) if gains else 0.0,
            "has_lowering_action": bool(gains and max(gains) >= config.MIN_GAIN),
            "escalated": any(a["action"] == "escalate" for a in actions),
            "actions": "; ".join(a["action"] for a in actions) or "keep",
        })
    res = pd.DataFrame(per_ticket)
    if res.empty:
        return res, {"tickets_replayed": 0}
    summary = {
        "stage": stage,
        "test_tickets": int(len(table)),
        "tickets_replayed": int(len(res)),
        "share_replayed": float(len(res) / len(table)),
        "share_with_free_candidate": float((res["candidates"] > 0).mean()),
        "share_with_lowering_action": float(res["has_lowering_action"].mean()),
        "mean_drop_in_risk_all": float(res["drop_in_risk"].mean()),
        "mean_drop_in_risk_when_action": float(res.loc[res["has_lowering_action"], "drop_in_risk"].mean())
        if res["has_lowering_action"].any() else 0.0,
        "share_escalated": float(res["escalated"].mean()),
        "mean_candidates": float(res["candidates"].mean()),
    }
    for tier in ("medium", "high"):
        sub = res[res["tier"] == tier]
        summary[f"{tier}_tickets"] = int(len(sub))
        summary[f"{tier}_share_with_lowering_action"] = float(sub["has_lowering_action"].mean()) if len(sub) else 0.0
    action_counts = res["actions"].str.split("; ").explode().value_counts()
    summary["action_counts"] = {str(k): int(v) for k, v in action_counts.items()}
    return res, summary
