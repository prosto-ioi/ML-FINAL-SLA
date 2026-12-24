"""Skill formula, shift logic and the action rules of the decision layer."""
from datetime import datetime

import numpy as np
import pandas as pd

from sla import config
from sla.decision import choose_actions, rank_candidates
from sla.skills import skill_table
from sla.workforce import on_shift, shift_end, status_label


def test_skill_formula_and_levels():
    rows = []
    # category with 6 agents; agent k has k breaches out of 20 tickets
    for k in range(6):
        rows += [{"final_assigned_to": f"A{k}", "final_category": "C", "breach": int(i < k * 3)} for i in range(20)]
    t = pd.DataFrame(rows)
    sk = skill_table(t).set_index("agent_id")
    p_c = t["breach"].mean()
    m = config.SKILL_SMOOTHING_M
    a3 = sk.loc["A3"]
    assert np.isclose(a3["skill_rate"], (a3["b"] + m * p_c) / (a3["n"] + m))
    assert sk.loc["A0", "level"] == 5 and sk.loc["A5", "level"] == 1
    assert sk["level"].between(1, 5).all()


def test_shift_crossing_midnight():
    # shift 20:00-05:00 on every day
    assert on_shift(datetime(2016, 5, 3, 2, 0), 20, 9, "0,1,2,3,4,5,6")
    assert not on_shift(datetime(2016, 5, 3, 12, 0), 20, 9, "0,1,2,3,4,5,6")
    assert shift_end(datetime(2016, 5, 3, 2, 0), 20, 9, "0,1,2,3,4,5,6") == datetime(2016, 5, 3, 5, 0)
    assert status_label(True, False, 8, 8) == "busy"
    assert status_label(False, False, 0, 8) == "off shift"


def _ranked(p_now, risks, teams):
    c = pd.DataFrame({"agent_id": [f"R{i}" for i in range(len(risks))], "team_id": teams,
                      "skill_level": [5] * len(risks), "status": ["on shift"] * len(risks),
                      "active_tickets": [1] * len(risks), "free_capacity": [7] * len(risks)})
    return rank_candidates(c, np.array(risks), p_now)


def _ctx(p, tier, prio=3):
    return {"probability": p, "tier": tier, "priority_level": prio, "category": "C",
            "current_agent": "R99", "current_team": "G1", "q50_hours": 5.0,
            "opened_at": datetime(2016, 5, 3, 10), "now": datetime(2016, 5, 3, 10)}


def test_low_risk_no_action():
    assert choose_actions(_ctx(0.1, "low"), _ranked(0.1, [0.05], ["G1"])) == []


def test_medium_risk_soft_suggestion_in_same_team():
    acts = choose_actions(_ctx(0.3, "medium"), _ranked(0.3, [0.2, 0.1], ["G1", "G2"]))
    assert acts[0]["action"] == "suggest a better agent" and acts[0]["team_id"] == "G1"


def test_high_risk_moves_team_when_no_one_free_in_team():
    acts = choose_actions(_ctx(0.7, "high"), _ranked(0.7, [0.4], ["G2"]))
    kinds = [a["action"] for a in acts]
    assert kinds[0] == "move to another team" and "inform team lead" in kinds


def test_high_risk_without_candidates_escalates():
    empty = _ranked(0.7, [], [])
    acts = choose_actions(_ctx(0.7, "high"), empty)
    assert [a["action"] for a in acts] == ["escalate"]


def test_high_priority_gets_two_agents():
    acts = choose_actions(_ctx(0.9, "high", prio=1), _ranked(0.9, [0.6, 0.7, 0.8], ["G1", "G1", "G1"]))
    kinds = [a["action"] for a in acts]
    assert "add a supporting agent" in kinds
    assert "add a third agent" in kinds  # risk stays above 40% with the best agent


def test_tiny_gain_is_not_a_reason_to_move():
    acts = choose_actions(_ctx(0.3, "medium"), _ranked(0.3, [0.295], ["G1"]))
    assert acts == []


def test_hand_over_counts_the_predicted_time_from_opening():
    """M2 predicts hours from opening; the time already spent must not be added twice."""
    week = "0,1,2,3,4,5,6"
    staff = pd.DataFrame({"agent_id": ["R99", "R1"], "team_id": ["G1", "G1"], "status": ["on shift", "off shift"],
                          "active_tickets": [1, 0], "shift_start": [8, 17], "shift_hours": [9, 9],
                          "work_days": [week, week]})
    levels = {("R1", "C"): 5}
    kinds = lambda ctx: [a["action"] for a in choose_actions(ctx, _ranked(0.7, [0.4], ["G1"]), staff, levels)]
    # now 16:00, shift ends 17:00, 10 h predicted from opening
    base = {**_ctx(0.7, "high"), "now": datetime(2016, 5, 3, 16), "q50_hours": 10.0}
    # opened at 15:00 -> done at 01:00, after the shift: hand over
    assert "hand over to the next shift" in kinds({**base, "opened_at": datetime(2016, 5, 3, 15)})
    # opened at 06:00 -> done at 16:00, within the shift: no hand-over
    assert "hand over to the next shift" not in kinds({**base, "opened_at": datetime(2016, 5, 3, 6)})
