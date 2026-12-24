"""Workforce database: teams, agents, skills, shifts, status and load (SQLite).

Real, from the training period of the log:
* which team every agent works in (the group they handled most tickets for);
* the skill level of every agent in every category (see ``skills.py``).

Synthetic - the log says nothing about schedules:
* the shift is the nine-hour window in which the agent was most active,
  on the weekdays the agent usually worked;
* the current load (active tickets) and breaks are simulated.

Synthetic data is used only by the decision layer and never enters model
training, so the model metrics do not depend on it.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
    team_id TEXT PRIMARY KEY,
    train_tickets INTEGER,
    n_agents INTEGER
);
CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY,
    team_id TEXT REFERENCES teams(team_id),
    train_tickets INTEGER,
    shift_start INTEGER,     -- hour 0-23
    shift_hours INTEGER,
    work_days TEXT,          -- e.g. "0,1,2,3,4" (Monday = 0)
    capacity INTEGER
);
CREATE TABLE IF NOT EXISTS team_members (
    agent_id TEXT REFERENCES agents(agent_id),
    team_id TEXT REFERENCES teams(team_id),
    PRIMARY KEY (agent_id, team_id)
);
CREATE TABLE IF NOT EXISTS skills (
    agent_id TEXT,
    category TEXT,
    n INTEGER,
    b INTEGER,
    category_rate REAL,
    skill_rate REAL,
    level INTEGER,
    PRIMARY KEY (agent_id, category)
);
CREATE TABLE IF NOT EXISTS status (
    agent_id TEXT PRIMARY KEY REFERENCES agents(agent_id),
    active_tickets INTEGER,
    on_break INTEGER,
    updated_at TEXT
);
"""


# ---------------------------------------------------------------------------
# Building the database
# ---------------------------------------------------------------------------
def _best_shift_start(hours: np.ndarray, length: int = config.SHIFT_HOURS) -> int:
    counts = np.bincount(hours.astype(int), minlength=24)
    windows = [counts[[(h + k) % 24 for k in range(length)]].sum() for h in range(24)]
    return int(np.argmax(windows))


def select_workforce(train_log: pd.DataFrame, n_teams: int = config.N_TEAMS,
                     n_agents: int = config.N_AGENTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Agents with their main team, and all (agent, team) memberships.

    With our resolver map (the normal case): every agent of the map; the main
    team is the primary group of the agent's busiest original resolver, and a
    virtual agent is a member of every team its pooled resolvers worked in.
    Without the map (synthetic test log): the busiest teams and agents of the
    training period, one team per agent.
    """
    ev = train_log.dropna(subset=["assigned_to", "assignment_group"])
    tickets = ev.groupby("assigned_to")["number"].nunique()
    if config.RESOLVER_MAP.exists():
        rm = pd.read_csv(config.RESOLVER_MAP)
        main = (rm.sort_values("incidents", ascending=False).groupby("new_resolver").head(1)
                .set_index("new_resolver")["primary_group"])
        agents = pd.DataFrame({"team_id": main, "train_tickets": tickets.reindex(main.index).fillna(0).astype(int)})
        members = rm[["new_resolver", "primary_group"]].drop_duplicates()
        members.columns = ["agent_id", "team_id"]
    else:
        home = ev.groupby("assigned_to")["assignment_group"].agg(lambda s: s.value_counts().index[0])
        agents = pd.DataFrame({"team_id": home, "train_tickets": tickets})
        team_volume = agents.groupby("team_id")["train_tickets"].sum().sort_values(ascending=False)
        pool = agents[agents["team_id"].isin(team_volume.index[:n_teams])].sort_values("train_tickets",
                                                                                       ascending=False)
        first = pool.groupby("team_id").head(1)  # the busiest agent of every team first
        agents = pd.concat([first, pool.drop(first.index)]).head(max(n_agents, len(first)))
        members = None
    agents = agents.sort_values("train_tickets", ascending=False)
    agents.index.name = "agent_id"
    agents = agents.reset_index()
    if members is None:
        members = agents[["agent_id", "team_id"]]
    return agents, members.reset_index(drop=True)


def agent_shifts(train_log: pd.DataFrame, agent_ids) -> pd.DataFrame:
    ev = train_log[train_log["assigned_to"].isin(agent_ids)].dropna(subset=["sys_updated_at"])
    rows = []
    for agent, grp in ev.groupby("assigned_to"):
        start = _best_shift_start(grp["sys_updated_at"].dt.hour.to_numpy())
        day_share = grp["sys_updated_at"].dt.weekday.value_counts(normalize=True)
        days = sorted(int(d) for d in day_share[day_share >= 0.05].index) or [0, 1, 2, 3, 4]
        rows.append({"agent_id": agent, "shift_start": start, "shift_hours": config.SHIFT_HOURS,
                     "work_days": ",".join(map(str, days))})
    return pd.DataFrame(rows)


def build_workforce_db(train_log: pd.DataFrame, skills: pd.DataFrame, path: Path | str = config.WORKFORCE_DB,
                       seed: int = config.RANDOM_STATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    agents, members = select_workforce(train_log)
    agents = agents.merge(agent_shifts(train_log, agents["agent_id"]), on="agent_id", how="left")
    agents["shift_start"] = agents["shift_start"].fillna(9).astype(int)
    agents["shift_hours"] = config.SHIFT_HOURS
    agents["work_days"] = agents["work_days"].fillna("0,1,2,3,4")
    agents["capacity"] = config.AGENT_CAPACITY
    team_ids = (pd.read_csv(config.GROUP_MAP)["new_group"].unique() if config.GROUP_MAP.exists()
                else members["team_id"].unique())
    team_tickets = train_log.groupby("assignment_group")["number"].nunique()
    teams = pd.DataFrame({"team_id": team_ids})
    teams["train_tickets"] = teams["team_id"].map(team_tickets).fillna(0).astype(int)
    teams["n_agents"] = teams["team_id"].map(members.groupby("team_id").size()).fillna(0).astype(int)
    sk = skills[skills["agent_id"].isin(agents["agent_id"])]
    rng = np.random.default_rng(seed)
    status = pd.DataFrame({
        "agent_id": agents["agent_id"],
        "active_tickets": np.minimum(rng.poisson(config.MEAN_ACTIVE_TICKETS, len(agents)), config.AGENT_CAPACITY),
        "on_break": (rng.random(len(agents)) < config.BREAK_PROBABILITY).astype(int),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    })
    with sqlite3.connect(path) as con:
        con.executescript(SCHEMA)
        teams.to_sql("teams", con, if_exists="append", index=False)
        agents[["agent_id", "team_id", "train_tickets", "shift_start", "shift_hours", "work_days", "capacity"]].to_sql(
            "agents", con, if_exists="append", index=False)
        members.to_sql("team_members", con, if_exists="append", index=False)
        sk.to_sql("skills", con, if_exists="append", index=False)
        status.to_sql("status", con, if_exists="append", index=False)
    return path


# ---------------------------------------------------------------------------
# Reading and updating
# ---------------------------------------------------------------------------
def on_shift(now: datetime, start: int, hours: int, days: str) -> bool:
    """True if ``now`` falls inside the agent's shift (shifts may cross midnight)."""
    work_days = {int(d) for d in str(days).split(",") if d != ""}
    for back in (0, 1):  # a shift that started yesterday may still be running
        day = (now - timedelta(days=back)).replace(hour=start, minute=0, second=0, microsecond=0)
        if day.weekday() in work_days and day <= now < day + timedelta(hours=hours):
            return True
    return False


def shift_end(now: datetime, start: int, hours: int, days: str) -> datetime | None:
    """End of the shift that is running at ``now`` (None if off shift)."""
    work_days = {int(d) for d in str(days).split(",") if d != ""}
    for back in (0, 1):
        day = (now - timedelta(days=back)).replace(hour=start, minute=0, second=0, microsecond=0)
        if day.weekday() in work_days and day <= now < day + timedelta(hours=hours):
            return day + timedelta(hours=hours)
    return None


def status_label(is_on_shift: bool, on_break: bool, active: int, capacity: int) -> str:
    if not is_on_shift:
        return "off shift"
    if on_break:
        return "on a break"
    if active >= capacity:
        return "busy"
    return "on shift"


class Workforce:
    """Thin layer over the SQLite database."""

    def __init__(self, path: Path | str = config.WORKFORCE_DB):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"workforce database not found: {self.path}")
        self.reload()

    def _query(self, sql: str, params=()) -> pd.DataFrame:
        with sqlite3.connect(self.path) as con:
            return pd.read_sql_query(sql, con, params=params)

    def reload(self) -> None:
        self.agents = self._query("SELECT * FROM agents")
        self.skills = self._query("SELECT * FROM skills")
        self.teams = self._query("SELECT * FROM teams")
        members = self._query("SELECT * FROM team_members")
        teams_of = members.groupby("agent_id")["team_id"].agg(lambda t: ",".join(sorted(t)))
        self.agents["teams"] = self.agents["agent_id"].map(teams_of).fillna(self.agents["team_id"])
        self._level = {(r.agent_id, r.category): int(r.level) for r in self.skills.itertuples()}

    def status_table(self) -> pd.DataFrame:
        return self._query("SELECT * FROM status")

    def level(self, agent_id: str, category: str) -> int | None:
        return self._level.get((agent_id, category))

    def snapshot(self, now: datetime, loads: pd.DataFrame | None = None) -> pd.DataFrame:
        """All agents with their status at ``now``.

        ``loads`` (agent_id, active_tickets, on_break) overrides the stored
        status; the replay uses it to simulate a different load per ticket.
        """
        df = self.agents.merge(loads if loads is not None else self.status_table(), on="agent_id", how="left")
        df["active_tickets"] = df["active_tickets"].fillna(0).astype(int)
        df["on_break"] = df["on_break"].fillna(0).astype(int)
        df["is_on_shift"] = [on_shift(now, int(s), int(h), d)
                             for s, h, d in zip(df["shift_start"], df["shift_hours"], df["work_days"])]
        df["status"] = [status_label(o, bool(b), int(a), int(c))
                        for o, b, a, c in zip(df["is_on_shift"], df["on_break"], df["active_tickets"], df["capacity"])]
        df["free_capacity"] = (df["capacity"] - df["active_tickets"]).clip(lower=0)
        return df

    def directory(self, now: datetime, team: str | None = None, category: str | None = None) -> pd.DataFrame:
        df = self.snapshot(now)
        if team:
            df = df[df["teams"].str.split(",").apply(lambda t: team in t)]
        if category:
            df = df.assign(skill_level=[self.level(a, category) for a in df["agent_id"]])
        return df

    def change_load(self, agent_id: str, delta: int) -> dict:
        with sqlite3.connect(self.path) as con:
            cur = con.execute("SELECT active_tickets FROM status WHERE agent_id = ?", (agent_id,))
            row = cur.fetchone()
            if row is None:
                raise KeyError(agent_id)
            capacity = int(self.agents.loc[self.agents["agent_id"] == agent_id, "capacity"].iloc[0])
            new = int(min(max(row[0] + delta, 0), capacity + 5))
            con.execute("UPDATE status SET active_tickets = ?, updated_at = ? WHERE agent_id = ?",
                        (new, datetime.now().isoformat(timespec="seconds"), agent_id))
        return {"agent_id": agent_id, "active_tickets": new, "capacity": capacity}


def simulate_loads(agent_ids, n_draws: int, seed: int = config.RANDOM_STATE) -> np.ndarray:
    """Random load and break flags for the replay: arrays of shape (n_draws, n_agents)."""
    rng = np.random.default_rng(seed)
    loads = np.minimum(rng.poisson(config.MEAN_ACTIVE_TICKETS, (n_draws, len(agent_ids))), config.AGENT_CAPACITY)
    breaks = rng.random((n_draws, len(agent_ids))) < config.BREAK_PROBABILITY
    return loads, breaks
