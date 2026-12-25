"""Project-wide settings.

Every number that the methodology fixes (thresholds, smoothing constant,
train/test share, workforce size) lives here, so the code, the notebooks and
the service read the same values.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]

# The raw event log can be moved with an environment variable; the tests use
# this to point the pipeline at a small synthetic log.
RAW_LOG = Path(os.environ.get("SLA_RAW_LOG", ROOT / "data" / "incident_event_log_processed.csv"))
PROCESSED_DIR = Path(os.environ.get("SLA_PROCESSED_DIR", ROOT / "data" / "processed"))
MODELS_DIR = Path(os.environ.get("SLA_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.environ.get("SLA_REPORTS_DIR", ROOT / "reports"))
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
WORKFORCE_DB = Path(os.environ.get("SLA_WORKFORCE_DB", MODELS_DIR / "workforce.sqlite"))

# Our workforce mapping (made by the team, committed to git):
# 78 original groups -> 24 teams (small groups merged into Team 24),
# 234 original resolvers -> 60 agents (45 real + 15 virtual agents that pool rare resolvers).
GROUP_MAP = Path(os.environ.get("SLA_GROUP_MAP", ROOT / "data" / "group_map.csv"))
RESOLVER_MAP = Path(os.environ.get("SLA_RESOLVER_MAP", ROOT / "data" / "resolver_map.csv"))

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Data cleaning (section 3 of the methodology)
# --------------------------------------------------------------------------
MISSING_TOKEN = "?"
# 98-100% empty in the log; dropped right after reading.
EMPTY_COLUMNS = ["caused_by", "vendor", "cmdb_ci", "rfc", "problem_id"]
DATE_COLUMNS = ["opened_at", "sys_created_at", "sys_updated_at", "resolved_at", "closed_at"]
DATE_FORMAT = "%d/%m/%Y %H:%M"

# Final results of a ticket. They are read to build labels and are never
# used as features.
LEAKY_COLUMNS = ["closed_at", "closed_code", "resolved_by", "resolved_at", "made_sla"]

FINISHED_STATES = {"Resolved", "Closed"}

# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
# Description of the ticket, used at both stages.
CAT_FEATURES_BASE = [
    "category",
    "subcategory",
    "u_symptom",
    "location",
    "contact_type",
    "caller_id",
    "opened_by",
    "assignment_group",
    "assigned_to",
]
ORDINAL_FEATURES = ["priority_level", "impact_level", "urgency_level"]
NUM_FEATURES_BASE = [
    "open_hour",
    "open_weekday",
    "open_month",
    "open_is_weekend",
    "hours_to_assignment",
] + ORDINAL_FEATURES

# Extra information that is known only once the ticket is in progress.
CAT_FEATURES_STAGE2 = ["incident_state"]
NUM_FEATURES_STAGE2 = ["reassignment_count", "reopen_count", "sys_mod_count", "hours_spent"]

# Columns with few values: one-hot for logistic regression.
LOW_CARDINALITY = ["contact_type", "incident_state"]

STAGES = (1, 2)

# --------------------------------------------------------------------------
# Train / validation / test
# --------------------------------------------------------------------------
TEST_SHARE = 0.20  # last 20% of incidents by opening time
# Inside the training period: the last 15% is used for early stopping,
# model selection and the F1 threshold. Test data is never used for choices.
VALID_SHARE_OF_TRAIN = 0.15

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
QUANTILES = (0.10, 0.50, 0.90)
TARGET_ENCODER_CV = 5
MIN_GROUP_SIZE_BASELINE = 20  # per-category baselines fall back to global below this

LGBM_CLF_PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=3000,
    random_state=RANDOM_STATE,
    verbose=-1,
    n_jobs=2,
)
LGBM_QUANTILE_PARAMS = dict(
    objective="quantile",
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=3000,
    random_state=RANDOM_STATE,
    verbose=-1,
    n_jobs=2,
)
CATBOOST_PARAMS = dict(
    iterations=3000,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=3.0,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=RANDOM_STATE,
    verbose=False,
    thread_count=2,
    allow_writing_files=False,
)
EARLY_STOPPING_ROUNDS = 150

# --------------------------------------------------------------------------
# Decision layer (section 5 of the methodology)
# --------------------------------------------------------------------------
RISK_MEDIUM = 0.20
RISK_HIGH = 0.40
HIGH_PRIORITY_LEVELS = {1, 2}  # 1 - Critical, 2 - High -> two agents from the start

SKILL_SMOOTHING_M = 10  # skill rate = (b + m * p_c) / (n + m)
SKILL_LEVELS = 5
MIN_SKILL_LEVEL = 3  # candidate must have level 3 or higher in the category
MIN_TICKETS_FOR_SKILL_CHECK = 10  # pairs used when the levels are checked

N_TEAMS = 24
N_AGENTS = 60
SHIFT_HOURS = 9
AGENT_CAPACITY = 8  # synthetic: max active tickets per agent
BREAK_PROBABILITY = 0.08  # synthetic: share of time on a break
MEAN_ACTIVE_TICKETS = 4.0  # synthetic: average load
MIN_GAIN = 0.02  # a change must lower the predicted risk by at least 2 points

# --------------------------------------------------------------------------
# Demo queue of the web page
# --------------------------------------------------------------------------
# Real test tickets of one working day, drawn at random. The day is a typical
# one: 27% of its tickets missed the SLA, the same as in the whole test period.
QUEUE_FILE = MODELS_DIR / "queue_sample.json"
QUEUE_DAY = "2016-05-20"
QUEUE_HOURS = (8, 18)
QUEUE_SIZE = 40

# Values offered in the form of the web page, from the training period
FORM_LISTS_FILE = MODELS_DIR / "form_lists.json"
FORM_CALLERS = 100  # the log has thousands of callers: only the most frequent are listed

# --------------------------------------------------------------------------
# Incidents entered on the web page
# --------------------------------------------------------------------------
INCIDENTS_DB = Path(os.environ.get("SLA_INCIDENTS_DB", ROOT / "data" / "app" / "incidents.sqlite"))
FIRST_FORECAST_HOURS = 1  # how long the forecast made at the assignment stays in force

# --------------------------------------------------------------------------
# Monthly retraining (retrain.py)
# --------------------------------------------------------------------------
# Closed incidents in the format of the cleaned log, added to it by the pipeline
NEW_EVENTS = os.environ.get("SLA_NEW_EVENTS")
SERVICE_URL = os.environ.get("SLA_SERVICE_URL", "http://localhost:8000")
RETRAIN_LAG_DAYS = 30  # by then 90% of incidents are closed; younger ones would be mostly the quick ones
RETRAIN_MIN_NEW = 500  # about 2% of the log: fewer cannot change the models
RETRAIN_MIN_GAIN = 0.003  # ROC-AUC; two trainings on the same data differ by up to this much
