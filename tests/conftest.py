"""Test set-up: a small SYNTHETIC log and the full pipeline run on it once.

The environment variables are set before ``sla`` is imported, so the tests
never touch data/, models/ or reports/ of the repository.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="sla_tests_"))
os.environ.update(
    SLA_RAW_LOG=str(TMP / "synthetic_log.csv"),
    SLA_PROCESSED_DIR=str(TMP / "processed"),
    SLA_MODELS_DIR=str(TMP / "models"),
    SLA_REPORTS_DIR=str(TMP / "reports"),
    SLA_WORKFORCE_DB=str(TMP / "models" / "workforce.sqlite"),
    SLA_INCIDENTS_DB=str(TMP / "app" / "incidents.sqlite"),
)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pytest  # noqa: E402

from make_synthetic_log import make_log  # noqa: E402


@pytest.fixture(scope="session")
def raw_log():
    df = make_log(n_incidents=1500, seed=1)
    df.to_csv(os.environ["SLA_RAW_LOG"], index=False)
    return df


@pytest.fixture(scope="session")
def pipeline_done(raw_log):
    """Run prepare -> train -> workforce -> queue -> lists once for all tests that need artifacts."""
    from sla import pipeline

    pipeline.prepare()
    pipeline.train()
    pipeline.workforce()
    pipeline.queue()
    pipeline.lists()
    return True


@pytest.fixture(scope="session")
def clean_log(raw_log):
    from sla.data import load_clean_log

    return load_clean_log()
