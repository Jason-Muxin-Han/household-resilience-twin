"""Shared pytest fixtures: offline calibrated twin, CRN scenario bank and small solver studies."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import pytest

from resilience_twin.config import SimulationConfig
from resilience_twin.pipeline import build_twin
from resilience_twin.scenarios import ScenarioBank


@pytest.fixture(scope="session")
def twin():
    return build_twin(months=60, allow_download=False)


@pytest.fixture(scope="session")
def bank(twin):
    return ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=128, T=60, seed=2026)


@pytest.fixture(scope="session")
def small_sp_study(twin):
    from resilience_twin.stochastic_programming import run_two_stage_study
    return run_two_stage_study(twin, archetype_id=3, horizon_months=6, S=8, seed=321)
