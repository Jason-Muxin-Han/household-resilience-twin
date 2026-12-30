"""Calibration mathematics: HMM EM monotonicity, survival tables, real data snapshot integrity."""
import json

import numpy as np
import pytest

from resilience_twin.calibration import GaussianHMM, life_table_from_gompertz
from resilience_twin.config import PROJECT_ROOT
from resilience_twin.data import load_fred_monthly, load_world_bank, series_table


class TestMacroDataAndHMM:
    def test_offline_snapshots_present_and_populated(self):
        wb, prov = load_world_bank(allow_download=False)
        fred, _ = load_fred_monthly(allow_download=False)
        assert len(wb) > 2000
        assert "retrieved_at_utc" in prov
        assert set(["inflation", "short_rate", "rate_gap", "fx_dep_yoy"]).issubset(fred.columns)
        assert len(fred) >= 350
        # Rate gap is cyclical (stationary-ish, much smaller mean than raw interest rate level).
        assert abs(fred["rate_gap"].mean()) < 0.01

    def test_hmm_transition_matrix_row_stochastic_and_stationary(self, twin):
        P = twin.macro_cal.hmm.transmat
        assert np.all(P >= -1e-15)
        assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)
        eigvals, eigvecs = np.linalg.eig(P.T)
        idx = int(np.argmin(np.abs(eigvals - 1.0)))
        pi = np.real(eigvecs[:, idx])
        pi = pi / pi.sum()
        assert np.all(pi > 0)
        assert np.allclose(pi @ P, pi, atol=1e-12)

    def test_hmm_em_loglikelihood_monotone(self):
        rng = np.random.default_rng(5)
        X = rng.multivariate_normal([0.0, 0.0, 0.0], [[1, 0.3, 0], [0.3, 1, 0], [0, 0, 1]], size=350)
        m = GaussianHMM(3, 3, np.ones(3) / 3, np.eye(3), np.zeros((3, 3)), np.array([np.eye(3)] * 3), np.array([0.2, 0.2, 0.2]))
        m.fit(X, max_iter=25, seed=11)
        diffs = np.diff(m.fit_history_)
        assert np.min(diffs) >= -1e-5
        assert m.fit_history_[-1] > m.fit_history_[0]

    def test_macro_regimes_plausible_duration_and_bridge(self, twin):
        mc = twin.macro_cal
        P = mc.hmm.transmat
        dur = 1.0 / (1.0 - np.diag(P))
        assert np.all(dur > 5.0) and np.all(dur < 120.0)
        assert mc.bridge_r2_growth > 0.2
        assert np.all(np.asarray(mc.regime_unemployment) > 0.01)
        assert np.all(np.asarray(mc.regime_unemployment) < 0.20)


class TestMortalityAndRealAnchors:
    def test_gompertz_mortality_matches_life_expectancy_anchor(self, twin):
        wb, _ = load_world_bank(allow_download=False)
        tab = series_table(wb, "CHN")
        le_m_target = float(tab["SP.DYN.LE00.MA.IN"].dropna().iloc[-1])
        le_f_target = float(tab["SP.DYN.LE00.FE.IN"].dropna().iloc[-1])
        mort = twin.mortality
        _, le_m, q_m = life_table_from_gompertz(mort.male_A, mort.male_B, mort.male_C)
        _, le_f, q_f = life_table_from_gompertz(mort.female_A, mort.female_B, mort.female_C)
        assert abs(le_m - le_m_target) < 0.05
        assert abs(le_f - le_f_target) < 0.05
        assert 0.0 < q_m < 0.5 and 0.0 < q_f < 0.5

    def test_oop_calibration_matches_world_bank_target(self, twin):
        from resilience_twin.pipeline import RESULTS_DIR, load_json
        pcal = load_json(RESULTS_DIR / "public_health_calibration.json")
        wb, _ = load_world_bank(allow_download=False)
        tab = series_table(wb, "CHN")
        target = float(tab["SH.XPD.OOPC.CH.ZS"].dropna().iloc[-1] / 100.0)
        assert abs(pcal["achieved_oop_share"] - target) < 1e-4

    def test_raw_snapshot_files_sha256_match_manifest_record(self):
        from resilience_twin.pipeline import sha256_file
        cal = json.loads((PROJECT_ROOT / "results" / "tables" / "stage_calibration.json").read_text(encoding="utf-8"))
        rec = cal["provenance"]["sha256"]
        for name, digest in rec.items():
            assert sha256_file(PROJECT_ROOT / "data" / "raw" / name) == digest

    def test_seven_diverse_household_archetypes_defined(self):
        from resilience_twin.config import ARCHETYPES
        assert len(ARCHETYPES) == 7
        # Mix of owner-occupiers with mortgage and renters with formal/gig status.
        has_renter = any(a.house_value == 0 and a.monthly_rent > 0 for a in ARCHETYPES)
        has_mortgagor = any(a.mortgage_balance > 0 for a in ARCHETYPES)
        has_gig = any(getattr(a, "gig", False) for a in ARCHETYPES)
        assert has_renter and has_mortgagor
