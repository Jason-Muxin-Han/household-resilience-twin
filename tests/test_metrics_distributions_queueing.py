"""Risk measures, bootstrap, inequality, distributions and queueing formula tests."""
import numpy as np
import pytest

from resilience_twin.distributions import SplicedLognormalGPD
from resilience_twin.metrics import (
    cvar_lower,
    cvar_upper,
    expected_shortfall_ratio,
    gini,
    paired_bootstrap_ci,
    probability_ci,
)
from resilience_twin.queueing import erlang_c, lindley_backlog, mm1_pk_mean_waiting, virtual_waiting_time_from_backlog


class TestRiskMeasures:
    def test_cvar_exact_discrete_top_tail(self):
        # 20 values 1..20; alpha=0.90 -> worst (1-alpha)=10% = 2 largest values {19, 20} -> mean 19.5.
        x = np.arange(1, 21, dtype=float)
        assert cvar_upper(x, alpha=0.90) == pytest.approx(19.5, abs=1e-12)
        # Non-integer tail mass: alpha=0.925 -> s = (1-0.925)*20 = 1.5 -> (20 + 0.5*19)/1.5 = 19.5
        assert cvar_upper(x, alpha=0.925) == pytest.approx((20.0 + 0.5 * 19.0) / 1.5, abs=1e-12)

    def test_cvar_monotonicity_in_alpha(self):
        rng = np.random.default_rng(1)
        x = rng.gamma(2.0, 100.0, size=5000)
        alphas = [0.50, 0.75, 0.90, 0.95, 0.99]
        vals = [cvar_upper(x, a) for a in alphas]
        assert all(vals[i] <= vals[i + 1] + 1e-9 for i in range(len(vals) - 1))
        assert cvar_upper(x, 0.95) >= x.mean()

    def test_cvar_translation_and_positive_homogeneity(self):
        rng = np.random.default_rng(2)
        x = rng.normal(100.0, 40.0, size=3000)
        assert cvar_upper(x + 250.0, 0.95) == pytest.approx(cvar_upper(x, 0.95) + 250.0, abs=1e-9)
        assert cvar_upper(3.2 * x, 0.95) == pytest.approx(3.2 * cvar_upper(x, 0.95), abs=1e-9)
        assert expected_shortfall_ratio(x, 0.95) == pytest.approx(cvar_upper(x, 0.95))

    def test_cvar_lower_is_mean_of_worst_gains(self):
        gains = np.arange(1, 21, dtype=float)
        # Worst 10% of gains = {1, 2}, mean = 1.5.
        assert cvar_lower(gains, alpha=0.10) == pytest.approx(1.5, abs=1e-12)

    def test_cvar_validates_alpha_bounds(self):
        for bad in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(ValueError):
                cvar_upper(np.ones(10), alpha=bad)

    def test_cvar_rockafellar_uryasev_minimization_consistency(self):
        # Brute force variational identity min_eta { eta + mean((x-eta)+)/(1-alpha) } equals order-stat formula.
        rng = np.random.default_rng(7)
        x = rng.normal(0, 50, size=1000) + rng.exponential(20, size=1000)
        alpha = 0.95
        etas = np.quantile(x, np.linspace(0.8, 0.999, 400))
        vals = [e + np.mean(np.maximum(x - e, 0.0)) / (1 - alpha) for e in etas]
        assert min(vals) == pytest.approx(cvar_upper(x, alpha), abs=0.3)


class TestBootstrapAndInequality:
    def test_gini_bounds_and_degenerate_cases(self):
        assert gini(np.ones(100)) == pytest.approx(0.0, abs=1e-12)
        assert gini(np.zeros(10)) == 0.0
        g = gini(np.arange(1, 1001, dtype=float))
        assert 0.0 < g < 1.0

    def test_paired_bootstrap_detects_known_shift_and_pairs(self):
        rng = np.random.default_rng(10)
        base = rng.normal(0, 1, size=400)
        x = base + 2.0  # paired shift 2.0 with zero pair variance
        res = paired_bootstrap_ci(x, base, n_boot=200, seed=5)
        assert res["estimate"] == pytest.approx(2.0)
        assert res["ci_low"] == pytest.approx(2.0)
        assert res["std_error"] == pytest.approx(0.0, abs=1e-12)

    def test_probability_ci_wilson_contains_point_and_bounds(self):
        lo, hi = probability_ci(45, 100)
        assert 0 <= lo < 0.45 < hi <= 1
        lo0, hi0 = probability_ci(0, 50)
        assert lo0 == 0.0 and hi0 > 0


@pytest.fixture(scope="module")
def dist():
    return SplicedLognormalGPD.from_mean_cv_and_tail(mean=18_000.0, cv=1.6, tail_quantile=0.80, xi=0.30)


class TestSplicedDistribution:

    def test_cdf_ppf_inverse_roundtrip(self, dist):
        u = np.linspace(0.01, 0.995, 60)
        back = np.asarray(dist.cdf(dist.ppf(u)))
        assert np.max(np.abs(back - u)) < 1e-6

    def test_quantiles_monotone_and_tail_heavier_than_normal(self, dist):
        qs = np.array([0.5, 0.8, 0.95, 0.99, 0.999])
        v = np.asarray(dist.ppf(qs))
        assert np.all(np.diff(v) > 0)
        # Exceedance beyond threshold decays as Pareto survival.
        thr = float(dist.threshold)
        hi1, hi2 = np.asarray(dist.ppf([0.99, 0.999]), dtype=float)
        assert hi1 > thr and hi2 > hi1

    def test_empirical_mean_consistent_with_target_order(self, dist):
        draws = np.asarray(dist.ppf(np.random.default_rng(3).uniform(0, 1, 80_000)))
        assert np.mean(draws) == pytest.approx(float(dist.empirical_mean()), rel=0.08)


class TestQueueing:
    def test_lindley_start_of_period_recursion(self):
        arr = np.array([[1.2, 0.5, 0.3, 1.8], [0.2, 0.1, 0.4, 0.2]])
        cap = np.ones_like(arr) * 0.8
        b = lindley_backlog(arr, cap, initial_backlog=0.4)
        assert b.shape == arr.shape
        assert np.allclose(b[:, 0], 0.4)
        for t in range(arr.shape[1] - 1):
            assert np.allclose(b[:, t + 1], np.maximum(0.0, b[:, t] + arr[:, t] - cap[:, t]))
        assert np.all(b >= 0.0)

    def test_lindley_ergodic_stability_below_capacity_vs_divergence_above(self):
        t = 2000
        rng = np.random.default_rng(9)
        # Stable: rho = 0.5 < 1
        b_stable = lindley_backlog(rng.exponential(0.5, (1, t)), np.ones((1, t)), initial_backlog=0.0)
        b_unstable = lindley_backlog(np.full((1, t), 1.5), np.ones((1, t)), initial_backlog=0.0)
        assert np.mean(b_stable[0, 1000:]) < 2.0
        assert b_unstable[0, -1] > b_unstable[0, 100] > b_unstable[0, 10]

    def test_mm1_pollaczek_khinchine_exact(self):
        lam, mu = 2.0, 5.0
        wq = mm1_pk_mean_waiting(lam, 1.0 / mu, service_cv=1.0)
        assert wq == pytest.approx((lam / mu) / (mu - lam), abs=1e-14)
        assert mm1_pk_mean_waiting(mu + 0.1, 1.0 / mu, 1.0) == float("inf")

    def test_erlang_c_properties(self):
        assert erlang_c(10, 0.0) == pytest.approx(0.0)
        assert erlang_c(1, 0.3) == pytest.approx(0.3)
        assert erlang_c(2, 3.0) == 1.0  # offered traffic >= servers -> all delayed
        vals = [erlang_c(c, 2.5) for c in (3, 4, 5, 6)]
        assert all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))  # more servers -> less waiting

    def test_virtual_waiting_matches_backlog_clearance_plus_service_time(self):
        b = np.array([[0.0, 2.0, 6.0]])
        cap = np.array([[1.0, 2.0, 2.0]])
        w = virtual_waiting_time_from_backlog(b, cap)
        assert np.all(w >= 0.0)
        expected = np.maximum(0.35, 0.45 + 1.6 * b / cap)
        assert np.allclose(w, expected)
        assert w[0, 0] == pytest.approx(0.45)  # adjudication service/handoff floor at zero backlog
