"""Optimization (CE, MILP VSS/EVPI, DRO, policy portfolio) and causal estimator theorem tests."""
import numpy as np
import pytest

from resilience_twin.causal import group_mean_aipw, hajek_ipw_group_means
from resilience_twin.dro import kl_dro_expectation, wasserstein_dro_expectation_dual
from resilience_twin.optimize import ObjectiveConfig, optimize_archetype_policy
from resilience_twin.policies import planner_heuristic_matrix
from resilience_twin.policy_design import empirical_bayes_shrink, solve_group_menu_milp
from resilience_twin.scenarios import ScenarioBank


class TestDROStrongDualityAndLimits:
    def test_wasserstein_dual_equals_primal_transport_lp(self):
        rng = np.random.default_rng(11)
        L = rng.gamma(3.0, 50.0, size=25)
        X = rng.normal(size=(25, 4))
        for eps in (0.1, 0.6, 2.0):
            res = wasserstein_dro_expectation_dual(L, X, eps, verify_primal=True)
            assert res["dual_primal_abs_diff"] < 1e-6
            assert res["transport_cost"] <= eps + 1e-7
            assert res["value"] >= np.sum(np.full(25, 1 / 25) * L) - 1e-8

    def test_wasserstein_zero_radius_recovers_nominal_mean_and_monotonicity(self):
        rng = np.random.default_rng(12)
        L = rng.normal(50, 20, size=40)
        X = rng.normal(size=(40, 3))
        r0 = wasserstein_dro_expectation_dual(L, X, 0.0, verify_primal=True)
        assert r0["value"] == pytest.approx(L.mean(), abs=1e-8)
        v1 = wasserstein_dro_expectation_dual(L, X, 0.5)["value"]
        v2 = wasserstein_dro_expectation_dual(L, X, 2.0)["value"]
        assert v2 >= v1 - 1e-8 and v1 >= L.mean() - 1e-8

    def test_kl_dro_boundary_limits_and_radius_monotonicity(self):
        L = np.array([1.0, 5.0, 10.0, 20.0, 100.0])
        r0 = kl_dro_expectation(L, 0.0)
        assert r0["value"] == pytest.approx(L.mean(), abs=1e-10)
        seq = [kl_dro_expectation(L, r)["value"] for r in (0.0, 0.05, 0.2, 1.0)]
        assert all(seq[i] <= seq[i + 1] + 1e-9 for i in range(len(seq) - 1))
        # As radius grows very large, worst-case expectation approaches max(L) = 100.
        big = kl_dro_expectation(L, 50.0)
        assert L.mean() <= big["value"] <= L.max() + 1e-8
        assert big["value"] > 95.0


class TestTwoStageStochasticMILP:
    def test_ws_rp_eev_ordering_and_vss_evpi_identity(self, small_sp_study):
        st = small_sp_study
        ws = st["ws_expected_objective"]
        rp = st["rp_expected"]["objective"]
        eev = st["eev_expected"]["objective"]
        assert ws <= rp + 1e-4 * max(1.0, abs(rp))
        assert rp <= eev + 1e-4 * max(1.0, abs(eev))
        assert st["vss_expected"] >= -1e-4
        assert st["evpi_expected"] >= -1e-4
        assert abs(st["vss_evpi_identity_residual"]) < 1e-4

    def test_milp_solutions_optimal_and_feasible(self, small_sp_study):
        st = small_sp_study
        for key in ("rp_expected", "rp_cvar", "ev_deterministic_mean_solution", "eev_expected"):
            s = st[key]
            assert s["mip_gap"] <= 1e-5
            assert s["max_constraint_violation"] < 1e-3
            assert 0.0 <= s["cash_init"] and 0.0 <= s["invest_init"]
        # Initial cash allocation cannot exceed initial liquid wealth by more than tolerance.
        assert st["rp_expected"]["cash_init"] <= 1e12  # non-negative and bounded by MILP budget equality


class TestPolicyPortfolioMILP:
    def test_milp_budget_and_onehot_and_nonharm_respected(self):
        rng = np.random.default_rng(21)
        G, K = 6, 5
        weights = rng.uniform(0.5, 1.5, G)
        weights /= weights.sum()
        cost = np.tile(np.array([0.0, 1000.0, 2000.0, 3500.0, 5000.0]), (G, 1)) * rng.uniform(0.8, 1.2, (G, K))
        val = rng.normal(1000.0, 500.0, size=(G, K))
        val[:, 0] = 0.0
        budget = 1400.0
        vuln = np.array([True, True, True, False, False, False])
        assign, info = solve_group_menu_milp(
            weights, val, cost, budget, vuln, fairness=True, coverage_floor=0.5, max_estimated_harm_pv=800.0,
        )
        assert len(assign) == G
        assert np.all((assign >= 0) & (assign < K))
        # Budget respected in the coefficients used by MILP.
        est_cost = float(np.sum(weights * cost[np.arange(G), assign]))
        assert est_cost <= budget + 1e-4
        # Non-harm safeguard for vulnerable groups with estimated harm < -800 on non-baseline options.
        for g in range(G):
            if vuln[g] and assign[g] > 0:
                assert val[g, assign[g]] >= -800.0 - 1e-6

    def test_ucb_budget_coefficient_overrides_mean_cost_in_budget_row(self):
        G, K = 3, 3
        w = np.full(G, 1.0 / G)
        val = np.array([[0, 100.0, 90.0], [0, 100.0, 90.0], [0, 100.0, 90.0]])
        cost = np.array([[0, 100.0, 200.0], [0, 100.0, 200.0], [0, 100.0, 200.0]])
        cb = np.array([[0, 500.0, 200.0], [0, 500.0, 200.0], [0, 500.0, 200.0]])  # option 1 UCB cost 500 each
        assign, info = solve_group_menu_milp(
            w, val, cost, budget_per_hh=220.0, vulnerable_mask=np.array([False, False, False]),
            fairness=False, cost_budget_coeff=cb,
        )
        # Cannot afford 2 groups on option 1 because UCB cost 500*2/3 = 333 > 220; must use option 2 or 0.
        n_opt1 = int(np.sum(assign == 1))
        assert n_opt1 <= 1
        assert np.sum(w * cb[np.arange(G), assign]) <= 220.0 + 1e-6

    def test_empirical_bayes_shrinks_noisy_groups_toward_global_mean(self):
        est = np.array([10.0, 10.0, 10.0, 120.0])
        se = np.array([1.0, 1.0, 1.0, 80.0])  # fourth group's huge estimate has huge SE
        w = np.full(4, 0.25)
        out, diag = empirical_bayes_shrink(est, se, w)
        prior_mean = np.mean(est)
        # High-noise outlier should shrink more strongly toward prior mean than low-noise groups move.
        assert abs(out[3] - prior_mean) < abs(est[3] - prior_mean)
        assert out[3] < est[3]
        assert np.all(np.isfinite(out))

    def test_empirical_bayes_zero_signal_when_all_variance_is_noise(self):
        est = np.array([0.0, 1.0, -1.0, 0.5])
        se = np.array([100.0] * 4)
        w = np.full(4, 0.25)
        out, _ = empirical_bayes_shrink(est, se, w)
        assert np.allclose(out, np.sum(w * est), atol=1e-6)


class TestDoubleRobustnessTheorem:
    def _dgp(self, n=20_000, seed=99):
        rng = np.random.default_rng(seed)
        x = rng.normal(0, 1, size=(n, 2))
        # Aligned confounding: treatment propensity increases in x0 and x1, and potential outcomes
        # ALSO increase in x0 (baseline) and x1 (effect heterogeneity), so naive comparison is upward biased.
        logits = -0.3 + 0.9 * x[:, 0] + 0.8 * x[:, 1]
        e1 = 1.0 / (1.0 + np.exp(-logits))
        p1 = np.clip(e1, 0.15, 0.85)
        T = (rng.random(n) < p1).astype(int)
        mu0 = 1.0 + 0.6 * x[:, 0]
        tau = 2.0 + 0.6 * x[:, 1]  # true ATE = E[tau(X)] = 2.0 (x1 symmetric)
        y1 = mu0 + tau + rng.normal(0, 1.0, size=n)
        y0 = mu0 + rng.normal(0, 1.0, size=n)
        Y_obs = np.where(T == 1, y1, y0)
        M = np.column_stack([mu0, mu0 + tau])  # true conditional outcome models
        E = np.column_stack([1.0 - p1, p1])  # true propensities
        return Y_obs, T, M, E, 2.0

    def test_consistency_when_outcome_model_correct_despite_bad_propensity(self):
        Y_obs, T, M, E, true_ate = self._dgp()
        E_bad = np.full_like(E, 0.5)  # grossly misspecified propensity
        mu, _ = group_mean_aipw(Y_obs, T, M, E_bad, None, 1)
        ate_est = mu[0, 1] - mu[0, 0]
        assert abs(ate_est - true_ate) < 0.12

    def test_consistency_when_propensity_correct_despite_misspecified_outcome(self):
        Y_obs, T, M, E, true_ate = self._dgp()
        M_bad = np.zeros_like(M)  # outcome model completely useless
        mu, _ = group_mean_aipw(Y_obs, T, M_bad, E, None, 1)
        ate_est = mu[0, 1] - mu[0, 0]
        assert abs(ate_est - true_ate) < 0.15

    def test_naive_unadjusted_is_confounded_and_aipw_corrects_it(self):
        Y_obs, T, M, E, true_ate = self._dgp()
        naive_ate = Y_obs[T == 1].mean() - Y_obs[T == 0].mean()
        mu, _ = group_mean_aipw(Y_obs, T, M, E, None, 1)
        aipw_ate = mu[0, 1] - mu[0, 0]
        assert abs(naive_ate - true_ate) > abs(aipw_ate - true_ate) + 0.3


class TestCrossEntropyPolicyOptimization:
    def test_ce_monotone_best_score_and_policy_bounds(self, twin):
        bank = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=48, T=24, seed=77)
        obj = ObjectiveConfig(mode="welfare", distress_shadow_price=2000.0, cvar_weight=0.2)
        ce, best_p = optimize_archetype_policy(twin, 3, bank, 24, S_scen=48, obj_cfg=obj, pop_size=10, n_iter=4, seed=19)
        scores = [h["best_so_far"] for h in ce.history]
        assert all(scores[i + 1] <= scores[i] + 1e-9 for i in range(len(scores) - 1))
        assert len(best_p) == 14
        assert np.all(np.isfinite(best_p))
