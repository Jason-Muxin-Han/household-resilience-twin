"""Global sensitivity analytical benchmarks, parallel invariance, CLI and persisted artifact consistency."""
import json
import subprocess
import sys

import numpy as np
import pytest

from resilience_twin.config import PROJECT_ROOT, RESULTS_DIR
from resilience_twin.sensitivity import (
    build_saltelli_design,
    morris_elementary_effects,
    run_sobol_generic,
    sobol_from_matrices,
    sobol_results_from_design_outputs,
)
from resilience_twin.twin import parallel_evaluate_joint_unit_sets, evaluate_joint_unit_sets


def _ishigami_unit(X: np.ndarray) -> dict[str, np.ndarray]:
    x = np.pi * (2.0 * X - 1.0)
    return {"y": np.sin(x[:, 0]) + 7.0 * np.sin(x[:, 1]) ** 2 + 0.1 * (x[:, 2] ** 4) * np.sin(x[:, 0])}


class TestSobolAndMorrisEstimators:
    def test_sobol_ishigami_against_analytic_values(self):
        true_s1 = np.array([0.31390519, 0.44241114, 0.0])
        true_st = np.array([0.55758886, 0.44241114, 0.24368366])
        r = run_sobol_generic(_ishigami_unit, k=3, N=2048, n_boot=30, seed=42)["y"]
        assert np.max(np.abs(r["S1"] - true_s1)) < 0.025
        assert np.max(np.abs(r["ST"] - true_st)) < 0.025

    def test_sobol_additive_linear_exact_as_n_grows(self):
        def f_lin(X):
            return {"y": 5.0 * X[:, 0] + 2.0 * X[:, 1] + 0.5 * X[:, 2]}
        # Variances of Uniform(0,1) coefficients: Var(w*x) = w^2/12 -> shares 25/28.25? compute exact:
        w2 = np.array([25.0, 4.0, 0.25]) / 12.0
        exp_s1 = w2 / w2.sum()
        r = run_sobol_generic(f_lin, k=3, N=1024, n_boot=20, seed=7)["y"]
        assert np.max(np.abs(r["S1"] - exp_s1)) < 0.02
        assert np.max(np.abs(r["ST"] - exp_s1)) < 0.02

    def test_sobol_estimator_rejects_non_power_of_two(self):
        with pytest.raises(ValueError):
            run_sobol_generic(_ishigami_unit, k=3, N=100)

    def test_sobol_degenerate_constant_function_returns_zero_indices(self):
        res = sobol_from_matrices(np.ones(32), np.ones(32), np.ones((32, 3)), fBA=np.ones((32, 3)))
        assert np.allclose(res["S1"], 0.0)
        assert np.allclose(res["ST"], 0.0)

    def test_saltelli_design_parts_concatenate_identically(self):
        X, score = build_saltelli_design(k=4, N=32, seed=123)
        assert X.shape == ((2 * 4 + 2) * 32, 4)
        out = _ishigami_unit(X)
        whole = sobol_results_from_design_outputs(out, 4, 32, n_boot=10, seed=99, design_score=score)
        # Split X into 4 pieces and reassemble -> bit-identical S1 and ST.
        chunks = [out["y"][i * 80:(i + 1) * 80] for i in range(4)]
        re_cat = {"y": np.concatenate(chunks)}
        re_res = sobol_results_from_design_outputs(re_cat, 4, 32, n_boot=10, seed=99, design_score=score)
        assert np.allclose(whole["y"]["S1"], re_res["y"]["S1"], atol=1e-14)
        assert np.allclose(whole["y"]["ST"], re_res["y"]["ST"], atol=1e-14)

    def test_morris_linear_function_recovers_exact_effects(self):
        # For linear additive f(X) = sum w_j x_j on [0,1]^k with elementary effect delta, mu_j == w_j.
        w = np.array([2.0, -1.5, 0.0, 4.0])

        def f_lin(X):
            return {"y": X @ w}

        mor = morris_elementary_effects(f_lin, k=4, n_trajectories=8, delta=0.2, seed=3)["y"]
        assert np.allclose(mor["mu"], w, atol=1e-9)
        assert np.allclose(mor["mu_star"], np.abs(w), atol=1e-9)


class TestParallelCRNInvariance:
    def test_parallel_and_sequential_parameter_set_evaluation_match(self, twin):
        from resilience_twin.scenarios import ScenarioBank
        bank = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=32, T=24, seed=1234)
        rng = np.random.default_rng(55)
        X = rng.uniform(0.1, 0.9, size=(40, 24))
        s = evaluate_joint_unit_sets(twin, X, bank, S_scen=32, horizon_months=24, archetype_id=3)
        p = parallel_evaluate_joint_unit_sets(twin, X, bank, S_scen=32, horizon_months=24, archetype_id=3, n_jobs=4)
        for k in s:
            assert np.max(np.abs(s[k] - p[k])) < 1e-6


class TestCLISmokeAndArtifacts:
    def test_cli_help_runs_and_lists_stages(self):
        proc = subprocess.run(
            [sys.executable, "-m", "resilience_twin", "--help"],
            capture_output=True, text=True, timeout=30, cwd=str(PROJECT_ROOT),
        )
        assert proc.returncode == 0
        for cmd in ("calibrate", "baseline", "optimize-ce", "optimize-oos", "stochastic", "dro", "causal", "policy-design", "sensitivity", "audit"):
            assert cmd in proc.stdout

    def test_persisted_results_jsons_valid_and_audited(self):
        tdir = RESULTS_DIR / "tables"
        audit_p = tdir / "audit_verification.json"
        if not audit_p.exists():
            pytest.skip("Full pipeline audit not yet generated on this machine")
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        assert audit["all_checks_passed"] is True
        sp_p = tdir / "stage_stochastic.json"
        if sp_p.exists():
            sp = json.loads(sp_p.read_text(encoding="utf-8"))
            assert all(c["WS_le_RP_le_EEV_satisfied"] for c in sp["optimality_and_ordering_checks"].values())
        sens_p = tdir / "stage_sensitivity.json"
        if sens_p.exists():
            s = json.loads(sens_p.read_text(encoding="utf-8"))
            assert all(o["sum_first_order_S1_raw"] <= 1.05 for o in s["outputs"].values())

    def test_causal_and_policy_design_share_identical_potential_outcomes_dataset(self):
        tdir = RESULTS_DIR / "tables"
        p_c, p_d = tdir / "stage_causal.json", tdir / "stage_policy_design.json"
        if not (p_c.exists() and p_d.exists()):
            pytest.skip("Causal/policy-design stage JSONs not yet generated")
        c = json.loads(p_c.read_text(encoding="utf-8"))
        d = json.loads(p_d.read_text(encoding="utf-8"))
        assert c.get("potential_outcomes_dataset_sha256")
        assert c["potential_outcomes_dataset_sha256"] == d.get("potential_outcomes_dataset_sha256")

    def test_self_contained_html_report_has_no_external_cdn_and_valid_structure(self):
        from resilience_twin.report import build_html_report
        p = build_html_report()
        txt = p.read_text(encoding="utf-8")
        assert "<html" in txt and "</html>" in txt
        assert txt.count("data:image/png;base64,") >= 10 or "figcard" in txt
        # Zero external script/link tags to CDNs (offline-capable guarantee).
        assert 'src="http' not in txt and 'href="https://cdn' not in txt
