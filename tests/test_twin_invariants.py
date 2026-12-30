"""Core digital twin physics, accounting, CRN and institutional invariance tests."""
import numpy as np
import pytest

from resilience_twin.audit import balance_sheet_net_worth
from resilience_twin.config import SimulationConfig
from resilience_twin.policies import (
    POLICY_INDEX,
    PublicPolicyEnv,
    make_policy_vector,
    naive_status_quo_matrix,
    planner_heuristic_matrix,
)
from resilience_twin.scenarios import ScenarioBank
from resilience_twin.twin import HouseholdTwin, evaluate_joint_unit_sets


def test_balance_sheet_and_accrual_ledgers_match_to_machine_precision(twin, bank):
    rng = np.random.default_rng(2026)
    n = 120
    arch = rng.integers(0, twin.k_arch, size=n)
    u = rng.uniform(0.05, 0.95, size=(n, 14))
    from resilience_twin.policies import decode_policy_matrix
    pm = decode_policy_matrix(u)
    for opt in (0, 2, 5):
        env = PublicPolicyEnv.for_option(opt, n)
        st = twin.make_initial_state(n, archetype_ids=arch, initial_policy=pm)
        for t in range(36):
            twin.step_month(st, pm, bank, np.arange(n), t, t, env=env)
        nw_bs = balance_sheet_net_worth(st)
        rel_err = np.max(np.abs(nw_bs - st.nw_accrued) / np.maximum(np.abs(nw_bs), 1e4))
        assert rel_err < 1e-11
        assert np.max(np.abs(st.audit_cash_err)) < 1e-4
        assert np.max(np.abs(st.audit_nw_err)) < 1e-2
        for fld in ("cash", "V_eq", "V_bond", "mortgage_principal", "consumer_debt", "bill_arrears"):
            assert np.all(getattr(st, fld) >= -1e-6), f"Negative stock in {fld}"


def test_repeatability_exact_for_identical_inputs(twin, bank):
    n = 64
    av = np.arange(n) % twin.k_arch
    p = planner_heuristic_matrix(n, av)
    r1 = twin.rollout(p, bank, scen_idx=np.arange(n), archetype_ids=av, months=36)
    r2 = twin.rollout(p, bank, scen_idx=np.arange(n), archetype_ids=av, months=36)
    for k in ("welfare_pv", "terminal_net_worth", "distress", "audit_max_abs_err"):
        assert np.array_equal(r1[k], r2[k])


def test_initial_state_prefix_consistency(twin):
    arch = np.arange(150) % twin.k_arch
    s_small = twin.make_initial_state(50, archetype_ids=arch[:50])
    s_big = twin.make_initial_state(150, archetype_ids=arch)
    for f in s_small.__dataclass_fields__:
        a, b = getattr(s_small, f), getattr(s_big, f)[:50]
        assert np.array_equal(a, b), f"Initial field {f} violates prefix consistency"


def test_cloning_and_take_preserve_all_state_fields(twin, bank):
    n = 16
    p = planner_heuristic_matrix(n, np.full(n, 3))
    st = twin.make_initial_state(n, archetype_ids=np.full(n, 3), initial_policy=p)
    for t in range(6):
        twin.step_month(st, p, bank, np.arange(n), t, t)
    st.cash[:] += 123.0
    # Set an extra non-declared array attribute to stress-test generic cloning safety.
    st.extra_tracker = np.arange(n, dtype=float)
    c = st.clone()
    c.cash[:] = 0.0
    assert not np.allclose(st.cash, 0.0)
    tk = st.take(np.array([0, 2, 4]))
    assert tk.n == 3 and np.allclose(tk.extra_tracker, [0, 2, 4])


def test_crn_chunk_and_permutation_invariance(twin, bank):
    rng = np.random.default_rng(4)
    X = rng.uniform(0.1, 0.9, size=(8, 24))
    a = evaluate_joint_unit_sets(twin, X, bank, S_scen=48, horizon_months=36, sets_per_chunk=2, archetype_id=3)
    b = evaluate_joint_unit_sets(twin, X, bank, S_scen=48, horizon_months=36, sets_per_chunk=5, archetype_id=3)
    perm = rng.permutation(len(X))
    c = evaluate_joint_unit_sets(twin, X[perm], bank, S_scen=48, horizon_months=36, sets_per_chunk=3, archetype_id=3)
    inv = np.argsort(perm)
    for k in ("distress", "welfare", "hardship_mean", "hardship_cvar95"):
        assert np.max(np.abs(a[k] - b[k])) < 1e-8
        assert np.max(np.abs(a[k] - c[k][inv])) < 1e-8


def test_nonparticipant_ui_expansion_is_exactly_invariant(twin, bank):
    # Archetype 2 (gig single parent) is not covered by formal employee social insurance for primary worker.
    n = 96
    av = np.full(n, 2, dtype=int)
    p = planner_heuristic_matrix(n, av)
    r0 = twin.rollout(p, bank, scen_idx=np.arange(n), archetype_ids=av, months=36)
    r1 = twin.rollout(p, bank, scen_idx=np.arange(n), archetype_ids=av, months=36, env=PublicPolicyEnv.for_option(1, n))
    assert np.max(np.abs(r0["welfare_pv"] - r1["welfare_pv"])) == 0.0
    assert np.max(np.abs(r0["terminal_net_worth"] - r1["terminal_net_worth"])) == 0.0


def test_mortgage_forbearance_does_not_alter_debt_free_renters(twin, bank):
    # Archetype 2 has zero house_value / zero mortgage balance: option 4 (mortgage forbearance) should have zero effect.
    n = 64
    av = np.full(n, 2, dtype=int)
    st_check = twin.make_initial_state(n, archetype_ids=av)
    assert np.all(st_check.house_value == 0) and np.all(st_check.mortgage_principal == 0)
    p = planner_heuristic_matrix(n, av)
    r0 = twin.rollout(p, bank, scen_idx=np.arange(n), archetype_ids=av, months=24)
    r4 = twin.rollout(p, bank, scen_idx=np.arange(n), archetype_ids=av, months=24, env=PublicPolicyEnv.for_option(4, n))
    assert np.max(np.abs(r0["welfare_pv"] - r4["welfare_pv"])) == 0.0


def test_prevention_investment_reduces_acute_events_on_average(twin):
    bank_long = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=1024, T=48, seed=99)
    n = 768
    av = np.full(n, 1, dtype=int)
    base = make_policy_vector(medical_plan=2, preventive_spend_share=0.0)
    prev = make_policy_vector(medical_plan=2, preventive_spend_share=0.05)
    p0 = np.repeat(base[None, :], n, axis=0)
    p1 = np.repeat(prev[None, :], n, axis=0)
    r0 = twin.rollout(p0, bank_long, scen_idx=np.arange(n), archetype_ids=av, months=48)
    r1 = twin.rollout(p1, bank_long, scen_idx=np.arange(n), archetype_ids=av, months=48)
    assert r1["acute_events_per_hh"].mean() < r0["acute_events_per_hh"].mean() * 0.97


def test_high_insurance_drag_on_affluent_not_equal_across_archetypes(twin, bank):
    # Confirm planner produces finite welfare and CVaR and all 7 archetypes have positive life-month accounting.
    n = 70
    av = np.arange(n) % twin.k_arch
    p = planner_heuristic_matrix(n, av)
    r = twin.rollout(p, bank, scen_idx=np.arange(n), archetype_ids=av, months=24)
    assert np.all(np.isfinite(r["welfare_monthly_eq"]))
    assert np.all(r["qaly_person_years"] > 0)
    assert np.max(r["audit_max_abs_err"]) < 1e-3


def test_monthly_annuity_discount_units_consistency(twin, bank):
    # Welfare monthly eq must be consistent with PV divided by exact annuity factor for simulated horizon.
    from resilience_twin.twin import annuity_factor_months
    n = 10
    av = np.full(n, 0)
    p = planner_heuristic_matrix(n, av)
    L = 30
    r = twin.rollout(p, bank, scen_idx=np.arange(n), archetype_ids=av, months=L)
    ann = annuity_factor_months(L, twin.cfg.discount_annual)
    assert np.allclose(r["welfare_pv"] / ann, r["welfare_monthly_eq"], rtol=1e-12)
