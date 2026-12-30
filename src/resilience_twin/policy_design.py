"""Optimal public policy menu allocation under fiscal budget, take-up friction and fairness constraints.

Honest evaluation protocol:
- Split households by pre-treatment strata into a 60% design sample and a 40% held-out
  policy evaluation sample. Stratum thresholds are learned on design covariates only.
- Estimate group potential-outcome contrasts on the design sample using cross-fitted
  generalized AIPW (welfare, distress risk, and fiscal cost), then optionally apply
  DerSimonian-Laird Empirical-Bayes shrinkage toward global option effects.
- Solve a multiple-choice MILP over group x instrument assignments with a PV fiscal
  budget constraint and vulnerable-group coverage / non-harm safeguards.
- Evaluate every frozen group assignment on the held-out sample using exact potential
  outcomes from the digital twin and exact expectation over independent take-up.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .causal import PolicyExperimentData, cross_fit_nuisance, group_mean_aipw
from .policies import PUBLIC_POLICY_META


BASE_TAKE_UP = np.array([1.0, 0.88, 0.78, 0.74, 0.86, 0.58], dtype=float)  # option 0 always baseline


@dataclass
class StrataScheme:
    income_cuts: np.ndarray
    buffer_cut: float
    vuln_cut: float

    def assign(self, X: np.ndarray) -> np.ndarray:
        inc_tier = np.digitize(X[:, 0], self.income_cuts).astype(int)  # 0 low,1 mid,2 high
        buffer_low = (X[:, 1] < self.buffer_cut).astype(int)
        vuln_score = X[:, 4] + 2.0 * X[:, 5] + 0.5 * X[:, 6]
        vuln_high = (vuln_score > self.vuln_cut).astype(int)
        return (inc_tier * 4 + buffer_low * 2 + vuln_high).astype(int)


def take_up_matrix(scheme: StrataScheme, G: int, K: int) -> np.ndarray:
    U = np.zeros((G, K), dtype=float)
    for g in range(G):
        inc_tier = g // 4
        vuln_high = g % 2
        doc_barrier = 0.84 if inc_tier == 0 else (0.94 if inc_tier == 1 else 1.0)
        for k in range(K):
            u = BASE_TAKE_UP[k] * doc_barrier
            if k == 3 and vuln_high == 1:
                u *= 1.08  # care-burdened families have stronger motivation to complete care subsidy applications
            U[g, k] = np.clip(u, 0.20, 0.97)
    U[:, 0] = 1.0
    return U


def _contrast_aug(Y: np.ndarray, T: np.ndarray, M: np.ndarray, E: np.ndarray, k: int, base: int = 0) -> np.ndarray:
    ak = M[:, k] + (T == k) * (Y - M[:, k]) / np.clip(E[:, k], 0.01, 1.0)
    ab = M[:, base] + (T == base) * (Y - M[:, base]) / np.clip(E[:, base], 0.01, 1.0)
    return ak - ab


def group_contrast_stats(aug: np.ndarray, groups: np.ndarray, G: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return group mean, SE and counts for precomputed influence-function increment `aug`."""
    mu = np.zeros(G)
    se = np.zeros(G)
    counts = np.zeros(G, dtype=int)
    for g in range(G):
        vals = aug[groups == g]
        counts[g] = len(vals)
        if len(vals) >= 3:
            mu[g] = float(np.mean(vals))
            se[g] = float(np.sqrt(np.var(vals, ddof=1) / len(vals)))
        elif len(vals) > 0:
            mu[g] = float(np.mean(vals))
            se[g] = float(np.std(aug) / np.sqrt(max(len(vals), 1)))
    return mu, se, counts


def empirical_bayes_shrink(est: np.ndarray, se: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """DerSimonian-Laird random-effects shrinkage of group contrasts toward global weighted mean."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    prior_mean = float(np.sum(w * est))
    v_obs = float(np.sum(w * (est - prior_mean) ** 2))
    v_noise = float(np.sum(w * se**2))
    tau2 = max(0.0, v_obs - v_noise)
    shrink = tau2 / np.maximum(tau2 + se**2, 1e-12)
    out = prior_mean + shrink * (est - prior_mean)
    return out, {"prior_mean": prior_mean, "observed_var": v_obs, "noise_var": v_noise, "signal_tau2": tau2, "mean_shrink_factor": float(np.sum(w * shrink))}


def solve_group_menu_milp(
    weights: np.ndarray,
    val_pv: np.ndarray,           # (G,K) estimated PV social value per household of offering option k to group g (incl take-up)
    cost_offer: np.ndarray,       # (G,K) expected PV fiscal cost per household of offer (incl take-up)
    budget_per_hh: float,
    vulnerable_mask: np.ndarray,
    fairness: bool = True,
    coverage_floor: float = 0.80,
    max_estimated_harm_pv: float = 8_000.0,
    cost_budget_coeff: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Multiple-choice MILP: assign one policy instrument per group subject to budget and safeguards."""
    G, K = val_pv.shape
    nvar = G * K

    def vid(g: int, k: int) -> int:
        return g * K + k

    c = np.zeros(nvar)
    ub_var = np.ones(nvar)
    for g in range(G):
        for k in range(K):
            c[vid(g, k)] = -float(weights[g] * val_pv[g, k])
            if fairness and vulnerable_mask[g] and k > 0 and val_pv[g, k] < -max_estimated_harm_pv:
                ub_var[vid(g, k)] = 0.0  # non-harm safeguard on vulnerable groups

    base_rows, base_cols, base_vals, base_lo, base_hi = [], [], [], [], []
    ncon = 0

    def add_base(entries: list[tuple[int, float]], low: float, high: float) -> None:
        nonlocal ncon
        for r, v in entries:
            base_rows.append(ncon)
            base_cols.append(r)
            base_vals.append(float(v))
        base_lo.append(float(low))
        base_hi.append(float(high))
        ncon += 1

    cb = cost_offer if cost_budget_coeff is None else cost_budget_coeff
    for g in range(G):
        add_base([(vid(g, k), 1.0) for k in range(K)], 1.0, 1.0)
    add_base([(vid(g, k), float(weights[g] * cb[g, k])) for g in range(G) for k in range(K)], -np.inf, float(budget_per_hh))

    cov_entries = [(vid(g, k), float(weights[g])) for g in range(G) if vulnerable_mask[g] for k in range(1, K)]

    def run_pass(objective_c: np.ndarray, cov_lower: float | None):
        rows = list(base_rows)
        cols = list(base_cols)
        vals = list(base_vals)
        lo = list(base_lo)
        hi = list(base_hi)
        nc = ncon
        if cov_lower is not None and cov_entries:
            for idx_e, val_e in cov_entries:
                rows.append(nc)
                cols.append(idx_e)
                vals.append(val_e)
            lo.append(float(cov_lower))
            hi.append(np.inf)
            nc += 1
        A = lil_matrix((nc, nvar), dtype=float)
        for rr, cc_i, vv in zip(rows, cols, vals):
            A[rr, cc_i] = vv
        return milp(
            c=objective_c, integrality=np.ones(nvar), bounds=Bounds(np.zeros(nvar), ub_var),
            constraints=LinearConstraint(A.tocsc(), np.array(lo), np.array(hi)),
            options={"time_limit": 30.0, "mip_rel_gap": 1e-6},
        )

    # Lexicographic fairness: never relax budget. First compute maximum achievable vulnerable coverage under
    # strict budget and non-harm bounds, then maximize social value subject to achieving min(target, max_achievable).
    relaxed_floor = False
    max_cov_frac = 0.0
    if fairness and cov_entries:
        c_cov = np.zeros(nvar)
        for idx_e, val_e in cov_entries:
            c_cov[idx_e] = -val_e
        r_cov = run_pass(c_cov, None)
        v_share = float(weights[vulnerable_mask].sum())
        if r_cov.success and r_cov.x is not None and v_share > 0:
            max_cov_frac = float(-r_cov.fun) / v_share
            target_cov_weight = min(coverage_floor * v_share, max_cov_frac * v_share - 1e-5)
            relaxed_floor = (coverage_floor * v_share) > (max_cov_frac * v_share + 1e-6)
            res = run_pass(c, max(0.0, target_cov_weight))
        else:
            res = run_pass(c, None)
            relaxed_floor = True
    else:
        res = run_pass(c, None)

    if not res.success or res.x is None:
        # Explicitly solve unconstrained-coverage (budget still enforced; option0 cost=0 makes this always feasible).
        res_fb = run_pass(c, None)
        z = np.round(res_fb.x).astype(int) if (res_fb.success and res_fb.x is not None) else np.tile(np.eye(K, dtype=int)[0], G)
        status = "fallback_budget_feasible: " + str(res.message)
        obj = float(-c @ z)
    else:
        z = np.round(res.x).astype(int)
        obj = float(-c @ z)
        status = str(res.message)
    assignment = np.array([int(np.argmax(z[g * K:(g + 1) * K])) for g in range(G)], dtype=int)
    est_social_value_pv = float(np.sum(weights * val_pv[np.arange(G), assignment]))
    est_cost_per_hh = float(np.sum(weights * cost_offer[np.arange(G), assignment]))
    return assignment, {
        "estimated_social_value_pv_per_hh": est_social_value_pv, "estimated_cost_pv_per_hh": est_cost_per_hh,
        "estimated_budget_coeff_pv_per_hh": float(np.sum(weights * cb[np.arange(G), assignment])),
        "solver_objective": obj,         "solver_status": status,
        "fairness_floor_relaxed_for_budget_feasibility": bool(relaxed_floor),
        "max_achievable_vulnerable_coverage_share": float(max_cov_frac),
    }


def evaluate_assignment_on_holdout(
    assignment: np.ndarray,
    g_hold: np.ndarray,
    Y_w_pot: np.ndarray,
    Y_d_pot: np.ndarray,
    F_pot: np.ndarray,
    U: np.ndarray,
    weights_horizon_months: int,
    shadow_lump_pv: float,
    vulnerable_mask: np.ndarray,
) -> dict[str, Any]:
    N_h = len(g_hold)
    idx = np.arange(N_h)
    k_assigned = assignment[g_hold]
    u_vec = U[g_hold, k_assigned]  # U[:,0]=1 ensures status quo baseline exact
    yw_base = Y_w_pot[:, 0]
    yd_base = Y_d_pot[:, 0]
    yw_offer = (1.0 - u_vec) * yw_base + u_vec * Y_w_pot[idx, k_assigned]
    yd_offer = (1.0 - u_vec) * yd_base + u_vec * Y_d_pot[idx, k_assigned]
    f_offer = np.where(k_assigned > 0, u_vec * F_pot[idx, k_assigned], F_pot[idx, 0])

    disc_annuity = float(np.sum((1.0 + 0.025) ** (-np.arange(weights_horizon_months) / 12.0)))
    w_gain_m = float(np.mean(yw_offer - yw_base))
    d_red_prob = float(np.mean(yd_base - yd_offer))  # positive = risk reduced
    mean_cost_pv = float(np.mean(f_offer))
    social_value_pv = w_gain_m * disc_annuity + shadow_lump_pv * d_red_prob

    G = len(vulnerable_mask)
    v_hh_mask = vulnerable_mask[g_hold]
    v_offered = (k_assigned[v_hh_mask] > 0).mean() if v_hh_mask.any() else 1.0
    low_inc_mask = (g_hold // 4) == 0
    low_inc_w_gain = float(np.mean((yw_offer - yw_base)[low_inc_mask])) if low_inc_mask.any() else 0.0
    low_inc_d_red = float(np.mean((yd_base - yd_offer)[low_inc_mask])) if low_inc_mask.any() else 0.0

    group_w_gains = []
    group_soc_gains = []
    for g in range(G):
        sel = g_hold == g
        if sel.any():
            group_w_gains.append(float(np.mean((yw_offer - yw_base)[sel])))
            group_soc_gains.append(float(np.mean((yw_offer - yw_base)[sel]) * disc_annuity + shadow_lump_pv * np.mean((yd_base - yd_offer)[sel])))
        else:
            group_w_gains.append(0.0)
            group_soc_gains.append(0.0)

    active_offer_share = float(np.mean(k_assigned > 0))
    assignment_counts = np.bincount(k_assigned, minlength=Y_w_pot.shape[1]).tolist()
    return {
        "mean_welfare_gain_vs_status_quo_cny_month": w_gain_m,
        "distress_reduction_vs_status_quo_pp": d_red_prob * 100.0,
        "mean_fiscal_cost_pv_per_hh_cny": mean_cost_pv,
        "social_value_pv_per_hh_cny": social_value_pv,
        "vulnerable_active_offer_coverage": float(v_offered),
        "overall_active_offer_share": active_offer_share,
        "lowest_income_tercile_welfare_gain_cny_month": low_inc_w_gain,
        "lowest_income_tercile_distress_reduction_pp": low_inc_d_red * 100.0,
        "min_group_welfare_change_cny_month": float(np.min(group_w_gains)),
        "n_groups_with_negative_welfare_gain": int(sum(1 for x in group_w_gains if x < -1.0)),
        "instrument_assignment_by_group": assignment.tolist(),
        "population_share_by_instrument": (np.bincount(k_assigned, minlength=Y_w_pot.shape[1]) / N_h).tolist(),
        "assignment_counts_holdout": assignment_counts,
        "group_welfare_gain_cny_month": group_w_gains,
    }


def run_policy_design_study(
    data: PolicyExperimentData,
    shadow_lump_pv: float = 200_000.0,
    budget_ratios: tuple[float, ...] = (0.0, 0.15, 0.25, 0.40, 0.55, 0.75, 0.90),
    design_fraction: float = 0.60,
    seed: int = 31415,
    cost_ucb_z: float = 1.2815515655446004,  # 90% normal quantile for inner-approximated chance budget
) -> dict[str, Any]:
    X, K = data.X, data.K
    G = 12  # 3 income tiers x 2 liquidity buffer levels x 2 health/care vulnerability levels

    # Pre-treatment thresholds from a random pilot half to define strata reproducibly without peeking at outcomes.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(data.N)
    n_des = int(round(design_fraction * data.N))
    des_idx, hold_idx = perm[:n_des], perm[n_des:]
    scheme = StrataScheme(
        income_cuts=np.quantile(X[des_idx, 0], [1.0 / 3.0, 2.0 / 3.0]),
        buffer_cut=float(np.median(X[des_idx, 1])),
        vuln_cut=float(np.median(X[des_idx, 4] + 2.0 * X[des_idx, 5] + 0.5 * X[des_idx, 6])),
    )
    g_all = scheme.assign(X)
    g_des, g_hold = g_all[des_idx], g_all[hold_idx]
    U = take_up_matrix(scheme, G, K)

    # Cross-fitted nuisance on design sample ONLY.
    X_d, T_d = X[des_idx], data.T_obs[des_idx]
    Yd_obs, Yw_obs, F_obs = data.Y_d_obs[des_idx], data.Y_w_obs[des_idx], data.F_obs[des_idx]
    M_d, E_d = cross_fit_nuisance(X_d, T_d, Yd_obs, K, n_splits=5, seed=seed + 11)
    M_w, _ = cross_fit_nuisance(X_d, T_d, Yw_obs, K, n_splits=5, seed=seed + 11)  # same seed -> same KFold splits -> reuse E_d
    M_f, _ = cross_fit_nuisance(X_d, T_d, F_obs, K, n_splits=5, seed=seed + 11)

    disc_annuity = float(np.sum((1.0 + 0.025) ** (-np.arange(data.horizon_months) / 12.0)))

    # Build group weights from design population shares.
    w_g = np.array([np.mean(g_des == g) for g in range(G)], dtype=float)
    if w_g.sum() > 0:
        w_g /= w_g.sum()

    # Social value contrast aug per actual treated (PV welfare gain + shadow * distress reduction).
    val_aipw_raw = np.zeros((G, K))
    val_aipw_se = np.zeros((G, K))
    for k in range(K):
        if k == 0:
            val_aipw_raw[:, k] = 0.0
            val_aipw_se[:, k] = 0.0
            continue
        aug_w_pv = _contrast_aug(Yw_obs, T_d, M_w, E_d, k, 0) * disc_annuity
        aug_d_red = -_contrast_aug(Yd_obs, T_d, M_d, E_d, k, 0)  # -(mu_k-mu_0) = mu_0-mu_k (reduction)
        aug_soc = aug_w_pv + shadow_lump_pv * aug_d_red
        m_est, se_est, _ = group_contrast_stats(aug_soc, g_des, G)
        val_aipw_raw[:, k], val_aipw_se[:, k] = m_est, se_est

    # Empirical Bayes shrinkage per option (with option 0 fixed at zero benefit).
    val_eb = np.zeros_like(val_aipw_raw)
    eb_diagnostics = {}
    for k in range(1, K):
        est_k = val_aipw_raw[:, k].copy()
        se_k = val_aipw_se[:, k].copy()
        # Avoid zero-count group blowups in shrinkage noise estimate.
        se_k = np.where(se_k <= 0, np.median(se_k[se_k > 0]) if np.any(se_k > 0) else 1.0, se_k)
        eb_k, info = empirical_bayes_shrink(est_k, se_k, w_g)
        val_eb[:, k] = eb_k
        eb_diagnostics[str(k)] = info

    # Convert per-recipient value to per-offer value using group take-up rates U (option0 unchanged).
    val_eb_offer = val_eb * U
    val_unshrunk_offer = val_aipw_raw * U

    # Naive observational within-group raw contrasts (no propensity/outcome confounding adjustment).
    val_naive_offer = np.zeros((G, K))
    for g in range(G):
        sel_g = g_des == g
        yw0 = Yw_obs[sel_g & (T_d == 0)]
        yd0 = Yd_obs[sel_g & (T_d == 0)]
        for k in range(1, K):
            sel_gk = sel_g & (T_d == k)
            if sel_gk.sum() >= 4 and len(yw0) >= 4:
                w_gain = float(Yw_obs[sel_gk].mean() - yw0.mean())
                d_red = float(yd0.mean() - Yd_obs[sel_gk].mean())
            else:
                # Fallback global raw contrast when cell too small.
                s0, sk = T_d == 0, T_d == k
                w_gain = float(Yw_obs[sk].mean() - Yw_obs[s0].mean())
                d_red = float(Yd_obs[s0].mean() - Yd_obs[sk].mean())
            val_naive_offer[g, k] = U[g, k] * (w_gain * disc_annuity + shadow_lump_pv * d_red)

    # Group-restricted oracle on design potential outcomes.
    val_oracle_offer = np.zeros((G, K))
    cost_oracle_offer = np.zeros((G, K))
    for g in range(G):
        sel = g_des == g
        for k in range(K):
            w_gain_true = float((data.Y_w_pot[des_idx][sel, k] - data.Y_w_pot[des_idx][sel, 0]).mean()) if sel.any() else 0.0
            d_red_true = float((data.Y_d_pot[des_idx][sel, 0] - data.Y_d_pot[des_idx][sel, k]).mean()) if sel.any() else 0.0
            f_true = float(data.F_pot[des_idx][sel, k].mean()) if sel.any() else 0.0
            val_oracle_offer[g, k] = U[g, k] * (w_gain_true * disc_annuity + shadow_lump_pv * d_red_true)
            cost_oracle_offer[g, k] = U[g, k] * max(f_true, 0.0)

    # Fiscal cost estimates (AIPW for causal models, naive for observational, oracle for oracle).
    cost_aipw_offer = np.zeros((G, K))
    cost_naive_offer = np.zeros((G, K))
    cost_se_aipw_offer = np.zeros((G, K))
    cost_se_naive_offer = np.zeros((G, K))
    mu_f_g, se_f_g = group_mean_aipw(F_obs, T_d, M_f, E_d, g_des, G)
    finite_se_f = se_f_g[np.isfinite(se_f_g) & (se_f_g > 0)]
    fallback_se_f = float(np.median(finite_se_f)) if len(finite_se_f) else 1000.0
    for g in range(G):
        for k in range(1, K):
            cost_aipw_offer[g, k] = U[g, k] * max(0.0, float(mu_f_g[g, k]))
            se_use = float(se_f_g[g, k]) if np.isfinite(se_f_g[g, k]) and se_f_g[g, k] > 0 else fallback_se_f
            cost_se_aipw_offer[g, k] = U[g, k] * se_use
            sel_gk = (g_des == g) & (T_d == k)
            f_n = float(F_obs[sel_gk].mean()) if sel_gk.sum() >= 4 else float(F_obs[T_d == k].mean())
            sd_n = float(F_obs[sel_gk].std(ddof=1)) if sel_gk.sum() >= 4 else float(F_obs[T_d == k].std(ddof=1))
            n_eff = max(int(sel_gk.sum()), 4)
            cost_naive_offer[g, k] = U[g, k] * max(0.0, f_n)
            cost_se_naive_offer[g, k] = U[g, k] * sd_n / np.sqrt(n_eff)

    # Upper-confidence budget coefficients: inner linear approximation of P(fiscal cost <= cap) >= 0.90.
    # Prevents the "optimizer's curse on costs" (selecting cells with negatively biased cost estimates).
    cost_ucb_aipw_offer = cost_aipw_offer + cost_ucb_z * cost_se_aipw_offer
    cost_ucb_naive_offer = cost_naive_offer + cost_ucb_z * cost_se_naive_offer

    vulnerable_mask = np.zeros(G, dtype=bool)
    for g in range(G):
        inc_tier = g // 4
        vuln_high = (g % 2) == 1
        vulnerable_mask[g] = (inc_tier == 0) or vuln_high

    # Reference budget: cost of universal comprehensive package (option 5) using AIPW estimated cost.
    budget_ref = float(np.sum(w_g * cost_aipw_offer[:, 5]))
    hold_Yw_pot = data.Y_w_pot[hold_idx]
    hold_Yd_pot = data.Y_d_pot[hold_idx]
    hold_F_pot = data.F_pot[hold_idx]

    def eval_all_on_holdout(g_assign_by_method: dict[str, np.ndarray]) -> dict[str, Any]:
        out = {}
        for name, g_assign in g_assign_by_method.items():
            out[name] = evaluate_assignment_on_holdout(
                g_assign, g_hold, hold_Yw_pot, hold_Yd_pot, hold_F_pot, U,
                data.horizon_months, shadow_lump_pv, vulnerable_mask,
            )
        return out

    curve_rows = []
    design_price_by_ratio: dict[float, float] = {}
    for ratio in budget_ratios:
        budget_per_hh = ratio * budget_ref
        if ratio <= 1e-12:
            assigns = {name: np.zeros(G, dtype=int) for name in ("causal_eb_aipw_fair", "causal_unshrunk_aipw_fair", "naive_observational_fair", "oracle_group_fair", "causal_eb_no_fairness", "best_affordable_universal_estimated")}
            universal_info = {"chosen_universal_option": 0, "feasible_universal_options": [0]}
        else:
            a_eb, _ = solve_group_menu_milp(w_g, val_eb_offer, cost_aipw_offer, budget_per_hh, vulnerable_mask, fairness=True, cost_budget_coeff=cost_ucb_aipw_offer)
            a_uns, _ = solve_group_menu_milp(w_g, val_unshrunk_offer, cost_aipw_offer, budget_per_hh, vulnerable_mask, fairness=True, cost_budget_coeff=cost_ucb_aipw_offer)
            a_nv, _ = solve_group_menu_milp(w_g, val_naive_offer, cost_naive_offer, budget_per_hh, vulnerable_mask, fairness=True, cost_budget_coeff=cost_ucb_naive_offer)
            a_or, _ = solve_group_menu_milp(w_g, val_oracle_offer, cost_oracle_offer, budget_per_hh, vulnerable_mask, fairness=True)
            a_nf, _ = solve_group_menu_milp(w_g, val_eb_offer, cost_aipw_offer, budget_per_hh, vulnerable_mask, fairness=False, cost_budget_coeff=cost_ucb_aipw_offer)
            assigns = {
                "causal_eb_aipw_fair": a_eb, "causal_unshrunk_aipw_fair": a_uns,
                "naive_observational_fair": a_nv, "oracle_group_fair": a_or, "causal_eb_no_fairness": a_nf,
            }
            # Best universal single instrument affordable within UCB budget discipline (evaluated by estimated AIPW value).
            feas = [0] + [k for k in range(1, K) if float(np.sum(w_g * cost_ucb_aipw_offer[:, k])) <= budget_per_hh * 1.0001]
            best_univ_k = max(feas, key=lambda k: float(np.sum(w_g * val_eb_offer[:, k])))
            assigns["best_affordable_universal_estimated"] = np.full(G, best_univ_k, dtype=int)
            universal_info = {
                "chosen_universal_option": int(best_univ_k), "feasible_universal_options": [int(k) for k in feas],
            }
        if ratio > 1e-12:
            design_price_by_ratio[float(ratio)] = float(
                np.sum(w_g * val_eb_offer[np.arange(G), assigns["causal_eb_no_fairness"]])
                - np.sum(w_g * val_eb_offer[np.arange(G), assigns["causal_eb_aipw_fair"]])
            )
        else:
            design_price_by_ratio[float(ratio)] = 0.0
        holdout_eval = eval_all_on_holdout(assigns)
        curve_rows.append({
            "budget_ratio_to_universal_comprehensive": float(ratio),
            "budget_pv_cny_per_household": float(budget_per_hh),
            **universal_info,
            "holdout_performance": holdout_eval,
        })

    # Sensitivity of social-value-optimal allocation to distress shadow price and fairness coverage floor.
    sensitivity_rows = []
    ref_ratio = 0.40
    budget_ref_pt = ref_ratio * budget_ref
    for shadow_alt in (0.0, 100_000.0, 200_000.0, 500_000.0):
        # Recompute EB social values with alternate shadow quickly from raw welfare/d components via linear combination.
        # Use linearity: val_eb at shadow_alt approximated by rescaling? Compute directly from augmented arrays cached locally.
        val_alt = np.zeros((G, K))
        for k in range(1, K):
            aug_w_pv = _contrast_aug(Yw_obs, T_d, M_w, E_d, k, 0) * disc_annuity
            aug_d_red = -_contrast_aug(Yd_obs, T_d, M_d, E_d, k, 0)
            m_alt, se_alt, _ = group_contrast_stats(aug_w_pv + shadow_alt * aug_d_red, g_des, G)
            se_alt = np.where(se_alt <= 0, np.median(se_alt[se_alt > 0]) if np.any(se_alt > 0) else 1.0, se_alt)
            eb_alt, _ = empirical_bayes_shrink(m_alt, se_alt, w_g)
            val_alt[:, k] = eb_alt * U[:, k]
        a_alt, _ = solve_group_menu_milp(w_g, val_alt, cost_aipw_offer, budget_ref_pt, vulnerable_mask, fairness=True, cost_budget_coeff=cost_ucb_aipw_offer)
        ev = evaluate_assignment_on_holdout(a_alt, g_hold, hold_Yw_pot, hold_Yd_pot, hold_F_pot, U, data.horizon_months, shadow_alt, vulnerable_mask)
        ev["social_value_evaluated_at_base_shadow_pv"] = float(
            ev["mean_welfare_gain_vs_status_quo_cny_month"] * disc_annuity + shadow_lump_pv * (ev["distress_reduction_vs_status_quo_pp"] / 100.0)
        )
        sensitivity_rows.append({"shadow_lump_pv_cny": float(shadow_alt), "holdout_eval_at_own_shadow": ev})

    # Summarize mean holdout results at reference budget across key methods for quick reading.
    ref_row = next(r for r in curve_rows if abs(r["budget_ratio_to_universal_comprehensive"] - 0.40) < 1e-9)
    key_summary = {
        name: {
            "holdout_social_value_pv_per_hh": ref_row["holdout_performance"][name]["social_value_pv_per_hh_cny"],
            "holdout_welfare_gain_cny_month": ref_row["holdout_performance"][name]["mean_welfare_gain_vs_status_quo_cny_month"],
            "holdout_distress_reduction_pp": ref_row["holdout_performance"][name]["distress_reduction_vs_status_quo_pp"],
            "holdout_fiscal_cost_pv_per_hh": ref_row["holdout_performance"][name]["mean_fiscal_cost_pv_per_hh_cny"],
            "vulnerable_offer_coverage": ref_row["holdout_performance"][name]["vulnerable_active_offer_coverage"],
            "lowest_income_welfare_gain_cny_month": ref_row["holdout_performance"][name]["lowest_income_tercile_welfare_gain_cny_month"],
            "groups_harmed": ref_row["holdout_performance"][name]["n_groups_with_negative_welfare_gain"],
            "holdout_cost_to_budget_cap_ratio": float(ref_row["holdout_performance"][name]["mean_fiscal_cost_pv_per_hh_cny"] / max(ref_row["budget_pv_cny_per_household"], 1.0)),
            "social_value_per_1000_cny_fiscal_cost": float(ref_row["holdout_performance"][name]["social_value_pv_per_hh_cny"] / max(ref_row["holdout_performance"][name]["mean_fiscal_cost_pv_per_hh_cny"] / 1000.0, 1e-6)),
            "assignment_by_group": ref_row["holdout_performance"][name]["instrument_assignment_by_group"],
        }
        for name in ("causal_eb_aipw_fair", "causal_unshrunk_aipw_fair", "naive_observational_fair", "oracle_group_fair", "causal_eb_no_fairness", "best_affordable_universal_estimated")
    }

    # Price of fairness: (no-fairness value - fair value) on design estimate and on held-out ground truth across budget curve.
    price_of_fairness_rows = []
    for r in curve_rows:
        hp = r["holdout_performance"]
        price_of_fairness_rows.append({
            "budget_ratio": r["budget_ratio_to_universal_comprehensive"],
            "design_estimated_price_pv_per_hh": float(design_price_by_ratio.get(float(r["budget_ratio_to_universal_comprehensive"]), 0.0)),
            "holdout_realized_fairness_welfare_cost_pv_per_hh": hp["causal_eb_no_fairness"]["social_value_pv_per_hh_cny"] - hp["causal_eb_aipw_fair"]["social_value_pv_per_hh_cny"],
            "extra_vulnerable_coverage_from_fairness": hp["causal_eb_aipw_fair"]["vulnerable_active_offer_coverage"] - hp["causal_eb_no_fairness"]["vulnerable_active_offer_coverage"],
            "extra_low_income_welfare_gain_cny_month": hp["causal_eb_aipw_fair"]["lowest_income_tercile_welfare_gain_cny_month"] - hp["causal_eb_no_fairness"]["lowest_income_tercile_welfare_gain_cny_month"],
        })

    # Group labels human-readable.
    group_labels = []
    inc_names = ["低收入层", "中收入层", "高收入层"]
    for g in range(G):
        inc_tier = g // 4
        b_low = (g // 2) % 2 == 1
        vh = g % 2 == 1
        group_labels.append(f"{inc_names[inc_tier]}·{'低流动缓冲' if b_low else '较高流动缓冲'}·{'高健康/照护脆弱' if vh else '低健康/照护脆弱'}")

    # Aggregate across full budget curve (strict budget and realized fiscal efficiency diagnostics).
    positive_rows = [r for r in curve_rows if r["budget_ratio_to_universal_comprehensive"] > 0]
    method_names = list(positive_rows[0]["holdout_performance"].keys())
    curve_aggregates = {}
    for m in method_names:
        curve_aggregates[m] = {
            "mean_holdout_social_value_pv_per_hh": float(np.mean([r["holdout_performance"][m]["social_value_pv_per_hh_cny"] for r in positive_rows])),
            "mean_holdout_fiscal_cost_pv_per_hh": float(np.mean([r["holdout_performance"][m]["mean_fiscal_cost_pv_per_hh_cny"] for r in positive_rows])),
            "mean_holdout_distress_reduction_pp": float(np.mean([r["holdout_performance"][m]["distress_reduction_vs_status_quo_pp"] for r in positive_rows])),
            "mean_budget_utilization_vs_cap": float(np.mean([
                r["holdout_performance"][m]["mean_fiscal_cost_pv_per_hh_cny"] / max(r["budget_pv_cny_per_household"], 1.0) for r in positive_rows
            ])),
            "fraction_of_budget_points_within_cap_on_holdout": float(np.mean([
                r["holdout_performance"][m]["mean_fiscal_cost_pv_per_hh_cny"] <= r["budget_pv_cny_per_household"] * 1.001 for r in positive_rows
            ])),
            "mean_social_pv_per_1000_cny_realized_fiscal_cost": float(np.mean([
                r["holdout_performance"][m]["social_value_pv_per_hh_cny"] / max(r["holdout_performance"][m]["mean_fiscal_cost_pv_per_hh_cny"] / 1000.0, 1.0)
                for r in positive_rows
            ])),
        }
    eb_curve = curve_aggregates["causal_eb_aipw_fair"]["mean_holdout_social_value_pv_per_hh"]
    nv_curve = curve_aggregates["naive_observational_fair"]["mean_holdout_social_value_pv_per_hh"]
    curve_comparison = {
        "mean_social_value_advantage_of_eb_aipw_over_naive_pv_per_hh": eb_curve - nv_curve,
        "fraction_of_positive_budget_points_eb_aipw_beats_naive": float(np.mean([
            r["holdout_performance"]["causal_eb_aipw_fair"]["social_value_pv_per_hh_cny"] >= r["holdout_performance"]["naive_observational_fair"]["social_value_pv_per_hh_cny"]
            for r in positive_rows
        ])),
        "mean_advantage_of_oracle_over_eb_aipw_pv_per_hh": curve_aggregates["oracle_group_fair"]["mean_holdout_social_value_pv_per_hh"] - eb_curve,
        "budget_utilization_mean_by_method": {m: curve_aggregates[m]["mean_budget_utilization_vs_cap"] for m in method_names},
        "curve_aggregates": curve_aggregates,
    }

    return {
        "curve_level_causal_vs_naive_comparison": curve_comparison,
        "horizon_months": data.horizon_months,
        "design_sample_n": int(n_des), "holdout_sample_n": int(len(hold_idx)),
        "strata_count": G, "strata_labels": group_labels,
        "strata_weights_design": w_g.tolist(),
        "take_up_probabilities_by_group_option": U.tolist(),
        "reference_budget_universal_comprehensive_pv_per_hh_cny": budget_ref,
        "social_welfare_shadow_lump_per_averted_distress_pv_cny": float(shadow_lump_pv),
        "cost_budget_ucb_z_for_estimated_methods": float(cost_ucb_z),
        "cost_budget_model_note": "Deployable MILP methods (EB-AIPW, unshrunk AIPW, naive, no-fairness EB) all enforce the same inner-approximated 90% chance-budget constraint via upper-confidence group cost coefficients mean + z*SE. Oracle benchmark uses exact group mean costs and is an idealized upper bound, not a deployable rule.",
        "reference_budget_40pct_key_summary_on_holdout": key_summary,
        "budget_allocation_curve": curve_rows,
        "price_of_fairness": price_of_fairness_rows,
        "empirical_bayes_shrinkage_diagnostics": eb_diagnostics,
        "shadow_price_sensitivity": sensitivity_rows,
        "group_estimated_social_value_per_offer_eb": val_eb_offer.tolist(),
        "group_estimated_social_value_per_offer_naive": val_naive_offer.tolist(),
        "group_true_design_social_value_per_offer_oracle": val_oracle_offer.tolist(),
    }
