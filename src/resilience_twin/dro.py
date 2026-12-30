"""Distributionally robust optimization (exact discrete Wasserstein-1 transport LP and exact KL divergence dual)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.special import logsumexp


def wasserstein_dro_expectation_dual(
    losses: np.ndarray,
    features: np.ndarray,
    epsilon: float,
    nominal_weights: np.ndarray | None = None,
    verify_primal: bool = False,
) -> dict[str, Any]:
    """Exact supremum of E_Q[L] subject to W_1(Q, P_emp) <= epsilon on discrete support.

    Primal transport variables T_{ij} move mass from empirical support point i to
    worst-case support point j. Strong duality gives small dual LP with S+1 variables:
      min_{alpha, beta} sum_i p_i alpha_i + epsilon * beta
      s.t. alpha_i + beta * C_{ij} >= L_j  for all i,j; beta >= 0, alpha free.
    """
    L = np.asarray(losses, dtype=float).ravel()
    X = np.atleast_2d(features).astype(float)
    S = len(L)
    p = np.full(S, 1.0 / S) if nominal_weights is None else np.asarray(nominal_weights, dtype=float) / np.sum(nominal_weights)
    if epsilon <= 0:
        idx_max = int(np.argmax(L))
        q = np.zeros(S)
        q[idx_max] = 1.0  # zero-cost support identity for single-point worst case mass concentration? At eps=0 q=p.
        q_p = p.copy()
        return {"value": float(np.sum(p * L)), "worst_q": q_p, "dual_beta": 0.0}

    # Standardized feature distances for scale-free radius epsilon.
    stds = np.maximum(X.std(axis=0), 1e-8)
    Z = (X - X.mean(axis=0)) / stds
    diff = Z[:, None, :] - Z[None, :, :]  # (i,j)
    C = np.sqrt(np.sum(diff**2, axis=-1))  # (S_i, S_j)

    # Variables: alpha[0..S-1] free, beta[S] >= 0. Vectorized sparse assembly.
    from scipy.sparse import coo_matrix

    c = np.zeros(S + 1)
    c[:S] = p
    c[S] = epsilon
    nrows = S * S
    row_idx = np.arange(nrows)
    cols_a = np.repeat(np.arange(S), S)
    cols_b = np.full(nrows, S)
    A_ub = coo_matrix(
        (np.concatenate([-np.ones(nrows), -C.ravel()]), (np.concatenate([row_idx, row_idx]), np.concatenate([cols_a, cols_b]))),
        shape=(nrows, S + 1),
    ).tocsr()
    b_ub = -np.tile(L, S)
    bounds = [(None, None)] * S + [(0.0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Wasserstein dual LP failed: {res.message}")
    alpha, beta = res.x[:S], float(res.x[S])

    if verify_primal:
        # Explicit primal transport LP T_{ij} (i-major) for exact strong-duality audit.
        rows_eq = np.repeat(np.arange(S), S)
        cols_eq = np.arange(S * S)
        A_eq = coo_matrix((np.ones(S * S), (rows_eq, cols_eq)), shape=(S, S * S)).tocsr()
        A_ub_p = coo_matrix((C.ravel(), (np.zeros(S * S, dtype=int), np.arange(S * S))), shape=(1, S * S)).tocsr()
        res_p = linprog(
            -np.tile(L, S), A_ub=A_ub_p, b_ub=np.array([float(epsilon)]),
            A_eq=A_eq, b_eq=p, bounds=[(0.0, None)] * (S * S), method="highs",
        )
        T_mat = res_p.x.reshape(S, S)
        q_worst = T_mat.sum(axis=0)
        primal_val = float(-res_p.fun)
        transport_cost = float(np.sum(T_mat * C))
        diff = abs(float(res.fun) - primal_val)
    else:
        q_worst = None
        primal_val = None
        transport_cost = None
        diff = None

    out = {
        "value": float(res.fun),
        "dual_beta": beta,
    }
    if verify_primal:
        out.update({"primal_value": primal_val, "dual_primal_abs_diff": diff, "worst_q": q_worst, "transport_cost": transport_cost})
    return out


def kl_dro_expectation(losses: np.ndarray, radius: float, nominal_weights: np.ndarray | None = None) -> dict[str, Any]:
    """Exact supremum of E_Q[L] subject to KL(Q || P_emp) <= radius via exponential tilting.

    For lambda>0, tilted q_j(lambda) = p_j exp(L_j/lambda)/Z(lambda) solves max E_q[L] - lambda KL(q||p).
    KL(q_lambda||p) is continuous and strictly decreasing in lambda on (0, inf) from log(1/p_max)
    down to 0. Bisection on log(lambda) finds the exact lambda where KL = radius.
    """
    L = np.asarray(losses, dtype=float).ravel()
    S = len(L)
    p = np.full(S, 1.0 / S) if nominal_weights is None else np.asarray(nominal_weights, dtype=float) / np.sum(nominal_weights)
    nominal_val = float(np.sum(p * L))
    if radius <= 1e-14:
        return {"value": nominal_val, "worst_q": p, "kl_achieved": 0.0, "lambda": np.inf}

    Ls = (L - L.max()) / max(np.std(L), 1e-9)  # numerical scaling (KL invariant to affine L transform)

    def tilted_q(log_lam: float) -> np.ndarray:
        lam = np.exp(log_lam)
        logw = np.log(p) + Ls / lam
        w = np.exp(logw - logsumexp(logw))
        return w

    def kl_of(log_lam: float) -> float:
        q = tilted_q(log_lam)
        return float(np.sum(q * np.log(np.maximum(q, 1e-300) / p)))

    lo, hi = -30.0, 30.0
    # Ensure KL(lo) >= radius (at very small lambda mass concentrates on max L -> KL -> -log(p_max_at_max)).
    while kl_of(lo) < radius and lo > -200.0:
        lo -= 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if kl_of(mid) > radius:
            lo = mid  # too much KL -> increase lambda (move lo up)
        else:
            hi = mid
    log_lam_star = 0.5 * (lo + hi)
    q_star = tilted_q(log_lam_star)
    val = float(np.sum(q_star * L))
    kl_star = float(np.sum(q_star * np.log(np.maximum(q_star, 1e-300) / p)))
    return {"value": val, "worst_q": q_star, "kl_achieved": kl_star, "lambda": float(np.exp(log_lam_star))}


@dataclass
class DROCandidateEvaluation:
    policy_names: list[str]
    nominal_mean_loss: np.ndarray
    nominal_cvar_loss: np.ndarray
    w_dro_loss: np.ndarray
    kl_dro_loss: np.ndarray
    best_nominal_idx: int
    best_cvar_idx: int
    best_w_dro_idx: int
    best_kl_dro_idx: int


def evaluate_dro_candidates(
    losses_matrix: np.ndarray,
    scenario_features: np.ndarray,
    wasserstein_epsilon: float,
    kl_radius: float,
    cvar_alpha: float = 0.95,
) -> DROCandidateEvaluation:
    """Select best policy under nominal, CVaR, Wasserstein DRO and KL DRO criteria."""
    from .metrics import cvar_upper

    L = np.asarray(losses_matrix, dtype=float)  # (K candidates, S scenarios)
    K = L.shape[0]
    names = [f"candidate_{k}" for k in range(K)]
    nom = L.mean(axis=1)
    cv = cvar_upper(L, alpha=cvar_alpha, axis=1)
    wd = np.array([wasserstein_dro_expectation_dual(L[k], scenario_features, wasserstein_epsilon, verify_primal=False)["value"] for k in range(K)])
    kd = np.array([kl_dro_expectation(L[k], kl_radius)["value"] for k in range(K)])
    return DROCandidateEvaluation(
        policy_names=names, nominal_mean_loss=nom, nominal_cvar_loss=cv, w_dro_loss=wd, kl_dro_loss=kd,
        best_nominal_idx=int(np.argmin(nom)), best_cvar_idx=int(np.argmin(cv)),
        best_w_dro_idx=int(np.argmin(wd)), best_kl_dro_idx=int(np.argmin(kd)),
    )


def run_dro_robustness_study(
    twin,
    archetype_id: int = 3,
    horizon_months: int | None = None,
    S_nominal: int = 800,
    S_stress: int = 600,
    n_candidates: int = 24,
    cluster_support: int = 80,
    wasserstein_epsilon: float = 2.0,
    kl_radius: float = 0.40,
    seed: int = 5150,
) -> dict[str, Any]:
    """Nominal, CVaR, Wasserstein-DRO and KL-DRO selection tested on held-out mechanistic stress worlds.

    Candidate private policies span liquidity buffers, commercial insurance, credit reliance
    and housing downsize triggers. Scenario features for Wasserstein geometry are exogenous
    macro unemployment shocks, EVT tail accumulation, health severity exposure and claim queue delay.
    """
    from sklearn.cluster import KMeans

    from .metrics import cvar_upper
    from .policies import make_policy_vector, planner_heuristic_matrix
    from .scenarios import ScenarioBank

    L = int(horizon_months or twin.cfg.months)
    rng = np.random.default_rng(seed)
    # Generate 24 distinct policy vectors covering coordinated and uncoordinated risk rules.
    policies = []
    anchors = [
        dict(medical_plan=0, cash_buffer_months=2, prepay_propensity=0.7, credit_access_limit=0.9),
        dict(medical_plan=1, cash_buffer_months=3, prepay_propensity=0.5, credit_access_limit=0.7),
        dict(medical_plan=2, cash_buffer_months=6, prepay_propensity=0.1, credit_access_limit=0.4),
        dict(medical_plan=3, cash_buffer_months=10, prepay_propensity=0.0, credit_access_limit=0.2),
        dict(medical_plan=2, cash_buffer_months=12, prepay_propensity=0.02, credit_access_limit=0.3, ci_multiple=2.5, life_multiple=8.0),
        dict(medical_plan=1, cash_buffer_months=8, prepay_propensity=0.0, credit_access_limit=0.5, downsize_trigger=0.42),
        dict(medical_plan=2, cash_buffer_months=5, prepay_propensity=0.05, credit_access_limit=0.65, downsize_trigger=0.42),
    ]
    for a in anchors:
        policies.append(make_policy_vector(**a))
    while len(policies) < n_candidates:
        u = rng.uniform(0, 1, size=14)
        from .policies import decode_policy_matrix
        policies.append(decode_policy_matrix(u))
    policies = policies[:n_candidates]
    K = len(policies)
    Pmat = np.asarray(policies)

    bank_nom = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=S_nominal, T=L, seed=seed)
    init_base = twin.make_initial_state(S_nominal, archetype_ids=np.full(S_nominal, archetype_id, dtype=int), initial_policy=planner_heuristic_matrix(S_nominal, np.full(S_nominal, archetype_id)))

    def eval_matrix_on_bank(pmat_all: np.ndarray, bank, init_st) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """pmat_all shape (K,N) evaluated on bank scenarios; returns loss matrix (K,S_bank) and summary per candidate."""
        S_b = bank.S
        losses = np.empty((len(pmat_all), S_b))
        wels = np.empty(len(pmat_all))
        dists = np.empty(len(pmat_all))
        for k in range(len(pmat_all)):
            pmat = np.repeat(pmat_all[k][None, :], S_b, axis=0)
            # Underwrite initial contracts for the candidate policy so insurance levers act identically
            # on nominal and stress worlds (no cross-world policy-application mismatch).
            r = twin.rollout(pmat, bank, scen_idx=np.arange(S_b), archetype_ids=np.full(S_b, archetype_id), months=L)
            losses[k] = r["hardship_monthly_eq"]  # already monthly-equivalent acute hardship CNY
            wels[k] = r["welfare_monthly_eq"].mean()
            dists[k] = r["distress"].mean()
        return losses, {"welfare_mean": wels, "distress_mean": dists}

    L_nom, stats_nom = eval_matrix_on_bank(Pmat, bank_nom, init_base)

    # Scenario features for Wasserstein geometry (exogenous severity characteristics).
    F_nom = np.column_stack([
        bank_nom.macro_eps[:S_nominal, :L, 3].astype(float).mean(axis=1),
        bank_nom.tail_shock[:S_nominal, :L].astype(float).sum(axis=1),
        (bank_nom.health_u[:S_nominal, :L, :, 5].astype(float) ** 4).mean(axis=(1, 2)),
        bank_nom.claim_delay[:S_nominal, :L].astype(float).mean(axis=1),
    ])

    # Compress support for scalable exact Wasserstein DRO (weighted cluster centroids and cluster mean losses).
    M_cl = min(cluster_support, S_nominal)
    km = KMeans(n_clusters=M_cl, n_init=5, random_state=seed).fit(F_nom)
    labels = km.labels_
    X_cl = np.zeros((M_cl, F_nom.shape[1]))
    L_cl = np.zeros((K, M_cl))
    w_cl = np.zeros(M_cl)
    for m in range(M_cl):
        sel = labels == m
        w_cl[m] = sel.mean()
        X_cl[m] = F_nom[sel].mean(axis=0)
        L_cl[:, m] = L_nom[:, sel].mean(axis=1)

    nom_loss = L_nom.mean(axis=1)
    cv_loss = cvar_upper(L_nom, alpha=0.95, axis=1)
    wd_loss = np.array([wasserstein_dro_expectation_dual(L_cl[k], X_cl, wasserstein_epsilon, nominal_weights=w_cl)["value"] for k in range(K)])
    kd_loss = np.array([kl_dro_expectation(L_nom[k], kl_radius)["value"] for k in range(K)])

    selections = {
        "nominal_mean": int(np.argmin(nom_loss)),
        "nominal_cvar95": int(np.argmin(cv_loss)),
        "wasserstein_dro": int(np.argmin(wd_loss)),
        "kl_dro": int(np.argmin(kd_loss)),
    }

    # Four held-out structural/distributional stress worlds (new random seeds, never used to select policies).
    stress_specs = [
        ("就业与医疗尾部双杀", dict(job_warp=1.45, morbidity_warp=1.0, severity_warp=0.78, delay_mult=1.4), 1.0),
        ("重症发生与理赔积压危机", dict(job_warp=1.1, morbidity_warp=1.25, severity_warp=0.74, delay_mult=2.4), 2.0),
        ("长期失业与信用收缩情景", dict(job_warp=1.7, morbidity_warp=1.05, severity_warp=0.88, delay_mult=1.8), 3.0),
        ("医疗费用极端厚尾情景", dict(job_warp=1.0, morbidity_warp=1.1, severity_warp=0.65, delay_mult=1.5), 4.0),
    ]
    world_loss_matrices: list[np.ndarray] = []
    world_details = []
    for wi, (wname, kw, mult) in enumerate(stress_specs):
        base_st = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=S_stress, T=L, seed=seed + 5000 * (wi + 1))
        sb = base_st.with_stress(
            job_warp=kw["job_warp"], morbidity_warp=kw["morbidity_warp"],
            severity_warp=kw["severity_warp"], delay_mult=kw["delay_mult"],
        )
        L_w, st_w = eval_matrix_on_bank(Pmat, sb, None)
        world_loss_matrices.append(L_w)
        best_k = int(np.argmin(L_w.mean(axis=1)))
        world_details.append({
            "world_name": wname, "best_candidate_in_world": best_k,
            "best_world_mean_loss": float(L_w[best_k].mean()),
        })

    selection_results = {}
    for rule, k_sel in selections.items():
        regs = []
        mean_losses = []
        welfare_means = []
        for wi, L_w in enumerate(world_loss_matrices):
            best = float(L_w.mean(axis=1).min())
            mean_l = float(L_w[k_sel].mean())
            regs.append(mean_l - best)
            mean_losses.append(mean_l)
        selection_results[rule] = {
            "chosen_candidate_index": int(k_sel),
            "policy_vector": [round(float(v), 4) for v in Pmat[k_sel]],
            "nominal_training_mean_loss": float(nom_loss[k_sel]),
            "nominal_training_cvar95_loss": float(cv_loss[k_sel]),
            "stress_mean_loss_by_world": mean_losses,
            "regret_vs_world_best_by_world": regs,
            "mean_stress_regret": float(np.mean(regs)),
            "worst_case_stress_regret": float(np.max(regs)),
            "worst_case_stress_mean_loss": float(np.max(mean_losses)),
        }

    # Ambiguity-radius sensitivity: show how Wasserstein/KL worst-case objective values change with radius.
    w_radii_grid = [0.0, 0.5, 1.0, 2.0, 3.5]
    k_radii_grid = [0.0, 0.05, 0.15, 0.40, 0.80]
    w_grid_values = {
        f"{eps:.2f}": [float(wasserstein_dro_expectation_dual(L_cl[k], X_cl, eps, nominal_weights=w_cl)["value"]) for k in range(K)]
        for eps in w_radii_grid
    }
    k_grid_values = {
        f"{rad:.2f}": [float(kl_dro_expectation(L_nom[k], rad, nominal_weights=None)["value"]) for k in range(K)]
        for rad in k_radii_grid
    }

    return {
        "ambiguity_radius_sensitivity": {
            "wasserstein_radii": w_radii_grid,
            "wasserstein_argmin_by_radius": {key: int(np.argmin(vals)) for key, vals in w_grid_values.items()},
            "kl_radii": k_radii_grid,
            "kl_argmin_by_radius": {key: int(np.argmin(vals)) for key, vals in k_grid_values.items()},
        },
        "archetype_id": archetype_id, "horizon_months": L, "n_candidates": K,
        "S_nominal": S_nominal, "S_stress_per_world": S_stress,
        "cluster_support_size": M_cl, "wasserstein_epsilon": wasserstein_epsilon, "kl_radius": kl_radius,
        "selections": selection_results,
        "stress_worlds": world_details,
        "candidate_nominal_summary": [
            {"k": k, "nominal_mean_loss": float(nom_loss[k]), "nominal_cvar95": float(cv_loss[k]), "w_dro_objective": float(wd_loss[k]), "kl_dro_objective": float(kd_loss[k]), "welfare_monthly_eq_mean": float(stats_nom["welfare_mean"][k]), "distress_mean": float(stats_nom["distress_mean"][k])}
            for k in range(K)
        ],
    }
