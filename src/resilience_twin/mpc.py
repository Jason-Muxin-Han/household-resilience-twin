"""Stratified stochastic model predictive control (receding-horizon household policy adaptation).

At decision checkpoints, household states are partitioned into vulnerability clusters
by k-means on standardized balance-sheet, income-risk and health features. For each
cluster, cross-entropy optimization searches a local policy update over a simulated
future horizon starting from an actual representative state with conditioned macro
regimes and current contract states. Only the first execution block (e.g., 12 months)
is committed before re-observing and re-planning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .policies import POLICY_NAMES, decode_policy_matrix, encode_policy_matrix, planner_heuristic_matrix
from .optimize import ObjectiveConfig, private_objective_per_candidate


def kmeans_labels(X: np.ndarray, K: int, rng: np.random.Generator, n_iter: int = 25) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    n = len(X)
    K_eff = min(max(K, 1), max(1, n))
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-8)
    Z = (X - mu) / sd
    # K-means++ style deterministic spread seeding with rng.
    centers = np.empty((K_eff, Z.shape[1]), dtype=float)
    centers[0] = Z[int(rng.integers(0, n))]
    for k in range(1, K_eff):
        d2 = np.min(np.sum((Z[:, None, :] - centers[None, :k, :]) ** 2, axis=2), axis=1)
        total = d2.sum()
        idx = int(np.argmax(d2)) if total <= 1e-12 else int(rng.choice(n, p=d2 / total))
        centers[k] = Z[idx]
    labels = np.zeros(n, dtype=int)
    for _ in range(n_iter):
        dist = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dist, axis=1)
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for k in range(K_eff):
            sub = Z[labels == k]
            if len(sub) > 0:
                centers[k] = sub.mean(axis=0)
    return labels, centers


def _state_feature_matrix(twin, st) -> np.ndarray:
    cpi = np.maximum(st.cpi_index, 1e-9)
    liq_real = (st.cash + st.V_eq + st.V_bond) / cpi
    nw_real = st.nw_accrued / cpi
    m_real = (st.mortgage_principal + st.mortgage_arrears) / cpi
    d_real = st.consumer_debt / cpi
    health_burden = np.sum(st.member_active * (st.health == 1), axis=1) + 2.0 * np.sum(st.member_active * (st.health == 2), axis=1)
    ue_frac = np.sum((~st.employed) & st.member_active[:, :2], axis=1).astype(float)
    arrear_real = (st.bill_arrears + st.rent_arrears + st.mortgage_arrears) / cpi
    return np.column_stack([liq_real, nw_real, m_real, d_real, health_burden, ue_frac, arrear_real])


@dataclass
class MPCRunResult:
    metrics: dict[str, Any]
    history: list[dict[str, Any]]
    final_state_params_mean: dict[str, float]


def run_mpc_on_bank(
    twin,
    bank,
    archetype_ids: np.ndarray | None = None,
    env=None,
    initial_state=None,
    warm_policy_matrix: np.ndarray | None = None,
    obj_cfg: ObjectiveConfig | None = None,
    total_months: int | None = None,
    checkpoint_block: int = 12,
    lookahead_months: int = 36,
    n_clusters: int = 4,
    S_future: int = 96,
    pop_size: int = 8,
    n_ce_iter: int = 3,
    seed: int = 2026,
) -> MPCRunResult:
    """Execute state-feedback MPC on a fixed common-random-number bank; returns per-path OOS metrics."""
    from .scenarios import ScenarioBank

    T_total = int(total_months or bank.T)
    T_total = min(T_total, bank.T)
    n_paths = len(archetype_ids) if archetype_ids is not None else (initial_state.n if initial_state is not None else bank.S)
    if archetype_ids is None and initial_state is not None:
        arch_arr = initial_state.archetype_id.copy()
    elif archetype_ids is not None:
        arch_arr = np.asarray(archetype_ids, dtype=int)
    else:
        arch_arr = np.arange(n_paths) % twin.k_arch

    obj_cfg = obj_cfg or ObjectiveConfig()
    rng = np.random.default_rng(seed)

    # Baseline initial contracts: warm policy (default planner heuristic).
    if warm_policy_matrix is None:
        warm_policy_matrix = planner_heuristic_matrix(n_paths, arch_arr)
    warm_policy_matrix = np.asarray(warm_policy_matrix, dtype=float)
    if initial_state is None:
        st_real = twin.make_initial_state(n_paths, archetype_ids=arch_arr, initial_policy=warm_policy_matrix)
    else:
        st_real = twin.clone_state(initial_state)
        arch_arr = st_real.archetype_id.copy()
    if env is None:
        from .policies import PublicPolicyEnv
        env = PublicPolicyEnv.constant(n_paths)

    scen_idx_real = np.arange(n_paths, dtype=int) % bank.S
    current_params = warm_policy_matrix.copy()
    active_params = current_params.copy()
    history: list[dict[str, Any]] = []

    checkpoints = list(range(0, T_total, checkpoint_block))
    for cp in checkpoints:
        t_abs = cp
        # 1. Stratify current household states by vulnerability features.
        X_feat = _state_feature_matrix(twin, st_real)
        labels, centers = kmeans_labels(X_feat, n_clusters, rng, n_iter=20)
        K_eff = int(labels.max()) + 1

        # Pick actual representative row nearest each cluster centroid (in standardized feature space).
        mu_f = X_feat.mean(axis=0)
        sd_f = np.maximum(X_feat.std(axis=0), 1e-8)
        Z_f = (X_feat - mu_f) / sd_f
        rep_real_indices = []
        mu_unit_clusters = []
        for k in range(K_eff):
            members = np.where(labels == k)[0]
            sub_z = Z_f[members]
            c_k = centers[k] if k < len(centers) else sub_z.mean(axis=0)
            nearest_local = int(np.argmin(np.sum((sub_z - c_k[None, :]) ** 2, axis=1)))
            rep_real_indices.append(int(members[nearest_local]))
            mu_unit_clusters.append(encode_policy_matrix(np.mean(current_params[members], axis=0)))
        rep_real_indices = np.array(rep_real_indices, dtype=int)
        mu_u = np.array(mu_unit_clusters, dtype=float)
        sigma_u = np.full_like(mu_u, 0.16)
        n_elite = max(2, int(np.ceil(pop_size * 0.25)))

        # 2. Fresh future scenario bank conditioned on current regime cross-section.
        S_fut = min(S_future, bank.S)
        current_regimes = bank.regime[scen_idx_real, min(cp, bank.T - 1)].astype(int)
        init_reg_fut = rng.choice(current_regimes, size=S_fut, replace=True) if len(current_regimes) > 0 else None
        H = int(min(lookahead_months, max(checkpoint_block, T_total - cp)))
        H = min(H, max(checkpoint_block, T_total - cp)) if cp < T_total else checkpoint_block
        bank_future = ScenarioBank.build(
            twin.macro_cal, twin.severity_dist, S=S_fut, T=H, seed=int(rng.integers(1, 2**31 - 1)),
            initial_regimes=init_reg_fut,
        )

        # Map all K*pop*S_fut planning rows to representative initial states and scenario streams.
        reps_state = st_real.take(rep_real_indices)
        P = pop_size
        S = S_fut
        init_rep_rows = reps_state.take(np.repeat(np.arange(K_eff), P * S))
        scen_idx_rows = np.tile(np.arange(S, dtype=int), K_eff * P)
        env_row_indices = np.repeat(rep_real_indices, P * S)
        env_rows = env.select(env_row_indices)

        best_x_u = mu_u.copy()
        best_s = np.full(K_eff, np.inf)
        ce_first_mean_score = None
        ce_last_mean_score = None

        for it in range(n_ce_iter):
            cand_unit = np.empty((K_eff, P, len(current_params[0])), dtype=float)
            for k in range(K_eff):
                cand_unit[k] = np.clip(rng.normal(mu_u[k], sigma_u[k], size=(P, cand_unit.shape[2])), 0.0, 1.0)
                cand_unit[k, 0] = np.clip(mu_u[k], 0.0, 1.0)
            # Also evaluate previous best explicitly as candidate 1 from iter 1 onward.
            if it > 0 and P >= 2:
                cand_unit[:, 1, :] = best_x_u
            dec_cand = decode_policy_matrix(cand_unit.reshape(-1, cand_unit.shape[2])).reshape(K_eff, P, -1)
            pmat_rows = np.repeat(dec_cand.reshape(-1, dec_cand.shape[2]), S, axis=0)

            res = twin.rollout(
                pmat_rows, bank_future, scen_idx=scen_idx_rows, initial_state=init_rep_rows,
                env=env_rows, months=H, start_month=t_abs, fork_lookahead=True,
                apply_candidate_initial_contracts=False,
            )
            scores = private_objective_per_candidate(res, K_eff * P, S, obj_cfg).reshape(K_eff, P)
            if it == 0:
                ce_first_mean_score = float(scores.mean())
            ce_last_mean_score = float(scores.mean())

            for k in range(K_eff):
                order = np.argsort(scores[k])
                elites = cand_unit[k, order[:n_elite], :]
                mu_new = elites.mean(axis=0)
                sd_new = elites.std(axis=0)
                mu_u[k] = np.clip(0.65 * mu_new + 0.35 * mu_u[k], 0.0, 1.0)
                sigma_u[k] = np.maximum(0.65 * sd_new + 0.35 * sigma_u[k], 0.03)
                kmin = int(order[0])
                if scores[k, kmin] < best_s[k]:
                    best_s[k] = float(scores[k, kmin])
                    best_x_u[k] = cand_unit[k, kmin].copy()
                mu_u[k] = np.clip(0.85 * mu_u[k] + 0.15 * best_x_u[k], 0.0, 1.0)

        # 3. Decode chosen parameter vector per cluster and apply to actual paths for next block.
        new_cluster_policies = decode_policy_matrix(best_x_u)
        for k in range(K_eff):
            active_params[labels == k] = new_cluster_policies[k]

        exec_end = min(T_total, cp + checkpoint_block)
        for t_exec in range(cp, exec_end):
            twin.step_month(st_real, active_params, bank, scen_idx_real, t_exec, t_exec, env=env)

        history.append({
            "checkpoint_month": float(cp),
            "execution_end_month": float(exec_end),
            "n_active_clusters": float(K_eff),
            "cluster_shares": [float(np.mean(labels == k)) for k in range(K_eff)],
            "planning_objective_mean_iter0": ce_first_mean_score,
            "planning_objective_mean_last": ce_last_mean_score,
            "chosen_policy_mean_by_cluster": {
                k: {name: float(np.mean(active_params[labels == k, j])) for j, name in enumerate(POLICY_NAMES)}
                for k in range(K_eff)
            },
            "realized_liquid_mean_real": float(np.mean((st_real.cash + st_real.V_eq + st_real.V_bond) / st_real.cpi_index)),
            "realized_cum_distress_rate": float(st_real.distress_ever.mean()),
            "audit_max_abs_err": float(max(np.max(st_real.audit_cash_err), np.max(st_real.audit_nw_err), np.max(st_real.audit_nonnegative_err))),
        })

    metrics = twin._summarize(st_real, months_run=T_total)
    final_mean = {name: float(np.mean(active_params[:, j])) for j, name in enumerate(POLICY_NAMES)}
    return MPCRunResult(metrics=metrics, history=history, final_state_params_mean=final_mean)


def run_static_policy_on_bank(
    twin,
    bank,
    policy_matrix: np.ndarray,
    archetype_ids: np.ndarray | None = None,
    initial_state=None,
    env=None,
    total_months: int | None = None,
) -> dict[str, Any]:
    T_total = min(int(total_months or bank.T), bank.T)
    pmat = np.asarray(policy_matrix, dtype=float)
    if pmat.ndim == 1:
        n = len(archetype_ids) if archetype_ids is not None else bank.S
        pmat = np.repeat(pmat[None, :], n, axis=0)
    return twin.rollout(pmat, bank, initial_state=initial_state, archetype_ids=archetype_ids, env=env, months=T_total)
