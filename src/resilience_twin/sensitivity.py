"""Global sensitivity analysis: Morris screening, Saltelli/Sobol variance decomposition, and structural model ensembles.

All variance decompositions are computed directly on the nonlinear coupled digital twin
using vectorized parameter batches on common random numbers -- no black-box surrogate model
is needed for the Sobol estimates. Outputs decompose variance of (a) mean catastrophe
probability and (b) tail CVaR95 of financial hardship across the 24-dimensional input space
comprising 14 household decision levers and 10 structural risk parameters.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import qmc, spearmanr

from .policies import POLICY_NAMES, make_policy_vector, planner_heuristic_matrix, naive_status_quo_matrix
from .twin import STRUCT_PARAM_SPECS, HouseholdTwin, evaluate_joint_unit_sets, parallel_evaluate_joint_unit_sets


def sobol_from_matrices(
    fA: np.ndarray,
    fB: np.ndarray,
    fAB: np.ndarray,
    n_boot: int = 200,
    seed: int = 123,
    fBA: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Saltelli (2010) first-order and Jansen (1999) total-effect Sobol estimators with row bootstrap CIs.

    fA, fB shape (N,). fAB has shape (N,k) with column i = f(A with col i from B).
    fBA (recommended) has shape (N,k) with column i = f(B with col i from A).
    Estimators:
      S1_i = Cov(fA, fBA_i - fB) / V   (Saltelli 2010 local-perturbation form: fBA_i - fB differs
             ONLY in coordinate i, avoiding both (1 - large) cancellation and the shared 24-dim
             common-mode fluctuation of (fB - fA)^2).
      ST_i = E[(fA - fAB_i)^2] / (2V)  (Jansen 1999 pure squared-difference form).
    """
    a = np.asarray(fA, dtype=float).ravel()
    b = np.asarray(fB, dtype=float).ravel()
    ab = np.asarray(fAB, dtype=float)
    ba = np.asarray(fBA, dtype=float) if fBA is not None else None
    N, k = ab.shape
    V = float(np.var(np.concatenate([a, b]), ddof=1))
    if V <= 1e-20:
        return {"S1": np.zeros(k), "ST": np.zeros(k), "S1_ci_low": np.zeros(k), "S1_ci_high": np.zeros(k), "ST_ci_low": np.zeros(k), "ST_ci_high": np.zeros(k), "variance": np.full(k, V)}

    ST = np.mean((a[:, None] - ab) ** 2, axis=0) / (2.0 * V)
    if ba is not None:
        d_loc = ba - b[:, None]
        S1 = (np.mean(a[:, None] * d_loc, axis=0) - float(np.mean(a)) * np.mean(d_loc, axis=0)) / V
    else:
        d_loc = None
        S1 = (np.mean(b[:, None] * ab, axis=0) - float(np.mean(b)) * np.mean(ab, axis=0)) / V

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    a_b = a[idx]
    b_b = b[idx]
    ab_b = ab[idx]
    V_b = np.maximum(np.var(np.concatenate([a_b, b_b], axis=1), axis=1, ddof=1), 1e-20)
    ST_b = np.mean((a_b[:, :, None] - ab_b) ** 2, axis=1) / (2.0 * V_b[:, None])
    if ba is not None and d_loc is not None:
        d_b = d_loc[idx]
        S_b = (np.mean(a_b[:, :, None] * d_b, axis=1) - a_b.mean(axis=1)[:, None] * d_b.mean(axis=1)) / V_b[:, None]
    else:
        S_b = (np.mean(b_b[:, :, None] * ab_b, axis=1) - b_b.mean(axis=1)[:, None] * ab_b.mean(axis=1)) / V_b[:, None]

    return {
        "S1": S1, "ST": ST,
        "max_abs_ST_minus_S1_negative_excess": float(np.max(S1 - ST)),
        "s1_exceeds_st_fraction": float(np.mean(S1 > ST + 0.05)),
        "S1_ci_low": np.quantile(S_b, 0.025, axis=0),
        "S1_ci_high": np.quantile(S_b, 0.975, axis=0),
        "ST_ci_low": np.quantile(ST_b, 0.025, axis=0),
        "ST_ci_high": np.quantile(ST_b, 0.975, axis=0),
        "bootstrap_neg_share": np.mean(S_b < -0.05, axis=0),
        "variance": np.full(k, V),
    }


def run_sobol_generic(
    fn: Callable[[np.ndarray], dict[str, np.ndarray]],
    k: int,
    N: int = 160,
    n_boot: int = 200,
    seed: int = 2026,
) -> dict[str, dict[str, np.ndarray]]:
    """Scrambled Sobol Saltelli design with (2k+2)*N model evaluations for S1 and ST.

    Uses ONE scrambled Sobol sequence of dimension 2k split into A=U[:, :k], B=U[:, k:] (screening
    32 candidate Owen scramble seeds deterministically for minimal cross-block column correlation
    to mitigate GF(2) direction-number linear dependencies at finite N), then forms both
    AB_i (A with col i from B) and BA_i (B with col i from A).
    """
    X_all, best_score = build_saltelli_design(k, N, seed)
    out_all = fn(X_all)
    return sobol_results_from_design_outputs(out_all, k, N, n_boot=n_boot, seed=seed, design_score=best_score)


def build_saltelli_design(k: int, N: int, seed: int = 2026) -> tuple[np.ndarray, float]:
    """Construct deterministic (2k+2)*N Saltelli rows [A, B, AB_1..k, BA_1..k] with screened scramble."""
    if N <= 0 or (N & (N - 1)) != 0:
        raise ValueError(f"Sobol base sample size N must be a positive power of 2, got {N}")
    best_U = None
    best_score = np.inf
    for s_off in range(32):
        U_cand = qmc.Sobol(d=2 * k, scramble=True, seed=seed + 131 * s_off).random(N)
        A_c, B_c = U_cand[:, :k], U_cand[:, k:]
        C_cross = np.corrcoef(np.hstack([A_c, B_c]).T)[:k, k:]
        C_a = np.corrcoef(A_c.T) - np.eye(k)
        C_b = np.corrcoef(B_c.T) - np.eye(k)
        score = float(max(np.max(np.abs(C_cross)), np.max(np.abs(C_a)), np.max(np.abs(C_b))))
        if score < best_score:
            best_score, best_U = score, U_cand
    assert best_U is not None
    U = best_U
    A = U[:, :k].copy()
    B = U[:, k:].copy()
    AB_list, BA_list = [], []
    for i in range(k):
        m = A.copy()
        m[:, i] = B[:, i]
        AB_list.append(m)
        mb = B.copy()
        mb[:, i] = A[:, i]
        BA_list.append(mb)
    return np.vstack([A, B] + AB_list + BA_list), float(best_score)


def sobol_results_from_design_outputs(
    out_all: dict[str, np.ndarray],
    k: int,
    N: int,
    n_boot: int = 200,
    seed: int = 2026,
    design_score: float = 0.0,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    total_rows = (2 * k + 2) * N
    for key, vals in out_all.items():
        v = np.asarray(vals, dtype=float)
        if v.shape != (total_rows,):
            continue
        fA = v[:N]
        fB = v[N:2 * N]
        fAB = np.stack([v[(2 + i) * N:(3 + i) * N] for i in range(k)], axis=1)
        fBA = np.stack([v[(2 + k + i) * N:(3 + k + i) * N] for i in range(k)], axis=1)
        results[key] = sobol_from_matrices(fA, fB, fAB, n_boot=n_boot, seed=seed + 77, fBA=fBA)
    results["_design_max_abs_AB_corr"] = float(design_score)
    return results


def morris_elementary_effects(
    fn: Callable[[np.ndarray], dict[str, np.ndarray]],
    k: int,
    n_trajectories: int = 16,
    delta: float = 0.2,
    seed: int = 314,
) -> dict[str, dict[str, np.ndarray]]:
    """One-at-a-time Morris trajectories on [0,1]^k with direction-safe fixed step size."""
    rng = np.random.default_rng(seed)
    design_blocks: list[np.ndarray] = []
    meta: list[tuple[int, int, float]] = []  # (traj_id, step_j, signed_delta)
    p_levels = np.linspace(0.0, 1.0 - delta, max(4, int(round(1.0 / delta))))

    for r in range(n_trajectories):
        # Random base on grid within [0, 1-delta].
        x = rng.choice(p_levels, size=k).astype(float)
        perm = rng.permutation(k)
        x_cur = x.copy()
        block = [x_cur.copy()]
        step_info = []
        for j_pos, j in enumerate(perm):
            direction = 1.0 if x_cur[j] <= 1.0 - delta + 1e-12 else -1.0
            x_next = x_cur.copy()
            x_next[j] = np.clip(x_cur[j] + direction * delta, 0.0, 1.0)
            actual_signed = x_next[j] - x_cur[j]
            block.append(x_next.copy())
            step_info.append((j, actual_signed))
            x_cur = x_next
        # Store trajectory matrix and mapping of elementary effect entries.
        start_idx = sum(b.shape[0] for b in design_blocks)
        design_blocks.append(np.array(block))
        # Flatten (k effects) into global design rows later via index bookkeeping.
        if r == 0:
            ee_index_map: list[list[int]] = [[] for _ in range(k)]
        base_offset = start_idx
        for s_pos, (j, sd) in enumerate(step_info):
            ee_index_map[j].append((base_offset + s_pos, base_offset + s_pos + 1, sd))  # type: ignore[arg-type]

    X_design = np.vstack(design_blocks)
    out = fn(X_design)
    results: dict[str, dict[str, np.ndarray]] = {}
    for key, y in out.items():
        y = np.asarray(y, dtype=float)
        if len(y) != X_design.shape[0]:
            continue
        mu = np.zeros(k)
        mu_star = np.zeros(k)
        sd_ee = np.zeros(k)
        for j in range(k):
            entries = ee_index_map[j]
            ees = np.array([(y[i1] - y[i0]) / sd if abs(sd) > 1e-12 else 0.0 for (i0, i1, sd) in entries], dtype=float)
            mu[j] = float(np.mean(ees))
            mu_star[j] = float(np.mean(np.abs(ees)))
            sd_ee[j] = float(np.std(ees, ddof=1)) if len(ees) > 1 else 0.0
        results[key] = {"mu": mu, "mu_star": mu_star, "sigma": sd_ee}
    return results


class LognormalSeverityLaw:
    """Pure lognormal medical severity comparator (thin tail relative to GPD-spliced law)."""

    def __init__(self, mean: float = 18_000.0, cv: float = 1.10):
        self.mean_target = mean
        self.sigma = float(np.sqrt(np.log1p(cv**2)))
        self.mu = float(np.log(mean) - 0.5 * self.sigma**2)

    def ppf(self, u: np.ndarray | float) -> np.ndarray | float:
        from scipy.stats import norm
        return np.exp(self.mu + self.sigma * norm.ppf(np.clip(u, 1e-10, 1 - 1e-10)))

    def empirical_mean(self, n: int = 10, seed: int = 1) -> float:
        return float(np.exp(self.mu + 0.5 * self.sigma**2))


def _save_step_npz(path: Path, d: dict[str, Any]) -> None:
    flat: dict[str, np.ndarray] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            for fk, fv in v.items():
                flat[f"{k}__{fk}"] = np.asarray(fv)
        else:
            flat[k] = np.asarray(v)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **flat)
    tmp.replace(path)


def _load_step_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        out: dict[str, Any] = {}
        for k in z.files:
            arr = z[k]
            if "__" in k:
                top, sub = k.split("__", 1)
                out.setdefault(top, {})[sub] = arr[()] if arr.ndim == 0 else arr
            else:
                out[k] = arr[()] if arr.ndim == 0 else arr
        return out


def _run_cached_npz(cache_dir: Path | None, name: str, fn) -> dict[str, Any]:
    if cache_dir is None:
        return fn()
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{name}.npz"
    if p.exists():
        return _load_step_npz(p)
    val = fn()
    _save_step_npz(p, val)
    return val


def run_global_sensitivity_study(
    twin: HouseholdTwin,
    horizon_months: int | None = None,
    N_sobol: int = 256,
    S_scen: int = 64,
    r_morris: int = 12,
    n_boot: int = 200,
    seed: int = 2026,
    cache_dir: str | Path | None = None,
    n_jobs: int = 8,
) -> dict[str, Any]:
    cdir = Path(cache_dir) if cache_dir is not None else None
    L = int(horizon_months or twin.cfg.months)
    k = 24
    bank = __import__("resilience_twin.scenarios", fromlist=["ScenarioBank"]).ScenarioBank.build(
        twin.macro_cal, twin.severity_dist, S=max(S_scen, 64), T=L, seed=seed + 909
    )

    names = list(POLICY_NAMES) + [s[0] for s in STRUCT_PARAM_SPECS]
    kinds = ["家庭决策参数"] * 14 + ["外部/结构风险参数"] * 10
    labels_cn = [
        "商业医疗险档位", "重疾险保额倍数", "定期寿险保额倍数", "失能收入险替代比例",
        "现金缓冲目标(月)", "权益资产目标权重", "提前还贷倾向", "技能/培训预算占比",
        "正式照护外包偏好", "消费弹性调整", "预防保健支出占比", "主动售房压力阈值",
        "信用额度使用意愿上限", "资产再平衡阈值带",
    ] + [s[3] for s in STRUCT_PARAM_SPECS]

    # 1. Morris screening on all 24 inputs (fast one-at-a-time).
    if N_sobol & (N_sobol - 1) != 0:
        raise ValueError(f"N_sobol must be a power of two for Sobol balance properties, got {N_sobol}")
    S_morris = min(S_scen, 64)
    sens_arch = 3  # high-LTV flexible-employment household (sharp insurance & liquidity interactions)
    tag = f"L{L}_N{N_sobol}_S{S_scen}_r{r_morris}_s{seed}"
    morris = _run_cached_npz(
        cdir, f"morris_{tag}",
        lambda: morris_elementary_effects(
            lambda X: parallel_evaluate_joint_unit_sets(twin, X, bank, S_scen=S_morris, horizon_months=L, sets_per_chunk=20, archetype_id=sens_arch, n_jobs=n_jobs),
            k=k, n_trajectories=r_morris, delta=0.2, seed=seed + 1,
        ),
    )

    # 2. Direct Saltelli/Sobol on full 24-dimensional space (no surrogate model).
    sobol = _run_cached_npz(
        cdir, f"sobol_main_{tag}",
        lambda: run_sobol_generic(
            lambda X: parallel_evaluate_joint_unit_sets(twin, X, bank, S_scen=S_scen, horizon_months=L, sets_per_chunk=16, archetype_id=sens_arch, n_jobs=n_jobs),
            k=k, N=N_sobol, n_boot=n_boot, seed=seed + 2,
        ),
    )

    # 3. Convergence check: half-size Sobol matrix (N/2) rank correlation with main estimate.
    sobol_half = _run_cached_npz(
        cdir, f"sobol_half_{tag}",
        lambda: run_sobol_generic(
            lambda X: parallel_evaluate_joint_unit_sets(twin, X, bank, S_scen=S_scen, horizon_months=L, sets_per_chunk=16, archetype_id=sens_arch, n_jobs=n_jobs),
            k=k, N=max(N_sobol // 2, 8), n_boot=20, seed=seed + 202,
        ),
    )

    outputs_summary: dict[str, Any] = {}
    for key in ("distress", "hardship_mean", "hardship_cvar95", "welfare"):
        s = sobol[key]
        m = morris[key]
        s1, st = s["S1"], s["ST"]
        order = np.argsort(-s1)
        rank_s1 = np.empty(k, dtype=int)
        rank_s1[order] = np.arange(1, k + 1)
        spearman_morris_sobol = float(spearmanr(m["mu_star"], st).statistic)
        rows = []
        for j in range(k):
            rows.append({
                "index": j, "name": names[j], "label_cn": labels_cn[j], "kind": kinds[j],
                "S1": float(s1[j]), "S1_ci_low": float(s["S1_ci_low"][j]), "S1_ci_high": float(s["S1_ci_high"][j]),
                "ST": float(st[j]), "ST_ci_low": float(s["ST_ci_low"][j]), "ST_ci_high": float(s["ST_ci_high"][j]),
                "interaction_excess_ST_minus_S1": float(st[j] - s1[j]),
                "morris_mu_star": float(m["mu_star"][j]), "morris_sigma": float(m["sigma"][j]),
                "rank_by_S1": int(rank_s1[j]),
            })
        rows_sorted = sorted(rows, key=lambda r: -r["S1"])
        policy_S1_sum = float(np.sum([max(0.0, r["S1"]) for r in rows if r["kind"] == "家庭决策参数"]))
        struct_S1_sum = float(np.sum([max(0.0, r["S1"]) for r in rows if r["kind"] != "家庭决策参数"]))
        sum_S1 = float(np.sum(s1))
        outputs_summary[key] = {
            "total_variance_across_parameter_prior": float(s["variance"][0]),
            "sum_first_order_S1_raw": sum_S1,
            "estimated_interaction_variance_share_1_minus_sumS1": float(1.0 - sum_S1),
            "policy_main_effect_share_sumS1": policy_S1_sum,
            "structural_main_effect_share_sumS1": struct_S1_sum,
            "spearman_rank_corr_morris_mu_star_vs_sobol_ST": spearman_morris_sobol,
            "max_S1_minus_ST_excess": float(s["max_abs_ST_minus_S1_negative_excess"]),
            "s1_exceeds_st_fraction": float(s["s1_exceeds_st_fraction"]),
            "sum_ST_raw": float(np.sum(st)),
            "sobol_half_N_rank_corr_ST": float(spearmanr(s["ST"], sobol_half[key]["ST"]).statistic),
            "top_parameters_by_S1": rows_sorted[:10],
            "all_parameters": rows,
        }

    # 4. Structural model ensemble test on policy robustness to medical-tail specification.
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)
        ep = cdir / f"ensemble_{tag}.json"
        if ep.exists():
            ensemble = json.loads(ep.read_text(encoding="utf-8"))
        else:
            ensemble = run_model_ensemble_study(twin, horizon_months=L, S=900, seed=seed + 55)
            from .pipeline import to_jsonable
            ep.write_text(json.dumps(to_jsonable(ensemble), ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        ensemble = run_model_ensemble_study(twin, horizon_months=L, S=900, seed=seed + 55)

    return {
        "horizon_months": L, "k_inputs": k, "N_sobol_base": N_sobol, "S_scenarios_per_eval": S_scen,
        "sensitivity_target_archetype_id": sens_arch,
        "sobol_design_max_abs_AB_correlation": float(sobol["_design_max_abs_AB_corr"]),
        "morris_trajectories": r_morris,
        "main_sobol_parameter_set_evaluations": (2 * k + 2) * N_sobol,
        "total_sobol_parameter_set_evaluations_including_half_N": (2 * k + 2) * (N_sobol + max(N_sobol // 2, 8)),
        "morris_parameter_set_evaluations": (k + 1) * r_morris,
        "equivalent_full_horizon_paths_simulated_for_main_sobol": (2 * k + 2) * N_sobol * S_scen,
        "parameter_ranges": {
            "policy": [(lo, hi, step) for (_, lo, hi, step) in __import__("resilience_twin.policies", fromlist=["POLICY_SPECS"]).POLICY_SPECS],
            "structural": [(s[1], s[2]) for s in STRUCT_PARAM_SPECS],
        },
        "outputs": outputs_summary,
        "model_ensemble": ensemble,
    }


def summarize_ensemble_decision(
    regret_summary: list[dict[str, Any]],
    cells: list[dict[str, Any]] | None = None,
    distress_shadow_price_cny_per_mo: float = 2_000.0,
) -> dict[str, Any]:
    """Decision-theoretic summary of structural model ensemble across risk attitudes.

    Pure mean welfare regret can be zero for a policy with high catastrophe probability (naive
    prepayment raises terminal wealth in surviving paths while exposing 14.7pp more distress).
    Risk-adjusted regret adds distress excess valued at an explicit monthly CNY shadow price.
    """
    models = sorted({c["model"] for c in cells}) if cells else []
    rows = []
    for r in regret_summary:
        if cells and models:
            d_ex_by_m = []
            for m in models:
                d_min = min(c["distress_prob"] for c in cells if c["model"] == m)
                d_p = next(c["distress_prob"] for c in cells if c["model"] == m and c["policy"] == r["policy"])
                d_ex_by_m.append(d_p - d_min)
            w_by_m = list(r["welfare_regret_by_model_cny_month"])
            ra_worst = float(max(w + distress_shadow_price_cny_per_mo * de for w, de in zip(w_by_m, d_ex_by_m)))
        else:
            d_ex_by_m = []
            ra_worst = float(r["mean_welfare_regret_across_models"] + distress_shadow_price_cny_per_mo * r["mean_distress_excess_across_models"])
        rows.append({
            "policy": r["policy"],
            "mean_welfare_regret": float(r["mean_welfare_regret_across_models"]),
            "worst_welfare_regret": float(r["worst_welfare_regret_across_models"]),
            "mean_distress_excess": float(r["mean_distress_excess_across_models"]),
            "risk_adjusted_mean_regret": float(r["mean_welfare_regret_across_models"] + distress_shadow_price_cny_per_mo * r["mean_distress_excess_across_models"]),
            "risk_adjusted_worst_regret": ra_worst,
        })
    return {
        "distress_shadow_price_cny_per_month": float(distress_shadow_price_cny_per_mo),
        "minimax_welfare_regret_policy": min(rows, key=lambda x: x["worst_welfare_regret"])["policy"],
        "minimax_risk_adjusted_worst_regret_policy": min(rows, key=lambda x: x["risk_adjusted_worst_regret"])["policy"],
        "min_mean_distress_excess_policy": min(rows, key=lambda x: x["mean_distress_excess"])["policy"],
        "policy_tradeoff_table": rows,
    }


def run_model_ensemble_study(twin: HouseholdTwin, horizon_months: int, S: int = 900, seed: int = 707) -> dict[str, Any]:
    """Evaluate fixed policies under alternative medical severity models (model misspecification regret)."""
    from .distributions import SplicedLognormalGPD
    from .scenarios import ScenarioBank

    arch_id = 3  # high-LTV household where medical/liquidity interactions are sharpest
    arch_vec = np.full(S, arch_id, dtype=int)
    base_twin = HouseholdTwin(
        twin.macro_cal, twin.mortality, None, twin.cfg,
        public_coinsurance_mult=twin.public_coinsurance_mult,
    )
    policies = {
        "naive_high_prepay_low_buffer": naive_status_quo_matrix(S, arch_vec),
        "planner_rule": planner_heuristic_matrix(S, arch_vec),
        "resilient_balanced": np.repeat(make_policy_vector(medical_plan=2, ci_multiple=2.0, life_multiple=5.0, di_ratio=0.3, cash_buffer_months=8.0, equity_share=0.45, prepay_propensity=0.05, credit_access_limit=0.45, downsize_trigger=0.45)[None, :], S, axis=0),
        "heavy_self_insurance": np.repeat(make_policy_vector(medical_plan=1, cash_buffer_months=12.0, equity_share=0.35, prepay_propensity=0.0, credit_access_limit=0.3)[None, :], S, axis=0),
    }

    xi_base = float(np.clip(twin.macro_cal.tail_gpd.xi, 0.16, 0.32))
    models = {
        "GPD_spliced_baseline": twin.severity_dist,
        "Lognormal_thin_tail": LognormalSeverityLaw(mean=18_000.0, cv=1.10),
        "GPD_heavy_tail_xi040": SplicedLognormalGPD.from_mean_cv_and_tail(mean=18_000.0, cv=1.65, tail_quantile=0.80, xi=0.40),
    }

    bank = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=S, T=horizon_months, seed=seed)
    table = []
    model_policy_welfare: dict[str, dict[str, float]] = {}
    for mname, dist in models.items():
        t_model = HouseholdTwin(
            twin.macro_cal, twin.mortality, None, twin.cfg,
            public_coinsurance_mult=twin.public_coinsurance_mult, severity_dist=dist,
        )
        wels = {}
        dists = {}
        for pname, pmat in policies.items():
            r = t_model.rollout(pmat, bank, scen_idx=np.arange(S), archetype_ids=arch_vec)
            w = float(r["welfare_monthly_eq"].mean())
            d = float(r["distress"].mean())
            wels[pname] = w
            dists[pname] = d
            table.append({"model": mname, "policy": pname, "welfare_monthly_eq_mean": w, "distress_prob": d, "audit_max": float(r["audit_max_abs_err"].max())})
        model_policy_welfare[mname] = wels

    # Regret of each fixed policy relative to best available policy inside each model specification.
    regret_rows = []
    for pname in policies:
        regrets_w = []
        regrets_d = []
        for mname in models:
            w_best = max(model_policy_welfare[mname].values())
            w_p = model_policy_welfare[mname][pname]
            regrets_w.append(w_best - w_p)  # welfare foregone (higher worse)
            d_best = min(r["distress_prob"] for r in table if r["model"] == mname)
            d_p = next(r["distress_prob"] for r in table if r["model"] == mname and r["policy"] == pname)
            regrets_d.append(d_p - d_best)
        regret_rows.append({
            "policy": pname,
            "welfare_regret_by_model_cny_month": regrets_w,
            "distress_excess_by_model": regrets_d,
            "mean_welfare_regret_across_models": float(np.mean(regrets_w)),
            "worst_welfare_regret_across_models": float(np.max(regrets_w)),
            "mean_distress_excess_across_models": float(np.mean(regrets_d)),
        })
    best_minimax_policy = min(regret_rows, key=lambda r: r["worst_welfare_regret_across_models"])["policy"]
    return {
        "models_tested": list(models.keys()),
        "policies_tested": list(policies.keys()),
        "cells": table,
        "regret_summary": regret_rows,
        "minimax_welfare_regret_policy": best_minimax_policy,
        "decision_summary": summarize_ensemble_decision(regret_rows, table),
    }


def sensitivity_paths(cache_dir: Path, N_sobol: int, S_scen: int, r_morris: int, seed: int, kind: str) -> tuple[str, Path | None]:
    """Resolve tag and standard combined-cache path used by run_global_sensitivity_study."""
    tag = f"L60_N{N_sobol}_S{S_scen}_r{r_morris}_s{seed}"
    combined = (cache_dir / f"{kind}_{tag}.npz") if kind != "morris" else (cache_dir / f"morris_{tag}.npz")
    return tag, combined


def run_morris_step_only(
    twin: HouseholdTwin,
    S_scen: int = 48,
    r_morris: int = 12,
    seed: int = 123,
    n_jobs: int = 8,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    L = 60
    k = 24
    bank = __import__("resilience_twin.scenarios", fromlist=["ScenarioBank"]).ScenarioBank.build(
        twin.macro_cal, twin.severity_dist, S=max(S_scen, 64), T=L, seed=seed + 909,
    )
    fn = lambda X: parallel_evaluate_joint_unit_sets(twin, X, bank, S_scen=min(S_scen, 64), horizon_months=L, sets_per_chunk=20, archetype_id=3, n_jobs=n_jobs)
    res = morris_elementary_effects(fn, k=k, n_trajectories=r_morris, delta=0.2, seed=seed + 1)
    if cache_dir is not None:
        tag = f"L{L}_N256_S{S_scen}_r{r_morris}_s{seed}"
        _save_step_npz(cache_dir / f"morris_{tag}.npz", res)
    return res


def run_sobol_design_part(
    twin: HouseholdTwin,
    kind: str,
    part_index: int,
    n_parts: int,
    N_sobol: int = 256,
    S_scen: int = 48,
    r_morris: int = 12,
    seed: int = 123,
    n_jobs: int = 8,
    cache_dir: Path | None = None,
) -> Path:
    """Evaluate one contiguous part of the Saltelli design and persist raw outputs to disk."""
    if kind not in ("sobol_main", "sobol_half"):
        raise ValueError("kind must be 'sobol_main' or 'sobol_half'")
    L = 60
    N = N_sobol if kind == "sobol_main" else max(N_sobol // 2, 8)
    s_design = (seed + 2) if kind == "sobol_main" else (seed + 202)
    tag = f"L{L}_N{N_sobol}_S{S_scen}_r{r_morris}_s{seed}"
    cdir = cache_dir or Path("results/cache/sensitivity_steps")
    cdir.mkdir(parents=True, exist_ok=True)
    part_path = cdir / f"{kind}_{tag}_part{part_index}of{n_parts}.npz"
    X_all, score = build_saltelli_design(k=24, N=N, seed=s_design)
    edges = np.linspace(0, len(X_all), n_parts + 1, dtype=int)
    lo, hi = int(edges[part_index]), int(edges[part_index + 1])
    bank = __import__("resilience_twin.scenarios", fromlist=["ScenarioBank"]).ScenarioBank.build(
        twin.macro_cal, twin.severity_dist, S=max(S_scen, 64), T=L, seed=seed + 909,
    )
    out = parallel_evaluate_joint_unit_sets(
        twin, X_all[lo:hi], bank, S_scen=S_scen, horizon_months=L,
        sets_per_chunk=16, archetype_id=3, n_jobs=n_jobs,
    )
    np.savez(part_path, **{k: np.asarray(v) for k, v in out.items()}, _lo=np.array(lo), _hi=np.array(hi), _design_score=np.array(score))
    return part_path


def assemble_sobol_parts_to_cache(
    N_sobol: int = 256,
    S_scen: int = 48,
    r_morris: int = 12,
    n_boot: int = 100,
    seed: int = 123,
    n_parts_main: int = 4,
    n_parts_half: int = 2,
    cache_dir: Path | None = None,
) -> dict[str, int]:
    """Assemble part caches into the exact combined caches consumed by run_global_sensitivity_study."""
    L = 60
    cdir = cache_dir or Path("results/cache/sensitivity_steps")
    tag = f"L{L}_N{N_sobol}_S{S_scen}_r{r_morris}_s{seed}"
    written = {}
    for kind, N, n_parts, n_boot_eff, s_design in (
        ("sobol_main", N_sobol, n_parts_main, n_boot, seed + 2),
        ("sobol_half", max(N_sobol // 2, 8), n_parts_half, 20, seed + 202),
    ):
        combined_path = cdir / f"{kind}_{tag}.npz"
        paths = [cdir / f"{kind}_{tag}_part{i}of{n_parts}.npz" for i in range(n_parts)]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing Sobol parts for {kind}: {missing}")
        X_all, score = build_saltelli_design(k=24, N=N, seed=s_design)
        total_rows = len(X_all)
        edges = np.linspace(0, total_rows, n_parts + 1, dtype=int)
        out_full: dict[str, list[np.ndarray]] = {}
        for i, p in enumerate(paths):
            with np.load(p, allow_pickle=False) as z:
                lo, hi = int(z["_lo"]), int(z["_hi"])
                if lo != int(edges[i]) or hi != int(edges[i + 1]):
                    raise ValueError(f"Part {p} bounds ({lo},{hi}) do not match expected ({edges[i]},{edges[i+1]})")
                for k in z.files:
                    if k.startswith("_"):
                        continue
                    out_full.setdefault(k, []).append(z[k].copy())
        out_concat = {k: np.concatenate(v, axis=0) for k, v in out_full.items()}
        res = sobol_results_from_design_outputs(out_concat, k=24, N=N, n_boot=n_boot_eff, seed=s_design, design_score=score)
        _save_step_npz(combined_path, res)
        written[kind] = int(total_rows)
    return written
