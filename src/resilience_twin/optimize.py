"""Cross-entropy global optimization on mixed discrete-continuous household policy space."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .metrics import cvar_upper
from .policies import decode_policy_matrix, encode_policy_matrix, make_policy_vector


@dataclass(frozen=True)
class ObjectiveConfig:
    """Scalar private objective in comparable monthly CNY-equivalent units (minimized)."""

    mode: str = "welfare"  # welfare | expected_wealth | tail_focus
    distress_shadow_price: float = 1_500.0  # CNY/month utility cost per unit probability of catastrophic distress
    cvar_weight: float = 0.35
    cvar_alpha: float = 0.95


@dataclass
class CEResult:
    best_x_unit: np.ndarray
    best_score: float
    history: list[dict[str, float]]
    evaluations: int
    mean_path: np.ndarray


def cross_entropy_optimize(
    objective_batch: Callable[[np.ndarray], np.ndarray],
    dim: int,
    pop_size: int = 32,
    n_iter: int = 12,
    elite_frac: float = 0.2,
    smoothing: float = 0.7,
    min_std: float = 0.035,
    initial_mean: np.ndarray | None = None,
    initial_std: float = 0.24,
    seed: int = 123,
) -> CEResult:
    """Continuous Gaussian cross-entropy search on unit hypercube with best-ever elitism.

    ``objective_batch(X_unit)`` receives shape (pop_size, dim) and returns minimization
    scores of shape (pop_size,). Common random numbers inside objective_batch make
    scores directly comparable across candidates and iterations.
    """
    rng = np.random.default_rng(seed)
    mu = np.full(dim, 0.5, dtype=float) if initial_mean is None else np.clip(np.asarray(initial_mean, dtype=float), 0.02, 0.98).copy()
    sigma = np.full(dim, initial_std, dtype=float)
    n_elite = max(2, int(np.ceil(pop_size * elite_frac)))
    history: list[dict[str, float]] = []
    best_score = np.inf
    best_x = mu.copy()

    for it in range(n_iter):
        # Include current mean explicitly in candidate pool to guarantee non-deterioration of best-so-far.
        samples = np.clip(rng.normal(mu[None, :], sigma[None, :], size=(pop_size, dim)), 0.0, 1.0)
        samples[0] = np.clip(mu, 0.0, 1.0)
        scores = np.asarray(objective_batch(samples), dtype=float).ravel()
        if len(scores) != pop_size or not np.all(np.isfinite(scores)):
            raise ValueError("objective_batch must return finite 1D scores matching population size")
        elite_idx = np.argsort(scores)[:n_elite]
        elites = samples[elite_idx]
        mu_new = elites.mean(axis=0)
        sd_new = elites.std(axis=0)
        mu = smoothing * mu_new + (1.0 - smoothing) * mu
        sigma = np.maximum(smoothing * sd_new + (1.0 - smoothing) * sigma, min_std)
        mu = np.clip(mu, 0.0, 1.0)

        iter_min_idx = int(np.argmin(scores))
        if scores[iter_min_idx] < best_score:
            best_score = float(scores[iter_min_idx])
            best_x = samples[iter_min_idx].copy()
        # Keep global best in mean trajectory anchor lightly to avoid losing good discrete combinations.
        mu = 0.85 * mu + 0.15 * best_x
        history.append({
            "iteration": float(it + 1),
            "iter_best": float(scores[iter_min_idx]),
            "best_so_far": float(best_score),
            "elite_mean_score": float(scores[elite_idx].mean()),
            "population_mean_score": float(scores.mean()),
            "mean_sigma": float(sigma.mean()),
        })
    return CEResult(best_x_unit=best_x, best_score=float(best_score), history=history, evaluations=pop_size * n_iter, mean_path=mu)


def private_objective_per_candidate(
    res: dict[str, np.ndarray],
    P: int,
    S: int,
    cfg: ObjectiveConfig,
) -> np.ndarray:
    """Aggregate per-path simulation results into P candidate minimization objectives."""
    def mat(key: str) -> np.ndarray:
        return np.asarray(res[key], dtype=float).reshape(P, S)

    welfare_m = mat("welfare_monthly_eq")
    distress = mat("distress")
    # Acute hardship in monthly-equivalent CNY (same unit as welfare_monthly_eq and shadow price).
    hardship_m = mat("hardship_monthly_eq")
    cvar_h = cvar_upper(hardship_m, alpha=cfg.cvar_alpha, axis=1)
    term_nw_real = mat("terminal_net_worth_real")

    if cfg.mode == "expected_wealth":
        # Maximize expected terminal real net worth (equivalently minimize negative monthly wealth increment proxy).
        return -term_nw_real.mean(axis=1) / 120.0
    if cfg.mode == "tail_focus":
        return -0.4 * welfare_m.mean(axis=1) + 3_000.0 * distress.mean(axis=1) + (cfg.cvar_weight + 0.5) * cvar_h
    # Welfare + explicit catastrophe shadow price + tail risk penalty (all CNY/month).
    return -welfare_m.mean(axis=1) + cfg.distress_shadow_price * distress.mean(axis=1) + cfg.cvar_weight * cvar_h


def optimize_archetype_policy(
    twin,
    archetype_id: int,
    bank_train,
    horizon_months: int,
    S_scen: int,
    obj_cfg: ObjectiveConfig,
    pop_size: int = 28,
    n_iter: int = 10,
    seed: int = 1234,
    warm_start_params: np.ndarray | None = None,
) -> tuple[CEResult, np.ndarray]:
    """Optimize a single archetype's 14-dimensional policy with exact CRN over S_scen paths."""
    S = min(S_scen, bank_train.S)
    from .policies import planner_heuristic_matrix
    init_pol = planner_heuristic_matrix(S, np.full(S, archetype_id, dtype=int))
    base_init = twin.make_initial_state(S, archetype_ids=np.full(S, archetype_id, dtype=int), initial_policy=init_pol)
    scen_idx = np.arange(S, dtype=int)
    eval_counter = 0

    def obj_fn(X_unit: np.ndarray) -> np.ndarray:
        nonlocal eval_counter
        P = X_unit.shape[0]
        decoded = decode_policy_matrix(X_unit)  # (P,d)
        pmat = np.repeat(decoded, S, axis=0)     # (P*S,d)
        init_rep = base_init.take(np.tile(np.arange(S, dtype=int), P))
        res = twin.rollout(
            pmat, bank_train, scen_idx=np.tile(scen_idx, P), initial_state=init_rep,
            months=horizon_months, start_month=0, apply_candidate_initial_contracts=False,
        )
        eval_counter += 1
        scores = private_objective_per_candidate(res, P, S, obj_cfg)
        # Keep max audit diagnostic in result object through closure.
        obj_fn.last_audit_max = float(res["audit_max_abs_err"].max())
        return scores

    warm = warm_start_params if warm_start_params is not None else make_policy_vector()
    init_mean = encode_policy_matrix(warm)
    ce = cross_entropy_optimize(
        obj_fn, dim=len(warm), pop_size=pop_size, n_iter=n_iter, initial_mean=init_mean,
        initial_std=0.26, seed=seed,
    )
    best_params = decode_policy_matrix(ce.best_x_unit)
    ce.audit_max_seen = float(getattr(obj_fn, "last_audit_max", 0.0))
    return ce, best_params
