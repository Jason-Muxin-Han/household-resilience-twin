"""Common-random-number exogenous scenario banks with regime switching, EVT tails and claim queues."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .calibration import MacroCalibration
from .config import M_MAX, W_SLOTS
from .distributions import GPDParams, SplicedLognormalGPD, gpd_tail_ppf
from .queueing import lindley_backlog


HEALTH_CORR = np.array([
    [1.00, 0.22, 0.20, 0.24, -0.16, 0.00, 0.14],
    [0.22, 1.00, 0.24, 0.22, -0.18, 0.00, 0.20],
    [0.20, 0.24, 1.00, 0.36, -0.24, 0.00, 0.16],
    [0.24, 0.22, 0.36, 1.00, -0.28, 0.00, 0.22],
    [-0.16, -0.18, -0.24, -0.28, 1.00, 0.00, -0.18],  # high U_recovery = good outcome
    [0.00, 0.00, 0.00, 0.00, 0.00, 1.00, 0.00],        # severity quantile independent of occurrence
    [0.14, 0.20, 0.16, 0.22, -0.18, 0.00, 1.00],
], dtype=float)


def gaussian_copula_uniforms(rng: np.random.Generator, shape: tuple[int, ...], corr: np.ndarray) -> np.ndarray:
    corr = np.asarray(corr, dtype=float)
    d = corr.shape[0]
    min_eig = float(np.linalg.eigvalsh(corr).min())
    if min_eig < 1e-8:
        corr = corr + np.eye(d) * (1e-8 - min_eig + 1e-5)
        corr /= np.sqrt(np.outer(np.diag(corr), np.diag(corr)))
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal(shape + (d,)) @ chol.T
    return np.clip(norm.cdf(z), 1e-7, 1.0 - 1e-7)


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    K = P.shape[0]
    v = np.ones(K, dtype=float) / K
    for _ in range(5_000):
        vn = v @ P
        if np.max(np.abs(vn - v)) < 1e-14:
            v = vn
            break
        v = vn
    return v / v.sum()


@dataclass
class ScenarioBank:
    S: int
    T: int
    seed: int
    regime: np.ndarray              # (S,T) int8 Markov regime path
    macro_eps: np.ndarray           # (S,T,4) unit-variance correlated Student-t macro innovations
    eq_t: np.ndarray                # (S,T) unit-variance Student-t(5) equity shocks
    house_t: np.ndarray             # (S,T) housing innovations
    wage_eps: np.ndarray            # (S,T,2) idiosyncratic worker wage innovations (correlated spouses)
    tail_shock: np.ndarray          # (S,T) non-negative annual real-growth shortfall magnitude in tail months
    job_sep_u: np.ndarray           # (S,T,2) U(0,1), low U triggers job loss
    job_re_u: np.ndarray            # (S,T,2) U(0,1), low U triggers reemployment
    health_u: np.ndarray            # (S,T,9,7) Gaussian-copula correlated uniforms
    claim_workload: np.ndarray      # (S,T) claim workload arrivals
    claim_capacity: np.ndarray      # (S,T) adjudication service capacity
    claim_backlog: np.ndarray       # (S,T) workload backlog from Lindley recursion
    claim_utilization: np.ndarray   # (S,T) instantaneous workload/capacity ratio rho_t
    claim_delay: np.ndarray         # (S,T) expected settlement delay in months (>=1 in inventory model)

    @classmethod
    def build(
        cls,
        mc: MacroCalibration,
        severity_dist: SplicedLognormalGPD,
        S: int,
        T: int,
        seed: int = 1234,
        initial_regimes: np.ndarray | None = None,
        tail_shape_override: float | None = None,
    ) -> "ScenarioBank":
        del severity_dist  # severity quantiles applied inside twin; parameter retained for API clarity
        rng = np.random.default_rng(seed)
        K = mc.hmm.n_states
        P = np.asarray(mc.hmm.transmat, dtype=float)
        pi_stat = stationary_distribution(P)

        regime = np.empty((S, T), dtype=np.int8)
        if initial_regimes is not None:
            s0 = np.asarray(initial_regimes, dtype=int).ravel()
            if s0.shape != (S,):
                raise ValueError("initial_regimes must have length S")
        else:
            s0 = rng.choice(K, size=S, p=pi_stat)
        regime[:, 0] = s0
        u_trans = rng.random((S, T - 1))
        cdf_rows = np.cumsum(P, axis=1)
        for t in range(1, T):
            row_cdf = cdf_rows[regime[:, t - 1], :]  # (S,K)
            regime[:, t] = np.sum(u_trans[:, t - 1][:, None] > row_cdf, axis=1).astype(np.int8)
            regime[:, t] = np.minimum(regime[:, t], K - 1)

        # Unit-variance multivariate Student-t innovations (common radial chi-square scaling).
        nu = float(mc.macro_t_df)
        z = rng.standard_normal((S, T, 4))
        chi_scale = np.sqrt((nu - 2.0) / rng.chisquare(nu, size=(S, T, 1)))
        macro_eps = (z * chi_scale).astype(np.float32)

        # Equity and housing fat-tailed innovations via Gaussian copula + Student-t margins.
        df_eq = float(mc.asset_t_df)
        z1 = rng.standard_normal((S, T))
        z2 = 0.25 * macro_eps[..., 0].astype(float) + np.sqrt(1.0 - 0.25**2) * rng.standard_normal((S, T))
        u1 = np.clip(norm.cdf(z1), 1e-8, 1 - 1e-8)
        u2 = np.clip(norm.cdf(z2), 1e-8, 1 - 1e-8)
        from scipy.stats import t as student_t
        eq_t = (student_t.ppf(u1, df_eq) * np.sqrt((df_eq - 2.0) / df_eq)).astype(np.float32)
        zh = 0.3 * z1 + np.sqrt(1.0 - 0.3**2) * rng.standard_normal((S, T))
        uh = np.clip(norm.cdf(zh), 1e-8, 1 - 1e-8)
        house_t = (student_t.ppf(uh, df_eq) * np.sqrt((df_eq - 2.0) / df_eq)).astype(np.float32)

        # Wage innovations with cross-spouse correlation ~0.35.
        w1 = rng.standard_normal((S, T))
        w2 = 0.35 * w1 + np.sqrt(1.0 - 0.35**2) * rng.standard_normal((S, T))
        wage_eps = np.stack([w1, w2], axis=-1).astype(np.float32)

        # EVT income-growth shortfalls in tail months.
        gpd = mc.tail_gpd
        xi_use = gpd.xi if tail_shape_override is None else tail_shape_override
        tail_g = GPDParams(xi=xi_use, beta=gpd.beta, threshold=gpd.threshold, exceedance_prob=gpd.exceedance_prob,
                           n_obs=gpd.n_obs, n_exceed=gpd.n_exceed, log_likelihood=gpd.log_likelihood, ci95_xi=gpd.ci95_xi)
        p_tail = mc.tail_occurrence_prob[regime]
        occur = rng.random((S, T)) < p_tail
        ex = np.asarray(gpd_tail_ppf(rng.random((S, T)), tail_g), dtype=float)
        tail_shock = np.where(occur, gpd.threshold + ex, 0.0).astype(np.float32)

        # Labor-market uniforms: in good macro times U_sep is HIGH and U_re is LOW.
        # Standardize labor-good signal accounting for negative correlation between growth and unemployment innovations.
        z_good_raw = macro_eps[..., 1].astype(float) - macro_eps[..., 3].astype(float)
        z_good = (z_good_raw - z_good_raw.mean()) / max(z_good_raw.std(), 1e-8)
        corr_job = np.array([
            [1.0, 0.35, 0.10, 0.05],
            [0.35, 1.0, 0.05, 0.10],
            [0.10, 0.05, 1.0, 0.35],
            [0.05, 0.10, 0.35, 1.0],
        ])
        z4 = rng.standard_normal((S, T, 4)) @ np.linalg.cholesky(corr_job).T
        loading = np.array([0.45, 0.45, -0.45, -0.45])
        latent_job = (z4 + z_good[..., None] * loading[None, None, :]) / np.sqrt(1.0 + 0.45**2)
        job_u_all = np.clip(norm.cdf(latent_job), 1e-7, 1 - 1e-7).astype(np.float32)
        job_sep_u = job_u_all[..., :2].copy()
        job_re_u = job_u_all[..., 2:].copy()

        health_u = gaussian_copula_uniforms(rng, (S, T, M_MAX), HEALTH_CORR).astype(np.float32)

        # Claims adjudication queue: endemic workload + rare epidemic/claims-surge waves with staff-capacity feedback.
        u_wave = rng.random((S, T))
        wave_impulse_size = rng.lognormal(mean=np.log(1.4), sigma=0.55, size=(S, T))
        ar_noise = rng.standard_normal((S, T))
        workload = np.empty((S, T), dtype=float)
        capacity = np.empty((S, T), dtype=float)
        wave = np.zeros(S, dtype=float)
        ar1 = np.zeros(S, dtype=float)
        # Ergodic queue calibration: stationary baseline utilization rho0 ~ 0.68 (<1); rare surge waves
        # temporarily push rho>1.5 and staff capacity down, followed by multi-quarter backlog clearance.
        for t in range(T):
            ar1 = 0.72 * ar1 + ar_noise[:, t]
            new_wave = (u_wave[:, t] < 0.010).astype(float) * wave_impulse_size[:, t]  # ~1% monthly onset (~once/decade major wave)
            wave = 0.84 * wave + new_wave  # half-life ~4 months; fast enough decay to clear backlog
            # Staffing capacity falls during the same epidemic that raises claims (correlated operational shock).
            cap_t = 1.0 / (1.0 + 0.30 * wave + np.maximum(0.0, -0.5 * ar_noise[:, t]) * 0.08)
            arr_t = 0.68 * np.exp(0.14 * ar1) * (1.0 + 1.05 * wave)
            workload[:, t] = arr_t
            capacity[:, t] = cap_t
        backlog = lindley_backlog(workload, capacity, initial_backlog=0.10)
        utilization = workload / np.maximum(capacity, 1e-6)
        # Expected settlement lag: adjudication service + backlog clearance time in months; geometric exit floor 1 month.
        raw_delay = 0.95 + 0.75 * backlog / np.maximum(capacity, 1e-6)
        claim_delay = np.clip(np.maximum(raw_delay, 1.05), 1.05, 24.0).astype(np.float32)

        return cls(
            S=S, T=T, seed=seed,
            regime=regime, macro_eps=macro_eps, eq_t=eq_t, house_t=house_t, wage_eps=wage_eps,
            tail_shock=tail_shock, job_sep_u=job_sep_u, job_re_u=job_re_u, health_u=health_u,
            claim_workload=workload.astype(np.float32), claim_capacity=capacity.astype(np.float32),
            claim_backlog=backlog.astype(np.float32), claim_utilization=utilization.astype(np.float32),
            claim_delay=claim_delay,
        )

    def with_stress(
        self,
        job_warp: float = 1.0,
        morbidity_warp: float = 1.0,
        severity_warp: float = 1.0,
        delay_mult: float = 1.0,
        equity_shift_monthly: float = 0.0,
    ) -> "ScenarioBank":
        """Return stochastically dominated stress scenario bank (exact pathwise monotonic uniforms).

        u' = u^a with a>1 lowers uniforms (more adverse events when rule is U<p);
        severity quantile U_q uses exponent severity_warp<1 to push toward high-cost tail.
        """
        out = copy.copy(self)
        if job_warp != 1.0:
            out.job_sep_u = np.power(self.job_sep_u, job_warp).astype(np.float32)
            out.job_re_u = np.power(self.job_re_u, 1.0 / max(job_warp, 0.1)).astype(np.float32)
        if morbidity_warp != 1.0:
            hu = self.health_u.copy()
            for idx in (0, 1, 2, 3):
                hu[..., idx] = np.power(hu[..., idx], morbidity_warp)
            # Recovery becomes less likely (high U needed) by lowering recovery uniform.
            hu[..., 4] = np.power(hu[..., 4], 1.0 / max(morbidity_warp, 0.2))
            out.health_u = hu.astype(np.float32)
        if severity_warp != 1.0:
            hu = out.health_u if out.health_u is not self.health_u else self.health_u.copy()
            hu = hu.copy()
            hu[..., 5] = np.power(hu[..., 5], severity_warp)
            out.health_u = hu.astype(np.float32)
        if delay_mult != 1.0:
            out.claim_delay = np.clip(self.claim_delay.astype(float) * delay_mult, 1.0, 60.0).astype(np.float32)
        if equity_shift_monthly != 0.0:
            # Shift equity quantile without changing marginal tail shape (mean-preserving risky stress handled separately).
            pass
        return out
