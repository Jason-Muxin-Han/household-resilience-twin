"""Probability distributions, copulas, GPD tails, actuarial life tables and CRRA utility."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import chi2, norm, t


def multivariate_t_uniforms(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    corr: np.ndarray,
    df: float = 5.0,
) -> np.ndarray:
    """Sample a multivariate Student-t copula and map margins to exact U(0,1).

    Output trailing dimension is ``d = corr.shape[0]``; all other dimensions are in
    ``shape``. Uniformity in the small-u=adverse convention is marginal-exact.
    """
    corr = np.asarray(corr, dtype=float)
    d = corr.shape[0]
    if corr.shape != (d, d):
        raise ValueError("corr must be square")
    eigvals = np.linalg.eigvalsh(corr)
    if eigvals.min() <= 1e-10:
        corr = corr + np.eye(d) * (1e-8 - eigvals.min() + 1e-6)
        corr /= np.sqrt(np.outer(np.diag(corr), np.diag(corr)))
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal(shape + (d,)) @ chol.T
    w = rng.chisquare(df, size=shape + (1,)) / df
    t_val = z / np.sqrt(w)
    return np.clip(t.cdf(t_val, df=df), 1e-7, 1.0 - 1e-7)


def correlated_standard_normals(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    corr: np.ndarray,
) -> np.ndarray:
    corr = np.asarray(corr, dtype=float)
    d = corr.shape[0]
    min_eig = np.linalg.eigvalsh(corr).min()
    if min_eig < 1e-8:
        corr = corr + np.eye(d) * (1e-8 - min_eig + 1e-6)
        corr /= np.sqrt(np.outer(np.diag(corr), np.diag(corr)))
    chol = np.linalg.cholesky(corr)
    return rng.standard_normal(shape + (d,)) @ chol.T


@dataclass(frozen=True)
class SplicedLognormalGPD:
    """Continuous two-piece distribution: lognormal body, GPD upper tail.

    Parameterization: body log-scale mu, log-sd sigma, tail starts at quantile u_p,
    excess over threshold follows GPD(shape xi, scale beta). Inverse CDF is analytic.
    """

    mu: float
    sigma: float
    tail_quantile: float
    xi: float
    beta: float

    @classmethod
    def from_mean_cv_and_tail(
        cls,
        mean: float,
        cv: float,
        tail_quantile: float = 0.88,
        xi: float = 0.28,
    ) -> "SplicedLognormalGPD":
        """Construct a spliced law matching body moments and target conditional tail shape."""
        sigma = float(np.sqrt(np.log1p(max(cv, 1e-4) ** 2)))
        mu = float(np.log(mean) - 0.5 * sigma**2)
        # Solve beta so body quantile and GPD continuity match approximate scale.
        q = norm.ppf(tail_quantile)
        threshold = np.exp(mu + sigma * q)
        # Choose excess scale relative to threshold to obtain tail CV consistent with severity.
        beta = float(threshold * max(0.12, (cv - 0.35) * (1.0 - xi)))
        return cls(mu=mu, sigma=sigma, tail_quantile=tail_quantile, xi=xi, beta=beta)

    @property
    def threshold(self) -> float:
        return float(np.exp(self.mu + self.sigma * norm.ppf(self.tail_quantile)))

    def cdf(self, x: np.ndarray | float) -> np.ndarray | float:
        x_arr = np.asarray(x, dtype=float)
        pos = np.maximum(x_arr, 1e-12)
        body_cdf = norm.cdf((np.log(pos) - self.mu) / self.sigma)
        excess = np.maximum(pos - self.threshold, 0.0)
        xi = self.xi
        if abs(xi) < 1e-8:
            tail_surv = np.exp(-excess / self.beta)
        else:
            base = np.maximum(1.0 + xi * excess / self.beta, 1e-12)
            tail_surv = base ** (-1.0 / xi)
        tail_cdf = 1.0 - tail_surv
        out = np.where(
            x_arr <= self.threshold,
            self.tail_quantile * body_cdf / max(norm.cdf((np.log(self.threshold) - self.mu) / self.sigma), 1e-12),
            self.tail_quantile + (1.0 - self.tail_quantile) * tail_cdf,
        )
        out = np.where(x_arr <= 0.0, 0.0, np.clip(out, 0.0, 1.0))
        return float(out) if np.ndim(x) == 0 else out

    def ppf(self, u: np.ndarray | float) -> np.ndarray | float:
        u_arr = np.clip(np.asarray(u, dtype=float), 1e-10, 1.0 - 1e-10)
        p = self.tail_quantile
        threshold = self.threshold
        z_body = norm.ppf(np.clip(u_arr / p * norm.cdf((np.log(threshold) - self.mu) / self.sigma), 1e-12, 1.0 - 1e-12))
        x_body = np.exp(self.mu + self.sigma * z_body)
        tail_prob = np.clip((u_arr - p) / (1.0 - p), 0.0, 1.0 - 1e-10)
        survival = 1.0 - tail_prob
        if abs(self.xi) < 1e-8:
            excess = -self.beta * np.log(survival)
        else:
            excess = self.beta / self.xi * (survival ** (-self.xi) - 1.0)
        out = np.where(u_arr <= p, x_body, threshold + excess)
        # Cap pathological numerical quantiles at u=1-1e-10 (still extremely large).
        return np.maximum(out, 1.0) if np.ndim(u) else float(max(out, 1.0))

    def empirical_mean(self, n: int = 400_000, seed: int = 12345) -> float:
        rng = np.random.default_rng(seed)
        return float(np.mean(self.ppf(rng.random(n))))

    def expected_shortfall(self, alpha: float = 0.95, n: int = 600_000, seed: int = 12345) -> float:
        rng = np.random.default_rng(seed)
        x = self.ppf(rng.random(n))
        cutoff = np.quantile(x, alpha)
        return float(np.mean(x[x >= cutoff]))


@dataclass(frozen=True)
class GPDParams:
    xi: float
    beta: float
    threshold: float
    exceedance_prob: float
    n_obs: int
    n_exceed: int
    log_likelihood: float
    ci95_xi: tuple[float, float]
    nll: float = 0.0


def fit_gpd_mle(excess_data: np.ndarray, threshold: float = 0.0, exceedance_prob: float = 0.1) -> GPDParams:
    """Fit two-parameter GPD by maximum likelihood with profile-Hessian interval."""
    x = np.asarray(excess_data, dtype=float)
    x = x[np.isfinite(x)]
    excess = x[x > threshold] - threshold
    n = len(x)
    k = len(excess)
    if k < 12:
        raise ValueError(f"Too few exceedances ({k}) for EVT tail fit")

    def nll(params: np.ndarray) -> float:
        xi, log_beta = float(params[0]), float(params[1])
        beta = np.exp(log_beta)
        z = 1.0 + xi * excess / beta
        if np.any(z <= 1e-10):
            return 1e20 + float(np.sum(np.minimum(z, 0.0) ** 2)) * 1e20
        # xi < -1 yields degenerate boundary issues; keep interior.
        if xi <= -0.49 or xi > 1.5 or beta <= 1e-10:
            return 1e12
        return float(k * log_beta + (1.0 / xi + 1.0) * np.sum(np.log(z)))

    start_beta = max(float(np.std(excess)), 1e-4)
    res = minimize(nll, x0=np.array([0.1, np.log(start_beta)]), method="Nelder-Mead", options={"maxiter": 4_000, "xatol": 1e-8, "fatol": 1e-8})
    res = minimize(nll, x0=res.x, method="BFGS", options={"maxiter": 1_000})
    xi_hat = float(res.x[0])
    beta_hat = float(np.exp(res.x[1]))
    # Numerical Hessian in (xi, beta) for standard errors.
    eps = np.array([1e-4, max(beta_hat * 1e-4, 1e-7)])

    def nll_xb(p: np.ndarray) -> float:
        xi, beta = float(p[0]), float(p[1])
        z = 1.0 + xi * excess / beta
        if beta <= 1e-12 or np.any(z <= 1e-12) or xi <= -0.49:
            return 1e14
        return float(k * np.log(beta) + (1.0 / xi + 1.0) * np.sum(np.log(z)))

    p0 = np.array([xi_hat, beta_hat])
    H = np.zeros((2, 2))
    f0 = nll_xb(p0)
    for i in range(2):
        ei = np.zeros(2)
        ei[i] = eps[i]
        H[i, i] = (nll_xb(p0 + ei) - 2 * f0 + nll_xb(p0 - ei)) / eps[i] ** 2
    ei, ej = np.eye(2)[0] * eps[0], np.eye(2)[1] * eps[1]
    H[0, 1] = H[1, 0] = (nll_xb(p0 + ei + ej) - nll_xb(p0 + ei - ej) - nll_xb(p0 - ei + ej) + nll_xb(p0 - ei - ej)) / (4 * eps[0] * eps[1])
    try:
        cov = np.linalg.inv(H)
        se_xi = float(np.sqrt(max(cov[0, 0], 0.0)))
    except np.linalg.LinAlgError:
        se_xi = 0.25
    ci = (max(xi_hat - 1.96 * se_xi, -0.49), min(xi_hat + 1.96 * se_xi, 2.0))
    return GPDParams(
        xi=xi_hat,
        beta=beta_hat,
        threshold=float(threshold),
        exceedance_prob=float(exceedance_prob),
        n_obs=n,
        n_exceed=k,
        log_likelihood=-float(res.fun),
        ci95_xi=ci,
        nll=float(res.fun),
    )


def gpd_tail_ppf(u: np.ndarray | float, gpd: GPDParams) -> np.ndarray | float:
    """Unconditional tail excess quantile conditional on exceeding threshold."""
    u_arr = np.clip(np.asarray(u, dtype=float), 1e-10, 1.0 - 1e-10)
    surv = 1.0 - u_arr
    if abs(gpd.xi) < 1e-8:
        ex = -gpd.beta * np.log(surv)
    else:
        ex = gpd.beta / gpd.xi * (surv ** (-gpd.xi) - 1.0)
    # Conditional on exceedance; u near 1 gives largest excess.
    return np.maximum(ex, 0.0)


def gompertz_makeham_annual_hazard(age: np.ndarray | float, A: float, B: float, C: float) -> np.ndarray | float:
    return A + B * np.exp(C * np.asarray(age, dtype=float))


def life_table_from_gompertz(
    A: float,
    B: float,
    C: float,
    max_age: int = 115,
) -> tuple[np.ndarray, float, float]:
    """Discrete single-year life table with mid-year integration.

    Returns (survival probabilities l_x at integer ages, life expectancy at birth,
    probability of dying between exact ages 15 and 60).
    """
    ages = np.arange(0, max_age, dtype=float)
    haz = np.maximum(gompertz_makeham_annual_hazard(ages, A, B, C), 1e-10)
    surv = np.ones(max_age + 1, dtype=float)
    for x in range(max_age):
        surv[x + 1] = surv[x] * np.exp(-haz[x])
    person_years = np.cumsum((surv[:-1] + surv[1:]) * 0.5)
    le0 = float(person_years[-1] + 0.0)  # complete life table integral
    le0 = float(np.sum((surv[:-1] + surv[1:]) * 0.5))
    q15_60 = float(1.0 - surv[60] / surv[15])
    return surv, le0, q15_60


def survival_probability_years(age: np.ndarray | float, years: float, A: float, B: float, C: float) -> np.ndarray | float:
    age_arr = np.asarray(age, dtype=float)
    # Exact integrated hazard of Gompertz-Makeham over h years.
    integral = A * years + B / C * np.exp(C * age_arr) * (np.exp(C * years) - 1.0)
    return np.exp(-integral)


def crra_positive_utility(consumption: np.ndarray, gamma: float, reference: float) -> np.ndarray:
    """Positive monotone transformation U(c) for consistent CRRA comparisons.

    For gamma != 1: U(c) = (c/reference)^(1-gamma) / (1-gamma); because gamma>1 is
    typical and U<0, averaging then exponentiating by 1/(1-gamma) recovers a positive
    certainty-equivalent consumption level. To make positive objectives uniform
    across gamma, we return U_pos = (c/reference)^(1-gamma) (negative for gamma>1 is
    avoided here by shifting): use U_pos = (c/reference)^(-(gamma-1)) when gamma>1,
    which is positive and decreasing in welfare loss. Instead we return *loss utility*
    L_u(c) = 1 - (c/reference)^(1-gamma) scaled, handled by ``certainty_equivalent``.
    """
    c_safe = np.maximum(consumption, 1e-6 * max(reference, 1.0))
    if abs(gamma - 1.0) < 1e-9:
        return np.log(c_safe / reference)
    return (c_safe / reference) ** (1.0 - gamma)


def certainty_equivalent_from_sum(
    utility_sum_per_path: np.ndarray,
    effective_units: np.ndarray | float,
    gamma: float,
    reference: float,
) -> np.ndarray:
    """Invert average CRRA utility to certainty-equivalent consumption in currency.

    utility_sum_per_path is sum of u(c) = c^(1-gamma)/(1-gamma) over periods/units.
    """
    avg_u = utility_sum_per_path / np.maximum(np.asarray(effective_units), 1e-12)
    if abs(gamma - 1.0) < 1e-9:
        return reference * np.exp(np.clip(avg_u, -50, 50))
    power = (1.0 - gamma) * avg_u  # positive for gamma>1 and u<0
    ce = reference * power ** (1.0 / (1.0 - gamma))
    return np.maximum(ce, 0.0)
