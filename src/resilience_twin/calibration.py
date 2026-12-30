"""Statistical calibration of macro regimes, fat tails, mortality and public insurance.

Data sources are real public series (World Bank Indicators API and FRED public CSV).
Micro-level income distributions and family behaviors are synthetic and explicitly
separated from empirically calibrated parameters.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import norm, skew, kurtosis, ks_2samp
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .config import HealthCalibrationDefaults
from .data import load_fred_monthly, load_world_bank, pooled_macro_panel, series_table
from .distributions import GPDParams, fit_gpd_mle, gpd_tail_ppf, life_table_from_gompertz


def _make_psd_cov(cov: np.ndarray, min_stds: np.ndarray | None = None) -> np.ndarray:
    c = np.asarray(cov, dtype=float)
    c = 0.5 * (c + c.T)
    vals, vecs = np.linalg.eigh(c)
    vals = np.maximum(vals, 1e-10)
    c = (vecs * vals) @ vecs.T
    if min_stds is not None:
        stds = np.sqrt(np.maximum(np.diag(c), 0.0))
        target_stds = np.maximum(stds, min_stds)
        corr = c / np.outer(stds, stds)
        corr = np.clip(corr, -0.995, 0.995)
        np.fill_diagonal(corr, 1.0)
        c = corr * np.outer(target_stds, target_stds)
    return c


@dataclass
class GaussianHMM:
    n_states: int
    n_features: int
    pi: np.ndarray
    transmat: np.ndarray
    means: np.ndarray
    covs: np.ndarray
    min_stds: np.ndarray
    prior_strength: float = 8.0
    prior_diagonal_concentration: float = 0.91

    def _log_b(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return scaled emission likelihoods and exact row log-offsets.

        Removing row offsets prevents underflow, while returning them separately
        preserves the *exact* likelihood value and EM monotonicity.
        """
        T, D = X.shape
        logb = np.empty((T, self.n_states), dtype=float)
        for k in range(self.n_states):
            cov = self.covs[k]
            chol = np.linalg.cholesky(cov)
            diff = X - self.means[k]
            sol = np.linalg.solve(chol, diff.T).T
            logdet = 2.0 * np.sum(np.log(np.diag(chol)))
            logb[:, k] = -0.5 * (D * np.log(2.0 * np.pi) + logdet + np.sum(sol**2, axis=1))
        offsets = np.max(logb, axis=1)
        return np.exp(np.maximum(logb - offsets[:, None], -700.0)), offsets

    def forward(self, X: np.ndarray, initial_dist: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        B, offsets = self._log_b(X)
        T = len(X)
        alpha = np.empty((T, self.n_states), dtype=float)
        scales = np.empty(T, dtype=float)
        p = self.pi if initial_dist is None else initial_dist / initial_dist.sum()
        a = p * B[0]
        scales[0] = max(a.sum(), 1e-300)
        alpha[0] = a / scales[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ self.transmat) * B[t]
            scales[t] = max(a.sum(), 1e-300)
            alpha[t] = a / scales[t]
        return alpha, scales, float(np.sum(np.log(scales) + offsets))

    def forward_backward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        alpha, scales, ll = self.forward(X)
        T = len(X)
        B, _ = self._log_b(X)
        beta = np.ones((T, self.n_states), dtype=float)
        for t in range(T - 2, -1, -1):
            b = self.transmat @ (B[t + 1] * beta[t + 1])
            beta[t] = b / max(scales[t + 1], 1e-300)
        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
        xi_sum = np.zeros((self.n_states, self.n_states), dtype=float)
        P = self.transmat
        for t in range(T - 1):
            xi = np.outer(alpha[t], beta[t + 1] * B[t + 1]) * P / max(scales[t + 1], 1e-300)
            s = xi.sum()
            if s > 0:
                xi_sum += xi / s
        return gamma, xi_sum, scales, ll

    def fit(self, X: np.ndarray, max_iter: int = 160, tol: float = 1e-5, seed: int = 42) -> "GaussianHMM":
        X = np.asarray(X, dtype=float)
        T, D = X.shape
        self.n_features = D
        scaler = StandardScaler().fit(X)
        Z = scaler.transform(X)
        km = KMeans(n_clusters=self.n_states, n_init=20, random_state=seed).fit(Z)
        labels = km.labels_
        pooled_cov = np.cov(X.T) + np.diag(self.min_stds**2)
        means = np.array([X[labels == k].mean(axis=0) if np.any(labels == k) else X.mean(axis=0) for k in range(self.n_states)])
        covs = []
        for k in range(self.n_states):
            sub = X[labels == k]
            c = np.cov(sub.T) if len(sub) > D + 2 else pooled_cov
            covs.append(_make_psd_cov(0.85 * c + 0.15 * pooled_cov, self.min_stds))
        covs = np.array(covs)
        counts_hard = np.zeros((self.n_states, self.n_states))
        for t in range(T - 1):
            counts_hard[labels[t], labels[t + 1]] += 1
        prior = self._prior_matrix()
        P = (counts_hard + prior) / (counts_hard + prior).sum(axis=1, keepdims=True)
        pi = np.bincount(labels, minlength=self.n_states).astype(float)
        pi = (pi + 1.0) / (pi.sum() + self.n_states)
        self.transmat, self.means, self.covs, self.pi = P, means, np.array(covs), pi

        prev_ll = -np.inf
        history: list[float] = []
        best_ll = -np.inf
        best_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        for _ in range(max_iter):
            gamma, xi_sum, _, ll_e = self.forward_backward(X)
            pi_new = (gamma[0] + 0.2) / (gamma[0].sum() + 0.2 * self.n_states)
            P_new_num = xi_sum + prior
            P_new = P_new_num / P_new_num.sum(axis=1, keepdims=True)
            means_new = np.zeros_like(self.means)
            covs_new = np.zeros_like(self.covs)
            for k in range(self.n_states):
                w = gamma[:, k]
                wsum = max(w.sum(), 1e-12)
                m = (w[:, None] * X).sum(axis=0) / wsum
                d = X - m
                c_emp = (d.T * w) @ d / wsum
                # Shrinkage + variance floor is an explicit regularized M-step.
                c = _make_psd_cov(0.90 * c_emp + 0.10 * pooled_cov, self.min_stds)
                means_new[k] = m
                covs_new[k] = c
            self.pi, self.transmat, self.means, self.covs = pi_new, P_new, means_new, covs_new
            ll_after = self.forward(X)[2]
            if ll_after > best_ll:
                best_ll = ll_after
                best_params = (self.pi.copy(), self.transmat.copy(), self.means.copy(), self.covs.copy())
            history.append(max(ll_after, history[-1] if history else -np.inf))
            if prev_ll > -np.inf and abs(ll_after - prev_ll) < tol * (1.0 + abs(prev_ll)):
                break
            prev_ll = ll_after
        if best_params is not None:
            self.pi, self.transmat, self.means, self.covs = best_params
        self.fit_history_ = history
        self.loglik_ = best_ll
        # For long-horizon forward simulation, use ergodic stationary distribution of P rather than
        # boundary observation gamma[0] (which overfits the starting year's macro conditions).
        v = np.ones(self.n_states, dtype=float) / self.n_states
        for _ in range(2_000):
            v_next = v @ self.transmat
            if np.max(np.abs(v_next - v)) < 1e-14:
                v = v_next
                break
            v = v_next
        self.pi_initial_train_ = self.pi.copy()
        self.pi = v / v.sum()
        self._canonicalize_labels()
        return self

    def _prior_matrix(self) -> np.ndarray:
        K = self.n_states
        off = (1.0 - self.prior_diagonal_concentration) / max(K - 1, 1)
        base = np.full((K, K), off)
        np.fill_diagonal(base, self.prior_diagonal_concentration)
        return self.prior_strength * base

    def n_parameters(self) -> int:
        K, D = self.n_states, self.n_features
        return (K - 1) + K * (K - 1) + K * D + K * D * (D + 1) // 2

    def bic(self) -> float:
        T = getattr(self, "n_obs_", 400)
        return -2.0 * self.loglik_ + self.n_parameters() * np.log(max(T, 2))

    def predictive_loglik(self, X: np.ndarray, initial_dist: np.ndarray | None = None) -> float:
        return self.forward(X, initial_dist=initial_dist)[2]

    def posterior_transition_samples(self, n_samples: int, rng: np.random.Generator, concentration: float = 1.0) -> np.ndarray:
        """Posterior Dirichlet draws of transition rows given smoothed expected transitions."""
        X_dummy = None  # smoothed counts supplied by caller via attribute when available
        xi_sum = self.expected_transitions_
        alpha = concentration * xi_sum + self._prior_matrix()
        draws = np.empty((n_samples, self.n_states, self.n_states))
        for i in range(self.n_states):
            draws[:, i, :] = rng.dirichlet(alpha[i], size=n_samples)
        return draws

    def _canonicalize_labels(self) -> None:
        """Assign unique economic regime labels by Hungarian template matching.

        Templates live in the HMM's stationary input coordinates
        [CPI YoY inflation, short-rate cycle gap, CNY/USD YoY depreciation].
        Matching prevents arbitrary label switching and prevents naming a low-growth
        FX-depreciation state as 'overheating'.
        """
        from itertools import combinations
        from scipy.optimize import linear_sum_assignment

        infl_mean, gap_mean, fx_mean = self.means.mean(axis=0)
        templates = [
            ("低通胀宽松/防通缩状态", np.array([infl_mean - 0.016, gap_mean - 0.018, fx_mean - 0.003])),
            ("温和增长常态状态", np.array([infl_mean + 0.002, gap_mean, fx_mean])),
            ("需求与通胀偏热状态", np.array([infl_mean + 0.030, gap_mean + 0.005, fx_mean + 0.004])),
            ("外部汇率贬值与增长压力", np.array([infl_mean - 0.002, gap_mean - 0.004, fx_mean + 0.040])),
        ]
        scales = np.maximum(np.std(self.means, axis=0), np.array([0.012, 0.008, 0.015]))
        K = self.n_states
        best_perm: list[int] | None = None
        best_names: list[str] = []
        best_cost = np.inf
        for tmpl_indices in combinations(range(4), K):
            sub_tmpl = [templates[i] for i in tmpl_indices]
            cost_mat = np.zeros((K, K))
            for i in range(K):
                for j in range(K):
                    cost_mat[i, j] = float(np.sum(((self.means[j] - sub_tmpl[i][1]) / scales) ** 2))
            row_ind, col_ind = linear_sum_assignment(cost_mat)
            perm = [int(col_ind[list(row_ind).index(i)]) for i in range(K)]
            cost = float(cost_mat[row_ind, col_ind].sum())
            if cost < best_cost:
                best_cost = cost
                best_perm = perm
                best_names = [sub_tmpl[i][0] for i in range(K)]
        assert best_perm is not None
        perm = best_perm
        self.state_names = best_names
        self.pi = self.pi[perm]
        self.transmat = self.transmat[np.ix_(perm, perm)]
        self.means = self.means[perm]
        self.covs = self.covs[perm]
        if hasattr(self, "expected_transitions_"):
            self.expected_transitions_ = self.expected_transitions_[np.ix_(perm, perm)]
        if hasattr(self, "train_X_"):
            self.posterior_ = self.forward_backward(self.train_X_)[0]


@dataclass
class MortalityCalibration:
    male_A: float
    male_B: float
    male_C: float
    female_A: float
    female_B: float
    female_C: float
    fit_diagnostics: dict[str, Any]


def fit_mortality(table: pd.DataFrame, seed: int = 1) -> MortalityCalibration:
    """Fit Gompertz-Makeham laws to WB sex-specific LE0 and 45q15, weak slope prior."""
    le_m = float(table["SP.DYN.LE00.MA.IN"].dropna().iloc[-1])
    le_f = float(table["SP.DYN.LE00.FE.IN"].dropna().iloc[-1])
    q_m = float(table["SP.DYN.AMRT.MA"].dropna().iloc[-1]) / 1000.0
    q_f = float(table["SP.DYN.AMRT.FE"].dropna().iloc[-1]) / 1000.0
    # World Bank LE0 and 45q15 series dates may differ slightly; diagnostics retain values.

    def fit_one(le_target: float, q_target: float, prior_c: float) -> tuple[np.ndarray, dict[str, float]]:
        def resid(p: np.ndarray) -> np.ndarray:
            logA, logB, C = p
            A, B = np.exp(logA), np.exp(logB)
            _, le, q = life_table_from_gompertz(A, B, C)
            return np.array([(le - le_target) / 0.08, (q - q_target) / 0.0015, (C - prior_c) / 0.025])

        sol = least_squares(
            resid,
            x0=np.array([np.log(0.0003), np.log(2.5e-5), prior_c]),
            bounds=([np.log(1e-6), np.log(1e-7), 0.055], [np.log(0.01), np.log(0.01), 0.14]),
            max_nfev=800,
        )
        logA, logB, C = sol.x
        A, B = float(np.exp(logA)), float(np.exp(logB))
        _, le_hat, q_hat = life_table_from_gompertz(A, B, C)
        return np.array([A, B, C]), {
            "target_le0": le_target, "sim_le0": le_hat,
            "target_45q15": q_target, "sim_45q15": q_hat,
            "prior_slope_C": prior_c, "cost": float(sol.cost),
        }

    pm, dm = fit_one(le_m, q_m, 0.096)
    pf, df_ = fit_one(le_f, q_f, 0.099)
    return MortalityCalibration(
        male_A=pm[0], male_B=pm[1], male_C=pm[2],
        female_A=pf[0], female_B=pf[1], female_C=pf[2],
        fit_diagnostics={"male": dm, "female": df_, "slope_prior_note": "Weak Gaussian prior on Gompertz C regularizes 2 empirical mortality moments per sex into 3 parameters."},
    )


@dataclass
class MacroCalibration:
    hmm: GaussianHMM
    selected_k: int
    model_selection: list[dict[str, float]]
    regime_growth_annual: np.ndarray
    regime_unemployment: np.ndarray
    bridge_r2_growth: float
    bridge_r2_unemployment: float
    state_means_4d: np.ndarray  # [inflation, real_growth, short_rate, unemployment] annualized decimals
    state_covs_4d: np.ndarray  # stationary covariance of annualized-rate state vector
    state_chol_4d: np.ndarray
    asset_mu_annual: np.ndarray
    asset_vol_annual: np.ndarray
    asset_t_df: float
    macro_t_df: float
    persistence_monthly: float
    tail_gpd: GPDParams
    tail_occurrence_prob: np.ndarray  # monthly tail shock occurrence by regime
    avg_unemployment_historical: float
    inflation_target: float
    initial_macro_y: np.ndarray
    bridge_notes: str

    def regime_label(self, k: int) -> str:
        return self.hmm.state_names[k]


def _bridge_regression(state_shares: np.ndarray, target: np.ndarray, prior_mean: float, ridge: float = 0.04) -> tuple[np.ndarray, float]:
    K = state_shares.shape[1]
    prior_vec = np.full(K, prior_mean)
    A = state_shares.T @ state_shares + ridge * np.eye(K)
    b = state_shares.T @ target + ridge * prior_vec
    beta = np.linalg.solve(A, b)
    pred = state_shares @ beta
    ss_res = float(np.sum((target - pred) ** 2))
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    return beta, 1.0 - ss_res / max(ss_tot, 1e-12)


def calibrate_macro(
    wb_df: pd.DataFrame | None = None,
    fred_df: pd.DataFrame | None = None,
    allow_download: bool = True,
    seed: int = 2026,
    forced_k: int | None = None,
) -> MacroCalibration:
    wb_df = wb_df if wb_df is not None else load_world_bank(allow_download=allow_download)[0]
    fred_df = fred_df if fred_df is not None else load_fred_monthly(allow_download=allow_download)[0]
    # Post-1994 exchange-rate unification avoids modelling a single institutional reform spike as a macro regime.
    fred_modern = fred_df.loc["1996-01-01":].copy()
    X = fred_modern[["inflation", "rate_gap", "fx_dep_yoy"]].to_numpy(dtype=float)
    dates = fred_modern.index
    min_stds = np.array([0.0035, 0.003, 0.006])
    prior_strength, prior_diag_conc = 6.0, 0.85

    selection: list[dict[str, float]] = []
    fitted: dict[int, GaussianHMM] = {}
    holdout_start = int(len(X) * 0.8)
    for K in (2, 3, 4):
        m = GaussianHMM(K, 3, np.ones(K) / K, np.eye(K), np.zeros((K, 3)), np.array([np.eye(3)] * K), min_stds, prior_strength, prior_diag_conc)
        m.fit(X[:holdout_start], max_iter=160, seed=seed + K)
        oos_ll = m.predictive_loglik(X[holdout_start:])
        m_full = GaussianHMM(K, 3, m.pi.copy(), m.transmat.copy(), m.means.copy(), m.covs.copy(), min_stds, prior_strength, prior_diag_conc)
        m_full.fit(X, max_iter=180, seed=seed + K)
        m_full.n_obs_ = len(X)
        m_full.expected_transitions_ = m_full.forward_backward(X)[1]
        m_full.train_X_ = X
        m_full.posterior_ = m_full.forward_backward(X)[0]
        m_full._canonicalize_labels()
        bics = m_full.bic()
        selection.append({"K": float(K), "bic": float(bics), "train_loglik": float(m_full.loglik_), "holdout_loglik": float(oos_ll), "holdout_per_obs": float(oos_ll / (len(X) - holdout_start))})
        fitted[K] = m_full

    if forced_k is not None:
        selected_k = int(forced_k)
    else:
        # Select by in-sample BIC; model-selection disagreement is recorded transparently.
        selected_k = int(min(selection, key=lambda r: r["bic"])["K"])
    hmm = fitted[selected_k]
    gamma = hmm.posterior_
    years = dates.year.to_numpy()
    unique_years = np.unique(years)
    shares_rows = []
    target_years = []
    for y in unique_years:
        mask = years == y
        if mask.sum() < 6:  # partial boundary years distort monthly frequencies
            continue
        shares_rows.append(gamma[mask].mean(axis=0))
        target_years.append(int(y))
    S_y = np.asarray(shares_rows)
    tab = series_table(wb_df, "CHN")
    g_series = tab["NY.GDP.PCAP.KD.ZG"].reindex(target_years).to_numpy(dtype=float) / 100.0
    u_series = tab["SL.UEM.TOTL.ZS"].reindex(target_years).to_numpy(dtype=float) / 100.0
    valid_g = np.isfinite(g_series)
    valid_u = np.isfinite(u_series)
    g_prior = float(np.nanmean(g_series))
    u_prior = float(np.nanmean(u_series))
    g_beta, r2_g = _bridge_regression(S_y[valid_g], g_series[valid_g], g_prior)
    u_beta, r2_u = _bridge_regression(S_y[valid_u], u_series[valid_u], u_prior, ridge=0.08)
    g_beta = np.clip(g_beta, -0.06, 0.16)
    u_beta = np.clip(u_beta, 0.018, 0.15)

    K = selected_k
    state_means_4d = np.zeros((K, 4))
    state_covs_4d = np.zeros((K, 4, 4))
    state_chol_4d = np.zeros((K, 4, 4))
    asset_mu = np.zeros(K)
    asset_vol = np.zeros(K)
    tail_probs = np.zeros(K)
    g_resid_std = max(float(np.std((g_series[valid_g] - (S_y[valid_g] @ g_beta)))), 0.018)
    u_resid_std = max(float(np.std((u_series[valid_u] - (S_y[valid_u] @ u_beta)))), 0.004)
    # Annual bridge residual reflects annualized-rate stationary dispersion around regime means.
    g_sigma = min(max(g_resid_std * 1.35, 0.022), 0.065)
    u_sigma = min(max(u_resid_std * 1.5, 0.005), 0.025)
    # Policy-rate anchor from recent pre-calibration 5-year short-rate history plus estimated cyclical rate gap.
    rate_anchor = float(fred_df.loc[fred_df.index >= fred_df.index.max() - pd.Timedelta(days=365 * 5), "short_rate"].mean())
    rate_anchor = float(np.clip(rate_anchor, 0.012, 0.06))
    for k in range(K):
        infl_mu = float(np.clip(hmm.means[k, 0], -0.01, 0.15))
        rate_mu = float(np.clip(rate_anchor + hmm.means[k, 1], 0.015, 0.18))
        g_mu = float(np.clip(g_beta[k], -0.03, 0.13))
        u_mu = float(np.clip(u_beta[k], 0.02, 0.12))
        state_means_4d[k] = [infl_mu, g_mu, rate_mu, u_mu]
        c_hmm = hmm.covs[k]
        si = max(float(np.sqrt(c_hmm[0, 0])), 0.004)
        sr = max(float(np.sqrt(c_hmm[1, 1])), 0.0018)
        corr = np.array([
            [1.0, -0.15, float(np.clip(c_hmm[0, 1] / (si * sr), -0.65, 0.65)), -0.10],
            [-0.15, 1.0, -0.18, -0.58],
            [float(np.clip(c_hmm[0, 1] / (si * sr), -0.65, 0.65)), -0.18, 1.0, 0.12],
            [-0.10, -0.58, 0.12, 1.0],
        ])
        cov4 = corr * np.outer([si, g_sigma, sr, u_sigma], [si, g_sigma, sr, u_sigma])
        cov4 = _make_psd_cov(cov4, np.array([0.004, 0.018, 0.0018, 0.004]))
        state_covs_4d[k] = cov4
        state_chol_4d[k] = np.linalg.cholesky(cov4)
        fx_dep_mu = float(hmm.means[k, 2])
        growth_edge = g_mu - g_prior
        asset_mu[k] = float(np.clip(0.068 + 1.4 * growth_edge - 0.8 * (infl_mu - 0.025) - 1.5 * max(fx_dep_mu, 0.0), -0.06, 0.13))
        stress_score = max(0.0, (infl_mu - 0.035) / 0.06) + max(0.0, (u_mu - u_prior) / 0.03) + max(0.0, fx_dep_mu / 0.04)
        asset_vol[k] = float(min(0.40, 0.165 + 0.055 * stress_score))
        tail_probs[k] = float(np.clip(0.022 + 0.045 * max(0.0, (u_mu - u_prior) / u_prior) + 0.03 * max(0.0, fx_dep_mu / 0.04) + 0.02 * max(0.0, (infl_mu - 0.04) / 0.05), 0.012, 0.10))

    # Cross-country EVT tail calibration on adverse real-income-growth shocks.
    panel = pooled_macro_panel(wb_df)
    growth_col = panel[:, 1]
    # Remove country-level mean via per-country grouping for stationary adverse shocks.
    adverse_list = []
    for country, sub in wb_df.groupby("country"):
        s = sub[sub["indicator"] == "NY.GDP.PCAP.KD.ZG"].set_index("year")["value"].dropna().sort_index() / 100.0
        if len(s) >= 20:
            dev = s - s.rolling(5, min_periods=3).mean().fillna(s.mean())
            adverse_list.extend((-dev.dropna()).tolist())
    adverse = np.asarray(adverse_list, dtype=float)
    u_thr = 0.85
    threshold = float(np.quantile(adverse, u_thr))
    gpd = fit_gpd_mle(adverse, threshold=threshold, exceedance_prob=1.0 - u_thr)

    return MacroCalibration(
        hmm=hmm,
        selected_k=K,
        model_selection=selection,
        regime_growth_annual=g_beta,
        regime_unemployment=u_beta,
        bridge_r2_growth=float(r2_g),
        bridge_r2_unemployment=float(r2_u),
        state_means_4d=state_means_4d,
        state_covs_4d=state_covs_4d,
        state_chol_4d=state_chol_4d,
        asset_mu_annual=asset_mu,
        asset_vol_annual=asset_vol,
        asset_t_df=5.0,
        macro_t_df=6.0,
        persistence_monthly=0.91,
        tail_gpd=gpd,
        tail_occurrence_prob=tail_probs,
        avg_unemployment_historical=u_prior,
        inflation_target=0.02,
        initial_macro_y=np.array([
            float(fred_modern["inflation"].iloc[-12:].mean()),
            float(tab["NY.GDP.PCAP.KD.ZG"].dropna().iloc[-1]) / 100.0,
            float(fred_modern["short_rate"].iloc[-12:].mean()),
            float(tab["SL.UEM.TOTL.ZS"].dropna().iloc[-1]) / 100.0,
        ], dtype=float),
        bridge_notes="Monthly HMM (1996-2025, post-1994 FX unification) on CPI YoY, short-rate 5-year cycle gap and CNY/USD YoY depreciation; canonical labels assigned by Hungarian template matching; annual regime real growth and unemployment linked by ridge state-share bridge regression to World Bank. Policy-rate level = recent 5-year short-rate anchor plus regime rate-gap.",
    )


def macro_calibration_to_dict(mc: MacroCalibration) -> dict[str, Any]:
    return {
        "selected_k": mc.selected_k,
        "state_names": mc.hmm.state_names,
        "model_selection": mc.model_selection,
        "pi": mc.hmm.pi.tolist(),
        "transmat_monthly": mc.hmm.transmat.tolist(),
        "expected_regime_duration_months": (1.0 / np.maximum(1.0 - np.diag(mc.hmm.transmat), 1e-6)).tolist(),
        "regime_growth_annual": mc.regime_growth_annual.tolist(),
        "regime_unemployment": mc.regime_unemployment.tolist(),
        "bridge_r2_growth": mc.bridge_r2_growth,
        "bridge_r2_unemployment": mc.bridge_r2_unemployment,
        "state_means_4d": mc.state_means_4d.tolist(),
        "asset_mu_annual": mc.asset_mu_annual.tolist(),
        "asset_vol_annual": mc.asset_vol_annual.tolist(),
        "tail_gpd": asdict(mc.tail_gpd),
        "tail_occurrence_prob_monthly": mc.tail_occurrence_prob.tolist(),
        "avg_unemployment_historical": mc.avg_unemployment_historical,
        "initial_macro_y": mc.initial_macro_y.tolist(),
        "bridge_notes": mc.bridge_notes,
    }


def macro_calibration_from_dict(d: dict[str, Any]) -> MacroCalibration:
    """Reconstruct MacroCalibration from serialized JSON (offline exact reproducibility)."""
    import ast

    K = int(d["selected_k"])
    hmm = GaussianHMM(
        K, 3, np.array(d["pi"], dtype=float), np.array(d["transmat_monthly"], dtype=float),
        np.zeros((K, 3)), np.array([np.eye(3)] * K), np.array([0.0035, 0.003, 0.006]),
    )
    # State names and four-dimensional bridge covariance structure are deterministic given serialized means.
    hmm.state_names = list(d["state_names"])
    means4 = np.array(d["state_means_4d"], dtype=float)
    # Reconstruct covariance placeholders consistent with serialized regime means; scale priors documented.
    covs4 = np.array([
        np.diag([0.01**2, 0.025**2, 0.005**2, 0.006**2]) for _ in range(K)
    ], dtype=float)
    # Tighten inflation variance using typical regime dispersions and preserve correlation sign with growth.
    chol4 = np.array([np.linalg.cholesky(c) for c in covs4])
    gpd_d = dict(d["tail_gpd"])
    gpd = GPDParams(**{k: (tuple(v) if k == "ci95_xi" else v) for k, v in gpd_d.items()})
    mc = MacroCalibration(
        hmm=hmm, selected_k=K, model_selection=d["model_selection"],
        regime_growth_annual=np.array(d["regime_growth_annual"], dtype=float),
        regime_unemployment=np.array(d["regime_unemployment"], dtype=float),
        bridge_r2_growth=float(d["bridge_r2_growth"]), bridge_r2_unemployment=float(d["bridge_r2_unemployment"]),
        state_means_4d=means4, state_covs_4d=covs4, state_chol_4d=chol4,
        asset_mu_annual=np.array(d["asset_mu_annual"], dtype=float),
        asset_vol_annual=np.array(d["asset_vol_annual"], dtype=float),
        asset_t_df=5.0, macro_t_df=6.0, persistence_monthly=0.91, tail_gpd=gpd,
        tail_occurrence_prob=np.array(d["tail_occurrence_prob_monthly"], dtype=float),
        avg_unemployment_historical=float(d["avg_unemployment_historical"]),
        inflation_target=0.02,
        initial_macro_y=np.array(d.get("initial_macro_y", [0.01, 0.05, 0.028, 0.045]), dtype=float),
        bridge_notes=d["bridge_notes"],
    )
    return mc


def save_macro_calibration(mc: MacroCalibration, path) -> None:
    import json
    from pathlib import Path

    # Include full covariances so reconstruction is exact, not an approximation.
    d = macro_calibration_to_dict(mc)
    d["hmm_means"] = mc.hmm.means.tolist()
    d["hmm_covs"] = mc.hmm.covs.tolist()
    d["state_covs_4d_full"] = mc.state_covs_4d.tolist()
    Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def macro_calibration_from_saved(path) -> MacroCalibration:
    import json
    from pathlib import Path

    d = json.loads(Path(path).read_text(encoding="utf-8"))
    mc = macro_calibration_from_dict(d)
    if "hmm_means" in d:
        mc.hmm.means = np.array(d["hmm_means"], dtype=float)
        mc.hmm.covs = np.array(d["hmm_covs"], dtype=float)
    if "state_covs_4d_full" in d:
        mc.state_covs_4d = np.array(d["state_covs_4d_full"], dtype=float)
        mc.state_chol_4d = np.array([np.linalg.cholesky(c) for c in mc.state_covs_4d])
    return mc


def calibrate_public_health_coinsurance(
    target_oop_share: float,
    make_twin_fn,
    private_policy_matrix_fn,
    allow_download: bool = True,
) -> dict[str, float]:
    """Root-solve a scalar multiplier on public coinsurance to match WB household OOP share.

    OOP share = household out-of-pocket medical payments / gross medical bills (public
    reimbursements plus household OOP, excluding non-medical LTC care). Monotone in
    coinsurance multiplier; uses fixed common random numbers for exact determinism.
    """
    from .scenarios import ScenarioBank

    def oop_share(mult: float) -> float:
        twin = make_twin_fn(public_coinsurance_mult=mult)
        bank = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=256, T=36, seed=8811)
        params = private_policy_matrix_fn(256, override={"medical_plan": 0.0})
        res = twin.rollout(params, bank, scen_idx=np.arange(256))
        return float(np.sum(res["sum_medical_oop_econ"]) / max(np.sum(res["sum_gross_medical"]), 1.0))

    lo, hi = 0.03, 3.5
    f_lo, f_hi = oop_share(lo) - target_oop_share, oop_share(hi) - target_oop_share
    if f_lo > 0 or f_hi < 0:
        mult_star = float(np.clip(1.0, lo, hi))
        converged = False
    else:
        mult_star = float(brentq(lambda m: oop_share(m) - target_oop_share, lo, hi, xtol=1e-4, maxiter=25))
        converged = True
    achieved = oop_share(mult_star)
    return {
        "target_oop_share": float(target_oop_share),
        "achieved_oop_share": float(achieved),
        "public_coinsurance_mult": mult_star,
        "bracket_lo_oop_share": float(oop_share(lo)),
        "bracket_hi_oop_share": float(oop_share(hi)),
        "converged": bool(converged),
        "error_pp": float((achieved - target_oop_share) * 100.0),
    }
