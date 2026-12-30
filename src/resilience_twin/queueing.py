"""Queueing theory for insurance claim settlement and health-system congestion.

Two complementary models are used:
1. Dynamic Lindley workload recursion B_{t+1} = max(0, B_t + A_t - S_t) to model
   non-stationary backlogs when claims surges temporarily push utilization rho > 1.
2. Exact stationary M/M/1 Pollaczek-Khinchine formula and Erlang-C formulas for
   benchmarking stable regimes and validating simulation mean delays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def lindley_backlog(arrival_work: np.ndarray, service_capacity: np.ndarray, initial_backlog: float | np.ndarray = 0.0) -> np.ndarray:
    """Simulate workload backlog along trailing time axis.

    ``arrival_work`` and ``service_capacity`` have shape (..., T), in consistent work units.
    Returns backlog at start of each period, shape (..., T).
    """
    a = np.asarray(arrival_work, dtype=float)
    s = np.asarray(service_capacity, dtype=float)
    if a.shape != s.shape:
        raise ValueError("arrival_work and service_capacity shapes differ")
    out = np.empty_like(a)
    b = np.broadcast_to(np.asarray(initial_backlog, dtype=float), a.shape[:-1]).copy()
    for t in range(a.shape[-1]):
        out[..., t] = b
        b = np.maximum(0.0, b + a[..., t] - s[..., t])
    return out


def virtual_waiting_time_from_backlog(
    backlog: np.ndarray,
    service_capacity: np.ndarray,
    adjudication_service_months: float = 0.45,
    scale: float = 1.6,
    min_delay_months: float = 0.35,
) -> np.ndarray:
    """Convert workload backlog into expected claim settlement delay in months.

    Backlog units are normalized monthly adjudication capacity. Dividing backlog by
    current monthly capacity gives backlog clearance time, to which professional
    adjudication service time and baseline handoff time are added.
    """
    capacity = np.maximum(service_capacity, 1e-6)
    return np.maximum(min_delay_months, adjudication_service_months + scale * backlog / capacity)


def simulate_settled_inventory(
    approved_claims: np.ndarray,
    delay_months: np.ndarray,
    initial_inventory: float | np.ndarray = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fluid inventory/Little's-Law recursion for claim liabilities.

    At month t, existing pending receivables R_{t-1} exit at rate 1/W_t where W_t
    (in months, >=1) is expected settlement time. Approved claims A_t then enter
    inventory. This yields exact flow conservation R_t = R_{t-1} - D_t + A_t and
    satisfies Little's Law L = lambda * W in stationarity for geometric exits.

    Returns (cash_settlements D_t, ending inventory R_t).
    """
    a = np.asarray(approved_claims, dtype=float)
    w = np.maximum(np.asarray(delay_months, dtype=float), 1.0)
    if a.shape != w.shape:
        raise ValueError("approved_claims and delay_months shapes differ")
    settlements = np.empty_like(a)
    inventory = np.empty_like(a)
    r = np.broadcast_to(np.asarray(initial_inventory, dtype=float), a.shape[:-1]).copy()
    for t in range(a.shape[-1]):
        d = np.minimum(r, r / w[..., t])
        r = r - d + np.maximum(a[..., t], 0.0)
        settlements[..., t] = d
        inventory[..., t] = r
    return settlements, inventory


def mm1_pk_mean_waiting(lmbda: float, service_mean: float, service_cv: float = 1.0) -> float:
    """Pollaczek-Khinchine stationary mean queue waiting time (excluding service)."""
    rho = lmbda * service_mean
    if rho >= 1.0:
        return float("inf")
    e_s2 = (service_cv**2 + 1.0) ** 1 * service_mean**2  # Var=(cv*mean)^2, E[S^2]=Var+mean^2
    return lmbda * e_s2 / (2.0 * (1.0 - rho))


def simulate_mm1_lindley(
    n_customers: int,
    lmbda: float,
    service_mean: float,
    seed: int = 7,
    warmup: int = 2_000,
) -> dict[str, float]:
    """Exact discrete-event M/M/1 Lindley recursion for validation against PK."""
    rng = np.random.default_rng(seed)
    interarrival = rng.exponential(1.0 / lmbda, size=n_customers)
    service = rng.exponential(service_mean, size=n_customers)
    wq = np.empty(n_customers, dtype=float)
    wq[0] = max(0.0, service[0] - interarrival[0])  # workload just after customer 1
    for n in range(1, n_customers):
        # Workload seen by customer n equals residual workload from prior queue.
        wq[n] = max(0.0, wq[n - 1] + service[n - 1] - interarrival[n])
    sample = wq[warmup:]
    theory_wq = mm1_pk_mean_waiting(lmbda, service_mean, 1.0)
    return {
        "sim_mean_wq": float(np.mean(sample)),
        "sim_se_wq": float(np.std(sample, ddof=1) / np.sqrt(len(sample))),
        "theory_wq": float(theory_wq),
        "utilization": float(lmbda * service_mean),
        "n": int(len(sample)),
    }


def erlang_c(c: int, offered_traffic_erlangs: float) -> float:
    """Erlang-C probability of waiting P(W_q > 0), numerically stable recursion."""
    a = float(offered_traffic_erlangs)
    if c < 1:
        raise ValueError("c must be >= 1")
    if a >= c:
        return 1.0
    term = 1.0
    total = 1.0
    for k in range(1, c):
        term *= a / k
        total += term
    last = term * (a / c)
    tail = last / (1.0 - a / c)
    return float(tail / (total + tail))
