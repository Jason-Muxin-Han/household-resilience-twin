"""Two-stage stochastic MILP for annual insurance menu + liquidity allocation.

Stage 1 (non-anticipative before shocks realize): choose one commercial insurance bundle
from a finite menu and split initial investable liquidity between cash reserve and a
risky/safe investment portfolio.

Stage 2 (monthly recourse over 12 months): liquidate portfolio, borrow/repay revolving
consumer credit and absorb or fail to absorb subsistence shortfall. Scenario cash-flow
components are generated directly from the nonlinear digital twin on common random numbers,
with unconstrained obligation streams separated from financing.

We compute exact MILP objectives (with HiGHS bounds/gaps), VSS = EEV - RP, EVPI = RP - WS,
and component partial-information values via scenario clustering, then verify chosen
bundles out-of-sample on the full nonlinear digital twin.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from sklearn.cluster import KMeans

from .policies import make_policy_vector


def build_insurance_menu(horizon_base: np.ndarray | None = None) -> list[np.ndarray]:
    """Structured menu of 24 distinct insurance bundles spanning premium/coverage trade-offs."""
    base = horizon_base if horizon_base is not None else make_policy_vector(
        cash_buffer_months=6.0, equity_share=0.4, prepay_propensity=0.1
    )
    bundles: list[np.ndarray] = []
    combos = list(product([0, 1, 2, 3], [0.0, 1.0, 2.0], [0.0, 6.0], [0.0, 0.4]))
    # Select a balanced 24-bundle subset deterministically (all medical plans represented equally).
    selected = combos[::3]
    anchors = [
        (0, 0.0, 0.0, 0.0), (1, 0.0, 0.0, 0.0), (2, 1.0, 0.0, 0.4),
        (3, 2.0, 6.0, 0.4), (2, 2.0, 6.0, 0.0), (1, 2.0, 0.0, 0.0),
    ]
    seen = set()
    ordered = []
    for t in anchors + selected + combos:
        if t not in seen:
            seen.add(t)
            ordered.append(t)
        if len(ordered) >= 24:
            break
    for mp, ci, life, di in ordered[:24]:
        p = base.copy()
        p[0], p[1], p[2], p[3] = mp, ci, life, di
        bundles.append(p)
    return bundles


@dataclass
class RecourseData:
    S: int
    T: int
    menu_count: int
    # Per (menu j, scenario s, month m) monthly monetary streams (CNY)
    cash_income: np.ndarray       # (J,S,T) includes wages net, UI, pension, social assistance and claims cash arrivals
    essential_subs: np.ndarray    # (J,S,T) subsistence nonhousing demand (shortfall-eligible)
    other_outflow: np.ndarray     # (J,S,T) medical/care/mortgage/premium/rent + baseline flex housing obligations
    port_return: np.ndarray       # (S,T) monthly portfolio return rate independent of bundle
    credit_apr: float
    credit_limit_mult: float
    initial_credit_debt: float
    initial_liquid_wealth: float
    credit_limit: float
    credit_limit_scen: np.ndarray  # (S,) scenario-contingent available revolving credit limits (credit crunch coupling)


def extract_recourse_data(
    twin,
    archetype_id: int,
    bundles: list[np.ndarray],
    bank,
    horizon_months: int = 12,
) -> RecourseData:
    S = bank.S
    T = horizon_months
    J = len(bundles)
    # Common base initial state replicated across all bundles for exact paired scenario shocks.
    base_init = twin.make_initial_state(S, archetype_ids=np.full(S, archetype_id, dtype=int))
    income = np.zeros((J, S, T))
    subs = np.zeros((J, S, T))
    other = np.zeros((J, S, T))
    pret = np.zeros((S, T))

    for j, bpol in enumerate(bundles):
        pmat = np.repeat(bpol[None, :], S, axis=0)
        res = twin.rollout(
            pmat, bank, scen_idx=np.arange(S, dtype=int), initial_state=base_init,
            months=T, start_month=0, record_trajectories=True, trajectory_subset=S,
        )
        tr = res["traj"]
        cpi = tr["cpi"]  # (S,T) real monetary normalization? Keep nominal flows and nominal initial wealth.
        income[j] = tr["cash_income_due"] + tr["claims_cash_in"]
        subs[j] = tr["living_subs_plan"]
        # Non-subsistence living baseline is treated as regular planned outflow (can be cut inside full twin OOS).
        other[j] = (
            tr["med_bill_hh_net"] + tr["care_bill_hh"] + tr["mort_due"]
            + tr["comm_prem_due"] + tr["rent_due_stream"] + tr["living_flex_plan"]
        )
        if j == 0:
            pret = tr["port_return_m"].copy()

    arch = twin.t_base_wage[archetype_id]
    init_liquid = float(twin.t_cash[archetype_id] + twin.t_invest[archetype_id])
    init_debt = float(twin.t_cdebt[archetype_id])
    monthly_ref_income = float(arch.sum())
    j_cfg = twin.cfg.jurisdiction
    credit_limit = monthly_ref_income * j_cfg.consumer_credit_limit_income_mult * 0.85  # ~3.8 months gross income approved limit
    credit_apr = float(np.clip(j_cfg.consumer_credit_spread + 0.035, 0.08, 0.24))
    # Scenario-contingent credit supply contraction coupled to macro unemployment innovations and tail shocks.
    u_shock = bank.macro_eps[:S, :T, 3].astype(float).mean(axis=1)
    tail_freq = (bank.tail_shock[:S, :T] > 0).mean(axis=1)
    credit_supply_factor = np.clip(0.85 * (1.0 - 0.55 * np.maximum(u_shock, 0.0) - 1.5 * tail_freq), 0.25, 1.0)
    willing_access = 0.65  # baseline willingness to utilize consumer credit under MILP liquidity rule
    credit_limit_scen = credit_limit * credit_supply_factor * willing_access

    return RecourseData(
        S=S, T=T, menu_count=J,
        cash_income=income, essential_subs=subs, other_outflow=other, port_return=pret,
        credit_apr=credit_apr, credit_limit_mult=j_cfg.consumer_credit_limit_income_mult,
        initial_credit_debt=init_debt, initial_liquid_wealth=init_liquid, credit_limit=credit_limit,
        credit_limit_scen=credit_limit_scen,
    )


@dataclass
class MILPSolution:
    objective: float
    dual_bound: float | None
    mip_gap: float | None
    x_menu: np.ndarray
    chosen_menu: int
    cash_init: float
    invest_init: float
    max_constraint_violation: float
    expected_shortfall_total: float
    distress_probability_model: float
    status_message: str


class TwoStageMILPBuilder:
    """Construct sparse MILP in scipy.optimize.milp (HiGHS) canonical form."""

    def __init__(self, data: RecourseData, mode: str = "cvar", cvar_alpha: float = 0.95, cvar_weight: float = 1.0, chance_eps: float = 0.10, shortfall_prob_threshold_mult: float = 0.5):
        if mode not in ("expected", "cvar", "chance"):
            raise ValueError(f"Unknown MILP mode {mode}")
        self.data = data
        self.mode = mode
        self.cvar_alpha = cvar_alpha
        self.cvar_weight = cvar_weight
        self.chance_eps = chance_eps
        self.shortfall_prob_threshold_mult = shortfall_prob_threshold_mult

    def solve(
        self,
        scenario_indices: np.ndarray | None = None,
        fixed_menu: int | None = None,
        fixed_cash_init: float | None = None,
        fixed_invest_init: float | None = None,
        subset_probabilities: np.ndarray | None = None,
    ) -> MILPSolution:
        d = self.data
        idx = np.arange(d.S) if scenario_indices is None else np.asarray(scenario_indices, dtype=int)
        S = len(idx)
        T = d.T
        J = d.menu_count
        probs = np.full(S, 1.0 / S) if subset_probabilities is None else np.asarray(subset_probabilities, dtype=float) / np.sum(subset_probabilities)

        # Variable indexing helper.
        blocks: dict[str, tuple[int, tuple[int, ...]]] = {}
        cursor = 0

        def add_block(name: str, shape: tuple[int, ...]) -> None:
            nonlocal cursor
            size = int(np.prod(shape))
            blocks[name] = (cursor, shape)
            cursor += size

        add_block("x", (J,))                      # menu binary
        add_block("c_init", ())                   # initial cash reserve
        add_block("v_init", ())                   # initial investment allocation
        add_block("C", (S, T))                    # end-of-month cash
        add_block("V", (S, T))                    # end-of-month portfolio value
        add_block("W", (S, T))                    # portfolio liquidation (book value sold)
        add_block("B", (S, T))                    # new consumer borrowing
        add_block("R", (S, T))                    # consumer debt repayment
        add_block("U", (S, T))                    # unmet subsistence consumption (CNY)
        add_block("Q", (S, T))                    # ending consumer debt balance
        add_block("z", (S,))                      # binary indicator: annual subsistence shortfall > threshold
        add_block("eta", ())                      # CVaR VaR auxiliary
        add_block("xi", (S,))                     # CVaR excess auxiliaries
        nvar = cursor

        c = np.zeros(nvar)
        integrality = np.zeros(nvar, dtype=int)
        lb = np.zeros(nvar)
        ub = np.full(nvar, np.inf)

        def sl(name: str, *idxs: int) -> np.ndarray:
            start, shape = blocks[name]
            off = 0
            stride = 1
            for k, ind in zip(reversed(range(len(shape))), reversed(idxs)):
                off += int(ind) * stride
                stride *= shape[k]
            return np.arange(start + off, start + off + 1) if False else start + off

        # Bounds for variables.
        for j in range(J):
            b = sl("x", j)
            integrality[b] = 1
            ub[b] = 1.0
        for name in ("C", "V", "W", "B", "R", "U", "Q"):
            start, shape = blocks[name]
            n = int(np.prod(shape))
            lb[start:start + n] = 0.0
        zb_start = blocks["z"][0]
        integrality[zb_start:zb_start + S] = 1
        ub[zb_start:zb_start + S] = 1.0
        eta_b = sl("eta")
        lb[eta_b] = -np.inf
        xi_start = blocks["xi"][0]
        lb[xi_start:xi_start + S] = 0.0

        # Linear constraint assembly via COO lists for speed and exactness.
        rows_l, cols_l, vals_l, rhs_lo, rhs_hi = [], [], [], [], []
        ncon = 0

        def add_row(entries: list[tuple[int, float]], lo: float, hi: float) -> None:
            nonlocal ncon
            for col, val in entries:
                if abs(val) > 0:
                    rows_l.append(ncon)
                    cols_l.append(int(col))
                    vals_l.append(float(val))
            rhs_lo.append(float(lo))
            rhs_hi.append(float(hi))
            ncon += 1

        # Menu selection sum x = 1 and full initial liquid wealth allocation c_init + v_init = L0.
        add_row([(sl("x", j), 1.0) for j in range(J)], 1.0, 1.0)
        L0 = d.initial_liquid_wealth
        add_row([(sl("c_init"), 1.0), (sl("v_init"), 1.0)], L0, L0)
        ub[sl("c_init")] = L0
        ub[sl("v_init")] = L0

        f_tc = 0.003
        r_c_m = d.credit_apr / 12.0
        r_cash_m = 0.002
        credit_init = d.initial_credit_debt

        # Scenario financial loss L_s over horizon in consistent CNY units:
        # L_s = -(terminal net financial wealth C_end+V_end-Q_end) + lambda_U * sum_t U_{s,t}.
        # Debt balance Q capitalizes accrued interest, so interest is counted exactly once through Q and cash repayments.
        lambda_U = 12.0  # welfare cost of 1 CNY of unmet basic consumption equals 12 CNY of wealth loss
        loss_terms: list[dict[int, float]] = []

        for s_pos in range(S):
            s_orig = idx[s_pos]
            shortfall_total_entries: list[tuple[int, float]] = []
            ldict: dict[int, float] = {}
            def acc(col: int, coef: float) -> None:
                ldict[col] = ldict.get(col, 0.0) + coef

            acc(sl("C", s_pos, T - 1), -1.0)
            acc(sl("V", s_pos, T - 1), -1.0)
            acc(sl("Q", s_pos, T - 1), 1.0)

            for m in range(T):
                prevC = sl("c_init") if m == 0 else sl("C", s_pos, m - 1)
                prevV = sl("v_init") if m == 0 else sl("V", s_pos, m - 1)
                lhs_cash: list[tuple[int, float]] = [(sl("C", s_pos, m), 1.0), (prevC, -(1.0 + r_cash_m))]
                for j in range(J):
                    net_need_const = (-d.cash_income[j, s_orig, m] + d.other_outflow[j, s_orig, m] + d.essential_subs[j, s_orig, m])
                    lhs_cash.append((sl("x", j), float(net_need_const)))
                lhs_cash += [(sl("U", s_pos, m), -1.0), (sl("W", s_pos, m), -(1.0 - f_tc)), (sl("B", s_pos, m), -1.0), (sl("R", s_pos, m), 1.0)]
                add_row(lhs_cash, 0.0, 0.0)

                ret_m = float(d.port_return[s_orig, m])
                add_row([(sl("V", s_pos, m), 1.0), (prevV, -(1.0 + ret_m)), (sl("W", s_pos, m), 1.0)], 0.0, 0.0)
                add_row([(sl("W", s_pos, m), 1.0), (prevV, -(1.0 + ret_m))], -np.inf, 0.0)

                q_entries = [(sl("Q", s_pos, m), 1.0), (sl("B", s_pos, m), -1.0), (sl("R", s_pos, m), 1.0)]
                if m == 0:
                    q_const_rhs = credit_init * (1.0 + r_c_m)
                else:
                    q_entries.append((sl("Q", s_pos, m - 1), -(1.0 + r_c_m)))
                    q_const_rhs = 0.0
                add_row(q_entries, q_const_rhs, q_const_rhs)

                r_entries = [(sl("R", s_pos, m), 1.0)]
                r_rhs = credit_init * (1.0 + r_c_m) if m == 0 else 0.0
                if m > 0:
                    r_entries.append((sl("Q", s_pos, m - 1), -1.0))
                add_row(r_entries, -np.inf, r_rhs)
                add_row([(sl("Q", s_pos, m), 1.0)], -np.inf, float(d.credit_limit_scen[idx[s_pos]]))

                u_entries = [(sl("U", s_pos, m), 1.0)]
                for j in range(J):
                    u_entries.append((sl("x", j), -float(d.essential_subs[j, s_orig, m])))
                add_row(u_entries, -np.inf, 0.0)
                shortfall_total_entries.append((sl("U", s_pos, m), 1.0))
                acc(sl("U", s_pos, m), lambda_U)

            base_subs_mean = float(np.mean(d.essential_subs[:, s_orig, :].sum(axis=1)))
            thr = base_subs_mean * self.shortfall_prob_threshold_mult * 0.25
            BigM = 8.0 * float(np.sum(np.max(d.essential_subs[:, s_orig, :], axis=0))) + 1_000_000.0
            add_row(shortfall_total_entries + [(sl("z", s_pos), -BigM)], -np.inf, thr)
            loss_terms.append(ldict)

        if self.mode == "chance":
            add_row([(sl("z", s_pos), float(probs[s_pos])) for s_pos in range(S)], -np.inf, self.chance_eps)

        # Assemble objective consistently: mean(L_s) + cvar_weight * CVaR_alpha(L_s) (CVaR modes) or mean(L_s) (expected mode).
        for s_pos in range(S):
            for col, coef in loss_terms[s_pos].items():
                c[col] += probs[s_pos] * coef
            # Tiny positive cost on z breaks indifference so z=0 whenever shortfall allows.
            c[sl("z", s_pos)] += probs[s_pos] * 1e-3
        eta_b = sl("eta")
        if self.mode in ("cvar", "chance"):
            c[eta_b] = self.cvar_weight
            for s_pos in range(S):
                entries = [(col, coef) for col, coef in loss_terms[s_pos].items()]
                entries += [(eta_b, -1.0), (sl("xi", s_pos), -1.0)]
                add_row(entries, -np.inf, 0.0)
                c[sl("xi", s_pos)] = self.cvar_weight * probs[s_pos] / (1.0 - self.cvar_alpha)
        else:
            # Keep CVaR variables fixed at 0 so objective is purely mean(L_s).
            lb[eta_b], ub[eta_b] = 0.0, 0.0
            lb[blocks["xi"][0]:blocks["xi"][0] + S] = 0.0
            ub[blocks["xi"][0]:blocks["xi"][0] + S] = 0.0

        # Optional fixed first-stage variables (for EEV evaluation).
        if fixed_menu is not None:
            for j in range(J):
                b = sl("x", j)
                val = 1.0 if j == fixed_menu else 0.0
                lb[b], ub[b] = val, val
        if fixed_cash_init is not None:
            b = sl("c_init")
            lb[b], ub[b] = float(fixed_cash_init), float(fixed_cash_init)
        if fixed_invest_init is not None:
            b = sl("v_init")
            lb[b], ub[b] = float(fixed_invest_init), float(fixed_invest_init)

        # Convert COO to CSC sparse matrix.
        from scipy.sparse import coo_matrix

        A = coo_matrix((vals_l, (rows_l, cols_l)), shape=(ncon, nvar)).tocsc()
        bounds = Bounds(lb, ub)
        constraints = LinearConstraint(A, np.array(rhs_lo), np.array(rhs_hi))
        res = milp(
            c=c, integrality=integrality, bounds=bounds, constraints=constraints,
            options={"time_limit": 90.0, "mip_rel_gap": 1e-4},
        )

        if not res.success or res.x is None:
            return MILPSolution(
                objective=float(res.fun) if res.fun is not None else np.inf,
                dual_bound=getattr(res, "mip_dual_bound", None), mip_gap=None,
                x_menu=np.zeros(J), chosen_menu=int(np.argmax(np.zeros(J))),
                cash_init=np.nan, invest_init=np.nan, max_constraint_violation=np.inf,
                expected_shortfall_total=np.inf, distress_probability_model=np.inf,
                status_message=str(res.message),
            )

        x = res.x
        x_menu = np.array([x[sl("x", j)] for j in range(J)])
        chosen = int(np.argmax(x_menu))
        C_arr = x[blocks["C"][0]:blocks["C"][0] + S * T].reshape(S, T)
        U_arr = x[blocks["U"][0]:blocks["U"][0] + S * T].reshape(S, T)
        z_arr = x[zb_start:zb_start + S]
        viol = max(
            float(np.max(np.abs(A @ x - np.clip(A @ x, np.array(rhs_lo), np.array(rhs_hi))))),
            float(np.max(np.maximum(lb - x, x - ub))),
        )
        # Economic MILP objective decomposition (independent of tiny tie-break constants): evaluate objective c@x exactly.
        obj = float(c @ x)
        return MILPSolution(
            objective=obj,
            dual_bound=float(getattr(res, "mip_dual_bound")) if getattr(res, "mip_dual_bound", None) is not None else None,
            mip_gap=float(getattr(res, "mip_gap")) if getattr(res, "mip_gap", None) is not None else None,
            x_menu=x_menu, chosen_menu=chosen,
            cash_init=float(x[sl("c_init")]), invest_init=float(x[sl("v_init")]),
            max_constraint_violation=float(viol),
            expected_shortfall_total=float(np.sum(probs[:, None] * U_arr)),
            distress_probability_model=float(np.sum(probs * z_arr)),
            status_message=str(res.message),
        )


def run_two_stage_study(
    twin,
    archetype_id: int = 3,
    horizon_months: int = 12,
    S: int = 64,
    seed: int = 4242,
    chance_eps: float = 0.08,
) -> dict[str, Any]:
    """Full stochastic-programming benchmark: RP, EEV, VSS, WS, EVPI, chance-constrained and partial-info EVPI."""
    from .policies import encode_policy_matrix

    bank = __import__("resilience_twin.scenarios", fromlist=["ScenarioBank"]).ScenarioBank.build(
        twin.macro_cal, twin.severity_dist, S=S, T=horizon_months, seed=seed
    )
    menu = build_insurance_menu(make_policy_vector(cash_buffer_months=4.0))
    data = extract_recourse_data(twin, archetype_id, menu, bank, horizon_months=horizon_months)

    cvar_b = TwoStageMILPBuilder(data, mode="cvar", cvar_weight=1.0)
    exp_b = TwoStageMILPBuilder(data, mode="expected")
    chance_b = TwoStageMILPBuilder(data, mode="chance", cvar_weight=0.6, chance_eps=chance_eps)

    rp_exp = exp_b.solve()
    ev_mean_data = RecourseData(
        S=1, T=data.T, menu_count=data.menu_count,
        cash_income=data.cash_income.mean(axis=1, keepdims=True),
        essential_subs=data.essential_subs.mean(axis=1, keepdims=True),
        other_outflow=data.other_outflow.mean(axis=1, keepdims=True),
        port_return=data.port_return.mean(axis=0, keepdims=True),
        credit_apr=data.credit_apr, credit_limit_mult=data.credit_limit_mult,
        initial_credit_debt=data.initial_credit_debt, initial_liquid_wealth=data.initial_liquid_wealth,
        credit_limit=data.credit_limit,
        credit_limit_scen=data.credit_limit_scen.mean(axis=0, keepdims=True) if data.credit_limit_scen.ndim > 1 else data.credit_limit_scen.mean().reshape(1),
    )
    ev_det = TwoStageMILPBuilder(ev_mean_data, mode="expected").solve()
    eev_sol = exp_b.solve(fixed_menu=ev_det.chosen_menu, fixed_cash_init=ev_det.cash_init, fixed_invest_init=ev_det.invest_init)

    # Exact expected-value stochastic programming decomposition: EEV >= RP >= WS.
    ws_obj_exp = 0.0
    ws_menu_counts = np.zeros(len(menu), dtype=float)
    for s in range(S):
        one = exp_b.solve(scenario_indices=np.array([s]))
        ws_obj_exp += one.objective / S
        ws_menu_counts[one.chosen_menu] += 1.0 / S

    vss_exp = eev_sol.objective - rp_exp.objective
    evpi_exp = rp_exp.objective - ws_obj_exp
    # CVaR policy solved separately as risk-averse extension.
    rp = cvar_b.solve()

    # Component partial information values: cluster scenarios by interest-rate path, income shock path or medical shock path.
    # Build clusters (K=4 groups) and solve sub-problems nonanticipative within each group -> objective >= WS and <= RP.
    def cluster_objective(feature_mat: np.ndarray, K_clusters: int = 4) -> tuple[float, list[int]]:
        km = KMeans(n_clusters=K_clusters, n_init=10, random_state=seed).fit(feature_mat)
        labels = km.labels_
        weighted_obj = 0.0
        for g in range(K_clusters):
            sub_idx = np.where(labels == g)[0]
            sub_obj = exp_b.solve(scenario_indices=sub_idx).objective
            weighted_obj += (len(sub_idx) / S) * sub_obj
        return float(weighted_obj), labels.tolist()

    # Construct interpretable scenario-level component feature matrices from twin recourse streams and bank macro.
    # Medical cost proxy per scenario: cross-menu average of medical obligation component (use other_outflow dispersion + medical OOP proxy).
    # Use first menu's deterministic stream variance plus scenario variation in non-mortgage outflow for medical severity proxy.
    rate_features = np.cumsum(bank.macro_eps[:S, :horizon_months, 2].astype(float), axis=1)  # policy-rate path shocks
    income_features = np.cumsum(bank.macro_eps[:S, :horizon_months, 1].astype(float) - bank.tail_shock[:S, :horizon_months].astype(float), axis=1)
    med_features = np.log1p(np.sum(data.other_outflow[0], axis=1) / max(np.mean(data.other_outflow[0]), 1.0))[:, None] * np.ones((1, 4))
    # Add severity variation across scenarios from bank health severity quantiles sum for medical shock features.
    sev_q = bank.health_u[:S, :horizon_months, :, 5].astype(float)
    med_features = np.column_stack([np.quantile(sev_q, q, axis=(1, 2)) for q in (0.5, 0.9, 0.98)])

    part_rate_obj, labels_rate = cluster_objective(rate_features)
    part_income_obj, labels_income = cluster_objective(income_features)
    part_med_obj, labels_med = cluster_objective(med_features)

    # Out-of-sample evaluation of MILP-chosen menu policy on full nonlinear twin (compared to planner and naive).
    oos_S = max(600, S * 20)
    oos_bank = __import__("resilience_twin.scenarios", fromlist=["ScenarioBank"]).ScenarioBank.build(
        twin.macro_cal, twin.severity_dist, S=oos_S, T=twin.cfg.months, seed=seed + 999
    )
    from .policies import planner_heuristic_matrix, naive_status_quo_matrix

    chance_sol = chance_b.solve()

    def oos_eval_menu(menu_idx: int, cash_init: float | None = None, invest_init: float | None = None) -> dict[str, float]:
        pol = np.repeat(menu[menu_idx][None, :], oos_S, axis=0)
        init_st = twin.make_initial_state(oos_S, archetype_ids=np.full(oos_S, archetype_id), initial_policy=pol)
        if cash_init is not None and invest_init is not None:
            init_st.cash[:] = float(cash_init)
            init_st.V_eq[:] = float(invest_init) * 0.45
            init_st.V_bond[:] = float(invest_init) * 0.55
            # Total liquid stock unchanged; NW stocks unchanged so accrual audit remains exact.
            init_st.min_real_nw = (init_st.cash + init_st.V_eq + init_st.V_bond + init_st.house_value - init_st.mortgage_principal - init_st.consumer_debt).copy()
        res = twin.rollout(
            pol, oos_bank, scen_idx=np.arange(oos_S), initial_state=init_st,
            apply_candidate_initial_contracts=True,
        )
        return {
            "welfare_monthly_eq_mean": float(res["welfare_monthly_eq"].mean()),
            "distress_prob": float(res["distress"].mean()),
            "hardship_loss_pv_mean": float(res["hardship_loss_pv"].mean()),
            "cvar95_hardship_loss_pv": float(__import__("resilience_twin.metrics", fromlist=["cvar_upper"]).cvar_upper(res["hardship_loss_pv"], 0.95)),
            "terminal_real_nw_median": float(np.median(res["terminal_net_worth_real"])),
            "foreclosure_rate": float(res["foreclosure_rate"].mean()),
            "audit_max": float(res["audit_max_abs_err"].max()),
        }

    def oos_eval_pol_matrix(pol_matrix: np.ndarray) -> dict[str, float]:
        res = twin.rollout(pol_matrix, oos_bank, scen_idx=np.arange(oos_S), archetype_ids=np.full(oos_S, archetype_id))
        return {
            "welfare_monthly_eq_mean": float(res["welfare_monthly_eq"].mean()),
            "distress_prob": float(res["distress"].mean()),
            "hardship_loss_pv_mean": float(res["hardship_loss_pv"].mean()),
            "cvar95_hardship_loss_pv": float(__import__("resilience_twin.metrics", fromlist=["cvar_upper"]).cvar_upper(res["hardship_loss_pv"], 0.95)),
            "terminal_real_nw_median": float(np.median(res["terminal_net_worth_real"])),
            "foreclosure_rate": float(res["foreclosure_rate"].mean()),
            "audit_max": float(res["audit_max_abs_err"].max()),
        }

    arch_vec = np.full(oos_S, archetype_id)
    oos_rp_exp = oos_eval_menu(rp_exp.chosen_menu, rp_exp.cash_init, rp_exp.invest_init)
    oos_cvar = oos_eval_menu(rp.chosen_menu, rp.cash_init, rp.invest_init)
    oos_chance = oos_eval_menu(chance_sol.chosen_menu, chance_sol.cash_init, chance_sol.invest_init)
    oos_ev_det = oos_eval_menu(ev_det.chosen_menu, ev_det.cash_init, ev_det.invest_init)
    oos_planner = oos_eval_pol_matrix(planner_heuristic_matrix(oos_S, arch_vec))
    oos_naive = oos_eval_pol_matrix(naive_status_quo_matrix(oos_S, arch_vec))

    def sol_summary(sol: MILPSolution) -> dict[str, Any]:
        return {
            "objective": sol.objective, "dual_bound": sol.dual_bound, "mip_gap": sol.mip_gap,
            "chosen_menu": sol.chosen_menu, "cash_init": sol.cash_init, "invest_init": sol.invest_init,
            "max_constraint_violation": sol.max_constraint_violation,
            "expected_shortfall_total": sol.expected_shortfall_total,
            "distress_probability_model": sol.distress_probability_model,
            "status_message": sol.status_message,
        }

    eev_minus_ws = eev_sol.objective - ws_obj_exp
    decomposition_residual = (vss_exp + evpi_exp) - eev_minus_ws
    return {
        "archetype_id": archetype_id, "S_scenarios": S, "menu_size": len(menu),
        "rp_cvar": sol_summary(rp), "rp_expected": sol_summary(rp_exp), "chance_constrained": sol_summary(chance_sol),
        "ev_deterministic_mean_solution": sol_summary(ev_det), "eev_expected": sol_summary(eev_sol),
        "vss_expected": float(vss_exp), "evpi_expected": float(evpi_exp),
        "ws_expected_objective": float(ws_obj_exp), "eev_minus_ws": float(eev_minus_ws),
        "vss_evpi_identity_residual": float(decomposition_residual),
        "ev_deterministic_menu": int(ev_det.chosen_menu),
        "partial_information": {
            "interest_rate_partial_evpi": float(rp_exp.objective - part_rate_obj),
            "income_shock_partial_evpi": float(rp_exp.objective - part_income_obj),
            "medical_severity_partial_evpi": float(rp_exp.objective - part_med_obj),
            "part_rate_obj": part_rate_obj, "part_income_obj": part_income_obj, "part_med_obj": part_med_obj,
            "labels_rate": labels_rate, "labels_income": labels_income, "labels_med": labels_med,
        },
        "oos_nonlinear_twin": {
            "rp_expected_policy": oos_rp_exp, "rp_cvar_policy": oos_cvar, "chance_policy": oos_chance,
            "ev_deterministic_policy": oos_ev_det,
            "planner_rule": oos_planner, "naive_rule": oos_naive,
        },
        "menu_policy_decoded": [np.round(menu[rp.chosen_menu], 4).tolist()],
    }
