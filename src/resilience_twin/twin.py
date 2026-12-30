"""Vectorized household health-labor-insurance-balance-sheet digital twin.

All time steps are monthly. Every household row in a batch may have a different
archetype, different private policy parameters, and different public-policy exposure.
Two independent accounting identities are audited on every path and every month:
1. Cash ledger identity: ending cash = beginning cash + all cash inflows - all cash outflows.
2. Accrual net-worth identity: balance-sheet net worth equals opening net worth plus
   cumulative accrued economic income minus accrued economic expenses plus capital gains.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import os
import numpy as np
import pandas as pd

from .calibration import MacroCalibration, MortalityCalibration
from .config import (
    ARCHETYPES,
    CHILD_SLOTS,
    COMMERCIAL_MEDICAL_PLANS,
    ELDER_SLOTS,
    M_MAX,
    PUBLIC_HEALTH_TIERS,
    W_SLOTS,
    HealthCalibrationDefaults,
    SimulationConfig,
)
from .data import latest_value
from .distributions import SplicedLognormalGPD, gompertz_makeham_annual_hazard
from .policies import POLICY_INDEX, PublicPolicyEnv, decode_policy_matrix
from .scenarios import ScenarioBank

# Health utility weights (EQ-5D style QALY weights for healthy / chronic / disabled / dead).
QALY_WEIGHTS = np.array([1.0, 0.86, 0.66, 0.0], dtype=float)

# Fixed sex convention by member slot (primary male, partner female, children/elder mix).
MEMBER_MALE = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=bool)


@dataclass
class TwinState:
    """All fields are numpy arrays whose first dimension equals the number of paths."""

    archetype_id: np.ndarray
    member_active: np.ndarray
    base_age: np.ndarray
    base_monthly_wage: np.ndarray
    social_rate: np.ndarray
    gig_flag: np.ndarray
    retirement_age: np.ndarray
    elder_cost_share: np.ndarray
    care_share: np.ndarray
    public_tier_base: np.ndarray
    formal_public_medical: np.ndarray
    rent_real_base: np.ndarray
    per_equiv_consumption: np.ndarray
    mortgage_var_share: np.ndarray
    mortgage_rate_fixed_contract: np.ndarray

    # Balance sheet stocks
    cash: np.ndarray
    V_eq: np.ndarray
    V_bond: np.ndarray
    house_value: np.ndarray
    pending_claims: np.ndarray
    nw_accrued: np.ndarray
    min_real_nw: np.ndarray
    mortgage_principal: np.ndarray
    mortgage_arrears: np.ndarray
    consumer_debt: np.ndarray
    bill_arrears: np.ndarray
    rent_arrears: np.ndarray

    # Mortgage & housing contract dynamics
    mortgage_rate_current: np.ndarray
    mortgage_months_left: np.ndarray
    mortgage_seasoning: np.ndarray
    mortgage_delinq_streak: np.ndarray
    housing_stress_streak: np.ndarray
    rent_delinq_streak: np.ndarray
    forbearance_used_spell: np.ndarray

    # Health state
    health: np.ndarray
    frailty: np.ndarray
    sick_months: np.ndarray
    unpaid_treatment_ratio: np.ndarray
    prev_prevention_intensity: np.ndarray
    prev_training_intensity: np.ndarray

    # Public and commercial medical deductible/cap accumulators (reset every January)
    pub_ded_used: np.ndarray
    pub_cap_used: np.ndarray
    comm_ded_used: np.ndarray
    comm_cap_used: np.ndarray

    # Commercial insurance contract state (annual renewal, monthly tenure tracking)
    active_med_plan: np.ndarray
    med_plan_tenure: np.ndarray
    med_underwriting_factor: np.ndarray
    ci_sum: np.ndarray
    ci_tenure: np.ndarray
    ci_claimed: np.ndarray
    ci_candidate_sum: np.ndarray
    ci_candidate_counter: np.ndarray
    life_sum: np.ndarray
    life_tenure: np.ndarray
    di_benefit_monthly: np.ndarray
    di_ratio_active: np.ndarray
    disability_months: np.ndarray
    lapse_pending: np.ndarray

    # Employment, human capital and social insurance
    employed: np.ndarray
    ue_months: np.ndarray
    ui_months_used: np.ndarray
    ui_receiving: np.ndarray
    reemp_streak: np.ndarray
    ref_wage: np.ndarray
    wage_real_level: np.ndarray
    wage_ar: np.ndarray
    skill: np.ndarray
    career_real_wage_sum: np.ndarray
    contrib_months: np.ndarray
    pension_started: np.ndarray
    pension_base: np.ndarray

    # Individual cumulative withholding tax YTD
    cum_gross_ytd: np.ndarray
    cum_ded_ytd: np.ndarray
    cum_tax_paid_ytd: np.ndarray

    # Macro & price indices
    macro_y: np.ndarray
    policy_rate_prev: np.ndarray
    cpi_index: np.ndarray
    med_price_index: np.ndarray
    care_price_index: np.ndarray
    discount_time_years: np.ndarray

    # Flow accumulators (PV unless named sum_/count)
    welfare_pv: np.ndarray
    pv_consumption_total: np.ndarray
    pv_equiv_scale: np.ndarray
    pv_qaly_cost: np.ndarray
    hardship_loss_pv: np.ndarray
    pv_premiums: np.ndarray
    pv_medical_oop_econ: np.ndarray
    pv_comm_approved: np.ndarray
    pv_claims_received: np.ndarray
    pv_policy_fiscal_cost: np.ndarray
    pv_total_public_spending: np.ndarray
    pv_training: np.ndarray
    pv_prevention: np.ndarray
    pv_net_labor_income: np.ndarray
    pv_aftertax_income: np.ndarray
    sum_emergency_grant: np.ndarray
    claim_delay_weighted_sum: np.ndarray
    claim_approved_weight: np.ndarray

    # Undiscounted sums for OOP share calibration and exposure ratios
    sum_medical_oop_econ: np.ndarray
    sum_gross_medical: np.ndarray
    sum_premiums_paid: np.ndarray
    months_observed: np.ndarray
    person_months_alive: np.ndarray
    qaly_person_months: np.ndarray
    unemployed_worker_months: np.ndarray
    informal_care_hours_sum: np.ndarray
    acute_event_count: np.ndarray
    chronic_onset_count: np.ndarray
    member_death_count: np.ndarray

    # Event counts / streaks / flags
    consec_sub_shortfall: np.ndarray
    max_consec_sub_shortfall: np.ndarray
    months_sub_shortfall: np.ndarray
    distress_ever: np.ndarray
    distress_months_count: np.ndarray
    foreclosures: np.ndarray
    evictions: np.ndarray
    downsizings: np.ndarray
    lapses: np.ndarray
    premium_shortfall_months: np.ndarray

    # WHO catastrophic health expenditure annual trackers
    year_oop: np.ndarray
    year_cons: np.ndarray
    che_years_hit: np.ndarray
    che_years_observed: np.ndarray

    # Audit residuals (running maximum absolute residual per path)
    audit_cash_err: np.ndarray
    audit_nw_err: np.ndarray
    audit_nonnegative_err: np.ndarray

    @property
    def n(self) -> int:
        return int(self.cash.shape[0])

    def clone(self) -> "TwinState":
        declared = {k: v.copy() for k, v in self.__dict__.items() if k in TwinState.__dataclass_fields__ and isinstance(v, np.ndarray)}
        out = TwinState(**declared)
        for k, v in self.__dict__.items():
            if k not in TwinState.__dataclass_fields__ and isinstance(v, np.ndarray):
                setattr(out, k, v.copy())
        return out

    def take(self, indices: np.ndarray) -> "TwinState":
        idx = np.asarray(indices, dtype=int)
        declared = {k: v[idx].copy() for k, v in self.__dict__.items() if k in TwinState.__dataclass_fields__ and isinstance(v, np.ndarray)}
        out = TwinState(**declared)
        for k, v in self.__dict__.items():
            if k not in TwinState.__dataclass_fields__ and isinstance(v, np.ndarray):
                setattr(out, k, v[idx].copy())
        return out

    def reset_horizon_accumulators(self) -> "TwinState":
        """Fork for forward-horizon MPC planning: keep stocks/streaks, reset flow metrics & PV clock."""
        flow_fields = (
            "welfare_pv", "pv_consumption_total", "pv_equiv_scale", "pv_qaly_cost", "hardship_loss_pv",
            "pv_premiums", "pv_medical_oop_econ", "pv_comm_approved", "pv_claims_received",
            "pv_policy_fiscal_cost", "pv_total_public_spending", "pv_training", "pv_prevention",
            "pv_net_labor_income", "pv_aftertax_income", "claim_delay_weighted_sum", "claim_approved_weight",
            "sum_medical_oop_econ", "sum_gross_medical", "sum_premiums_paid", "sum_emergency_grant", "months_observed",
            "person_months_alive", "qaly_person_months", "unemployed_worker_months", "informal_care_hours_sum",
            "acute_event_count", "chronic_onset_count", "member_death_count",
            "max_consec_sub_shortfall", "months_sub_shortfall", "distress_ever", "distress_months_count",
            "foreclosures", "evictions", "downsizings", "lapses", "premium_shortfall_months",
            "che_years_hit", "che_years_observed", "discount_time_years",
        )
        out = self.clone()
        for f in flow_fields:
            getattr(out, f)[:] = 0.0
        out.max_consec_sub_shortfall[:] = out.consec_sub_shortfall
        return out


class HouseholdTwin:
    def __init__(
        self,
        macro_cal: MacroCalibration,
        mortality_cal: MortalityCalibration,
        wb_table: pd.DataFrame | None = None,
        sim_config: SimulationConfig | None = None,
        public_coinsurance_mult: float = 1.0,
        severity_dist: SplicedLognormalGPD | None = None,
    ) -> None:
        self.macro_cal = macro_cal
        self.mortality = mortality_cal
        self.cfg = sim_config or SimulationConfig()
        self.public_coinsurance_mult = float(public_coinsurance_mult)
        self.health_defaults = HealthCalibrationDefaults()

        # Real-data anchors (World Bank).
        if wb_table is not None:
            pm25 = latest_value(wb_table, "EN.ATM.PM25.MC.M3", 32.0)
            oop_target = latest_value(wb_table, "SH.XPD.OOPC.CH.ZS", 32.17) / 100.0
            che_usd = latest_value(wb_table, "SH.XPD.CHEX.PC.CD", 763.0)
            fx = latest_value(wb_table, "PA.NUS.FCRF", 7.15)
            gdp_pc_usd = latest_value(wb_table, "NY.GDP.PCAP.CD", 13_300.0)
        else:
            pm25, oop_target, che_usd, fx, gdp_pc_usd = 32.0, 0.3217, 763.0, 7.15, 13_300.0
        self.wb_anchors = {
            "pm25_ug_m3": float(pm25),
            "oop_share_target": float(oop_target),
            "che_per_capita_usd": float(che_usd),
            "che_per_capita_cny_year": float(che_usd * fx),
            "fx_cny_per_usd": float(fx),
            "gdp_per_capita_cny_year": float(gdp_pc_usd * fx),
        }
        # PM2.5 exposure hazard multiplier relative to clean-air reference 25 ug/m3 (small elasticity).
        self.pm25_hazard_mult = float((max(pm25, 5.0) / 25.0) ** 0.12)
        self.qaly_value_cny = float(self.wb_anchors["gdp_per_capita_cny_year"] * self.cfg.jurisdiction.qaly_value_gdp_pc_mult)

        # Spliced lognormal-GPD acute inpatient bill distribution; calibrated to target unconditional mean at age 40.
        xi_med = float(np.clip(macro_cal.tail_gpd.xi, 0.16, 0.32))
        self.severity_dist = severity_dist or SplicedLognormalGPD.from_mean_cv_and_tail(
            mean=18_000.0, cv=1.45, tail_quantile=0.86, xi=xi_med
        )
        self.severity_mean_scale = float(18_000.0 / max(self.severity_dist.empirical_mean(250_000, seed=909), 1.0))

        # Mortality hazard parameters by member slot (male/female GM laws).
        mA, mB, mC = mortality_cal.male_A, mortality_cal.male_B, mortality_cal.male_C
        fA, fB, fC = mortality_cal.female_A, mortality_cal.female_B, mortality_cal.female_C
        self.slot_A = np.where(MEMBER_MALE, mA, fA)[None, :]  # (1,9) broadcast
        self.slot_B = np.where(MEMBER_MALE, mB, fB)[None, :]
        self.slot_C = np.where(MEMBER_MALE, mC, fC)[None, :]

        # Public and commercial plan tables.
        self.pub_ded_base = np.array([t.deductible_inpatient for t in PUBLIC_HEALTH_TIERS], dtype=float)
        self.pub_cin_base = np.array([t.coinsurance_inpatient for t in PUBLIC_HEALTH_TIERS], dtype=float)
        self.pub_cout_base = np.array([t.coinsurance_outpatient for t in PUBLIC_HEALTH_TIERS], dtype=float)
        self.pub_cap_base = np.array([t.cap_inpatient for t in PUBLIC_HEALTH_TIERS], dtype=float)
        self.pub_cov_in = np.array([t.covered_share_inpatient for t in PUBLIC_HEALTH_TIERS], dtype=float)
        self.pub_cov_out = np.array([t.covered_share_outpatient for t in PUBLIC_HEALTH_TIERS], dtype=float)
        self.pub_out_cap = np.array([t.outpatient_monthly_cap for t in PUBLIC_HEALTH_TIERS], dtype=float)
        self.pub_prem_monthly = np.array([t.premium_monthly for t in PUBLIC_HEALTH_TIERS], dtype=float)

        self.cplan_ded = np.array([p.deductible_annual for p in COMMERCIAL_MEDICAL_PLANS], dtype=float)
        self.cplan_coins = np.array([p.coinsurance for p in COMMERCIAL_MEDICAL_PLANS], dtype=float)
        self.cplan_cap = np.array([p.cap_annual for p in COMMERCIAL_MEDICAL_PLANS], dtype=float)
        self.cplan_share = np.array([p.residual_coverage_share for p in COMMERCIAL_MEDICAL_PLANS], dtype=float)
        self.cplan_prem35 = np.array([p.premium_age35_monthly for p in COMMERCIAL_MEDICAL_PLANS], dtype=float)
        self.cplan_wait = np.array([p.general_waiting_months for p in COMMERCIAL_MEDICAL_PLANS], dtype=int)

        # Archetype static lookup tables (index K_ARCHETYPE).
        K = len(ARCHETYPES)
        self.k_arch = K
        self.t_adult_active = np.array([a.adult_active for a in ARCHETYPES], dtype=int)
        self.t_base_age = np.array([a.initial_ages_array() for a in ARCHETYPES], dtype=float)
        self.t_member_active = np.array([a.member_active_tuple for a in ARCHETYPES], dtype=bool)
        self.t_base_wage = np.array([a.adult_base_wages for a in ARCHETYPES], dtype=float)
        self.t_gig = np.array([a.gig for a in ARCHETYPES], dtype=bool)
        self.t_formal_pm = np.array([a.formal_public_medical for a in ARCHETYPES], dtype=bool)
        self.t_ret_age = np.array([a.retirement_ages for a in ARCHETYPES], dtype=float)
        self.t_elder_share = np.zeros((K, M_MAX), dtype=float)
        self.t_public_tier = np.ones((K, M_MAX), dtype=int)
        for k, a in enumerate(ARCHETYPES):
            self.t_elder_share[k, 5:9] = np.array(a.elder_cost_shares)
            # Formal workers on employee medical insurance; dependents and informal workers on resident scheme.
            self.t_public_tier[k, 0] = 0 if a.formal_public_medical[0] else 1
            self.t_public_tier[k, 1] = (0 if a.formal_public_medical[1] else 1) if a.adult_active[1] else 1
        # Informal self-employed participation in social pension scheme: high-LTV gig contributes voluntarily at 18%,
        # single gig parent on resident medical cannot afford contributions (0%); formal employees 10.5%.
        self.t_social_rate = np.where(self.t_formal_pm, self.cfg.jurisdiction.employee_social_rate, 0.0)
        self.t_social_rate[3, 0] = 0.18  # high-LTV gig archetype voluntary social pension contribution
        self.t_cash = np.array([a.cash for a in ARCHETYPES], dtype=float)
        self.t_invest = np.array([a.invest for a in ARCHETYPES], dtype=float)
        self.t_house = np.array([a.house_value for a in ARCHETYPES], dtype=float)
        self.t_mort = np.array([a.mortgage_balance for a in ARCHETYPES], dtype=float)
        self.t_mrate = np.array([a.mortgage_rate_initial for a in ARCHETYPES], dtype=float)
        self.t_mmonths = np.array([a.mortgage_months_left for a in ARCHETYPES], dtype=float)
        self.t_varshare = np.array([a.variable_rate_share for a in ARCHETYPES], dtype=float)
        self.t_cdebt = np.array([a.consumer_debt for a in ARCHETYPES], dtype=float)
        self.t_rent = np.array([a.monthly_rent for a in ARCHETYPES], dtype=float)
        self.t_pereq = np.array([a.per_equiv_consumption for a in ARCHETYPES], dtype=float)
        self.t_frailty_shift = np.array([a.risk_frailty_shift for a in ARCHETYPES], dtype=float)

    # ----------------------- helper functions -----------------------

    def _tax(self, annual_taxable: np.ndarray) -> np.ndarray:
        j = self.cfg.jurisdiction
        x = np.maximum(annual_taxable, 0.0)
        out = np.zeros_like(x, dtype=float)
        for k, rate in enumerate(j.tax_rates):
            lo = j.tax_thresholds[k]
            hi = j.tax_thresholds[k + 1] if k + 1 < len(j.tax_thresholds) else np.inf
            out += rate * np.maximum(0.0, np.minimum(x, hi) - lo)
        return out

    @staticmethod
    def _annuity(balance: np.ndarray, annual_rate: np.ndarray, months_left: np.ndarray) -> np.ndarray:
        b = np.maximum(balance, 0.0)
        n = np.maximum(months_left, 1.0)
        r = np.maximum(annual_rate, 0.0) / 12.0
        denom = np.where(r > 1e-10, 1.0 - np.power(1.0 + r, -n), np.nan)
        p = np.where(r > 1e-10, b * r / np.maximum(denom, 1e-12), b / n)
        # Elementwise final-installment settlement (never a batch-wide boolean).
        return np.where(months_left <= 1.0, b, np.minimum(b, np.maximum(p, 0.0)))

    @staticmethod
    def _equiv_scale(health: np.ndarray, member_active: np.ndarray) -> np.ndarray:
        alive = (health < 3) & member_active
        adults = alive[:, :2].sum(axis=1).astype(float)
        children = alive[:, 2:5].sum(axis=1).astype(float)
        elders = alive[:, 5:9].sum(axis=1).astype(float)
        scale = np.where(adults >= 1, 1.0 + 0.5 * (adults - 1.0), 0.5) + 0.3 * children + 0.5 * elders
        any_alive = alive.any(axis=1)
        return np.where(any_alive, np.maximum(scale, 0.5), 1.0)

    def make_initial_state(
        self,
        n: int,
        archetype_ids: np.ndarray | None = None,
        initial_policy: np.ndarray | None = None,
        seed: int | None = None,
        env: PublicPolicyEnv | None = None,
    ) -> TwinState:
        rng = np.random.default_rng(self.cfg.seed + 101 if seed is None else seed)
        if archetype_ids is None:
            ids = np.arange(n, dtype=int) % self.k_arch
            rng.shuffle(ids)
        else:
            ids = np.asarray(archetype_ids, dtype=int).ravel()
            if len(ids) != n:
                raise ValueError("archetype_ids length must equal n")

        def g(tab: np.ndarray) -> np.ndarray:
            return tab[ids].copy()

        member_active = g(self.t_member_active)
        base_age = g(self.t_base_age)
        base_wage = g(self.t_base_wage)
        social_rate = g(self.t_social_rate)
        gig_flag = g(self.t_gig)
        ret_age = g(self.t_ret_age)
        elder_share = g(self.t_elder_share)
        public_tier_base = g(self.t_public_tier)
        formal_pm = g(self.t_formal_pm)

        care_share = np.where(np.arange(M_MAX)[None, :] >= 5, elder_share, np.where(np.arange(M_MAX)[None, :] < 2, 1.0, 1.0))
        care_share = care_share * member_active

        # Frailty & initial state random draws use four INDEPENDENT sub-generators so that each
        # array's C-order draw sequence never shifts another field's stream. This guarantees exact
        # prefix consistency: row i's initial state depends only on (seed, archetype_ids[:i+1]) and
        # never on batch size n -- a prerequisite for exact common-random-number CRN batching.
        base_seed_init = int(self.cfg.seed + 101 if seed is None else seed)
        ss_fr = np.random.SeedSequence(base_seed_init).spawn(4)
        z_common = np.random.default_rng(ss_fr[0]).standard_normal((n, 1))
        z_ind = np.random.default_rng(ss_fr[1]).standard_normal((n, M_MAX))
        frailty = g(self.t_frailty_shift)[:, None] + 0.55 * z_common + 0.8 * z_ind

        # Initial health prevalence consistent with age (chronic and ADL disability).
        u_init = np.random.default_rng(ss_fr[2]).random((n, M_MAX))
        dis_prob = np.clip(0.003 * np.maximum(age_clip := np.maximum(base_age - 60.0, 0.0), 0.0) ** 1.25, 0.0, 0.32)
        dis_prob = np.where(base_age < 60, np.minimum(dis_prob, 0.025), dis_prob)
        chr_prob = np.clip(0.035 + 0.0075 * np.maximum(base_age - 30.0, 0.0), 0.035, 0.62) * (1.0 - dis_prob)
        health = np.zeros((n, M_MAX), dtype=np.int64)
        health = np.where(u_init < dis_prob, 2, np.where(u_init < dis_prob + chr_prob, 1, 0))
        health = np.where(member_active, health, 0).astype(np.int64)

        # Initial employment and wage states.
        u_job = np.random.default_rng(ss_fr[3]).random((n, W_SLOTS))
        emp_prob = np.where(gig_flag, 0.92, 0.955)
        employed = member_active[:, :2] & (base_age[:, :2] < ret_age) & (health[:, :2] < 2) & (u_job < emp_prob)
        wage_real = base_wage.copy()
        ref_wage = base_wage * 0.98
        ue_months = np.where(member_active[:, :2] & (base_age[:, :2] < ret_age) & ~employed, 3.0, 0.0)

        cpi0 = np.ones(n, dtype=float)
        active_adults = (member_active[:, :2] & (health[:, :2] < 3)).sum(axis=1)
        social_months0 = np.where((base_age[:, :2] < ret_age) & member_active[:, :2], 60.0 + 5.0 * (np.minimum(base_age[:, :2], 55.0) - 30.0), 0.0)
        social_months0 = np.maximum(social_months0, np.where(social_rate > 0, 24.0, 0.0))
        contrib_months = np.where(social_rate > 0, social_months0, 0.0)
        pension_started = (base_age[:, :2] >= ret_age) & member_active[:, :2]
        avg_career_real_init = base_wage * 0.92
        pension_base = np.where(
            pension_started,
            self.cfg.jurisdiction.pension_replacement_rate * avg_career_real_init * (0.65 + 0.35 * np.minimum(contrib_months / 300.0, 1.0)),
            0.0,
        )
        career_real_sum = avg_career_real_init * np.maximum(contrib_months, 1.0)

        # Housing & balance sheet.
        cash = g(self.t_cash)
        total_inv = g(self.t_invest)
        age0_primary = base_age[:, 0]
        init_eq_share = np.clip(0.55 - 0.004 * (age0_primary - 30.0), 0.2, 0.6)
        V_eq = total_inv * init_eq_share
        V_bond = total_inv * (1.0 - init_eq_share)
        H = g(self.t_house)
        M = g(self.t_mort)
        MA = np.zeros(n)
        rent_real = g(self.t_rent)
        cdebt = g(self.t_cdebt)
        r0 = np.zeros(n)
        nw0 = cash + V_eq + V_bond + H + r0 - (M + MA) - cdebt

        pol = initial_policy if initial_policy is not None else np.tile(
            np.array([2.0, 1.0, 5.0, 0.4, 6.0, 0.45, 0.15, 0.03, 0.6, 0.6, 0.01, 0.55, 0.35, 0.08]), (n, 1)
        )
        if len(pol) != n:
            pol = np.tile(pol[:1], (n, 1))
        prev_prev_int = pol[:, POLICY_INDEX["preventive_spend_share"]].astype(float).copy()
        prev_train_int = pol[:, POLICY_INDEX["training_budget_share"]].astype(float).copy()

        zeros_n = lambda: np.zeros(n, dtype=float)
        zeros_nm = lambda: np.zeros((n, M_MAX), dtype=float)
        zeros_nw = lambda: np.zeros((n, W_SLOTS), dtype=float)

        st = TwinState(
            archetype_id=ids, member_active=member_active, base_age=base_age,
            base_monthly_wage=base_wage, social_rate=social_rate, gig_flag=gig_flag,
            retirement_age=ret_age, elder_cost_share=elder_share, care_share=care_share,
            public_tier_base=public_tier_base, formal_public_medical=formal_pm,
            rent_real_base=rent_real, per_equiv_consumption=g(self.t_pereq),
            mortgage_var_share=g(self.t_varshare), mortgage_rate_fixed_contract=g(self.t_mrate),
            cash=cash, V_eq=V_eq, V_bond=V_bond, house_value=H, pending_claims=r0,
            nw_accrued=nw0.copy(), min_real_nw=nw0.copy(), mortgage_principal=M, mortgage_arrears=MA,
            consumer_debt=cdebt, bill_arrears=zeros_n(), rent_arrears=zeros_n(),
            mortgage_rate_current=g(self.t_mrate), mortgage_months_left=g(self.t_mmonths),
            mortgage_seasoning=np.where(M > 0, 18.0, 0.0), mortgage_delinq_streak=zeros_n(),
            housing_stress_streak=zeros_n(), rent_delinq_streak=zeros_n(), forbearance_used_spell=zeros_n(),
            health=health, frailty=frailty, sick_months=np.zeros((n, M_MAX), dtype=np.int64),
            unpaid_treatment_ratio=zeros_nm(), prev_prevention_intensity=prev_prev_int,
            prev_training_intensity=prev_train_int,
            pub_ded_used=zeros_nm(), pub_cap_used=zeros_nm(), comm_ded_used=zeros_nm(), comm_cap_used=zeros_nm(),
            active_med_plan=np.clip(np.round(pol[:, POLICY_INDEX["medical_plan"]]), 0, 3).astype(int).copy() if len(pol) == n else np.full(n, 2, dtype=int),
            med_plan_tenure=np.full(n, 12.0), med_underwriting_factor=np.ones(n),
            ci_sum=zeros_nw(), ci_tenure=np.full((n, W_SLOTS), 12.0), ci_claimed=np.zeros((n, W_SLOTS), dtype=bool),
            ci_candidate_sum=zeros_nw(), ci_candidate_counter=np.zeros((n, W_SLOTS), dtype=np.int64),
            life_sum=zeros_nw(), life_tenure=np.full((n, W_SLOTS), 12.0),
            di_benefit_monthly=zeros_nw(), di_ratio_active=zeros_nw(), disability_months=zeros_nw(),
            lapse_pending=np.zeros(n, dtype=bool),
            employed=employed, ue_months=ue_months, ui_months_used=np.where(employed, 0.0, 3.0),
            ui_receiving=np.zeros((n, W_SLOTS), dtype=bool), reemp_streak=np.where(employed, 12.0, 0.0),
            ref_wage=ref_wage, wage_real_level=wage_real, wage_ar=np.zeros((n, W_SLOTS)), skill=zeros_nw(),
            career_real_wage_sum=career_real_sum, contrib_months=contrib_months,
            pension_started=pension_started, pension_base=pension_base,
            cum_gross_ytd=zeros_nw(), cum_ded_ytd=zeros_nw(), cum_tax_paid_ytd=zeros_nw(),
            macro_y=np.tile(self.macro_cal.initial_macro_y, (n, 1)), policy_rate_prev=np.full(n, self.macro_cal.initial_macro_y[2]),
            cpi_index=cpi0, med_price_index=np.ones(n), care_price_index=np.ones(n), discount_time_years=zeros_n(),
            welfare_pv=zeros_n(), pv_consumption_total=zeros_n(), pv_equiv_scale=zeros_n(), pv_qaly_cost=zeros_n(),
            hardship_loss_pv=zeros_n(), pv_premiums=zeros_n(), pv_medical_oop_econ=zeros_n(),
            pv_comm_approved=zeros_n(), pv_claims_received=zeros_n(), pv_policy_fiscal_cost=zeros_n(),
            pv_total_public_spending=zeros_n(), pv_training=zeros_n(), pv_prevention=zeros_n(),
            pv_net_labor_income=zeros_n(), pv_aftertax_income=zeros_n(), sum_emergency_grant=zeros_n(), claim_delay_weighted_sum=zeros_n(), claim_approved_weight=zeros_n(),
            sum_medical_oop_econ=zeros_n(), sum_gross_medical=zeros_n(), sum_premiums_paid=zeros_n(),
            months_observed=zeros_n(), person_months_alive=zeros_n(), qaly_person_months=zeros_n(),
            unemployed_worker_months=zeros_n(), informal_care_hours_sum=zeros_n(),
            acute_event_count=zeros_n(), chronic_onset_count=zeros_n(), member_death_count=zeros_n(),
            consec_sub_shortfall=zeros_n(), max_consec_sub_shortfall=zeros_n(), months_sub_shortfall=zeros_n(),
            distress_ever=np.zeros(n, dtype=bool), distress_months_count=zeros_n(),
            foreclosures=zeros_n(), evictions=zeros_n(), downsizings=zeros_n(), lapses=zeros_n(),
            premium_shortfall_months=zeros_n(), year_oop=zeros_n(), year_cons=zeros_n(),
            che_years_hit=zeros_n(), che_years_observed=zeros_n(),
            audit_cash_err=zeros_n(), audit_nw_err=zeros_n(), audit_nonnegative_err=zeros_n(),
        )
        if initial_policy is not None and len(initial_policy) == n:
            self._apply_initial_contracts(st, initial_policy)
        else:
            self._apply_initial_contracts(st, np.tile(np.array([2.0, 1.5, 5.0, 0.4, 6.0, 0.45, 0.12, 0.03, 0.6, 0.6, 0.01, 0.55, 0.35, 0.08]), (n, 1)))
        return st

    def _apply_initial_contracts(self, st: TwinState, params: np.ndarray) -> None:
        """Each strategy starts with seasoned in-force contracts matching its policy bundle (no artificial initial wait)."""
        ins = self.cfg.insurance
        j = self.cfg.jurisdiction
        n = st.n
        cpi = st.cpi_index
        age_w = st.base_age[:, :2]
        exists_w = st.member_active[:, :2] & (st.health[:, :2] < 3)
        st.active_med_plan[:] = np.clip(np.round(params[:, POLICY_INDEX["medical_plan"]]), 0, 3).astype(int)
        st.med_plan_tenure[:] = 12.0
        st.med_underwriting_factor[:] = 1.0
        ci_mult = params[:, POLICY_INDEX["ci_multiple"]]
        req_ci = ci_mult[:, None] * st.base_monthly_wage * 12.0 * cpi[:, None]
        st.ci_sum[:] = np.where(exists_w & (age_w < ins.ci_max_entry_age), req_ci, 0.0)
        st.ci_tenure[:] = np.where(st.ci_sum > 0, 12.0, 0.0)
        st.ci_claimed[:] = False
        st.ci_candidate_sum[:] = 0.0
        st.ci_candidate_counter[:] = 0
        life_mult = params[:, POLICY_INDEX["life_multiple"]]
        req_life = life_mult[:, None] * st.base_monthly_wage * 12.0 * cpi[:, None]
        st.life_sum[:] = np.where(exists_w & (age_w < ins.life_expiry_age), req_life, 0.0)
        st.life_tenure[:] = np.where(st.life_sum > 0, 12.0, 0.0)
        di_ratio = params[:, POLICY_INDEX["di_ratio"]]
        st.di_ratio_active[:] = np.where(exists_w & (age_w < st.retirement_age), di_ratio[:, None], 0.0)
        st.di_benefit_monthly[:] = st.di_ratio_active * st.base_monthly_wage * cpi[:, None]
        st.disability_months[:] = np.where(st.health[:, :2] == 2, 6.0, 0.0)
        st.lapse_pending[:] = False

    def _annual_renewal_and_lapse(self, st: TwinState, params: np.ndarray, t_abs: int, n: int) -> None:
        """Apply nonpayment lapse, then annual contract renewals with health underwriting and waiting resets."""
        ins = self.cfg.insurance
        # 1. Lapse from unpaid premiums in previous month.
        lapse = st.lapse_pending.copy()
        if np.any(lapse):
            st.lapses += lapse.astype(float)
            st.active_med_plan[lapse] = 0
            st.ci_sum[lapse] = 0.0
            st.life_sum[lapse] = 0.0
            st.di_benefit_monthly[lapse] = 0.0
            st.di_ratio_active[lapse] = 0.0
            st.lapse_pending[:] = False

        if t_abs % 12 != 0:
            return

        age_w = st.base_age[:, :2] + t_abs / 12.0
        exists_w = st.member_active[:, :2] & (st.health[:, :2] < 3)
        health_w = st.health[:, :2]
        any_chronic_hh = np.any((st.health == 1) & st.member_active, axis=1)

        # Commercial medical plan: changing plan restarts 30-day general waiting and health-load underwriting on switch.
        req_plan = np.clip(np.round(params[:, POLICY_INDEX["medical_plan"]]), 0, 3).astype(int)
        switched = req_plan != st.active_med_plan
        st.med_underwriting_factor = np.where(
            switched,
            1.0 + np.where(any_chronic_hh, ins.underwriting_switch_load, 0.0),
            st.med_underwriting_factor,
        )
        st.med_underwriting_factor = np.where(switched | lapse, 1.0 + np.where(switched & any_chronic_hh, ins.underwriting_switch_load, 0.0), st.med_underwriting_factor)
        st.med_plan_tenure = np.where(switched, 0.0, st.med_plan_tenure)
        st.active_med_plan = req_plan

        # Critical illness sum per worker: new increases require non-chronic health and entry age < 58.
        ci_mult = params[:, POLICY_INDEX["ci_multiple"]]
        req_ci = ci_mult[:, None] * st.base_monthly_wage * 12.0 * st.cpi_index[:, None]
        can_increase_ci = (age_w < ins.ci_max_entry_age) & (health_w == 0) & exists_w
        allowed_ci = np.where(req_ci <= st.ci_sum, req_ci, np.where(can_increase_ci, req_ci, st.ci_sum))
        ci_increased = allowed_ci > st.ci_sum + 1e-6
        st.ci_tenure = np.where(ci_increased | ((st.ci_sum == 0) & (allowed_ci > 0)), 0.0, st.ci_tenure)
        st.ci_sum = np.where(exists_w & (age_w < ins.life_expiry_age), allowed_ci, 0.0)
        st.ci_tenure = np.where(st.ci_sum > 0, st.ci_tenure, 0.0)

        # Term life sum: expiry at age 65; increases underwritten on current health.
        life_mult = params[:, POLICY_INDEX["life_multiple"]]
        req_life = life_mult[:, None] * st.base_monthly_wage * 12.0 * st.cpi_index[:, None]
        can_inc_life = (age_w < ins.life_expiry_age) & (health_w == 0) & exists_w
        allowed_life = np.where(req_life <= st.life_sum, req_life, np.where(can_inc_life, req_life, st.life_sum))
        life_increased = (allowed_life > st.life_sum + 1e-6) | ((st.life_sum == 0) & (allowed_life > 0))
        st.life_tenure = np.where(life_increased, 0.0, st.life_tenure)
        st.life_sum = np.where(exists_w & (age_w < ins.life_expiry_age), allowed_life, 0.0)
        st.life_tenure = np.where(st.life_sum > 0, st.life_tenure, 0.0)

        # Disability income benefit ratio: increases blocked while already disabled (h==2).
        di_ratio = params[:, POLICY_INDEX["di_ratio"]]
        target_benefit = di_ratio[:, None] * st.base_monthly_wage * st.cpi_index[:, None]
        allowed_di_ben = np.where(target_benefit <= st.di_benefit_monthly, target_benefit,
                                  np.where((health_w < 2) & exists_w, target_benefit, st.di_benefit_monthly))
        st.di_benefit_monthly = np.where(exists_w & (age_w < st.retirement_age), allowed_di_ben, 0.0)
        st.di_ratio_active = np.where(st.base_monthly_wage * st.cpi_index[:, None] > 0,
                                      st.di_benefit_monthly / np.maximum(st.base_monthly_wage * st.cpi_index[:, None], 1.0), 0.0)

    # ----------------------- monthly transition -----------------------

    def step_month(
        self,
        st: TwinState,
        params: np.ndarray,
        bank: ScenarioBank,
        scen_idx: np.ndarray,
        t_bank: int,
        t_abs: int,
        env: PublicPolicyEnv | None = None,
        trajectory_sink: dict[str, list[np.ndarray]] | None = None,
        struct: np.ndarray | None = None,
    ) -> None:
        n = st.n
        cfg = self.cfg
        j = cfg.jurisdiction
        ins = cfg.insurance
        mc = self.macro_cal
        pidx = POLICY_INDEX
        sidx = np.asarray(scen_idx, dtype=int)

        if env is None:
            env = PublicPolicyEnv.constant(n)

        # Annual tax YTD and insurance deductible/cap resets on January.
        is_jan = (t_abs % 12) == 0
        if is_jan:
            st.cum_gross_ytd[:] = 0.0
            st.cum_ded_ytd[:] = 0.0
            st.cum_tax_paid_ytd[:] = 0.0
            st.pub_ded_used[:] = 0.0
            st.pub_cap_used[:] = 0.0
            st.comm_ded_used[:] = 0.0
            st.comm_cap_used[:] = 0.0

        # Opening balance sheet snapshot for independent audits.
        C0 = st.cash.copy()
        E0 = st.V_eq.copy()
        B0 = st.V_bond.copy()
        H0_book = st.house_value.copy()
        R0 = st.pending_claims.copy()
        M0 = st.mortgage_principal.copy()
        MA0 = st.mortgage_arrears.copy()
        D0 = st.consumer_debt.copy()
        BArr0 = st.bill_arrears.copy()
        RArr0 = st.rent_arrears.copy()
        nw0_bs = C0 + E0 + B0 + H0_book + R0 - (M0 + MA0) - D0 - BArr0 - RArr0

        # 1. Macro regime & annualized macro state vector evolution.
        s_reg = bank.regime[sidx, t_bank].astype(int)
        mu = mc.state_means_4d[s_reg]
        rho = mc.persistence_monthly
        chol = mc.state_chol_4d[s_reg]
        eps = bank.macro_eps[sidx, t_bank].astype(float)
        innov = np.einsum("nij,nj->ni", chol, eps) * np.sqrt(1.0 - rho**2)
        y_new = mu + rho * (st.macro_y - mu) + innov
        y_new[:, 0] = np.clip(y_new[:, 0], -0.03, 0.25)
        y_new[:, 1] = np.clip(y_new[:, 1], -0.12, 0.22)
        y_new[:, 2] = np.clip(y_new[:, 2], 0.008, 0.24)
        y_new[:, 3] = np.clip(y_new[:, 3], 0.012, 0.24)
        d_policy_rate = y_new[:, 2] - st.macro_y[:, 2]
        st.macro_y = y_new
        st.policy_rate_prev = y_new[:, 2]

        r_cpi_m = np.power(1.0 + np.clip(y_new[:, 0], -0.04, 0.45), 1.0 / 12.0) - 1.0
        st.cpi_index *= (1.0 + r_cpi_m)
        st.med_price_index *= (1.0 + r_cpi_m) * ((1.0 + j.health_excess_inflation) ** (1.0 / 12.0))
        st.care_price_index *= (1.0 + r_cpi_m) * ((1.015) ** (1.0 / 12.0))
        cpi = st.cpi_index

        # Asset returns.
        eq_t = bank.eq_t[sidx, t_bank].astype(float)
        house_t = bank.house_t[sidx, t_bank].astype(float)
        tail_sh = bank.tail_shock[sidx, t_bank].astype(float)
        tail_mag_annual = tail_sh  # decimal magnitude of annual growth shortfall
        crash_extra = np.where(tail_mag_annual > mc.tail_gpd.threshold * 1.2, 0.30 * tail_mag_annual, 0.0)
        r_eq = np.clip(mc.asset_mu_annual[s_reg] / 12.0 + mc.asset_vol_annual[s_reg] / np.sqrt(12.0) * eq_t - crash_extra, -0.45, 0.35)
        r_carry = np.clip((y_new[:, 2] + 0.003) / 12.0, 0.001, 0.02)
        r_bond = np.clip(r_carry - 3.2 * d_policy_rate, -0.06, 0.06)
        r_cash_annual = np.clip(y_new[:, 2] * 0.78, 0.002, 0.12)
        cash_interest = C0 * (r_cash_annual / 12.0)
        r_house = np.clip(r_cpi_m + 0.45 * (y_new[:, 1] - 0.05) / 12.0 - 2.2 * d_policy_rate + 0.022 * house_t, -0.09, 0.09)
        if struct is not None:
            r_eq = np.clip(r_eq + struct[:, 6] / 12.0, -0.48, 0.38)
            r_house = np.clip(r_house + struct[:, 7] / 12.0, -0.10, 0.10)

        E_pre = E0 * (1.0 + r_eq)
        B_pre = B0 * (1.0 + r_bond)
        V_pre = E_pre + B_pre
        inv_gain = (E_pre + B_pre) - (E0 + B0)
        H_market = st.house_value * (1.0 + r_house)

        # 2. Prior receivable claim settlements (cash arrives after Lindley-driven queue delay).
        W_delay = bank.claim_delay[sidx, t_bank].astype(float)
        W_eff = np.maximum(W_delay * (struct[:, 8] if struct is not None else 1.0), 1.0)
        claims_settled = np.minimum(R0, R0 / W_eff)
        pending_claims_after_settle = R0 - claims_settled

        # 3. Annual insurance renewal & lapse, housing stress & forced/voluntary housing exit.
        self._annual_renewal_and_lapse(st, params, t_abs, n)
        age_now = st.base_age + t_abs / 12.0  # current age this month
        p_down_trig = params[:, pidx["downsize_trigger"]]

        # Expected monthly income before current transitions (predetermined information for housing decision).
        gross_est_w = st.wage_real_level * cpi[:, None] * np.exp(st.skill + st.wage_ar)
        ui_rate_eff_pre = np.clip(j.ui_replacement_rate + env.ui_replacement_add, 0.0, 0.85)
        ui_hist_elig_pre = (st.social_rate > 0) & (st.contrib_months >= j.ui_eligibility_contrib_months)
        expected_ui_inc_w = np.where(ui_hist_elig_pre, st.ref_wage * ui_rate_eff_pre[:, None], 0.0)
        inc_est_prev = np.sum(np.where(st.employed, gross_est_w[:, :2] * 0.78, expected_ui_inc_w), axis=1) + np.sum(
            np.where(st.pension_started & (st.health[:, :2] < 3), st.pension_base, 0.0), axis=1
        )
        pmt_prev = self._annuity(st.mortgage_principal, st.mortgage_rate_current, st.mortgage_months_left)
        pti = np.where(st.house_value > 0, (pmt_prev + np.where(st.rent_real_base > 0, 0.0, 0.0)) / np.maximum(inc_est_prev, 1_000.0), 0.0)
        stress_cond = (st.house_value > 0) & ((pti > p_down_trig) | (st.mortgage_arrears > 1.5 * np.maximum(pmt_prev, 1.0)))
        st.housing_stress_streak = np.where(stress_cond, st.housing_stress_streak + 1.0, np.maximum(0.0, st.housing_stress_streak - 1.0))

        Lm_prior = M0 + MA0
        p_force_down = params[:, pidx["cash_buffer_months"]]
        liquid_now = st.cash + V_pre
        ess_ref = self._equiv_scale(st.health, st.member_active) * st.per_equiv_consumption * cpi
        voluntary_down = (
            (st.house_value > 0) & (st.mortgage_principal > 1.0)
            & (st.housing_stress_streak >= 6.0) & (liquid_now < 3.0 * np.maximum(ess_ref, 1.0))
            & (H_market * 0.97 > Lm_prior * 1.05) & (p_down_trig < 0.845)
        )
        invol_foreclose = (
            (st.house_value > 0) & (st.mortgage_principal > 1.0)
            & ((st.mortgage_delinq_streak >= 6.0) | ((st.mortgage_arrears > 4.0 * np.maximum(pmt_prev, 1.0)) & (liquid_now < 0.5 * ess_ref)))
        )
        sold_house = voluntary_down | invol_foreclose
        discount_rate = np.where(invol_foreclose, j.mortgage_liquidation_discount, 0.02)
        selling_cost_rate = np.where(invol_foreclose, 0.04, j.mortgage_selling_cost_rate)
        sale_price = np.where(sold_house, H_market * (1.0 - discount_rate), 0.0)
        sale_fee = np.where(sold_house, sale_price * selling_cost_rate, 0.0)
        payoff_close = np.where(sold_house, np.minimum(Lm_prior, np.maximum(0.0, sale_price - sale_fee)), 0.0)
        house_price_effect = np.where(sold_house, sale_price - H0_book, H_market - H0_book)
        H_after_house = np.where(sold_house, 0.0, H_market)

        # Sequential S1 allocation of closing payoff to arrears first then principal (M_1, MA_1).
        arr_paid_close = np.minimum(MA0, payoff_close)
        prin_paid_close = payoff_close - arr_paid_close
        M_1 = np.where(sold_house, np.maximum(0.0, st.mortgage_principal - prin_paid_close), st.mortgage_principal)
        MA_1 = np.where(sold_house, np.maximum(0.0, MA0 - arr_paid_close), MA0)
        # Remaining post-closing principal also affected by prior month? st.mortgage_principal == M0, so use M0 - prin_paid_close.
        M_1 = np.maximum(0.0, M0 - prin_paid_close)
        MA_1 = np.maximum(0.0, MA0 - arr_paid_close)

        renter_now = (st.rent_real_base > 0) | (st.house_value == 0)
        # A seller becomes renter immediately; set new real rent (in constant base CNY before cpi multiplication).
        new_rent_real_down = np.maximum(1_600.0, (0.52 * 0.024 * H_market / 12.0) / cpi)
        st.rent_real_base = np.where(sold_house, new_rent_real_down, st.rent_real_base)
        renter_after_sale = renter_now | sold_house

        # Rent arrears eviction for current renters (prior arrears + high delinquency streak).
        rent_due_prev_est = st.rent_real_base * cpi
        evict_now = (
            renter_after_sale & ~sold_house & (st.rent_arrears > 2.2 * np.maximum(rent_due_prev_est, 1.0))
            & (st.rent_delinq_streak >= 3.0)
        )
        moving_cost = np.where(evict_now, 1.5 * rent_due_prev_est, 0.0)
        st.rent_real_base = np.where(evict_now, np.maximum(1_100.0, 0.70 * st.rent_real_base), st.rent_real_base)
        st.downsizings += voluntary_down.astype(float)
        st.foreclosures += invol_foreclose.astype(float)
        st.evictions += evict_now.astype(float)
        if np.any(sold_house):
            st.mortgage_months_left = np.where(sold_house, np.maximum(st.mortgage_months_left, 60.0), st.mortgage_months_left)
            st.housing_stress_streak[sold_house] = 0.0
        if np.any(evict_now):
            st.rent_delinq_streak[evict_now] = 0.0

        # 4. Employment transitions (using pre-health health status and macro labor conditions).
        u_sep = bank.job_sep_u[sidx, t_bank].astype(float)
        u_re = bank.job_re_u[sidx, t_bank].astype(float)
        health_start_w = st.health[:, :2]
        age_w = age_now[:, :2]
        working_age = st.member_active[:, :2] & (age_w < st.retirement_age)
        u_rate_y = y_new[:, 3]
        g_rate_y = y_new[:, 1]
        u_dev = u_rate_y - mc.avg_unemployment_historical
        g_dev = g_rate_y - np.mean(mc.state_means_4d[:, 1])
        macro_sep_mult = np.exp(np.clip(22.0 * u_dev - 4.0 * g_dev, -1.5, 2.2))
        macro_re_mult = np.exp(np.clip(-20.0 * u_dev + 4.0 * g_dev, -2.0, 1.5))
        sep_base_annual = np.where(st.gig_flag, 0.24, 0.065)
        p_sep_base = 1.0 - np.exp(-sep_base_annual / 12.0)
        health_sep_factor = np.exp(0.55 * (health_start_w == 1) + 1.6 * (health_start_w == 2) + 0.025 * np.maximum(age_w - 45.0, 0.0) - 0.7 * st.skill)
        p_sep = np.clip(p_sep_base * macro_sep_mult[:, None] * health_sep_factor, 0.0, 0.65)
        if struct is not None:
            p_sep = np.clip(p_sep * struct[:, 0][:, None], 0.0, 0.85)

        ui_rate_eff = np.clip(j.ui_replacement_rate + env.ui_replacement_add, 0.0, 0.85)
        p_re_base = 1.0 - np.exp(-1.8 / 12.0)
        dur_disc = 1.0 / (1.0 + 0.08 * st.ue_months)
        # Modest empirical moral-hazard response on reemployment hazard (liquidity vs incentive trade-off).
        benefit_elast = np.where(
            ui_hist_elig_pre,
            np.clip(1.0 - j.ui_moral_hazard_elasticity * (ui_rate_eff[:, None] - 0.45), 0.82, 1.12),
            1.0,
        )
        health_re_factor = np.exp(0.8 * st.skill - 0.03 * np.maximum(age_w - 45.0, 0.0) - 0.4 * (health_start_w == 1) - 1.5 * (health_start_w == 2))
        p_re = np.clip(p_re_base * dur_disc * macro_re_mult[:, None] * health_re_factor * benefit_elast, 0.001, 0.65)
        if struct is not None:
            p_re = np.clip(p_re * struct[:, 1][:, None], 0.0005, 0.75)

        separate = st.employed & working_age & (u_sep < p_sep)
        reemploy = (~st.employed) & working_age & (health_start_w < 2) & (u_re < p_re)
        employed_trans = np.where(separate, False, np.where(reemploy, True, st.employed))
        retired_now = st.member_active[:, :2] & (age_w >= st.retirement_age)
        employed_trans = np.where(retired_now, False, employed_trans)
        # Track unemployment spell duration and reemployment stability for UI benefit resetting.
        st.ue_months = np.where(employed_trans, 0.0, np.where(working_age, st.ue_months + 1.0, 0.0))
        st.reemp_streak = np.where(employed_trans, st.reemp_streak + 1.0, 0.0)
        st.ui_months_used = np.where(st.reemp_streak >= 12.0, 0.0, st.ui_months_used)
        st.forbearance_used_spell = np.where(np.any(~employed_trans & working_age, axis=1), st.forbearance_used_spell, 0.0)

        # 5. Health transitions with correlated copula uniforms, frailty, pollution and prevention.
        hu = bank.health_u[sidx, t_bank].astype(float)
        h0 = st.health.copy()
        alive0 = st.member_active & (h0 < 3)
        prev_int = np.clip(st.prev_prevention_intensity, 0.0, 0.05)
        prev_mort_red = np.exp(-2.5 * prev_int)
        prev_acute_red = np.exp(-5.0 * prev_int)
        prev_chr_red = np.exp(-4.0 * prev_int)
        unpaid_med_stress = 1.0 + 2.2 * np.clip(st.unpaid_treatment_ratio, 0.0, 1.0)
        macro_mort_stress = 1.0 + 5.0 * np.maximum(u_dev, 0.0)

        gm_h0 = self.slot_A + self.slot_B * np.exp(self.slot_C * age_now)
        death_mult = np.exp(0.22 * st.frailty + 0.45 * (h0 == 1) + 1.25 * (h0 == 2)) * self.pm25_hazard_mult * prev_mort_red[:, None] * unpaid_med_stress * macro_mort_stress[:, None]
        p_death = np.where(alive0, np.clip(1.0 - np.exp(-gm_h0 * death_mult / 12.0), 0.0, 0.35), 0.0)

        acute_annual = 0.085 * np.exp(0.020 * (age_now - 35.0))
        p_acute = np.where(
            alive0,
            np.clip(1.0 - np.exp(-acute_annual * np.exp(0.32 * st.frailty + 0.55 * (h0 == 1) + 0.8 * (h0 == 2)) * prev_acute_red[:, None] * (1.0 + 0.5 * (tail_sh > 0)[:, None]) / 12.0), 0.0, 0.7),
            0.0,
        )
        chronic_annual = 0.013 * np.exp(0.028 * np.maximum(age_now - 30.0, 0.0))
        p_chronic = np.where(h0 == 0, np.clip(1.0 - np.exp(-chronic_annual * np.exp(0.3 * st.frailty) * prev_chr_red[:, None] / 12.0), 0.0, 0.2), 0.0)
        prog_annual = 0.018 * np.exp(0.035 * np.maximum(age_now - 40.0, 0.0))
        p_prog = np.where(h0 == 1, np.clip(1.0 - np.exp(-prog_annual * np.exp(0.35 * st.frailty) * np.exp(-3.0 * prev_int[:, None]) / 12.0), 0.0, 0.2), 0.0)
        p_rem = np.where(h0 == 1, np.clip(0.010 + 0.8 * prev_int[:, None], 0.004, 0.05), 0.0)
        p_rehab = np.where(h0 == 2, np.clip(0.004 + 0.5 * prev_int[:, None], 0.003, 0.025), 0.0)
        if struct is not None:
            p_acute = np.clip(p_acute * struct[:, 2][:, None], 0.0, 0.85)
            p_chronic = np.clip(p_chronic * struct[:, 3][:, None], 0.0, 0.4)
            p_prog = np.clip(p_prog * struct[:, 3][:, None], 0.0, 0.4)

        died = alive0 & (hu[..., 0] < p_death)
        survivors = alive0 & ~died
        acute = survivors & (hu[..., 1] < p_acute)
        chronic_onset = survivors & (h0 == 0) & (hu[..., 2] < p_chronic)
        progression = survivors & (h0 == 1) & (hu[..., 3] < p_prog)
        remission = survivors & (h0 == 1) & ~progression & (hu[..., 4] > (1.0 - p_rem))
        rehab = survivors & (h0 == 2) & (hu[..., 4] > (1.0 - p_rehab))

        new_h = h0.copy()
        new_h = np.where(chronic_onset, 1, new_h)
        new_h = np.where(progression, 2, new_h)
        new_h = np.where(remission, 0, new_h)
        new_h = np.where(rehab, 1, new_h)
        new_h = np.where(died, 3, new_h)
        new_h = np.where(st.member_active, new_h, 0).astype(np.int64)
        st.health = new_h
        alive_now = st.member_active & (new_h < 3)

        # Sickness recovery work-capacity spell; higher severity extends recovery duration.
        st.sick_months = np.maximum(0, st.sick_months - 1)
        acute_dur = np.where(hu[..., 5] > 0.85, 2, 1)
        st.sick_months = np.where(acute, np.maximum(st.sick_months, acute_dur), st.sick_months).astype(np.int64)
        st.unpaid_treatment_ratio *= 0.85

        # Workers losing ability to work (disabled h==2) or dying exit employment immediately.
        emp_final = employed_trans & alive_now[:, :2] & (new_h[:, :2] < 2) & (age_w < st.retirement_age)
        newly_jobless_from_health = employed_trans & ~emp_final
        st.ue_months = np.where(emp_final, st.ue_months, np.where(working_age & alive_now[:, :2], np.maximum(st.ue_months, 1.0), st.ue_months))
        st.employed = emp_final

        # Pension trigger at statutory retirement age.
        newly_retired = alive_now[:, :2] & (age_w >= st.retirement_age) & ~st.pension_started
        if np.any(newly_retired):
            avg_career_real = st.career_real_wage_sum / np.maximum(st.contrib_months, 1.0)
            pb_new = j.pension_replacement_rate * avg_career_real * (0.65 + 0.35 * np.minimum(st.contrib_months / 300.0, 1.0)) * cpi[:, None]
            st.pension_base = np.where(newly_retired, pb_new, st.pension_base)
        st.pension_started = st.pension_started | newly_retired
        # Partial indexation of pensions with prices between retirement dates.
        st.pension_base = np.where(st.pension_started, st.pension_base * (1.0 + r_cpi_m[:, None] * 0.7), st.pension_base)

        # DI duration and monthly DI approval (benefit stops at statutory retirement age; pension takes over).
        st.disability_months = np.where(new_h[:, :2] == 2, st.disability_months + 1.0, 0.0)
        di_active_mask = (
            st.member_active[:, :2] & (new_h[:, :2] == 2) & (st.disability_months > ins.di_elimination_months)
            & (age_w < st.retirement_age) & (st.di_benefit_monthly > 0)
        )
        di_approved_w = np.where(di_active_mask, st.di_benefit_monthly, 0.0)
        di_approved = np.sum(di_approved_w, axis=1)

        # CI 3-month survival clause candidates (existing candidates checked first).
        has_cand = st.ci_candidate_sum > 0
        st.ci_candidate_counter = np.where(has_cand, st.ci_candidate_counter + 1, 0)
        mature_cand = has_cand & (st.ci_candidate_counter >= ins.ci_survival_clause_months)
        pay_cand = mature_cand & (new_h[:, :2] < 3)  # survived 3-month survival period
        ci_approved = np.sum(np.where(pay_cand, st.ci_candidate_sum, 0.0), axis=1)
        st.ci_claimed = st.ci_claimed | pay_cand
        clear_cand = mature_cand
        st.ci_candidate_sum = np.where(clear_cand, 0.0, st.ci_candidate_sum)
        st.ci_candidate_counter = np.where(clear_cand, 0, st.ci_candidate_counter)

        # New qualifying critical illness diagnoses (new chronic onset or very severe acute episode).
        qualifying_ci = (
            st.member_active[:, :2] & (new_h[:, :2] < 3) & (age_w < ins.ci_max_entry_age + 7)
            & (st.ci_sum > 0) & ~st.ci_claimed & (st.ci_tenure >= ins.ci_waiting_months)
            & (st.ci_candidate_sum <= 0)
            & (chronic_onset[:, :2] | (acute[:, :2] & (hu[:, :2, 5] > 0.86)))
        )
        st.ci_candidate_sum = np.where(qualifying_ci, st.ci_sum, st.ci_candidate_sum)
        st.ci_candidate_counter = np.where(qualifying_ci, 0, st.ci_candidate_counter)

        # Term life death benefit (natural death after waiting period, age < expiry).
        life_pay_w = np.where(
            st.member_active[:, :2] & died[:, :2] & (st.life_sum > 0)
            & (st.life_tenure >= ins.life_waiting_months) & (age_w < ins.life_expiry_age),
            st.life_sum, 0.0,
        )
        life_approved = np.sum(life_pay_w, axis=1)

        # 6. Care needs and informal/formal care substitution -> labor supply and fiscal subsidies.
        is_elder_slot = np.arange(M_MAX)[None, :] >= 5
        care_unit_member = np.where(
            is_elder_slot, 0.16 * (new_h == 1) + 1.0 * (new_h == 2), 0.05 * (new_h == 1) + 0.90 * (new_h == 2)
        ) * alive_now * st.care_share
        care_units = np.sum(care_unit_member, axis=1)
        # Endogenous care-price response: policy parameter is baseline preference at unsubsidized user price;
        # subsidies lower the net price of formal care, inducing substitution from unpaid care subject to liquidity constraints.
        care_liquidity_factor = np.clip((st.cash + V_pre) / np.maximum(6.0 * care_units * 5_600.0 * st.care_price_index, 5_000.0), 0.25, 1.0)
        formal_share_p = np.clip(
            params[:, pidx["formal_care_share"]] + 0.65 * env.care_subsidy_rate * care_liquidity_factor,
            0.0, 1.0,
        )
        care_unit_price_full = 5_600.0 * st.care_price_index * (struct[:, 5] if struct is not None else 1.0)
        gross_formal_care = formal_share_p * care_units * care_unit_price_full
        gov_care_subsidy = env.care_subsidy_rate * gross_formal_care
        care_bill_hh = gross_formal_care - gov_care_subsidy

        informal_hours_total = (1.0 - formal_share_p) * 105.0 * care_units
        partner_present = alive_now[:, 1]
        w0_alloc = np.where(partner_present, 0.58, 1.0)
        w1_alloc = np.where(partner_present, 0.42, 0.0)
        informal_hours_w = np.column_stack([informal_hours_total * w0_alloc, informal_hours_total * w1_alloc])
        lf_care = np.clip(1.0 - 0.0045 * informal_hours_w, 0.45, 1.0)
        lf_sick = np.where(st.sick_months[:, :2] > 0, 0.45, 1.0)

        # 7. Labor income, social insurance, cumulative IIT withholding, UI, pensions and social assistance.
        real_wage_growth_pass = 0.55 * y_new[:, 1] / 12.0
        st.wage_real_level *= (1.0 + real_wage_growth_pass)[:, None]
        tail_wage_hit = tail_sh / 12.0  # transitory AR wage shock component from EVT tail months
        st.wage_ar = 0.90 * st.wage_ar + 0.032 * bank.wage_eps[sidx, t_bank].astype(float) - tail_wage_hit[:, None]
        st.wage_ar = np.clip(st.wage_ar, -0.45, 0.35)
        # Human capital accumulation from last month's *actually funded* training intensity with uncertain payoff.
        skill_gain_month = (0.018 / 12.0) * np.power(np.clip(st.prev_training_intensity, 0.0, 0.15) / 0.03, 0.65)
        st.skill = np.maximum(0.0, st.skill * (1.0 - 0.10 / 12.0) + skill_gain_month[:, None] * np.exp(0.15 * bank.wage_eps[sidx, t_bank].astype(float)))

        gross_full_w = st.wage_real_level * cpi[:, None] * np.exp(st.skill + st.wage_ar)
        gross_earned_w = np.where(st.employed, gross_full_w * lf_care * lf_sick, 0.0)
        avg_soc_wage = j.social_avg_wage_monthly * cpi
        contrib_base_w = np.clip(gross_earned_w, j.social_contrib_floor_multiple * avg_soc_wage[:, None], j.social_contrib_cap_multiple * avg_soc_wage[:, None])
        social_paid_w = np.where(gross_earned_w > 0, st.social_rate * contrib_base_w, 0.0)

        contrib_months_prev = st.contrib_months.copy()
        # UI benefit eligibility uses contribution months accumulated prior to this month's payroll contribution.
        ui_max_base = j.ui_max_months
        ui_max_eff = ui_max_base + env.ui_duration_add[:, None]
        used_prior = st.ui_months_used.copy()
        ui_elig_w = (
            (~st.employed) & working_age & alive_now[:, :2] & (st.social_rate > 0)
            & (contrib_months_prev >= j.ui_eligibility_contrib_months) & (used_prior < ui_max_eff) & (st.ref_wage > 0)
        )
        ui_benefit_w = np.where(ui_elig_w, ui_rate_eff[:, None] * st.ref_wage, 0.0)
        ui_benefit_total = np.sum(ui_benefit_w, axis=1)
        ui_incremental = np.where(
            used_prior < ui_max_base,
            ui_benefit_w * (env.ui_replacement_add[:, None] / np.maximum(ui_rate_eff[:, None], 1e-4)),
            ui_benefit_w,
        )
        ui_incremental_total = np.sum(ui_incremental, axis=1)
        st.ui_months_used = np.where(ui_elig_w, st.ui_months_used + 1.0, st.ui_months_used)
        st.ui_receiving = ui_elig_w

        # Individual cumulative tax withholding with special additional deductions claimed on primary earner.
        child_count = np.sum(st.member_active[:, 2:5] & alive_now[:, 2:5], axis=1)
        elder_count = np.sum(st.member_active[:, 5:9] & alive_now[:, 5:9], axis=1)
        special_total = j.child_special_deduction_monthly * child_count * cpi / 1.0
        # Statutory CNY deduction amounts are nominal fixed standards (no CPI indexation of statutory CNY brackets/deductions).
        special_total = j.child_special_deduction_monthly * child_count
        elder_special = np.minimum(j.elder_special_deduction_cap_monthly * elder_count, j.elder_special_deduction_cap_monthly)
        special_total = special_total + elder_special
        special_w = np.column_stack([special_total, np.zeros(n)])  # primary earner claims household special deductions
        basic_ded_w = np.where(gross_earned_w > 0, j.basic_tax_deduction_monthly, 0.0)
        st.cum_gross_ytd += gross_earned_w
        st.cum_ded_ytd += basic_ded_w + social_paid_w + special_w
        cum_taxable = np.maximum(0.0, st.cum_gross_ytd - st.cum_ded_ytd)
        cum_tax_liab = self._tax(cum_taxable)
        tax_w = np.maximum(0.0, cum_tax_liab - st.cum_tax_paid_ytd)
        st.cum_tax_paid_ytd += tax_w

        net_wage_w = gross_earned_w - social_paid_w - tax_w
        net_wage_total = np.sum(net_wage_w, axis=1)
        pension_total = np.sum(np.where(st.pension_started & alive_now[:, :2], st.pension_base, 0.0), axis=1)

        # Caregiver wage compensation (fiscal program pays share of estimated foregone after-tax earnings from informal care).
        foregone_gross_w = gross_full_w * (1.0 - lf_care)
        foregone_net_est_w = foregone_gross_w * (1.0 - st.social_rate - 0.16)
        gov_caregiver_comp = env.caregiver_wage_comp_rate * np.sum(np.where(alive_now[:, :2], foregone_net_est_w, 0.0), axis=1)

        # Update contribution history, career real wages and smoothed reference wage for UI.
        contrib_inc = (gross_earned_w > 0) & (st.social_rate > 0)
        st.contrib_months += contrib_inc.astype(float)
        st.career_real_wage_sum += np.where(st.social_rate > 0, gross_earned_w / cpi[:, None], 0.0)
        st.ref_wage = np.where(st.employed & (gross_earned_w > 0), 0.88 * st.ref_wage + 0.12 * np.maximum(gross_earned_w, 1.0), st.ref_wage)

        # Means-tested urban social assistance (dibao) with explicit liquid-asset test (poverty-trap notch included).
        equiv_scale = self._equiv_scale(new_h, st.member_active)
        poverty_line_total = j.dibao_per_equiv_monthly * cpi * equiv_scale
        liquid_for_asset_test = st.cash + V_pre
        income_pre_dibao = net_wage_total + ui_benefit_total + pension_total
        asset_eligible = liquid_for_asset_test < j.dibao_asset_test_multiple * poverty_line_total
        dibao = np.where(asset_eligible & alive_now.any(axis=1), np.minimum(np.maximum(0.0, poverty_line_total - income_pre_dibao), 0.65 * poverty_line_total), 0.0)

        # Dynamic effective public medical tier: formal employee or UI recipient retains tier 0; others tier 1 (or base tier).
        tier_eff = st.public_tier_base.copy()
        for w in range(W_SLOTS):
            tier0_w = alive_now[:, w] & ((st.formal_public_medical[:, w] & st.employed[:, w]) | st.ui_receiving[:, w])
            tier_eff[:, w] = np.where(tier0_w, 0, np.where(st.member_active[:, w], 1, tier_eff[:, w]))
        is_tier1 = (tier_eff == 1) & alive_now
        res_prem_per_member = self.pub_prem_monthly[1] * cpi[:, None] * np.ones_like(st.health)
        # Public medical premium for tier 1 is statutory resident contribution (not CPI-indexed every month by full cpi; modest annual index).
        resident_prem_cpi_factor = np.power(cpi, 0.4)
        res_prem_member = self.pub_prem_monthly[1] * resident_prem_cpi_factor[:, None] * is_tier1
        res_prem_due = np.sum(res_prem_member, axis=1)

        # 8. Medical bills, basic public insurance settlement and commercial supplemental coordination of benefits.
        u_care_intensity = hu[..., 6]
        age_factor_out = np.where(age_now < 18.0, 0.65 + 0.35 * age_now / 18.0, np.power(np.maximum(age_now, 18.0) / 40.0, 0.55))
        out_bill = (
            125.0 * age_factor_out * (0.8 + 0.4 * u_care_intensity)
            * np.where(new_h == 1, 1.75, np.where(new_h == 2, 2.4, 1.0))
            * st.med_price_index[:, None] * alive_now
        )
        raw_acute = np.asarray(self.severity_dist.ppf(hu[..., 5]), dtype=float) * self.severity_mean_scale * (struct[:, 4][:, None] if struct is not None else 1.0)
        in_bill = np.where(acute, raw_acute * np.exp(0.016 * (age_now - 40.0)) * st.med_price_index[:, None], 0.0)
        gross_med = np.sum(out_bill + in_bill, axis=1)

        pub_cin_eff = np.clip(self.pub_cin_base[tier_eff] * self.public_coinsurance_mult, 0.01, 0.97)
        pub_cout_eff = np.clip(self.pub_cout_base[tier_eff] * self.public_coinsurance_mult, 0.01, 0.97)
        elig_out = out_bill * self.pub_cov_out[tier_eff]
        pub_out_pay = np.minimum(elig_out * (1.0 - pub_cout_eff), self.pub_out_cap[tier_eff] * cpi[:, None])

        elig_in = in_bill * self.pub_cov_in[tier_eff]
        pub_ded_cny = self.pub_ded_base[tier_eff] * cpi[:, None]
        pub_ded_rem = np.maximum(0.0, pub_ded_cny - st.pub_ded_used)
        pub_ded_used_now = np.minimum(elig_in, pub_ded_rem)
        above_pub_ded = np.maximum(0.0, elig_in - pub_ded_used_now)
        pub_pot_pay = above_pub_ded * (1.0 - pub_cin_eff)
        pub_cap_cny = self.pub_cap_base[tier_eff] * cpi[:, None]
        pub_cap_rem = np.maximum(0.0, pub_cap_cny - st.pub_cap_used)
        pub_in_pay = np.minimum(pub_pot_pay, pub_cap_rem)
        st.pub_ded_used += pub_ded_used_now
        st.pub_cap_used += pub_in_pay

        pub_pay_member = pub_out_pay + pub_in_pay
        pub_med_pay_total = np.sum(pub_pay_member, axis=1)
        hh_med_after_pub_member = np.maximum(0.0, (out_bill + in_bill) - pub_pay_member)
        gov_med_relief_member = env.medical_relief_rate[:, None] * hh_med_after_pub_member
        gov_med_relief_total = np.sum(gov_med_relief_member, axis=1)
        resid_med_member = hh_med_after_pub_member - gov_med_relief_member
        med_bill_hh_net = np.sum(resid_med_member, axis=1)

        # Commercial medical supplemental claim on residual bill after public insurance and public relief.
        mp = st.active_med_plan
        c_ded_cny = self.cplan_ded[mp][:, None] * cpi[:, None]
        c_cap_cny = self.cplan_cap[mp][:, None] * cpi[:, None]
        c_wait = self.cplan_wait[mp]
        c_active_mask = (
            (mp[:, None] > 0) & (st.med_plan_tenure[:, None] >= c_wait[:, None]) & alive_now
        )
        comm_elig_member = resid_med_member * self.cplan_share[mp][:, None]
        cd_rem = np.maximum(0.0, c_ded_cny - st.comm_ded_used)
        cd_used_now = np.where(c_active_mask, np.minimum(comm_elig_member, cd_rem), 0.0)
        ca_above = np.maximum(0.0, comm_elig_member - cd_used_now)
        cc_rem = np.maximum(0.0, c_cap_cny - st.comm_cap_used)
        comm_med_pay_member = np.where(c_active_mask, np.minimum(ca_above * (1.0 - self.cplan_coins[mp][:, None]), cc_rem), 0.0)
        st.comm_ded_used += cd_used_now
        st.comm_cap_used += comm_med_pay_member
        comm_med_approved = np.sum(comm_med_pay_member, axis=1)

        med_oop_econ_month = np.sum(np.maximum(0.0, resid_med_member - comm_med_pay_member), axis=1)
        comm_approved_total = comm_med_approved + ci_approved + life_approved + di_approved
        # Fluid receivable inventory update: approved claims add to R, settled cash leaves R.
        R_end = pending_claims_after_settle + comm_approved_total

        # 9. Commercial insurance premiums and mortgage interest / scheduled payment.
        age_factor_med = np.exp(ins.medical_age_slope * np.maximum(age_now - 35.0, 0.0))
        prem_med_comm = np.sum(
            self.cplan_prem35[mp][:, None] * age_factor_med * (1.0 + ins.premium_load) * st.med_underwriting_factor[:, None] * alive_now,
            axis=1,
        )
        ci_annual_rate = ins.ci_base_annual_rate_age35 * np.exp(ins.ci_age_slope * np.maximum(age_w - 35.0, 0.0))
        prem_ci = np.sum(
            np.where(st.member_active[:, :2] & alive_now[:, :2] & (st.ci_sum > 0) & ~st.ci_claimed & (age_w < ins.life_expiry_age),
                     st.ci_sum * ci_annual_rate * (1.0 + ins.premium_load) / 12.0, 0.0),
            axis=1,
        )
        life_annual_rate = ins.life_base_annual_rate_age35 * np.exp(ins.life_age_slope * np.maximum(age_w - 35.0, 0.0))
        prem_life = np.sum(
            np.where(st.member_active[:, :2] & alive_now[:, :2] & (st.life_sum > 0) & (age_w < ins.life_expiry_age),
                     st.life_sum * life_annual_rate * (1.0 + ins.premium_load) / 12.0, 0.0),
            axis=1,
        )
        di_month_rate = ins.di_monthly_rate_on_monthly_benefit * np.exp(ins.di_age_slope * np.maximum(age_w - 35.0, 0.0))
        prem_di = np.sum(
            np.where(st.member_active[:, :2] & alive_now[:, :2] & (st.di_benefit_monthly > 0) & (age_w < st.retirement_age),
                     st.di_benefit_monthly * di_month_rate * (1.0 + ins.premium_load) * (1.0 - di_active_mask.astype(float)), 0.0),
            axis=1,
        )
        comm_prem_due = (prem_med_comm + prem_ci + prem_life + prem_di) * (struct[:, 9] if struct is not None else 1.0)

        # Mortgage rate annual reset (LPR-linked variable share) and unsecured deficiency rate after foreclosure.
        consumer_apr = np.clip(y_new[:, 2] + j.consumer_credit_spread, 0.055, 0.32)
        floating_ref = np.clip(y_new[:, 2] + j.mortgage_reference_spread, 0.022, 0.14)
        new_mort_rate = (1.0 - st.mortgage_var_share) * st.mortgage_rate_fixed_contract + st.mortgage_var_share * floating_ref
        st.mortgage_rate_current = np.where(is_jan & (H_after_house > 0), new_mort_rate, st.mortgage_rate_current)
        eff_mort_rate = np.where(H_after_house > 0, st.mortgage_rate_current, consumer_apr)

        I_m_gross = M_1 * (eff_mort_rate / 12.0)
        # Forbearance: principal payment deferred while unemployment spell is within policy window; government subsidizes half interest.
        any_ue_working = np.any((~st.employed) & working_age & alive_now[:, :2], axis=1)
        forbear_active = any_ue_working & (env.forbearance_max_months > 0) & (st.forbearance_used_spell < env.forbearance_max_months) & (M_1 > 0)
        gov_mort_sub = np.where(forbear_active, env.forbearance_interest_subsidy_rate * I_m_gross, 0.0)
        i_m_hh = I_m_gross - gov_mort_sub
        st.forbearance_used_spell = np.where(forbear_active, st.forbearance_used_spell + 1.0, st.forbearance_used_spell)

        pmt_ann = self._annuity(M_1, eff_mort_rate, st.mortgage_months_left)
        p_due_eff = np.where(forbear_active, 0.0, np.where(st.mortgage_months_left <= 1.0, M_1, np.minimum(M_1, np.maximum(0.0, pmt_ann - i_m_hh))))
        due_mort_budget = i_m_hh + p_due_eff
        st.mortgage_months_left = np.where(M_1 > 0, np.maximum(0.0, st.mortgage_months_left - 1.0), 0.0)
        st.mortgage_seasoning += np.where(M_1 > 0, 1.0, 0.0)

        I_c = D0 * (consumer_apr / 12.0)
        due_cons_budget = np.minimum(D0 + I_c, I_c + 0.03 * D0)

        # Owner property maintenance (non-discretionary accrual; unfunded portion becomes bill arrears).
        maint_due = np.where(H_after_house > 0, 0.004 * H_after_house / 12.0, 0.0)
        new_l_bills = med_bill_hh_net + care_bill_hh + res_prem_due + maint_due + moving_cost
        b_oblig = BArr0 + new_l_bills
        rent_due = np.where(renter_after_sale, st.rent_real_base * cpi, 0.0)
        l_r_oblig = RArr0 + rent_due
        l_1_total_mort = M_1 + MA_1 + i_m_hh
        # Debt-workout behavior: pay current obligations plus a manageable installment on legacy arrears,
        # while unpaid balances remain in liability stocks and can be amortized faster from surplus cash.
        demand_mort_budget = np.minimum(l_1_total_mort, i_m_hh + p_due_eff + 0.25 * MA_1)
        d_oblig = D0 + I_c
        demand_cons_budget = np.minimum(d_oblig, due_cons_budget)
        demand_bills_budget = np.minimum(b_oblig, new_l_bills + 0.15 * BArr0)
        demand_rent_budget = np.minimum(l_r_oblig, rent_due + 0.25 * RArr0)

        # 10. Priority budget allocation from total realizable funding capacity F.
        ess_nonhousing_sub = cfg.subsistence_share * equiv_scale * st.per_equiv_consumption * cpi
        c_base_nonhousing = equiv_scale * st.per_equiv_consumption * cpi
        c_flex_base = np.maximum(0.0, c_base_nonhousing - ess_nonhousing_sub)

        ref_norm_income = np.sum(st.base_monthly_wage, axis=1) * cpi * 0.78 + 1.0
        income_now_cash = net_wage_total + ui_benefit_total + pension_total + dibao + gov_caregiver_comp
        income_drop = np.clip(1.0 - income_now_cash / ref_norm_income, 0.0, 1.0)

        # Essential monthly cash requirement used to size emergency fund target B_target.
        housing_cash_essential = np.where(renter_after_sale, rent_due, due_mort_budget)
        ess_cash_month = ess_nonhousing_sub + housing_cash_essential + res_prem_due
        b_target = params[:, pidx["cash_buffer_months"]] * ess_cash_month
        liquid_for_buffer = st.cash + V_pre
        buf_ratio = liquid_for_buffer / np.maximum(b_target, 0.25 * ess_cash_month + 1_000.0)
        flex_cut = params[:, pidx["consumption_flexibility"]] * np.clip(0.55 * income_drop + 0.45 * np.maximum(0.0, 1.0 - buf_ratio), 0.0, 1.0)
        c_flex_target = c_flex_base * (1.0 - flex_cut)

        # Explicit child education/childcare spending by developmental stage (real CNY indexed by CPI).
        child_age = age_now[:, 2:5]
        edu_month_unit = np.where(
            child_age < 3.0, 1_450.0,
            np.where(child_age < 6.0, 1_250.0, np.where(child_age < 15.0, 680.0, np.where(child_age < 18.0, 1_080.0, np.where(child_age < 24.0, 2_200.0, 0.0)))),
        )
        edu_plan = np.sum(np.where(st.member_active[:, 2:5] & alive_now[:, 2:5], edu_month_unit, 0.0), axis=1) * cpi
        edu_target = edu_plan * (1.0 - 0.65 * flex_cut)

        # Training and prevention planned budget relative to reference household income.
        ref_gross_base = np.sum(st.base_monthly_wage * st.member_active[:, :2], axis=1) * cpi
        train_plan = params[:, pidx["training_budget_share"]] * ref_gross_base
        prev_plan = params[:, pidx["preventive_spend_share"]] * ref_gross_base
        # Unemployed adults have more time for training but constrained cash; training plan scaled modestly by labor participation.
        train_plan = train_plan * np.where(st.member_active[:, 0] & (age_w[:, 0] < st.retirement_age[:, 0]), 1.0, 0.4)

        # Total realizable funding F: cash on hand (incl gross house sale proceeds) + net liquidation value of investments + willing credit room.
        cash_nonasset_in = (
            net_wage_total + ui_benefit_total + pension_total + dibao + gov_caregiver_comp
            + claims_settled + cash_interest
        )
        c_liquid_start = C0 + cash_nonasset_in + sale_price
        macro_credit_factor = np.clip(1.0 - 18.0 * np.maximum(u_dev, 0.0), 0.35, 1.05)
        credit_limit_eff = np.maximum(0.0, (ref_gross_base * j.consumer_credit_limit_income_mult) * macro_credit_factor)
        f_tc = j.investment_transaction_cost
        v_net_liq = V_pre * (1.0 - f_tc)
        willing_credit_room = np.maximum(0.0, credit_limit_eff * params[:, pidx["credit_access_limit"]] - d_oblig)

        rem_f = np.maximum(0.0, c_liquid_start) + v_net_liq + willing_credit_room

        def alloc_priority(demand: np.ndarray) -> np.ndarray:
            nonlocal rem_f
            d = np.maximum(demand, 0.0)
            paid = np.minimum(d, rem_f)
            rem_f = rem_f - paid
            return paid

        # P1: subsistence nonhousing food/basic needs; unfunded part is real consumption shortfall, not a financial liability.
        c_subs_actual = alloc_priority(ess_nonhousing_sub)
        # P2: current medical/care/resident premium/maintenance bills plus installment on legacy arrears.
        bills_paid_basic = alloc_priority(demand_bills_budget)
        # P3: current rent plus installment on legacy rent arrears.
        rent_paid_basic = alloc_priority(demand_rent_budget)
        # P4: commercial insurance premiums (grace period this month; lapse next month if insufficiently paid).
        comm_prem_paid = alloc_priority(comm_prem_due)
        # P5: mortgage scheduled payment & arrears.
        mort_paid_budget = alloc_priority(demand_mort_budget)
        # P6: revolving consumer minimum payment.
        cons_paid_basic = alloc_priority(demand_cons_budget)
        # P7: discretionary nonhousing living and education quality spending (funded proportionally).
        flex_bucket_demand = c_flex_target + edu_target
        flex_bucket_funded = alloc_priority(flex_bucket_demand)
        flex_ratio = np.where(flex_bucket_demand > 1e-9, flex_bucket_funded / np.maximum(flex_bucket_demand, 1e-9), 0.0)
        c_flex_actual = c_flex_target * flex_ratio
        edu_actual = edu_target * flex_ratio
        # P8: prevention & human-capital training (funded proportionally to their plans).
        tp_demand = prev_plan + train_plan
        tp_funded = alloc_priority(tp_demand)
        tp_ratio = np.where(tp_demand > 1e-9, tp_funded / np.maximum(tp_demand, 1e-9), 0.0)
        prev_actual = prev_plan * tp_ratio
        train_actual = train_plan * tp_ratio

        nonhousing_actual_total = c_subs_actual + c_flex_actual + edu_actual
        sub_shortfall = np.maximum(0.0, ess_nonhousing_sub - c_subs_actual)
        sub_short_ratio = sub_shortfall / np.maximum(ess_nonhousing_sub, 1.0)

        lapse_flag = (comm_prem_due > 0) & (comm_prem_paid < 0.90 * comm_prem_due)
        st.lapse_pending = lapse_flag
        st.premium_shortfall_months += lapse_flag.astype(float)

        # 11. Financing of basic cash outlays: cash on hand -> investment sales -> consumer borrowing -> emergency grant floor.
        payoff_in_basic = payoff_close
        outlay_basic = (
            nonhousing_actual_total + bills_paid_basic + rent_paid_basic + comm_prem_paid
            + (payoff_in_basic + mort_paid_budget) + cons_paid_basic
            + train_actual + prev_actual + sale_fee
        )
        f_needed = np.maximum(0.0, outlay_basic - c_liquid_start)
        s_gross = np.minimum(V_pre, f_needed / max(1.0 - f_tc, 1e-9))
        s_gross = np.maximum(0.0, s_gross)
        sell_fee = s_gross * f_tc
        net_sale_cash = s_gross - sell_fee
        rem_need_after_sale = np.maximum(0.0, f_needed - net_sale_cash)
        borrow_new = np.minimum(rem_need_after_sale, willing_credit_room)
        borrow_new = np.maximum(0.0, borrow_new)
        emergency_grant = np.maximum(0.0, rem_need_after_sale - borrow_new)  # residual street-level emergency relief (normally ~0)

        c_after_basic_raw = c_liquid_start + net_sale_cash + borrow_new + emergency_grant - outlay_basic
        c_after_basic = np.maximum(0.0, c_after_basic_raw)
        basic_cash_clip_err = np.abs(c_after_basic_raw - c_after_basic)

        # 12. Surplus allocation strictly from cash above target buffer (never financed by new borrowing).
        c_run = c_after_basic.copy()

        def spend_surplus(amount_desired: np.ndarray, floor_keep: np.ndarray) -> np.ndarray:
            nonlocal c_run
            avail = np.maximum(0.0, c_run - floor_keep)
            out = np.minimum(np.maximum(amount_desired, 0.0), avail)
            c_run = c_run - out
            return out

        extra_bills = spend_surplus(b_oblig - bills_paid_basic, 0.25 * b_target)
        bills_paid_total = bills_paid_basic + extra_bills
        rent_paid_total = rent_paid_basic
        # Extra consumer debt paydown (75% of surplus above full target buffer).
        extra_cons = np.minimum(d_oblig - cons_paid_basic, 0.75 * np.maximum(0.0, c_run - b_target))
        extra_cons = spend_surplus(extra_cons, b_target)
        cons_paid_total = cons_paid_basic + extra_cons

        # Extra mortgage prepayment with penalty during lock-in window and interest-spread-dependent propensity.
        mort_rate_eff = eff_mort_rate
        r_safe_ref = r_cash_annual
        prepay_attractive = (mort_rate_eff > r_safe_ref + 0.006).astype(float)
        prepay_will = params[:, pidx["prepay_propensity"]] * (0.35 + 0.65 * prepay_attractive)
        penalty_rate_eff = np.where(st.mortgage_seasoning < j.prepayment_penalty_years * 12, j.prepayment_penalty_rate, 0.0)
        s_for_prepay = np.maximum(0.0, c_run - b_target) * prepay_will
        max_extra_mort_budget = np.minimum(s_for_prepay, np.maximum(0.0, l_1_total_mort - mort_paid_budget))
        extra_mort_prin = np.minimum(
            np.maximum(0.0, M_1),
            max_extra_mort_budget / np.maximum(1.0 + penalty_rate_eff, 1.0),
        )
        # Also ensure budget payment + extra principal payment does not exceed post-closing liability M_1+MA_1+i_m_hh.
        max_extra_principal_room = np.maximum(0.0, l_1_total_mort - mort_paid_budget)
        extra_mort_prin = np.minimum(extra_mort_prin, max_extra_principal_room)
        extra_mort_prin = np.minimum(extra_mort_prin, M_1)
        penalty_cash = penalty_rate_eff * extra_mort_prin
        # Pay principal and penalty via surplus floor logic together so cash never goes negative.
        total_prepay_cash = extra_mort_prin + penalty_cash
        paid_prepay_cash = spend_surplus(total_prepay_cash, b_target)
        scale_pre = np.where(total_prepay_cash > 1e-12, paid_prepay_cash / np.maximum(total_prepay_cash, 1e-12), 0.0)
        extra_mort_prin = extra_mort_prin * scale_pre
        penalty_cash = penalty_cash * scale_pre

        # Sequential liability stock updates (mortgage M & MA, consumer D, bill & rent arrears, receivables R).
        mort_paid_reg_total = mort_paid_budget + extra_mort_prin
        mort_paid_total_all = payoff_close + mort_paid_reg_total
        ma_oblig_after_reg = MA_1 + i_m_hh
        arr_paid_reg = np.minimum(ma_oblig_after_reg, mort_paid_reg_total)
        MA_end = np.maximum(0.0, ma_oblig_after_reg - arr_paid_reg)
        prin_paid_reg = np.maximum(0.0, mort_paid_reg_total - arr_paid_reg)
        M_end = np.maximum(0.0, M_1 - prin_paid_reg)

        D_end = np.maximum(0.0, d_oblig + borrow_new - cons_paid_total)
        bill_arr_end = np.maximum(0.0, b_oblig - bills_paid_total)
        rent_arr_end = np.maximum(0.0, l_r_oblig - rent_paid_total)

        # Investment sales across sleeves proportionally, then portfolio buys directed to underweight sleeve,
        # plus band-triggered internal rebalancing paid for by surplus cash.
        sale_frac = np.where(V_pre > 1e-12, np.minimum(s_gross / np.maximum(V_pre, 1e-12), 1.0), 0.0)
        E_after_sale = E_pre * (1.0 - sale_frac)
        B_after_sale = B_pre * (1.0 - sale_frac)

        # Portfolio target adjusted downward when liquid buffer below target (self-protection de-risking).
        p_eq_raw = params[:, pidx["equity_share"]]
        p_eq_eff = p_eq_raw * np.clip(c_after_basic / np.maximum(b_target, 1_000.0), 0.25, 1.0)
        reb_band = params[:, pidx["rebalance_band"]]
        V_after_sale = E_after_sale + B_after_sale
        w_eq_cur = np.where(V_after_sale > 1e-9, E_after_sale / np.maximum(V_after_sale, 1e-12), p_eq_eff)
        drift = p_eq_eff - w_eq_cur
        reb_trigger = (np.abs(drift) > reb_band) & (V_after_sale > 10_000.0)
        shift_val = np.where(reb_trigger, 0.5 * drift * V_after_sale, 0.0)
        shift_val = np.clip(shift_val, -E_after_sale, B_after_sale)  # positive buys equity from bonds; negative sells equity
        reb_fee = 2.0 * f_tc * np.abs(shift_val)
        # Pay rebalance fee from surplus cash; unfunded part reduces executed shift proportionally.
        max_fee_budget = np.maximum(0.0, c_run - 0.5 * b_target)
        reb_scale = np.where(reb_fee > 1e-12, np.minimum(1.0, max_fee_budget / np.maximum(reb_fee, 1e-12)), 1.0)
        shift_val = shift_val * reb_scale
        reb_fee = reb_fee * reb_scale
        c_run = np.maximum(0.0, c_run - reb_fee)

        # Remaining surplus above target buffer invested.
        buy_cash = np.maximum(0.0, c_run - b_target)
        V_bought_net = buy_cash * (1.0 - f_tc)
        buy_fee = buy_cash - V_bought_net
        E_pre_buy = E_after_sale + shift_val
        B_pre_buy = B_after_sale - shift_val
        V_total_after_buy_pre = E_pre_buy + B_pre_buy + V_bought_net
        T_eq = p_eq_eff * V_total_after_buy_pre
        buy_eq = np.minimum(V_bought_net, np.maximum(0.0, T_eq - E_pre_buy))
        buy_bond = V_bought_net - buy_eq
        c_run = np.maximum(0.0, c_run - buy_cash)
        V_eq_end = np.maximum(0.0, E_pre_buy + buy_eq)
        V_bond_end = np.maximum(0.0, B_pre_buy + buy_bond)
        V_end = V_eq_end + V_bond_end

        c_end_seq = c_run

        # Update balance-sheet state stocks.
        st.cash = np.maximum(0.0, c_end_seq)
        st.V_eq, st.V_bond = V_eq_end, V_bond_end
        st.house_value = H_after_house
        st.pending_claims = R_end
        st.mortgage_principal, st.mortgage_arrears = M_end, MA_end
        st.consumer_debt = D_end
        st.bill_arrears, st.rent_arrears = bill_arr_end, rent_arr_end

        # 13. Independent ledger audits (cash identity and accrual net-worth identity).
        cash_in_all = cash_nonasset_in + sale_price + s_gross + borrow_new + emergency_grant
        cash_out_all = (
            c_subs_actual + bills_paid_total + rent_paid_total + comm_prem_paid
            + mort_paid_total_all + cons_paid_total + nonhousing_actual_total
            + train_actual + prev_actual + sale_fee + sell_fee
            + penalty_cash + reb_fee + buy_cash
        )
        cash_out_all = (
            nonhousing_actual_total + bills_paid_total + rent_paid_total + comm_prem_paid
            + mort_paid_total_all + cons_paid_total + train_actual + prev_actual
            + sale_fee + sell_fee + penalty_cash + reb_fee + buy_cash
        )
        c_end_ledger = C0 + cash_in_all - cash_out_all
        cash_audit = np.abs(c_end_ledger - st.cash) + basic_cash_clip_err
        st.audit_cash_err = np.maximum(st.audit_cash_err, cash_audit)

        nw_end_bs = st.cash + V_end + st.house_value + R_end - (M_end + MA_end) - D_end - bill_arr_end - rent_arr_end
        econ_in = (
            net_wage_total + pension_total + ui_benefit_total + dibao + gov_caregiver_comp + emergency_grant
            + pub_med_pay_total + gov_med_relief_total + gov_care_subsidy + gov_mort_sub
            + comm_approved_total + cash_interest
        )
        econ_exp = (
            gross_med + gross_formal_care + res_prem_due + maint_due + nonhousing_actual_total
            + train_actual + prev_actual + comm_prem_paid + rent_due + I_m_gross + I_c
            + sale_fee + penalty_cash + buy_fee + sell_fee + reb_fee + moving_cost
        )
        d_nw_accrual = econ_in - econ_exp + inv_gain + house_price_effect
        st.nw_accrued = st.nw_accrued + d_nw_accrual
        nw_audit = np.abs(nw_end_bs - st.nw_accrued)
        st.audit_nw_err = np.maximum(st.audit_nw_err, nw_audit)

        stock_floor_viol = np.minimum.reduce([
            st.cash, V_eq_end, V_bond_end, st.house_value, R_end, M_end, MA_end, D_end, bill_arr_end, rent_arr_end,
        ])
        st.audit_nonnegative_err = np.maximum(st.audit_nonnegative_err, np.maximum(0.0, -stock_floor_viol))

        # 14. Welfare, QALYs, WHO catastrophic health expenditure and distress accumulators.
        months_from_start = st.discount_time_years
        w_disc = np.power(1.0 + cfg.discount_annual, -months_from_start)
        st.discount_time_years += 1.0 / 12.0

        housing_service = np.where(renter_after_sale, rent_due, j.imputed_rent_annual_rate * H_after_house / 12.0)
        consumption_welfare_hh = nonhousing_actual_total + housing_service
        c_ref_hh = 1.3 * equiv_scale * st.per_equiv_consumption * cpi
        downside_gap = np.maximum(0.0, c_ref_hh - consumption_welfare_hh)
        cons_welfare_val = consumption_welfare_hh - (cfg.crra_gamma / (2.0 * np.maximum(c_ref_hh, 1.0))) * downside_gap**2

        q_weights = QALY_WEIGHTS[new_h]
        qaly_loss_units = np.sum(st.member_active * (1.0 - q_weights), axis=1)  # includes 1.0 for each deceased active member
        qaly_cost_month = qaly_loss_units * (self.qaly_value_cny / 12.0)
        w_flow = cons_welfare_val - qaly_cost_month
        st.welfare_pv += w_disc * w_flow
        st.pv_consumption_total += w_disc * consumption_welfare_hh
        st.pv_equiv_scale += w_disc * equiv_scale
        st.pv_qaly_cost += w_disc * qaly_cost_month

        unpaid_mort_shortfall = np.maximum(0.0, due_mort_budget - mort_paid_reg_total)
        unpaid_mort_ratio = unpaid_mort_shortfall / np.maximum(due_mort_budget, 1.0)
        rent_short_ratio = np.maximum(0.0, rent_due - rent_paid_basic) / np.maximum(rent_due, 1.0)
        st.mortgage_delinq_streak = np.where(
            (M_1 > 10.0) & (due_mort_budget > 1.0) & (unpaid_mort_shortfall > 0.15 * due_mort_budget),
            st.mortgage_delinq_streak + 1.0, np.maximum(0.0, st.mortgage_delinq_streak - 1.0),
        )
        st.rent_delinq_streak = np.where(
            renter_after_sale & (rent_short_ratio > 0.15), st.rent_delinq_streak + 1.0, np.maximum(0.0, st.rent_delinq_streak - 1.0)
        )
        # Delinquent mortgage payments not covered by cash remain in M/MA; record unpaid treatment feedback on health.
        unpaid_med_new = np.maximum(0.0, med_bill_hh_net - bills_paid_basic * (med_bill_hh_net / np.maximum(new_l_bills, 1.0)))
        med_unpaid_frac = np.clip(unpaid_med_new / np.maximum(med_bill_hh_net, 1.0), 0.0, 1.0)
        st.unpaid_treatment_ratio = np.clip(
            st.unpaid_treatment_ratio + (0.35 * np.sum((med_unpaid_frac[:, None] > 0.2) & acute, axis=1) / np.maximum(alive_now.sum(axis=1), 1) * 4.0)[:, None],
            0.0, 1.0,
        )

        st.consec_sub_shortfall = np.where(sub_short_ratio > 0.08, st.consec_sub_shortfall + 1.0, 0.0)
        st.max_consec_sub_shortfall = np.maximum(st.max_consec_sub_shortfall, st.consec_sub_shortfall)
        st.months_sub_shortfall += (sub_shortfall > 0.03 * ess_nonhousing_sub).astype(float)

        maxed_credit = (D_end > 0.96 * np.maximum(credit_limit_eff * params[:, pidx["credit_access_limit"]], 1.0)) & (credit_limit_eff > 0)
        heavy_arrears = (bill_arr_end + rent_arr_end + MA_end) > (1.5 * np.maximum(income_now_cash, ref_norm_income * 0.5))
        distress_now = (st.consec_sub_shortfall >= 3.0) | invol_foreclose | (maxed_credit & heavy_arrears)
        newly_distressed = distress_now & ~st.distress_ever
        st.distress_ever = st.distress_ever | distress_now
        st.distress_months_count += distress_now.astype(float)

        # Acute financial hardship & catastrophe deadweight loss (monthly CNY flow).
        # Routine medical OOP and formal care bills are NOT added linearly here: they are ordinary
        # consumption components already deducted in utility u(c) and the balance sheet; adding
        # them linearly would double-penalize chosen care and dominate CVaR with a policy-insensitive floor.
        # Instead we count: (i) unmet subsistence food/housing/bills, (ii) forced-sale foreclosure discount
        # loss, (iii) eviction displacement cost, (iv) catastrophic medical OOP above 10% of after-tax income
        # (relative to subsistence floor when income is zero), and (v) involuntary policy lapse disruption.
        income_for_che = np.maximum(net_wage_total + pension_total + ui_benefit_total + dibao, ess_nonhousing_sub)
        che_excess_month = np.maximum(0.0, med_oop_econ_month - 0.10 * income_for_che)
        hardship_month_loss = (
            20.0 * sub_shortfall
            + 2.0 * che_excess_month
            + invol_foreclose.astype(float) * np.maximum(0.15 * H_market, 20_000.0)
            + evict_now.astype(float) * 3.0 * rent_due
            + lapse_flag.astype(float) * (0.2 * ref_gross_base)
        )
        st.hardship_loss_pv += w_disc * hardship_month_loss

        prem_paid_total = comm_prem_paid + res_prem_due  # resident premium accrued & in bill liability; report statutory obligation
        st.pv_premiums += w_disc * (comm_prem_paid + res_prem_due)
        st.sum_premiums_paid += (comm_prem_paid + res_prem_due)
        st.pv_medical_oop_econ += w_disc * med_oop_econ_month
        st.sum_medical_oop_econ += med_oop_econ_month
        st.sum_gross_medical += gross_med
        st.pv_comm_approved += w_disc * comm_approved_total
        st.pv_claims_received += w_disc * claims_settled
        policy_fiscal_month = ui_incremental_total + gov_med_relief_total + gov_care_subsidy + gov_caregiver_comp + gov_mort_sub
        st.pv_policy_fiscal_cost += w_disc * policy_fiscal_month
        st.pv_total_public_spending += w_disc * (pub_med_pay_total + pension_total + ui_benefit_total + dibao + policy_fiscal_month + emergency_grant)
        st.sum_emergency_grant += emergency_grant
        st.pv_training += w_disc * train_actual
        st.pv_prevention += w_disc * prev_actual
        st.pv_net_labor_income += w_disc * np.maximum(net_wage_total, 0.0)
        st.pv_aftertax_income += w_disc * np.maximum(net_wage_total + pension_total + ui_benefit_total, 0.0)
        st.claim_delay_weighted_sum += comm_approved_total * W_eff
        st.claim_approved_weight += comm_approved_total

        st.months_observed += 1.0
        st.person_months_alive += np.sum(alive_now, axis=1)
        st.qaly_person_months += np.sum(alive_now * q_weights, axis=1)
        st.unemployed_worker_months += np.sum((~st.employed) & working_age & alive_now[:, :2], axis=1)
        st.informal_care_hours_sum += np.minimum(informal_hours_total, 220.0)
        st.acute_event_count += np.sum(acute, axis=1)
        st.chronic_onset_count += np.sum(chronic_onset, axis=1)
        st.member_death_count += np.sum(died, axis=1)

        st.year_oop += med_oop_econ_month
        st.year_cons += consumption_welfare_hh
        if (t_abs + 1) % 12 == 0:
            che_hit = st.year_oop > 0.10 * np.maximum(st.year_cons, 1.0)
            st.che_years_hit += (che_hit & alive_now.any(axis=1)).astype(float)
            st.che_years_observed += alive_now.any(axis=1).astype(float)
            st.year_oop[:] = 0.0
            st.year_cons[:] = 0.0

        # Update contract tenure counters and mortgage seasoning.
        st.med_plan_tenure = np.where(st.active_med_plan > 0, st.med_plan_tenure + 1.0, 0.0)
        st.ci_tenure = np.where(st.ci_sum > 0, st.ci_tenure + 1.0, 0.0)
        st.life_tenure = np.where(st.life_sum > 0, st.life_tenure + 1.0, 0.0)

        # Record prior training intensity for next month's human-capital formation.
        st.prev_training_intensity = (train_actual / np.maximum(ref_gross_base, 1.0)).copy()
        st.prev_prevention_intensity = (prev_actual / np.maximum(ref_gross_base, 1.0)).copy()

        st.min_real_nw = np.minimum(st.min_real_nw, nw_end_bs / cpi)

        if trajectory_sink is not None:
            traj_values = {
                "cash": st.cash, "investments": V_end, "net_worth": nw_end_bs, "house_value": st.house_value,
                "mortgage": M_end + MA_end, "consumer_debt": D_end, "pending_claims": R_end,
                "consumption": consumption_welfare_hh, "sub_shortfall": sub_shortfall,
                "med_oop": med_oop_econ_month, "premiums": comm_prem_paid + res_prem_due,
                "claim_delay": W_eff, "unemployed_adults": np.sum((~st.employed) & alive_now[:, :2], axis=1),
                "health_mean": np.sum(np.where(alive_now, q_weights, 0.0), axis=1) / np.maximum(st.member_active.sum(axis=1), 1),
                "med_plan": st.active_med_plan.astype(float), "cpi": cpi, "policy_rate": y_new[:, 2], "inflation": y_new[:, 0],
                "policy_fiscal_cost": policy_fiscal_month, "stress_flag": distress_now.astype(float),
                # Unconstrained economic demand/obligation streams for two-stage stochastic programming.
                "cash_income_due": net_wage_total + ui_benefit_total + pension_total + dibao + gov_caregiver_comp,
                "claims_cash_in": claims_settled,
                "med_bill_hh_net": med_bill_hh_net,
                "care_bill_hh": care_bill_hh,
                "mort_due": due_mort_budget,
                "comm_prem_due": comm_prem_due,
                "living_subs_plan": ess_nonhousing_sub,
                "living_flex_plan": c_flex_base + edu_plan,
                "rent_due_stream": rent_due,
                "port_return_m": (E_pre + B_pre) / np.maximum(E0 + B0, 1.0) - 1.0,
                "comm_approved_m": comm_approved_total,
            }
            for k, arr in traj_values.items():
                trajectory_sink.setdefault(k, []).append(arr.copy())

    def clone_state(self, st: TwinState) -> TwinState:
        return st.clone()

    def take_state(self, st: TwinState, indices: np.ndarray) -> TwinState:
        return st.take(indices)

    # ----------------------- rollout & batch evaluation -----------------------

    def rollout(
        self,
        params: np.ndarray,
        bank: ScenarioBank,
        scen_idx: np.ndarray | None = None,
        env: PublicPolicyEnv | None = None,
        initial_state: TwinState | None = None,
        archetype_ids: np.ndarray | None = None,
        months: int | None = None,
        start_month: int = 0,
        record_trajectories: bool = False,
        trajectory_subset: int = 24,
        fork_lookahead: bool = False,
        apply_candidate_initial_contracts: bool = False,
        struct_rows: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Simulate paths with per-row private policy parameters and common-random-number bank indexing."""
        pmat = np.asarray(params, dtype=float)
        if pmat.ndim == 1:
            pmat = np.tile(pmat[None, :], (bank.S if scen_idx is None else len(scen_idx), 1))
        n = pmat.shape[0]
        L = int(months or self.cfg.months)
        if start_month + 0 > bank.T and months is None:
            L = bank.T - start_month
        if t_out_of_range(start_month, L, bank.T) and months is not None:
            raise ValueError(f"Requested bank indices exceed bank.T={bank.T}: start={start_month}, L={L}")

        if initial_state is None:
            st = self.make_initial_state(n, archetype_ids=archetype_ids, initial_policy=pmat)
            if env is not None:
                pass
        else:
            if initial_state.n != n:
                raise ValueError("initial_state path count must match params rows")
            st = self.clone_state(initial_state)
            if apply_candidate_initial_contracts:
                self._apply_initial_contracts(st, pmat)
            if fork_lookahead:
                st = st.reset_horizon_accumulators()

        if scen_idx is None:
            sidx = np.arange(n, dtype=int) % bank.S
        else:
            sidx = np.asarray(scen_idx, dtype=int).ravel()
            if len(sidx) != n:
                raise ValueError("scen_idx must have length n")
            sidx = np.mod(sidx, bank.S)

        traj: dict[str, list[np.ndarray]] | None = {} if record_trajectories else None
        for t_local in range(L):
            self.step_month(st, pmat, bank, sidx, t_local, start_month + t_local, env=env, trajectory_sink=traj, struct=struct_rows)

        return self._summarize(st, record_trajectories=record_trajectories, trajectory_sink=traj, trajectory_subset=trajectory_subset, months_run=L)

    def _summarize(
        self,
        st: TwinState,
        record_trajectories: bool = False,
        trajectory_sink: dict[str, list[np.ndarray]] | None = None,
        trajectory_subset: int = 24,
        months_run: int | None = None,
    ) -> dict[str, np.ndarray]:
        # Exact monthly annuity discount factor over months_run periods (all paths share discount clock).
        L_run = int(months_run) if months_run is not None else int(round(float(np.mean(st.discount_time_years)) * 12.0))
        L_run = max(L_run, 1)
        annuity = max(annuity_factor_months(L_run, self.cfg.discount_annual), 1e-6)
        disc_units_vec = np.full(st.n, annuity, dtype=float)

        nw_end = st.cash + st.V_eq + st.V_bond + st.house_value + st.pending_claims - (st.mortgage_principal + st.mortgage_arrears) - st.consumer_debt - st.bill_arrears - st.rent_arrears
        cpi_end = np.maximum(st.cpi_index, 1e-9)
        bequest_pv = self.cfg.bequest_weight * np.power(1.0 + self.cfg.discount_annual, -st.discount_time_years) * np.maximum(nw_end, 0.0)
        welfare_pv_total = st.welfare_pv + bequest_pv
        welfare_monthly_eq = welfare_pv_total / disc_units_vec
        initial_members = np.maximum(st.member_active.sum(axis=1).astype(float), 1.0)
        avg_members = np.maximum(st.person_months_alive / np.maximum(st.months_observed, 1.0), 1.0)

        out = {
            "welfare_pv": welfare_pv_total,
            "welfare_monthly_eq": welfare_monthly_eq,
            "hardship_loss_pv": st.hardship_loss_pv,
            "hardship_monthly_eq": st.hardship_loss_pv / annuity,
            "distress": st.distress_ever.astype(float),
            "distress_months": st.distress_months_count,
            "terminal_net_worth": nw_end,
            "terminal_net_worth_real": nw_end / cpi_end,
            "min_real_net_worth": st.min_real_nw,
            "mean_c_eq": st.pv_consumption_total / np.maximum(st.pv_equiv_scale, 1e-9),
            "premiums_pv": st.pv_premiums,
            "premiums_to_net_labor": np.clip(st.pv_premiums / np.maximum(st.pv_aftertax_income, 1.0), 0.0, 10.0),
            "pv_net_labor_income": st.pv_net_labor_income,
            "pv_aftertax_income": st.pv_aftertax_income,
            "medical_oop_pv": st.pv_medical_oop_econ,
            "che_rate": st.che_years_hit / np.maximum(st.che_years_observed, 1.0),
            "policy_fiscal_cost_pv": st.pv_policy_fiscal_cost,
            "total_public_spending_pv": st.pv_total_public_spending,
            "sum_medical_oop_econ": st.sum_medical_oop_econ,
            "sum_gross_medical": st.sum_gross_medical,
            "sum_premiums_paid": st.sum_premiums_paid,
            "months_shortfall": st.months_sub_shortfall,
            "max_consec_shortfall": st.max_consec_sub_shortfall,
            "foreclosure_rate": (st.foreclosures > 0).astype(float),
            "eviction_rate": (st.evictions > 0).astype(float),
            "downsize_rate": (st.downsizings > 0).astype(float),
            "lapses_per_hh": st.lapses,
            "foreclosures_count": st.foreclosures,
            "qaly_person_years": st.qaly_person_months / 12.0,
            "qaly_loss_cost_pv": st.pv_qaly_cost,
            "unemployment_rate_worker_months": st.unemployed_worker_months / np.maximum(st.months_observed * np.maximum((st.member_active[:, :2]).sum(axis=1), 1), 1.0),
            "informal_care_hours_per_month": st.informal_care_hours_sum / np.maximum(st.months_observed, 1.0),
            "acute_events_per_hh": st.acute_event_count,
            "chronic_onsets_per_hh": st.chronic_onset_count,
            "member_deaths_per_hh": st.member_death_count,
            "claim_delay_weighted_sum_total": st.claim_delay_weighted_sum,
            "claim_approved_sum_total": st.claim_approved_weight,
            "claim_delay_weighted_months": st.claim_delay_weighted_sum / np.maximum(st.claim_approved_weight, 1.0),
            "claim_delay_population_months": st.claim_delay_weighted_sum / np.maximum(np.maximum(st.claim_approved_weight, 1.0), 1.0),
            "sum_emergency_grant": st.sum_emergency_grant,
            "pending_claims_end": st.pending_claims,
            "liquid_assets_end": st.cash + st.V_eq + st.V_bond,
            "consumer_debt_end": st.consumer_debt,
            "arrears_end": st.bill_arrears + st.rent_arrears + st.mortgage_arrears,
            "audit_cash_err": st.audit_cash_err,
            "audit_nw_err": st.audit_nw_err,
            "audit_nonnegative_err": st.audit_nonnegative_err,
            "audit_max_abs_err": np.maximum(np.maximum(st.audit_cash_err, st.audit_nw_err), st.audit_nonnegative_err),
        }
        # Zero-approval paths should report typical baseline delay rather than NaN/infinite placeholder.
        no_approval = st.claim_approved_weight <= 0
        out["claim_delay_weighted_months"][no_approval] = 1.2
        # Training and skill end levels for behavioral diagnostics.
        out["skill_mean"] = np.mean(st.skill, axis=1)
        out["policy_fiscal_cost_per_month_eq"] = st.pv_policy_fiscal_cost / disc_units_vec

        if record_trajectories and trajectory_sink:
            sub = np.arange(min(trajectory_subset, st.n))
            out["traj"] = {k: np.stack(v, axis=1)[sub, :] for k, v in trajectory_sink.items()}
        return out

    def evaluate_param_sets(
        self,
        param_unit_matrix: np.ndarray,
        bank: ScenarioBank,
        S_scen_per_set: int = 64,
        env_unit_or_matrix: np.ndarray | None = None,
        archetype_mode: str = "mixed",
        chunk_rows: int = 8_192,
        seed: int = 777,
        horizon_months: int | None = None,
    ) -> np.ndarray:
        """Evaluate P parameter sets on common S_scen_per_set scenarios in bounded-memory vectorized chunks.

        Used by Morris/Sobol sensitivity and surrogate-free global robustness analysis.
        Returns matrix (P, n_metrics) for standardized metrics plus column names in ``last_metric_names``.
        """
        from .policies import decode_policy_matrix

        X = np.atleast_2d(param_unit_matrix)
        P = X.shape[0]
        decoded = decode_policy_matrix(X)
        S = min(S_scen_per_set, bank.S)
        base_scen_idx = np.arange(S, dtype=int)
        rng = np.random.default_rng(seed)
        arch_choices = rng.integers(0, self.k_arch, size=P * S) if archetype_mode == "mixed" else np.full(P * S, 0, dtype=int)

        # Full path set size P*S processed in chunks of complete parameter sets so reshape stays aligned.
        sets_per_chunk = max(1, chunk_rows // S)
        rows_per_chunk = sets_per_chunk * S
        collected: list[np.ndarray] = []
        metric_names: list[str] | None = None
        for start_set in range(0, P, sets_per_chunk):
            end_set = min(start_set + sets_per_chunk, P)
            p_chunk = np.repeat(decoded[start_set:end_set], S, axis=0)
            # CRN ordering: within each parameter set, S scenarios in fixed order; scenario assignment fixed across chunks.
            s_idx = np.tile(base_scen_idx, end_set - start_set)
            arch_chunk = arch_choices[start_set * S : end_set * S]
            env_chunk = None
            if env_unit_or_matrix is not None:
                em = np.asarray(env_unit_or_matrix)
                env_rows = np.repeat(em[start_set:end_set] if em.shape[0] == P else em[:1], S, axis=0)
                env_chunk = PublicPolicyEnv.stack_options(env_rows.ravel().astype(int))
            res = self.rollout(
                p_chunk, bank, scen_idx=s_idx, archetype_ids=arch_chunk,
                env=env_chunk, months=horizon_months,
            )
            # Aggregate to mean per parameter set.
            keys = ["welfare_monthly_eq", "hardship_loss_pv", "distress", "terminal_net_worth_real", "medical_oop_pv", "che_rate", "premiums_to_net_labor", "foreclosure_rate", "lapses_per_hh", "min_real_net_worth"]
            arr = np.column_stack([np.mean(res[k].reshape(end_set - start_set, S), axis=1) for k in keys])
            metric_names = keys
            collected.append(arr)
        self.last_metric_names = metric_names or []
        return np.vstack(collected)


# Structural uncertainty ranges corresponding to unit-cube coordinates in [0,1]^10.
STRUCT_PARAM_SPECS: tuple[tuple[str, float, float, str], ...] = (
    ("job_separation_hazard_mult", 0.50, 1.80, "失业/工作中断 hazard 倍率"),
    ("reemployment_hazard_mult", 0.50, 1.60, "再就业 hazard 倍率"),
    ("acute_hospitalization_mult", 0.60, 1.60, "急性住院发生 hazard 倍率"),
    ("chronic_progression_mult", 0.60, 1.60, "慢病发生与失能进展倍率"),
    ("medical_severity_scale_mult", 0.60, 1.80, "住院费用重尾尺度倍率"),
    ("formal_care_price_mult", 0.60, 1.60, "正式照护市场价格倍率"),
    ("equity_annual_return_shift", -0.05, 0.05, "权益资产年化超额收益偏移"),
    ("housing_annual_return_shift", -0.06, 0.04, "住房价格年化超额收益偏移"),
    ("claim_settlement_delay_mult", 0.60, 2.50, "商业保险理赔结算延迟倍率"),
    ("premium_loading_mult", 0.70, 1.60, "商业保险保费附加费率倍率"),
)


def decode_struct_unit(u: np.ndarray) -> np.ndarray:
    arr = np.asarray(u, dtype=float)
    scalar = arr.ndim == 1
    a2 = np.atleast_2d(arr)
    out = np.empty_like(a2)
    for j, (_, lo, hi, _) in enumerate(STRUCT_PARAM_SPECS):
        out[:, j] = lo + (hi - lo) * np.clip(a2[:, j], 0.0, 1.0)
    return out[0] if scalar else out


def evaluate_joint_unit_sets(
    twin: HouseholdTwin,
    x_joint_unit: np.ndarray,
    bank: ScenarioBank,
    S_scen: int = 64,
    horizon_months: int | None = None,
    sets_per_chunk: int = 32,
    archetype_id: int | None = 3,
) -> dict[str, np.ndarray]:
    """Direct (surrogate-free) evaluation of joint private+structural parameter sets on CRN bank.

    Initial contracts at t=0 are underwritten according to each candidate's insurance policy
    vector (term life/CI/DI sums assured are fixed at inception, so they must reflect the candidate
    to measure their sensitivity). Archetype composition per scenario slot is held fixed across
    all parameter sets for exact common-random-number pairing.

    Returns per-set arrays (P,) for expected distress, expected welfare, expected hardship loss
    and tail CVaR95 of monthly-equivalent acute hardship loss across the S_scen scenario paths.
    """
    from .policies import decode_policy_matrix
    from .metrics import cvar_upper

    X = np.atleast_2d(np.asarray(x_joint_unit, dtype=float))
    P = X.shape[0]
    dp = decode_policy_matrix(X[:, :14])
    ds = decode_struct_unit(X[:, 14:24])
    S = min(S_scen, bank.S)
    L = int(horizon_months or twin.cfg.months)
    slot_arch = np.full(S, int(archetype_id), dtype=int) if archetype_id is not None else (np.arange(S) % twin.k_arch)
    s_idx = np.arange(S, dtype=int)
    # Build ONE reference initial population of S families and replicate its exact rows across
    # all candidate blocks. Together with per-field sub-seeded make_initial_state, this makes
    # every candidate face identical initial health/frailty/wages/balance sheets and identical
    # bank shocks (exact CRN), and results are strictly invariant to chunk size and batch order.
    base_init = twin.make_initial_state(S, archetype_ids=slot_arch)

    out_dist = np.empty(P)
    out_welf = np.empty(P)
    out_hard = np.empty(P)
    out_cvar = np.empty(P)
    max_audit = 0.0
    for start in range(0, P, sets_per_chunk):
        end = min(P, start + sets_per_chunk)
        ps = end - start
        pmat = np.repeat(dp[start:end], S, axis=0)
        smat = np.repeat(ds[start:end], S, axis=0)
        init_rows = base_init.take(np.tile(s_idx, ps))
        res = twin.rollout(
            pmat, bank, scen_idx=np.tile(s_idx, ps),
            initial_state=init_rows, months=L, start_month=0,
            struct_rows=smat, apply_candidate_initial_contracts=True,
        )
        out_dist[start:end] = res["distress"].reshape(ps, S).mean(axis=1)
        out_welf[start:end] = res["welfare_monthly_eq"].reshape(ps, S).mean(axis=1)
        hard_m = res["hardship_monthly_eq"].reshape(ps, S)
        out_hard[start:end] = hard_m.mean(axis=1)
        out_cvar[start:end] = cvar_upper(hard_m, alpha=0.95, axis=1)
        max_audit = max(max_audit, float(res["audit_max_abs_err"].max()))
    return {
        "distress": out_dist, "welfare": out_welf, "hardship_mean": out_hard, "hardship_cvar95": out_cvar,
        "audit_max": np.full(P, max_audit),
    }


def annuity_factor_months(months: int, discount_annual: float) -> float:
    t = np.arange(max(int(months), 1), dtype=float)
    return float(np.sum((1.0 + discount_annual) ** (-t / 12.0)))


def t_out_of_range(start: int, L: int, bank_T: int) -> bool:
    # Twin indexes t_bank from 0..L-1 whenever start_month refers to age offset in lookahead or slice offset;
    # callers passing bank slices for MPC can pass sliced bank views. For standard full runs start=0.
    return start < 0 or L < 0 or L > bank_T


_MP_EVAL_CTX: dict[str, Any] = {}


def _mp_eval_init(twin, bank, S_scen: int, L: int, archetype_id: int | None, sets_per_chunk: int) -> None:
    _MP_EVAL_CTX["args"] = (twin, bank, S_scen, L, archetype_id, sets_per_chunk)


def _mp_eval_chunk(X_sub: np.ndarray) -> dict[str, np.ndarray]:
    twin, bank, S_scen, L, arch_id, psc = _MP_EVAL_CTX["args"]
    return evaluate_joint_unit_sets(twin, X_sub, bank, S_scen=S_scen, horizon_months=L, sets_per_chunk=psc, archetype_id=arch_id)


def parallel_evaluate_joint_unit_sets(
    twin: HouseholdTwin,
    x_joint_unit: np.ndarray,
    bank: ScenarioBank,
    S_scen: int = 64,
    horizon_months: int | None = None,
    sets_per_chunk: int = 16,
    archetype_id: int | None = None,
    n_jobs: int = 1,
) -> dict[str, np.ndarray]:
    """Multiprocess evaluation across parameter sets using fork copy-on-write sharing.

    Bit-for-bit identical to sequential chunk evaluation (already verified for prefix,
    chunk-size and permutation invariance) and scales near-linearly with CPU cores.
    """
    X = np.asarray(x_joint_unit, dtype=float)
    P = X.shape[0]
    import multiprocessing as mp

    n_cores = os.cpu_count() or 1
    jobs = max(1, min(int(n_jobs), n_cores, max(1, P // max(sets_per_chunk, 8))))
    if jobs <= 1 or "fork" not in mp.get_all_start_methods():
        return evaluate_joint_unit_sets(
            twin, X, bank, S_scen=S_scen, horizon_months=horizon_months,
            sets_per_chunk=sets_per_chunk, archetype_id=archetype_id,
        )
    L = int(horizon_months or twin.cfg.months)
    # Partition into ~2 blocks per worker for load balancing; each block evaluated internally in small CRN chunks.
    n_blocks = max(jobs, min(4 * jobs, max(jobs, P // (sets_per_chunk * 4))))
    edges = np.linspace(0, P, n_blocks + 1, dtype=int)
    blocks = [X[edges[i]:edges[i + 1]] for i in range(n_blocks) if edges[i + 1] > edges[i]]
    ctx = mp.get_context("fork")
    with ctx.Pool(
        processes=jobs, initializer=_mp_eval_init,
        initargs=(twin, bank, S_scen, L, archetype_id, sets_per_chunk),
    ) as pool:
        parts = pool.map(_mp_eval_chunk, blocks, chunksize=1)
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
