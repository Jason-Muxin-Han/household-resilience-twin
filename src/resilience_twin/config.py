"""Model configuration, institutional parameters and household archetypes.

Monetary amounts are in current CNY unless explicitly stated. Rates stored in state
vectors are decimals (0.03 = 3%). Public-institution parameters follow mainland
China urban institutional rules circa 2023-2025; they are transparent modelling
approximations, not legal or actuarial quotations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

M_MAX = 9  # slots: 0-1 adults, 2-4 children, 5-8 four parents/elders
W_SLOTS = 2
CHILD_SLOTS = (2, 3, 4)
ELDER_SLOTS = (5, 6, 7, 8)


@dataclass(frozen=True)
class PublicHealthTier:
    """Basic public medical insurance parameters before calibration adjustment."""

    name: str
    deductible_inpatient: float
    coinsurance_inpatient: float
    coinsurance_outpatient: float
    cap_inpatient: float
    covered_share_inpatient: float
    covered_share_outpatient: float
    outpatient_monthly_cap: float
    premium_monthly: float  # resident contribution paid by household; 0 if payroll-funded


PUBLIC_HEALTH_TIERS = (
    PublicHealthTier("职工基本医保(在职/领金期)", 1200.0, 0.14, 0.42, 450_000.0, 0.88, 0.78, 4000.0, 0.0),
    PublicHealthTier("城乡居民基本医保", 500.0, 0.32, 0.52, 250_000.0, 0.80, 0.68, 2200.0, 52.0),
)


@dataclass(frozen=True)
class CommercialMedicalPlan:
    name: str
    deductible_annual: float
    coinsurance: float
    cap_annual: float
    residual_coverage_share: float
    premium_age35_monthly: float
    general_waiting_months: int


COMMERCIAL_MEDICAL_PLANS = (
    CommercialMedicalPlan("无商业医疗险", 0.0, 1.0, 0.0, 0.0, 0.0, 0),
    CommercialMedicalPlan("高额免赔补充医疗(百万医疗型)", 12_000.0, 0.25, 2_000_000.0, 0.80, 26.0, 1),
    CommercialMedicalPlan("中端补充医疗", 5_000.0, 0.15, 3_000_000.0, 0.90, 54.0, 1),
    CommercialMedicalPlan("低免赔高覆盖补充医疗", 1_000.0, 0.05, 5_000_000.0, 0.95, 118.0, 1),
)


@dataclass(frozen=True)
class Jurisdiction:
    code: str = "CN_URBAN"
    currency: str = "CNY"
    # China individual income tax comprehensive income brackets (annual, nominal).
    tax_thresholds: tuple[float, ...] = (0.0, 36_000.0, 144_000.0, 300_000.0, 420_000.0, 660_000.0, 960_000.0)
    tax_rates: tuple[float, ...] = (0.03, 0.10, 0.20, 0.25, 0.30, 0.35, 0.45)
    basic_tax_deduction_monthly: float = 5_000.0
    child_special_deduction_monthly: float = 2_000.0  # 2023+ standard, per child
    elder_special_deduction_cap_monthly: float = 1_500.0  # non-only-child allocation assumption
    # Employee payroll social insurance: pension 8% + medical 2% + unemployment 0.5%.
    employee_social_rate: float = 0.105
    gig_social_rate: float = 0.20  # voluntary flexible-employment pension+medical contribution approximation
    social_avg_wage_monthly: float = 9_200.0  # indexed by CPI and real wage growth
    social_contrib_cap_multiple: float = 3.0
    social_contrib_floor_multiple: float = 0.6
    pension_replacement_rate: float = 0.44
    pension_min_months: int = 180
    ui_replacement_rate: float = 0.45
    ui_moral_hazard_elasticity: float = 0.18
    ui_max_months: int = 18
    ui_eligibility_contrib_months: int = 12
    ui_medical_premium_covered: bool = True  # UI fund pays employee medical contribution during receipt
    dibao_per_equiv_monthly: float = 1_050.0  # urban subsistence allowance scale, indexed by CPI
    dibao_asset_test_multiple: float = 3.0  # liquid financial assets below multiple of monthly allowance base
    mortgage_reference_spread: float = 0.012  # mortgage reference spread above policy-rate anchor
    consumer_credit_spread: float = 0.115  # unsecured credit APR spread above policy rate
    consumer_credit_limit_income_mult: float = 4.5  # approved limit as multiple of monthly household gross income
    mortgage_liquidation_discount: float = 0.13
    mortgage_selling_cost_rate: float = 0.025
    prepayment_penalty_years: int = 3
    prepayment_penalty_rate: float = 0.01
    investment_transaction_cost: float = 0.003
    imputed_rent_annual_rate: float = 0.024
    health_excess_inflation: float = 0.025  # medical trend minus CPI trend
    # Health economics threshold: value of a statistical QALY as multiple of GDP per capita.
    qaly_value_gdp_pc_mult: float = 1.5


@dataclass(frozen=True)
class InsurancePricing:
    premium_load: float = 0.22
    medical_age_slope: float = 0.034
    ci_base_annual_rate_age35: float = 0.0028
    ci_age_slope: float = 0.068
    ci_max_entry_age: int = 58
    ci_waiting_months: int = 3
    ci_survival_clause_months: int = 3
    life_base_annual_rate_age35: float = 0.00085
    life_age_slope: float = 0.078
    life_expiry_age: float = 65.0
    life_waiting_months: int = 1
    di_monthly_rate_on_monthly_benefit: float = 0.020
    di_age_slope: float = 0.045
    di_elimination_months: int = 6
    di_benefit_end_age: float = 65.0
    underwriting_switch_load: float = 0.28  # health load when plan/cover changes under chronic illness


@dataclass(frozen=True)
class ArchetypeSpec:
    key: str
    name_cn: str
    description: str
    adult_active: tuple[int, int]
    adult_ages: tuple[float, float]
    adult_base_wages: tuple[float, float]
    gig: tuple[int, int]
    formal_public_medical: tuple[int, int]
    retirement_ages: tuple[float, float]
    child_ages: tuple[float, float, float]
    elder_ages: tuple[float, float, float, float]
    elder_cost_shares: tuple[float, float, float, float]
    cash: float
    invest: float
    house_value: float
    mortgage_balance: float
    mortgage_rate_initial: float
    mortgage_months_left: float
    variable_rate_share: float
    consumer_debt: float
    monthly_rent: float
    per_equiv_consumption: float
    risk_frailty_shift: float = 0.0

    @property
    def member_active_tuple(self) -> tuple[int, ...]:
        return (
            1,
            int(self.adult_active[1]),
            *(1 if a > 0 else 0 for a in self.child_ages),
            *(1 if a > 0 else 0 for a in self.elder_ages),
        )

    def initial_ages_array(self) -> tuple[float, ...]:
        return tuple(self.adult_ages) + tuple(self.child_ages) + tuple(self.elder_ages)


ARCHETYPES: tuple[ArchetypeSpec, ...] = (
    ArchetypeSpec(
        key="young_mortgage",
        name_cn="城市青年首套房家庭",
        description="30岁前后双职工、一名幼儿、较高房贷余额，收入尚可但流动性缓冲有限。",
        adult_active=(1, 1), adult_ages=(29, 28), adult_base_wages=(15_500, 11_500),
        gig=(0, 0), formal_public_medical=(1, 1), retirement_ages=(63, 58),
        child_ages=(2, 0, 0), elder_ages=(0, 0, 0, 0), elder_cost_shares=(0, 0, 0, 0),
        cash=185_000, invest=95_000, house_value=2_450_000, mortgage_balance=1_420_000,
        mortgage_rate_initial=0.033, mortgage_months_left=300, variable_rate_share=0.85,
        consumer_debt=18_000, monthly_rent=0.0, per_equiv_consumption=3_300,
    ),
    ArchetypeSpec(
        key="sandwich",
        name_cn="二孩四老夹心层家庭",
        description="双职工养育两个孩子并分担四位父母医疗照护，照护与收入中断高度耦合。",
        adult_active=(1, 1), adult_ages=(38, 36), adult_base_wages=(21_000, 15_500),
        gig=(0, 0), formal_public_medical=(1, 1), retirement_ages=(63, 58),
        child_ages=(8, 4, 0), elder_ages=(70, 72, 71, 74), elder_cost_shares=(0.36, 0.36, 0.36, 0.36),
        cash=540_000, invest=380_000, house_value=4_200_000, mortgage_balance=1_850_000,
        mortgage_rate_initial=0.0345, mortgage_months_left=260, variable_rate_share=0.85,
        consumer_debt=25_000, monthly_rent=0.0, per_equiv_consumption=3_850, risk_frailty_shift=0.1,
    ),
    ArchetypeSpec(
        key="single_gig_parent",
        name_cn="灵活就业单亲带娃家庭",
        description="单收入、自雇波动、居民医保、租房与 childcare/照护双重压力。",
        adult_active=(1, 0), adult_ages=(34, 34), adult_base_wages=(12_500, 0),
        gig=(1, 0), formal_public_medical=(0, 0), retirement_ages=(63, 58),
        child_ages=(6, 0, 0), elder_ages=(68, 0, 0, 0), elder_cost_shares=(0.40, 0, 0, 0),
        cash=95_000, invest=32_000, house_value=0, mortgage_balance=0,
        mortgage_rate_initial=0.0, mortgage_months_left=0, variable_rate_share=0.0,
        consumer_debt=48_000, monthly_rent=3_200, per_equiv_consumption=2_950, risk_frailty_shift=0.15,
    ),
    ArchetypeSpec(
        key="high_ltv_gig",
        name_cn="高杠杆新市民家庭",
        description="自雇主业+兼职副业的年轻家庭，LTV高、消费信贷使用较多、收入与房价尾部风险同向。",
        adult_active=(1, 1), adult_ages=(31, 29), adult_base_wages=(14_000, 7_800),
        gig=(1, 0), formal_public_medical=(0, 1), retirement_ages=(63, 58),
        child_ages=(1, 0, 0), elder_ages=(66, 69, 0, 0), elder_cost_shares=(0.20, 0.20, 0, 0),
        cash=78_000, invest=42_000, house_value=2_050_000, mortgage_balance=1_640_000,
        mortgage_rate_initial=0.033, mortgage_months_left=320, variable_rate_share=0.90,
        consumer_debt=62_000, monthly_rent=0.0, per_equiv_consumption=3_000, risk_frailty_shift=0.2,
    ),
    ArchetypeSpec(
        key="near_retirement_care",
        name_cn="临近退休与高龄照护家庭",
        description="临近退休、慢病概率上升、仍需赡养80岁以上父母，剩余房贷与养老储备争夺流动性。",
        adult_active=(1, 1), adult_ages=(57, 55), adult_base_wages=(18_000, 10_500),
        gig=(0, 0), formal_public_medical=(1, 1), retirement_ages=(63, 58),
        child_ages=(0, 0, 0), elder_ages=(82, 84, 0, 0), elder_cost_shares=(0.50, 0.50, 0, 0),
        cash=690_000, invest=920_000, house_value=3_100_000, mortgage_balance=480_000,
        mortgage_rate_initial=0.036, mortgage_months_left=78, variable_rate_share=0.6,
        consumer_debt=10_000, monthly_rent=0.0, per_equiv_consumption=3_700, risk_frailty_shift=0.15,
    ),
    ArchetypeSpec(
        key="affluent_dual",
        name_cn="高收入双职工资产较厚家庭",
        description="收入与金融资产较高，仍需评估大额责任风险、资产波动与照护替代成本。",
        adult_active=(1, 1), adult_ages=(42, 40), adult_base_wages=(36_000, 28_000),
        gig=(0, 0), formal_public_medical=(1, 1), retirement_ages=(63, 58),
        child_ages=(12, 9, 0), elder_ages=(74, 76, 0, 0), elder_cost_shares=(0.25, 0.25, 0, 0),
        cash=1_500_000, invest=3_200_000, house_value=6_500_000, mortgage_balance=1_200_000,
        mortgage_rate_initial=0.032, mortgage_months_left=210, variable_rate_share=0.8,
        consumer_debt=0.0, monthly_rent=0.0, per_equiv_consumption=4_600, risk_frailty_shift=-0.05,
    ),
    ArchetypeSpec(
        key="formal_renter_new_citizen",
        name_cn="正式就业租房新市民家庭",
        description="参加职工社保与公积金体系外租房的青年双职工、一名婴幼儿、无房产；是失业保障与医疗减负的直接目标群体。",
        adult_active=(1, 1), adult_ages=(27, 26), adult_base_wages=(14_800, 10_200),
        gig=(0, 0), formal_public_medical=(1, 1), retirement_ages=(63, 58),
        child_ages=(1, 0, 0), elder_ages=(0, 0, 0, 0), elder_cost_shares=(0, 0, 0, 0),
        cash=105_000, invest=42_000, house_value=0, mortgage_balance=0,
        mortgage_rate_initial=0.0, mortgage_months_left=0, variable_rate_share=0.0,
        consumer_debt=14_000, monthly_rent=3_900, per_equiv_consumption=3_100, risk_frailty_shift=0.0,
    ),
)


@dataclass(frozen=True)
class HealthCalibrationDefaults:
    """Fallback Gompertz-Makeham hazards (annual, hazard(age)=A+B*exp(C*age))."""

    male_A: float = 0.00032
    male_B: float = 0.000025
    male_C: float = 0.096
    female_A: float = 0.00018
    female_B: float = 0.000016
    female_C: float = 0.099
    # Monthly health-transition annual baseline hazards (multipliers applied by age/frailty).
    acute_base_age35_annual: float = 0.115
    chronic_base_age45_annual: float = 0.030
    disable_base_age50_annual: float = 0.0045
    remission_monthly: float = 0.012
    rehab_monthly: float = 0.006


@dataclass
class SimulationConfig:
    months: int = 120
    discount_annual: float = 0.025
    crra_gamma: float = 3.0
    bequest_weight: float = 0.35
    cvar_alpha: float = 0.95
    tail_ruin_penalty: float = 1.0
    subsistence_share: float = 0.55  # share of non-housing baseline consumption treated as subsistence
    subsistence_shortfall_multiplier: float = 7.0
    foreclosure_stress_cost_months: float = 8.0
    audit_tolerance: float = 1e-5
    seed: int = 20261229
    jurisdiction: Jurisdiction = field(default_factory=Jurisdiction)
    insurance: InsurancePricing = field(default_factory=InsurancePricing)


@dataclass(frozen=True)
class ModeConfig:
    name: str
    horizon_months: int
    train_scenarios: int
    eval_scenarios: int
    ce_population: int
    ce_iterations: int
    milp_scenarios: int
    causal_population: int
    sobol_n: int
    sobol_scenarios: int
    morris_trajectories: int
    bootstrap_reps: int


MODES = {
    "fast": ModeConfig("fast", 60, 128, 512, 16, 4, 32, 2_400, 32, 24, 6, 80),
    "standard": ModeConfig("standard", 120, 384, 3_000, 28, 10, 80, 8_000, 160, 64, 16, 300),
    "full": ModeConfig("full", 120, 512, 8_000, 40, 16, 128, 14_000, 384, 96, 24, 500),
}
