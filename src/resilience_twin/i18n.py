"""Shared bilingual label dictionaries for figures and interactive HTML reports.

All mappings are keyed by stable machine identifiers (archetype index, policy option
index, English parameter `name` field, or exact canonical Chinese label strings stored
in calibration JSONs) so translations never drift when display wording changes.
"""
from __future__ import annotations

ARCH_SHORT_EN: dict[int, str] = {
    0: "Young 1st-home",
    1: "Sandwich 4-elders",
    2: "Gig single parent",
    3: "High-LTV migrant",
    4: "Near-retire care",
    5: "Affluent dual-earn",
    6: "Formal-worker renter",
}

ARCH_FULL_EN: dict[int, str] = {
    0: "Urban young first-home family",
    1: "Sandwich-generation family (two kids, four elders)",
    2: "Gig / informal single-parent family",
    3: "High-leverage new-migrant homeowner family",
    4: "Near-retirement family with elder-care burden",
    5: "High-income dual-earner family with thick assets",
    6: "Formal-employee renter new-migrant family",
}

STATE_SHORT_EN: list[str] = [
    "Low-infl. easing",
    "Moderate norm",
    "Demand/infl. hot",
    "FX & growth stress",
]

STATE_FULL_EN_BY_ZH: dict[str, str] = {
    "低通胀宽松/防通缩状态": "Low-inflation easing / deflation-hedging regime",
    "温和增长常态状态": "Moderate-growth normal regime",
    "需求与通胀偏热状态": "Demand and inflation overheating regime",
    "外部汇率贬值与增长压力": "External FX depreciation and growth-pressure regime",
}

# Parameter labels keyed by `row["name"]` in sensitivity JSON (`all_parameters`).
PARAM_LABEL_EN: dict[str, str] = {
    "medical_plan": "Commercial medical plan tier",
    "ci_multiple": "Critical-illness cover multiple",
    "life_multiple": "Term life cover multiple",
    "di_ratio": "Disability income replacement ratio",
    "cash_buffer_months": "Target cash buffer (months)",
    "equity_share": "Target equity allocation weight",
    "prepay_propensity": "Mortgage prepayment propensity",
    "training_budget_share": "Skill / training budget share",
    "formal_care_share": "Formal care outsourcing preference",
    "consumption_flexibility": "Consumption adjustment flexibility",
    "preventive_spend_share": "Preventive health spend share",
    "downsize_trigger": "Voluntary home-sale stress trigger",
    "credit_access_limit": "Credit-limit utilization cap",
    "rebalance_band": "Portfolio rebalancing band",
    "job_separation_hazard_mult": "Job separation hazard multiplier",
    "reemployment_hazard_mult": "Reemployment hazard multiplier",
    "acute_hospitalization_mult": "Acute hospitalization hazard multiplier",
    "chronic_progression_mult": "Chronic onset & disability progression mult.",
    "medical_severity_scale_mult": "Hospital bill tail severity scale mult.",
    "formal_care_price_mult": "Formal care market price multiplier",
    "equity_annual_return_shift": "Equity annual excess return shift",
    "housing_annual_return_shift": "Housing annual excess return shift",
    "claim_settlement_delay_mult": "Claim settlement delay multiplier",
    "premium_loading_mult": "Commercial premium loading multiplier",
}

PARAM_KIND_EN: dict[str, str] = {
    "家庭决策参数": "Household decision",
    "外部/结构风险参数": "Structural risk",
}

PUBLIC_OPT_EN: dict[int, str] = {
    0: "Status-quo policy baseline",
    1: "Unemployment insurance expansion",
    2: "Catastrophic medical OOP relief",
    3: "Formal care subsidy & caregiver compensation",
    4: "Unemployment mortgage forbearance & interest subsidy",
    5: "Comprehensive resilience package",
}

DRO_WORLD_EN: dict[str, str] = {
    "就业与医疗尾部双杀": "Job + medical tail double hit",
    "重症发生与理赔积压危机": "Critical illness & claim backlog crisis",
    "长期失业与信用收缩情景": "Prolonged unemployment & credit crunch",
    "医疗费用极端厚尾情景": "Extreme medical expense thick tail",
}

DRO_CRIT_EN: dict[str, str] = {
    "nominal_mean": "Nominal mean",
    "nominal_cvar95": "Nominal CVaR95",
    "wasserstein_dro": "Wasserstein DRO",
    "kl_dro": "KL DRO",
}

ENS_POLICY_SHORT_EN: dict[str, str] = {
    "naive_high_prepay_low_buffer": "Naive high prepay",
    "planner_rule": "Planner heuristic",
    "resilient_balanced": "Resilient balanced",
    "heavy_self_insurance": "Heavy self-insurance",
}

ENS_POLICY_FULL_EN: dict[str, str] = {
    "naive_high_prepay_low_buffer": "Naive high prepayment / low cash buffer",
    "planner_rule": "Planner heuristic rule",
    "resilient_balanced": "Resilient balanced (8m cash + low prepay)",
    "heavy_self_insurance": "Thick self-insurance (12m cash buffer)",
}

ENS_MODEL_EN: dict[str, str] = {
    "GPD_spliced_baseline": "GPD-spliced baseline",
    "Lognormal_thin_tail": "Lognormal thin tail",
    "GPD_heavy_tail_xi040": "Heavy GPD tail (xi=0.40)",
}


def param_label(row: dict, lang: str) -> str:
    if lang != "en":
        return str(row.get("label_cn", row.get("name", "")))
    return PARAM_LABEL_EN.get(str(row.get("name", "")), str(row.get("name", "")))


def kind_label(kind: str, lang: str) -> str:
    return PARAM_KIND_EN.get(kind, kind) if lang == "en" else kind


def state_full_en(name_zh: str, idx: int) -> str:
    return STATE_FULL_EN_BY_ZH.get(name_zh, f"Macro regime {idx + 1}")
