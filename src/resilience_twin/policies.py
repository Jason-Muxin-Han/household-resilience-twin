"""Private household decision policy encoding and public policy instruments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import ARCHETYPES

# Four discrete contract dimensions + ten continuous behavioral/asset dimensions.
POLICY_SPECS: tuple[tuple[str, float, float, float | None], ...] = (
    ("medical_plan", 0.0, 3.0, 1.0),          # index into COMMERCIAL_MEDICAL_PLANS
    ("ci_multiple", 0.0, 3.0, 0.5),           # multiple of worker annual base wage, per worker
    ("life_multiple", 0.0, 12.0, 1.0),        # multiple of worker annual base wage, term to age 65
    ("di_ratio", 0.0, 0.7, 0.1),              # share of worker monthly reference wage replaced
    ("cash_buffer_months", 0.0, 18.0, None),
    ("equity_share", 0.0, 0.85, None),
    ("prepay_propensity", 0.0, 1.0, None),
    ("training_budget_share", 0.0, 0.10, None),
    ("formal_care_share", 0.0, 1.0, None),
    ("consumption_flexibility", 0.0, 1.0, None),
    ("preventive_spend_share", 0.0, 0.04, None),
    ("downsize_trigger", 0.30, 0.85, None),    # housing payment / expected net income ratio threshold
    ("credit_access_limit", 0.0, 1.0, None),  # fraction of approved consumer limit household is willing to use
    ("rebalance_band", 0.02, 0.20, None),
)

POLICY_NAMES = tuple(s[0] for s in POLICY_SPECS)
N_POLICY_DIMS = len(POLICY_SPECS)
POLICY_INDEX = {name: i for i, name in enumerate(POLICY_NAMES)}


def decode_policy_matrix(X_unit: np.ndarray) -> np.ndarray:
    """Map unit-cube optimization coordinates [0,1]^d to policy space with discrete grids."""
    X = np.asarray(X_unit, dtype=float)
    scalar_input = X.ndim == 1
    X2 = np.atleast_2d(X)
    out = np.empty_like(X2, dtype=float)
    for j, (_, lo, hi, step) in enumerate(POLICY_SPECS):
        val = lo + (hi - lo) * np.clip(X2[:, j], 0.0, 1.0)
        if step is not None:
            val = np.round(val / step) * step
        out[:, j] = np.clip(val, lo, hi)
    return out[0] if scalar_input else out


def encode_policy_matrix(values: np.ndarray) -> np.ndarray:
    """Inverse mapping of policy values to unit cube (for warm starts)."""
    V = np.asarray(values, dtype=float)
    scalar_input = V.ndim == 1
    V2 = np.atleast_2d(V)
    out = np.empty_like(V2, dtype=float)
    for j, (_, lo, hi, _) in enumerate(POLICY_SPECS):
        out[:, j] = (np.clip(V2[:, j], lo, hi) - lo) / max(hi - lo, 1e-12)
    return out[0] if scalar_input else out


def make_policy_vector(**overrides: float) -> np.ndarray:
    base = np.array([4.0, 1.5, 5.0, 0.4, 6.0, 0.45, 0.15, 0.03, 0.6, 0.6, 0.01, 0.55, 0.35, 0.08])
    for k, v in overrides.items():
        if k not in POLICY_INDEX:
            raise KeyError(f"Unknown policy parameter {k}")
        base[POLICY_INDEX[k]] = v
    # Round only discrete columns via canonical decode(encode()).
    return decode_policy_matrix(encode_policy_matrix(base))


def policy_to_dict(row: np.ndarray) -> dict[str, float]:
    arr = np.asarray(row, dtype=float).ravel()
    return {name: float(arr[i]) for i, name in enumerate(POLICY_NAMES)}


def naive_status_quo_matrix(n: int, archetype_ids: np.ndarray | None = None) -> np.ndarray:
    """Common behavioral failure modes: underinsurance, tiny buffer, aggressive prepayment, high credit reliance."""
    out = np.tile(
        make_policy_vector(
            medical_plan=1, ci_multiple=0.0, life_multiple=1.0, di_ratio=0.0,
            cash_buffer_months=2.5, equity_share=0.62, prepay_propensity=0.65,
            training_budget_share=0.012, formal_care_share=0.35, consumption_flexibility=0.2,
            preventive_spend_share=0.003, downsize_trigger=0.80, credit_access_limit=0.95,
            rebalance_band=0.15,
        ),
        (n, 1),
    )
    if archetype_ids is not None:
        arch = np.asarray(archetype_ids)
        # Low-income / informal families often hold no commercial medical insurance at baseline.
        out[arch == 2, POLICY_INDEX["medical_plan"]] = 0.0
    return out


def planner_heuristic_matrix(n: int, archetype_ids: np.ndarray) -> np.ndarray:
    """Transparent financial-planning rules of thumb (not optimized by the model)."""
    arch = np.asarray(archetype_ids, dtype=int).ravel()
    ids = np.clip(arch, 0, len(ARCHETYPES) - 1)
    out = np.tile(make_policy_vector(), (n, 1))
    ages = np.array([a.adult_ages[0] for a in ARCHETYPES], dtype=float)[ids]
    incomes = np.array([a.adult_base_wages[0] + a.adult_base_wages[1] for a in ARCHETYPES], dtype=float)[ids]
    mort = np.array([a.mortgage_balance for a in ARCHETYPES], dtype=float)[ids]
    med_plan = np.where(incomes < 14_000, 1.0, np.where(incomes > 50_000, 3.0, 2.0))
    life_mult = np.clip(5.0 + 0.6 * mort / np.maximum(incomes * 12.0, 1.0), 3.0, 10.0)
    ci_mult = np.where(incomes < 14_000, 1.0, 1.5)
    eq_share = np.clip(0.68 - 0.007 * (ages - 30.0), 0.25, 0.65)
    care_share = np.where(arch == 1, 0.60, 0.55)
    vals = np.column_stack([
        med_plan, ci_mult, life_mult, np.full(n, 0.5), np.full(n, 6.0), eq_share, np.full(n, 0.12),
        np.full(n, 0.03), care_share, np.full(n, 0.6), np.full(n, 0.01),
        np.full(n, 0.55), np.full(n, 0.35), np.full(n, 0.08),
    ])
    for j, (_, lo, hi, step) in enumerate(POLICY_SPECS):
        v = np.clip(vals[:, j], lo, hi)
        if step is not None:
            v = np.round(v / step) * step
        out[:, j] = v
    return out


@dataclass(frozen=True)
class PublicPolicyOptionMeta:
    code: str
    name_cn: str
    description: str
    admin_complexity: float  # drives application friction / incomplete take-up


PUBLIC_POLICY_META: tuple[PublicPolicyOptionMeta, ...] = (
    PublicPolicyOptionMeta("status_quo", "现行政策基线", "维持现有社保、救助与商业保险环境。", 0.0),
    PublicPolicyOptionMeta("ui_boost", "失业保障扩容包", "失业金替代率提高20个百分点、领取期限延长6个月。", 0.20),
    PublicPolicyOptionMeta("medical_relief", "灾难性医疗自付减免", "基本医保报销后家庭剩余医疗账单的45%由财政救助直接结算给医院。", 0.38),
    PublicPolicyOptionMeta("care_support", "正式照护补贴与照护者补偿", "正式照护费用补贴40%，并补偿非正式照护造成的净工资损失25%。", 0.45),
    PublicPolicyOptionMeta("mortgage_forbearance", "失业房贷宽限与利息补助", "失业前9个月暂停计划内本金偿还，财政承担当期房贷利息的50%。", 0.28),
    PublicPolicyOptionMeta("comprehensive", "综合韧性支持包", "失业金替代率+12个百分点且延长4个月、医疗自付减免25%、正式照护补贴25%、失业前6个月利息补助40%；但申请流程复杂、领取摩擦最高。", 0.62),
)


@dataclass
class PublicPolicyEnv:
    """Per-path public policy parameters (shape (n,) each) for batched heterogeneous simulation."""

    ui_replacement_add: np.ndarray
    ui_duration_add: np.ndarray
    medical_relief_rate: np.ndarray
    care_subsidy_rate: np.ndarray
    caregiver_wage_comp_rate: np.ndarray
    forbearance_interest_subsidy_rate: np.ndarray
    forbearance_max_months: np.ndarray

    @property
    def n(self) -> int:
        return int(self.ui_replacement_add.shape[0])

    @classmethod
    def constant(cls, n: int, **kwargs: float) -> "PublicPolicyEnv":
        defaults = {
            "ui_replacement_add": 0.0,
            "ui_duration_add": 0.0,
            "medical_relief_rate": 0.0,
            "care_subsidy_rate": 0.0,
            "caregiver_wage_comp_rate": 0.0,
            "forbearance_interest_subsidy_rate": 0.0,
            "forbearance_max_months": 0.0,
        }
        defaults.update(kwargs)
        return cls(**{k: np.full(n, float(v), dtype=float) for k, v in defaults.items()})

    @classmethod
    def for_option(cls, option: int, n: int) -> "PublicPolicyEnv":
        mapping: dict[int, dict[str, float]] = {
            0: {},
            1: {"ui_replacement_add": 0.20, "ui_duration_add": 6.0},
            2: {"medical_relief_rate": 0.45},
            3: {"care_subsidy_rate": 0.40, "caregiver_wage_comp_rate": 0.25},
            4: {"forbearance_interest_subsidy_rate": 0.50, "forbearance_max_months": 9.0},
            5: {
                "ui_replacement_add": 0.12, "ui_duration_add": 4.0,
                "medical_relief_rate": 0.25, "care_subsidy_rate": 0.25,
                "forbearance_interest_subsidy_rate": 0.40, "forbearance_max_months": 6.0,
            },
        }
        if option not in mapping:
            raise ValueError(f"Unknown public policy option {option}")
        return cls.constant(n, **mapping[option])

    @classmethod
    def stack_options(cls, option_ids: np.ndarray) -> "PublicPolicyEnv":
        ids = np.asarray(option_ids, dtype=int).ravel()
        fields = {}
        names = cls.constant(1).__dataclass_fields__.keys()
        for fname in names:
            lut = np.array([getattr(cls.for_option(o, 1), fname)[0] for o in range(len(PUBLIC_POLICY_META))], dtype=float)
            fields[fname] = lut[ids]
        return cls(**fields)

    def select(self, indices: np.ndarray) -> "PublicPolicyEnv":
        idx = np.asarray(indices)
        return PublicPolicyEnv(**{k: getattr(self, k)[idx] for k in self.__dataclass_fields__})
