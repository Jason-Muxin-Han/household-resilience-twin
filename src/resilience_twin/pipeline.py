"""Modular, checkpointed experiment pipeline for Household Resilience Twin.

Every stage persists a self-contained JSON artifact into ``results/tables/stage_*.json``
and reusable heavy caches into ``results/cache/`` so that:
  * experiments can be executed one stage at a time or end-to-end via the CLI;
  * interrupted runs resume without recomputing completed expensive stages;
  * figures, the interactive HTML report, and verification tests all read the SAME
    persisted numbers (no hand-copied or stale result constants anywhere).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import fields
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .calibration import (
    calibrate_macro,
    calibrate_public_health_coinsurance,
    fit_mortality,
    macro_calibration_from_saved,
    macro_calibration_to_dict,
    save_macro_calibration,
)
from .causal import PolicyExperimentData, run_causal_benchmark, run_dr_learner_policy_value, simulate_policy_potential_outcomes
from .config import ARCHETYPES, PROJECT_ROOT, RESULTS_DIR, SimulationConfig
from .data import load_fred_monthly, load_world_bank, series_table
from .dro import run_dro_robustness_study
from .metrics import paired_bootstrap_ci
from .mpc import run_mpc_on_bank, run_static_policy_on_bank
from .optimize import ObjectiveConfig, optimize_archetype_policy
from .policies import (
    POLICY_INDEX,
    POLICY_NAMES,
    POLICY_SPECS,
    PUBLIC_POLICY_META,
    naive_status_quo_matrix,
    planner_heuristic_matrix,
)
from .policy_design import run_policy_design_study
from .scenarios import ScenarioBank
from .sensitivity import run_global_sensitivity_study
from .stochastic_programming import run_two_stage_study
from .twin import HouseholdTwin

TABLES_DIR = RESULTS_DIR / "tables"
CACHE_DIR = RESULTS_DIR / "cache"
FIGURES_DIR = RESULTS_DIR / "figures"


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_twin(months: int = 60, allow_download: bool = False, public_coinsurance_mult: float | None = None) -> HouseholdTwin:
    """Construct the calibrated nonlinear twin from persisted real-data calibrations (offline by default)."""
    wb, _ = load_world_bank(allow_download=allow_download)
    tab = series_table(wb, "CHN")
    mpath = RESULTS_DIR / "macro_calibration.json"
    if mpath.exists():
        mc = macro_calibration_from_saved(mpath)
    else:
        fred, _ = load_fred_monthly(allow_download=allow_download)
        mc = calibrate_macro(wb, fred, allow_download=False)
        save_macro_calibration(mc, mpath)
    mort = fit_mortality(tab)
    if public_coinsurance_mult is None:
        pcal_path = RESULTS_DIR / "public_health_calibration.json"
        if pcal_path.exists():
            public_coinsurance_mult = float(load_json(pcal_path)["public_coinsurance_mult"])
        else:
            public_coinsurance_mult = 1.0
    cfg = SimulationConfig(months=months)
    return HouseholdTwin(mc, mort, tab, cfg, public_coinsurance_mult=float(public_coinsurance_mult))


# ---------------------------------------------------------------------------
# Potential-outcome dataset persistence (lossless, pickle-free)
# ---------------------------------------------------------------------------

def save_potential_data(data: PolicyExperimentData, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    for f in fields(PolicyExperimentData):
        val = getattr(data, f.name)
        if isinstance(val, np.ndarray):
            arrays[f.name] = val
        else:
            meta[f.name] = to_jsonable(val)
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    save_json(stem.with_suffix(".meta.json"), meta)


def load_potential_data(stem: Path) -> PolicyExperimentData:
    meta = load_json(stem.with_suffix(".meta.json"))
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    return PolicyExperimentData(**meta, **arrays)


# ---------------------------------------------------------------------------
# 1. Calibration on real public macro / mortality / health financing data
# ---------------------------------------------------------------------------

def run_stage_calibrate(allow_download: bool = False) -> dict[str, Any]:
    t0 = time.time()
    wb, wb_prov = load_world_bank(allow_download=allow_download)
    fred, fred_prov = load_fred_monthly(allow_download=allow_download)
    tab = series_table(wb, "CHN")

    mc = calibrate_macro(wb, fred, allow_download=False)
    save_macro_calibration(mc, RESULTS_DIR / "macro_calibration.json")

    mort = fit_mortality(tab)
    save_json(RESULTS_DIR / "mortality_calibration.json", {
        "male_A": mort.male_A, "male_B": mort.male_B, "male_C": mort.male_C,
        "female_A": mort.female_A, "female_B": mort.female_B, "female_C": mort.female_C,
        "diagnostics": mort.fit_diagnostics,
    })

    target_oop = float(tab["SH.XPD.OOPC.CH.ZS"].dropna().iloc[-1] / 100.0)

    def make_twin_fn(public_coinsurance_mult: float = 1.0) -> HouseholdTwin:
        return HouseholdTwin(mc, mort, tab, SimulationConfig(months=36), public_coinsurance_mult=public_coinsurance_mult)

    def pol_mat(n: int, override: dict | None = None) -> np.ndarray:
        from .policies import make_policy_vector
        arr = np.tile(make_policy_vector(medical_plan=0, preventive_spend_share=0.008), (n, 1))
        if override:
            for k, v in override.items():
                arr[:, POLICY_INDEX[k]] = v
        return arr

    pcal = calibrate_public_health_coinsurance(target_oop, make_twin_fn, pol_mat, allow_download=False)
    save_json(RESULTS_DIR / "public_health_calibration.json", pcal)

    # Mortality life expectancy cross-check from fitted Gompertz-Makeham hazards at exact ages.
    mort_check = {}
    for sex, (A, B, C) in {"male": (mort.male_A, mort.male_B, mort.male_C), "female": (mort.female_A, mort.female_B, mort.female_C)}.items():
        ages = np.arange(0, 111, dtype=float)
        q = np.clip(1.0 - np.exp(-(A + B * np.exp(C * ages))), 0.0, 1.0)
        surv = np.concatenate([[1.0], np.cumprod(1.0 - q[:-1])])
        le0 = float(np.sum(surv) - 0.5)
        mort_check[sex] = {"life_expectancy_at_birth_years_from_hazard_integral": le0}

    wb_raw = DATA_RAW_PROVENANCE("provenance_manifest.json")
    fred_raw = DATA_RAW_PROVENANCE("fred_provenance_manifest.json")
    out = {
        "elapsed_seconds": time.time() - t0,
        "offline_snapshot_mode": not allow_download,
        "macro": macro_calibration_to_dict(mc),
        "mortality": to_jsonable(mort.fit_diagnostics),
        "mortality_life_table_integral_check": mort_check,
        "public_health_calibration": pcal,
        "real_world_anchor_values_china": {
            "oop_share_target_latest_pct": target_oop * 100.0,
            "life_expectancy_latest": float(tab["SP.DYN.LE00.IN"].dropna().iloc[-1]),
            "unemployment_latest_pct": float(tab["SL.UEM.TOTL.ZS"].dropna().iloc[-1]),
            "inflation_latest_pct": float(tab["FP.CPI.TOTL.ZG"].dropna().iloc[-1]),
            "gdp_pc_growth_latest_pct": float(tab["NY.GDP.PCAP.KD.ZG"].dropna().iloc[-1]),
            "health_expenditure_per_capita_usd_latest": float(tab["SH.XPD.CHEX.PC.CD"].dropna().iloc[-1]),
            "pm25_latest": float(tab["EN.ATM.PM25.MC.M3"].dropna().iloc[-1]),
            "population_65plus_share_latest_pct": float(tab["SP.POP.65UP.TO.ZS"].dropna().iloc[-1]),
        },
        "provenance": {
            "world_bank": wb_prov, "fred": fred_prov,
            "world_bank_manifest": wb_raw, "fred_manifest": fred_raw,
            "sha256": {
                name: sha256_file(PROJECT_ROOT / "data" / "raw" / name)
                for name in ["worldbank_snapshot.json", "fred_monthly_snapshot.json"]
            },
        },
    }
    save_json(TABLES_DIR / "stage_calibration.json", out)
    return out


def DATA_RAW_PROVENANCE(name: str) -> dict[str, Any]:
    p = PROJECT_ROOT / "data" / "raw" / name
    return load_json(p) if p.exists() else {}


# ---------------------------------------------------------------------------
# 2. Baseline micro-simulation & cross-archetype behavioral comparison
# ---------------------------------------------------------------------------

def _metrics_summary(r: dict[str, np.ndarray]) -> dict[str, float]:
    keys = [
        "welfare_monthly_eq", "distress", "foreclosure_rate", "eviction_rate", "downsize_rate",
        "lapses_per_hh", "che_rate", "months_shortfall", "terminal_net_worth_real",
        "hardship_monthly_eq", "claim_delay_mean", "informal_care_hours_per_month",
        "unemployment_rate_worker_months", "acute_events_per_hh", "member_deaths_per_hh",
        "qaly_loss_person_months", "premiums_pv", "pv_aftertax_income",
    ]
    out: dict[str, float] = {}
    for k in keys:
        if k in r:
            arr = np.asarray(r[k], dtype=float)
            out[k] = float(np.median(arr) if k == "terminal_net_worth_real" else np.mean(arr))
    out["terminal_net_worth_real_p10"] = float(np.quantile(r["terminal_net_worth_real"], 0.10))
    out["terminal_net_worth_real_p90"] = float(np.quantile(r["terminal_net_worth_real"], 0.90))
    out["aggregate_premiums_to_aftertax_income"] = float(r["premiums_pv"].sum() / max(r["pv_aftertax_income"].sum(), 1.0))
    out["oop_share_of_gross_medical"] = float(r["sum_medical_oop_econ"].sum() / max(r["sum_gross_medical"].sum(), 1.0))
    out["audit_max_abs_err"] = float(np.max(r["audit_max_abs_err"]))
    return out


def run_stage_baseline() -> dict[str, Any]:
    t0 = time.time()
    twin = build_twin(months=120)
    K = len(ARCHETYPES)
    bank = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=3000, T=120, seed=42)
    W = bank.claim_delay
    queue_stats = {
        "claim_delay_mean_months": float(W.mean()),
        "claim_delay_p50": float(np.quantile(W, 0.50)),
        "claim_delay_p90": float(np.quantile(W, 0.90)),
        "claim_delay_p99": float(np.quantile(W, 0.99)),
        "months_with_delay_above_4_share": float(np.mean(W > 4.0)),
        "mean_instant_utilization_rho": float(bank.claim_utilization.mean()),
        "backlog_mean_first_half": float(bank.claim_backlog[:, :60].mean()),
        "backlog_mean_second_half": float(bank.claim_backlog[:, 60:].mean()),
    }

    # A. Balanced mixed-population comparison (10-year horizon).
    N_mix = 3500
    arch_mix = np.arange(N_mix) % K
    mixed: dict[str, Any] = {}
    fan: dict[str, Any] = {}
    for name, fn in [("planner", planner_heuristic_matrix), ("naive", naive_status_quo_matrix)]:
        pm = fn(N_mix, arch_mix)
        r = twin.rollout(pm, bank, scen_idx=np.arange(N_mix), archetype_ids=arch_mix, record_trajectories=True, trajectory_subset=N_mix)
        mixed[name] = {"overall": _metrics_summary(r), "by_archetype_id": {}}
        for a in range(K):
            sel = arch_mix == a
            sub_r = {k: (v[sel] if isinstance(v, np.ndarray) and v.shape[:1] == (N_mix,) else v) for k, v in r.items() if k != "traj"}
            mixed[name]["by_archetype_id"][str(a)] = _metrics_summary(sub_r)
        if name == "planner":
            tr = r["traj"]
        else:
            tr_n = r["traj"]

    # Fan chart quantiles of real net worth & real consumption for 4 representative archetypes (in 10k CNY).
    fan_arches = [0, 2, 3, 4]
    for a in fan_arches:
        sel = arch_mix == a
        fan[str(a)] = {}
        for label, tr in [("planner", tr), ("naive", tr_n)]:
            nw_real = tr["net_worth"][sel][:, :] / tr["cpi"][sel]
            cons_real = tr["consumption"][sel] / tr["cpi"][sel]
            qs = [0.10, 0.25, 0.50, 0.75, 0.90]
            fan[str(a)][label] = {
                "month_index": list(range(0, 120, 3)),
                "net_worth_real_10k_quantiles": {str(q): np.round(np.quantile(nw_real[:, ::3], q, axis=0) / 1e4, 2).tolist() for q in qs},
                "consumption_real_monthly_mean_1k": np.round(cons_real.mean(axis=0)[::3] / 1e3, 3).tolist(),
            }

    # B. Homogeneous archetype runs with CRN pairing + preventive-ablation third arm.
    N_pure = 1400
    arch_rows = []
    by_arch: dict[str, Any] = {}
    for a in range(K):
        av = np.full(N_pure, a, dtype=int)
        p_pl = planner_heuristic_matrix(N_pure, av)
        p_nv = naive_status_quo_matrix(N_pure, av)
        p_no_prev = p_pl.copy()
        p_no_prev[:, POLICY_INDEX["preventive_spend_share"]] = 0.0
        rr = {
            "planner": twin.rollout(p_pl, bank, scen_idx=np.arange(N_pure), archetype_ids=av),
            "naive": twin.rollout(p_nv, bank, scen_idx=np.arange(N_pure), archetype_ids=av),
            "planner_no_prevention": twin.rollout(p_no_prev, bank, scen_idx=np.arange(N_pure), archetype_ids=av),
        }
        s_pl = _metrics_summary(rr["planner"])
        s_nv = _metrics_summary(rr["naive"])
        s_np = _metrics_summary(rr["planner_no_prevention"])
        ci_d = paired_bootstrap_ci(rr["naive"]["distress"], rr["planner"]["distress"], n_boot=300, seed=10 + a)
        ci_w = paired_bootstrap_ci(rr["planner"]["welfare_monthly_eq"], rr["naive"]["welfare_monthly_eq"], n_boot=300, seed=20 + a)
        by_arch[str(a)] = {"name_cn": ARCHETYPES[a].name_cn, "planner": s_pl, "naive": s_nv, "planner_no_prevention": s_np}
        arch_rows.append({
            "archetype_id": a, "name_cn": ARCHETYPES[a].name_cn,
            "distress_planner": s_pl["distress"], "distress_naive": s_nv["distress"],
            "distress_reduction_planner_vs_naive_pp": (ci_d["estimate"]) * 100.0,
            "distress_reduction_ci_low_pp": ci_d["ci_low"] * 100.0, "distress_reduction_ci_high_pp": ci_d["ci_high"] * 100.0,
            "foreclosure_planner": s_pl["foreclosure_rate"], "foreclosure_naive": s_nv["foreclosure_rate"],
            "welfare_gain_planner_vs_naive_cny_mo": ci_w["estimate"],
            "welfare_gain_ci_low": ci_w["ci_low"], "welfare_gain_ci_high": ci_w["ci_high"],
            "prem_income_planner": s_pl["aggregate_premiums_to_aftertax_income"],
            "prem_income_naive": s_nv["aggregate_premiums_to_aftertax_income"],
            "acute_events_planner": s_pl.get("acute_events_per_hh", 0.0),
            "acute_events_no_prevention": s_np.get("acute_events_per_hh", 0.0),
            "prevention_acute_reduction_frac": 1.0 - s_pl.get("acute_events_per_hh", 0.0) / max(s_np.get("acute_events_per_hh", 1.0), 1e-9),
        })
    pd.DataFrame(arch_rows).to_csv(TABLES_DIR / "baseline_by_archetype.csv", index=False, encoding="utf-8-sig")

    out = {
        "horizon_months": 120, "n_mixed_paths": N_mix, "n_pure_paths_per_archetype": N_pure,
        "elapsed_seconds": time.time() - t0, "claim_queue_stats": queue_stats,
        "mixed": mixed, "by_archetype_pure": by_arch, "archetype_table": arch_rows, "fan_charts": fan,
        "archetype_descriptions": {str(a): ARCHETYPES[a].description for a in range(K)},
    }
    save_json(TABLES_DIR / "stage_baseline.json", out)
    return out


# ---------------------------------------------------------------------------
# 3. Cross-entropy global policy optimization & OOS benchmark with rolling MPC
# ---------------------------------------------------------------------------

DEFAULT_OBJ_CFG = ObjectiveConfig(mode="welfare", distress_shadow_price=2000.0, cvar_weight=0.25)


def run_stage_optimize_ce(
    arch_ids: Iterable[int] = (3, 2, 0),
    pop_size: int = 24,
    n_iter: int = 10,
    S_scen: int = 256,
    horizon_months: int = 60,
) -> dict[str, Any]:
    t0 = time.time()
    twin = build_twin(months=horizon_months)
    cache_path = CACHE_DIR / "ce_policies.json"
    cached = load_json(cache_path) if cache_path.exists() else {}
    results_arch = {}
    for a in arch_ids:
        ta = time.time()
        bank = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=max(S_scen, 256), T=horizon_months, seed=11)
        ce, best_p = optimize_archetype_policy(
            twin, int(a), bank, horizon_months, S_scen=S_scen, obj_cfg=DEFAULT_OBJ_CFG,
            pop_size=pop_size, n_iter=n_iter, seed=100 + int(a),
        )
        p_dict = {name: float(best_p[j]) for j, name in enumerate(POLICY_NAMES)}
        entry = {
            "archetype_id": int(a), "name_cn": ARCHETYPES[int(a)].name_cn,
            "best_score_cny_month_eq": float(ce.best_score), "best_policy": best_p.tolist(),
            "best_policy_dict": p_dict, "best_x_unit": np.asarray(ce.best_x_unit).tolist(),
            "history": to_jsonable(ce.history), "evaluations": int(ce.evaluations),
            "elapsed_seconds": time.time() - ta,
            "planner_policy_dict": {name: float(planner_heuristic_matrix(1, np.array([a]))[0, j]) for j, name in enumerate(POLICY_NAMES)},
            "naive_policy_dict": {name: float(naive_status_quo_matrix(1, np.array([a]))[0, j]) for j, name in enumerate(POLICY_NAMES)},
        }
        cached[str(int(a))] = entry
        results_arch[str(int(a))] = entry
    save_json(cache_path, cached)
    all_out = {"horizon_months": horizon_months, "objective_config": asdict_plain(DEFAULT_OBJ_CFG), "by_archetype": cached}
    save_json(TABLES_DIR / "stage_optimize_ce.json", all_out)
    return all_out


def asdict_plain(dc_obj: Any) -> dict[str, Any]:
    return {k: getattr(dc_obj, k) for k in dc_obj.__dataclass_fields__}


def run_stage_optimize_oos(
    arch_ids: Iterable[int] = (3,),
    horizon_months: int = 60,
    n_banks: int = 3,
    S_per_bank: int = 384,
    run_mpc: bool = True,
) -> dict[str, Any]:
    """OOS comparison on independent scenario banks never seen during policy optimization.

    Two explicitly separated protocols are reported:
      * fixed_vintage: all strategies start from the exact same seasoned initial contracts
        (planner contract vintage); differences isolate dynamic buffer/care/credit/career
        behavior and subsequent policy-driven renewals. MPC also uses this protocol.
      * own_underwritten_initial_bundle: each strategy starts with its own initial insurance
        bundle underwritten at t=0 (seasoned tenure, no artificial initial waiting period).
    """
    twin = build_twin(months=horizon_months)
    ce_cache = load_json(CACHE_DIR / "ce_policies.json") if (CACHE_DIR / "ce_policies.json").exists() else {}
    out_all_path = TABLES_DIR / "stage_oos_comparison.json"
    merged: dict[str, Any] = load_json(out_all_path)["by_archetype"] if out_all_path.exists() else {}

    for a in arch_ids:
        a = int(a)
        if str(a) not in ce_cache:
            run_stage_optimize_ce(arch_ids=(a,), horizon_months=horizon_months)
            ce_cache = load_json(CACHE_DIR / "ce_policies.json")
        best_p = np.asarray(ce_cache[str(a)]["best_policy"], dtype=float)
        ta = time.time()
        strat_keys = ["mpc", "ce_fixed_vintage", "ce_own_initial_bundle", "planner", "naive"]
        pooled: dict[str, list[np.ndarray]] = {}
        mpc_first_history = None
        per_bank_stats = []
        for b in range(n_banks):
            bbank = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=S_per_bank, T=horizon_months, seed=3100 + 97 * b)
            av = np.full(S_per_bank, a, dtype=int)
            planner_p = planner_heuristic_matrix(S_per_bank, av)
            init_base = twin.make_initial_state(S_per_bank, archetype_ids=av, initial_policy=planner_p)
            static_runs = {
                "planner": run_static_policy_on_bank(twin, bbank, planner_p, archetype_ids=av, initial_state=init_base, total_months=horizon_months),
                "naive": run_static_policy_on_bank(twin, bbank, naive_status_quo_matrix(S_per_bank, av), archetype_ids=av, initial_state=init_base, total_months=horizon_months),
                "ce_fixed_vintage": run_static_policy_on_bank(twin, bbank, np.repeat(best_p[None, :], S_per_bank, axis=0), archetype_ids=av, initial_state=init_base, total_months=horizon_months),
            }
            r_own = twin.rollout(np.repeat(best_p[None, :], S_per_bank, axis=0), bbank, scen_idx=np.arange(S_per_bank), archetype_ids=av, months=horizon_months)
            static_runs["ce_own_initial_bundle"] = r_own
            if run_mpc:
                rm = run_mpc_on_bank(
                    twin, bbank, archetype_ids=av, initial_state=init_base, warm_policy_matrix=planner_p,
                    obj_cfg=DEFAULT_OBJ_CFG, total_months=horizon_months, checkpoint_block=12,
                    lookahead_months=36, n_clusters=4, S_future=96, pop_size=8, n_ce_iter=3,
                    seed=777 + b,
                )
                static_runs["mpc"] = rm.metrics
                if mpc_first_history is None:
                    mpc_first_history = to_jsonable(rm.history)
            bank_row = {}
            for k in strat_keys:
                rr = static_runs[k]
                bank_row[k] = {
                    "welfare_m": float(np.mean(rr["welfare_monthly_eq"])),
                    "distress": float(np.mean(rr["distress"])),
                    "audit_max": float(np.max(rr["audit_max_abs_err"])),
                }
            per_bank_stats.append(bank_row)
            for k in strat_keys:
                for f in ("welfare_monthly_eq", "distress", "hardship_monthly_eq", "foreclosure_rate", "lapses_per_hh", "terminal_net_worth_real", "audit_max_abs_err", "pv_net_labor_income", "premiums_pv", "welfare_pv", "hardship_loss_pv"):
                    if f in static_runs[k]:
                        pooled.setdefault(f"{k}::{f}", []).append(np.asarray(static_runs[k][f], dtype=float))

        def cat(skey: str, field: str) -> np.ndarray:
            return np.concatenate(pooled[f"{skey}::{field}"])

        summary: dict[str, Any] = {}
        N_tot = n_banks * S_per_bank
        for k in strat_keys:
            w = cat(k, "welfare_monthly_eq")
            d = cat(k, "distress")
            hm = cat(k, "hardship_monthly_eq")
            summary[k] = {
                "welfare_monthly_eq_mean": float(w.mean()), "welfare_se": float(w.std(ddof=1) / np.sqrt(N_tot)),
                "distress_mean": float(d.mean()),
                "distress_ci95_halfwidth": float(1.96 * np.sqrt(max(d.mean() * (1 - d.mean()), 1e-6) / N_tot)),
                "hardship_monthly_eq_mean": float(hm.mean()),
                "hardship_cvar95_monthly": float(np.sort(hm)[int(np.floor(0.95 * len(hm))):].mean()),
                "foreclosure_mean": float(cat(k, "foreclosure_rate").mean()),
                "lapses_per_hh_mean": float(cat(k, "lapses_per_hh").mean()),
                "terminal_net_worth_real_median": float(np.median(cat(k, "terminal_net_worth_real"))),
                "audit_max_abs_err": float(cat(k, "audit_max_abs_err").max()),
            }
        # Paired comparisons relative to planner (banks 0..n_banks-1 all share identical CRN within bank).
        ce_pl_diff = cat("ce_fixed_vintage", "welfare_monthly_eq") - cat("planner", "welfare_monthly_eq")
        mpc_pl_diff = cat("mpc", "welfare_monthly_eq") - cat("planner", "welfare_monthly_eq") if run_mpc else np.array([0.0])
        def paired_welfare_and_distress(skey: str) -> dict[str, Any]:
            dw = cat(skey, "welfare_monthly_eq") - cat("planner", "welfare_monthly_eq")
            # Positive distress_diff_pp means skey has HIGHER distress than planner.
            dd = (cat(skey, "distress") - cat("planner", "distress")) * 100.0
            rng_b = np.random.default_rng(9000 + a)
            bidx = rng_b.integers(0, N_tot, size=(400, N_tot))
            w_boot = dw[bidx].mean(axis=1)
            d_boot = dd[bidx].mean(axis=1)
            return {
                "welfare_diff_mean_cny_mo": float(dw.mean()),
                "welfare_diff_ci95": [float(np.quantile(w_boot, 0.025)), float(np.quantile(w_boot, 0.975))],
                "distress_diff_pp": float(dd.mean()),
                "distress_diff_ci95_pp": [float(np.quantile(d_boot, 0.025)), float(np.quantile(d_boot, 0.975))],
                "distress_reduction_pp": float(-dd.mean()),
            }

        paired_vs_planner = {
            "ce_fixed_vintage_vs_planner": paired_welfare_and_distress("ce_fixed_vintage"),
            "ce_own_initial_bundle_vs_planner": paired_welfare_and_distress("ce_own_initial_bundle"),
        }
        if run_mpc:
            paired_vs_planner["mpc_vs_planner"] = paired_welfare_and_distress("mpc")
        merged[str(a)] = {
            "archetype_id": a, "name_cn": ARCHETYPES[a].name_cn, "horizon_months": horizon_months,
            "n_banks": n_banks, "S_per_bank": S_per_bank, "total_oos_paths": N_tot,
            "run_mpc": run_mpc, "elapsed_seconds": time.time() - ta,
            "summary": summary, "paired_vs_planner": paired_vs_planner,
            "mpc_first_bank_history": mpc_first_history,
        }
        # Persist incremental per-archetype cache so interrupted multi-arch runs never lose work.
        save_json(CACHE_DIR / f"oos_arch_{a}.json", merged[str(a)])

    save_json(out_all_path, {
        "protocol_notes": {
            "fixed_vintage": "All strategies start from the exact same seasoned initial contracts (planner vintage); compares ongoing cash/credit/care/prepay/career/downsize dynamics without initial underwriting selection effects.",
            "own_underwritten_initial_bundle": "CE-own-initial-bundle starts with its chosen insurance plan and sum insured underwritten at t=0 (seasoned 12-month tenure), showing total value of full insurance-bundle optimization.",
        },
        "by_archetype": merged,
    })
    return {"by_archetype": merged}


# ---------------------------------------------------------------------------
# 4. Exact two-stage stochastic MILP (CVaR, chance constraints, VSS/EVPI, EVPI partial)
# ---------------------------------------------------------------------------

def run_stage_stochastic(arch_ids: Iterable[int] = (3, 2), S_scen: int = 32) -> dict[str, Any]:
    twin = build_twin(months=120)
    out_path = TABLES_DIR / "stage_stochastic.json"
    merged: dict[str, Any] = load_json(out_path)["by_archetype"] if out_path.exists() else {}
    for a in arch_ids:
        a = int(a)
        S_use = S_scen if a != 2 else min(S_scen, 28)
        t0 = time.time()
        res = run_two_stage_study(twin, archetype_id=a, horizon_months=12, S=S_use, seed=4242 + a)
        res["wall_seconds_including_oos_twin_eval"] = time.time() - t0
        save_json(CACHE_DIR / f"two_stage_arch_{a}.json", res)
        merged[str(a)] = res
    # Cross-archetype consistency check on VSS/EVPI inequalities.
    checks = {}
    for a_str, st in merged.items():
        ws = float(st["ws_expected_objective"])
        rp = float(st["rp_expected"]["objective"])
        eev = float(st["eev_expected"]["objective"])
        tol = 1e-4 * max(1.0, abs(rp), abs(eev), abs(ws))
        checks[a_str] = {
            "WS": ws, "RP": rp, "EEV": eev,
            "WS_le_RP_le_EEV_satisfied": bool(ws <= rp + tol and rp <= eev + tol),
            "vss_nonneg": bool(st["vss_expected"] >= -tol),
            "evpi_nonneg": bool(st["evpi_expected"] >= -tol),
            "identity_residual": float(st["vss_evpi_identity_residual"]),
            "all_mip_gaps_zero_or_below_1e_6": all(
                float(st[k]["mip_gap"]) <= 1e-6
                for k in ("rp_expected", "eev_expected", "ev_deterministic_mean_solution", "rp_cvar")
                if k in st and isinstance(st[k], dict) and "mip_gap" in st[k]
            ),
        }
    save_json(out_path, {"by_archetype": merged, "optimality_and_ordering_checks": checks})
    return {"by_archetype": merged, "optimality_and_ordering_checks": checks}


# ---------------------------------------------------------------------------
# 5. Distributionally robust optimization (Wasserstein & KL ambiguity sets)
# ---------------------------------------------------------------------------

def run_stage_dro() -> dict[str, Any]:
    twin = build_twin(months=60)
    t0 = time.time()
    dro = run_dro_robustness_study(
        twin, archetype_id=3, horizon_months=60, S_nominal=600, S_stress=400,
        n_candidates=24, cluster_support=80, wasserstein_epsilon=2.5, kl_radius=0.5, seed=5150,
    )
    dro["elapsed_seconds"] = time.time() - t0
    save_json(TABLES_DIR / "stage_dro.json", dro)
    return dro


# ---------------------------------------------------------------------------
# 6. Causal inference benchmark on digital-twin potential outcomes
# ---------------------------------------------------------------------------

def get_potential_data(N: int = 8000, horizon_months: int = 60, seed: int = 2026, regenerate: bool = False) -> PolicyExperimentData:
    stem = CACHE_DIR / f"potential_outcomes_N{N}_T{horizon_months}_s{seed}"
    if not regenerate and stem.with_suffix(".npz").exists():
        return load_potential_data(stem)
    twin = build_twin(months=horizon_months)
    data = simulate_policy_potential_outcomes(twin, N=N, horizon_months=horizon_months, seed=seed)
    save_potential_data(data, stem)
    return data


def potential_outcomes_sha256(data: PolicyExperimentData) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(data.T_obs, dtype=np.int64).tobytes())
    for arr in (data.X, data.E_true, data.Y_d_pot, data.Y_w_pot, data.F_pot):
        h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


def run_stage_causal(R_assignments: int = 24, N: int = 8000) -> dict[str, Any]:
    t0 = time.time()
    data = get_potential_data(N=N, horizon_months=60, seed=2026)
    bench_cache = CACHE_DIR / f"causal_bench_N{N}_R{R_assignments}.json"
    if bench_cache.exists():
        bench = load_json(bench_cache)
    else:
        bench = run_causal_benchmark(data, R_assignments=R_assignments, seed=777)
        save_json(bench_cache, bench)
    dr_w5 = run_dr_learner_policy_value(data, option=5, outcome_kind="welfare", seed=101)
    dr_w2 = run_dr_learner_policy_value(data, option=2, outcome_kind="welfare", seed=102)
    dr_d3 = run_dr_learner_policy_value(data, option=3, outcome_kind="distress", seed=103)
    out = {
        "potential_outcomes_dataset_sha256": potential_outcomes_sha256(data),
        "simulation_audit_max_abs_err": float(data.audit_max),
        "feature_names": list(data.feature_names),
        "archetype_counts": np.bincount(data.archetype_ids, minlength=len(ARCHETYPES)).tolist(),
        "benchmark": bench,
        "dr_learner_policy_value_curves": {
            "comprehensive_option5_welfare": dr_w5,
            "medical_relief_option2_welfare": dr_w2,
            "care_support_option3_distress": dr_d3,
        },
        "elapsed_seconds": time.time() - t0,
    }
    save_json(TABLES_DIR / "stage_causal.json", out)
    return out


# ---------------------------------------------------------------------------
# 7. Policy menu MILP design with Empirical Bayes shrinkage & lexicographic fairness
# ---------------------------------------------------------------------------

def run_stage_policy_design() -> dict[str, Any]:
    t0 = time.time()
    data = get_potential_data(N=8000, horizon_months=60, seed=2026)
    pd_res = run_policy_design_study(data, shadow_lump_pv=200_000.0)
    pd_res["potential_outcomes_dataset_sha256"] = potential_outcomes_sha256(data)
    pd_res["elapsed_seconds"] = time.time() - t0
    save_json(TABLES_DIR / "stage_policy_design.json", pd_res)
    return pd_res


# ---------------------------------------------------------------------------
# 8. Global sensitivity: Morris + direct Sobol + structural model ensemble
# ---------------------------------------------------------------------------

def run_stage_sensitivity(N_sobol: int = 256, S_scen: int = 48, r_morris: int = 12, n_boot: int = 100) -> dict[str, Any]:
    twin = build_twin(months=60)
    t0 = time.time()
    sens = run_global_sensitivity_study(
        twin, horizon_months=60, N_sobol=N_sobol, S_scen=S_scen, r_morris=r_morris,
        n_boot=n_boot, seed=123, cache_dir=CACHE_DIR / "sensitivity_steps",
    )
    sens["wall_seconds_including_cached_reuse"] = time.time() - t0
    save_json(TABLES_DIR / "stage_sensitivity.json", sens)
    return sens


# ---------------------------------------------------------------------------
# 9. Precomputed response-surface grid for the offline interactive explorer
# ---------------------------------------------------------------------------

def run_stage_explorer_grid() -> dict[str, Any]:
    """Simulate a 4D policy grid on CRN paths for 4 archetypes; the HTML report interpolates live in-browser."""
    t0 = time.time()
    twin = build_twin(months=60)
    bank = ScenarioBank.build(twin.macro_cal, twin.severity_dist, S=160, T=60, seed=8888)
    S = 128
    axes = {
        "cash_buffer_months": [1.0, 3.0, 6.0, 9.0, 12.0],
        "prepay_propensity": [0.0, 0.2, 0.45, 0.7, 1.0],
        "medical_plan": [0, 1, 2],
        "downsize_trigger": [0.25, 0.45, 0.65, 0.85],
    }
    ax_names = ["cash_buffer_months", "prepay_propensity", "medical_plan", "downsize_trigger"]
    shape = [len(axes[k]) for k in ax_names]
    archetype_ids = [0, 2, 3, 4]
    flat_combos = []
    for i0, v0 in enumerate(axes[ax_names[0]]):
        for i1, v1 in enumerate(axes[ax_names[1]]):
            for i2, v2 in enumerate(axes[ax_names[2]]):
                for i3, v3 in enumerate(axes[ax_names[3]]):
                    flat_combos.append(((i0, i1, i2, i3), (v0, v1, v2, v3)))
    P = len(flat_combos)
    base_from_policies = make_policy_base_vector()

    grid_data: dict[str, Any] = {}
    for a in archetype_ids:
        arr_dist = np.zeros(shape, dtype=float)
        arr_welf = np.zeros(shape, dtype=float)
        arr_forc = np.zeros(shape, dtype=float)
        arr_hard = np.zeros(shape, dtype=float)
        init_one = twin.make_initial_state(S, archetype_ids=np.full(S, a, dtype=int), initial_policy=planner_heuristic_matrix(S, np.full(S, a)))
        init_rows = init_one.take(np.tile(np.arange(S, dtype=int), P))
        pmat_rows = np.empty((P * S, len(base_from_policies)), dtype=float)
        smat = None
        for idx, (ijk, vals) in enumerate(flat_combos):
            pv = base_from_policies.copy()
            for nm, vv in zip(ax_names, vals):
                pv[POLICY_INDEX[nm]] = vv
            # Holding all other levers at planner-like baseline for the selected archetype.
            planner_ref = planner_heuristic_matrix(1, np.array([a]))[0].copy()
            mask = np.ones(14, dtype=bool)
            for nm in ax_names:
                mask[POLICY_INDEX[nm]] = False
            pv[mask] = planner_ref[mask]
            pmat_rows[idx * S:(idx + 1) * S] = pv[None, :]
        r = twin.rollout(
            pmat_rows, bank, scen_idx=np.tile(np.arange(S, dtype=int), P),
            initial_state=init_rows, months=60, apply_candidate_initial_contracts=True,
        )
        for idx, (ijk, _) in enumerate(flat_combos):
            sl = slice(idx * S, (idx + 1) * S)
            arr_dist[ijk] = float(r["distress"][sl].mean())
            arr_welf[ijk] = float(r["welfare_monthly_eq"][sl].mean())
            arr_forc[ijk] = float(r["foreclosure_rate"][sl].mean())
            hm = r["hardship_monthly_eq"][sl]
            arr_hard[ijk] = float(np.sort(hm)[int(0.95 * len(hm)):].mean())

        def flat_round(arr: np.ndarray) -> list[float]:
            return [round(float(x), 4 if np.max(arr) < 1.0 else 2) for x in arr.ravel()]

        grid_data[str(a)] = {
            "name_cn": ARCHETYPES[a].name_cn,
            "distress": flat_round(arr_dist), "welfare": flat_round(arr_welf),
            "foreclosure": flat_round(arr_forc), "hardship_cvar95": flat_round(arr_hard),
        }
    out = {
        "axis_names": ax_names, "axes": axes, "shape": shape, "order": "C-order (last axis varies fastest)",
        "scenarios_per_cell": S, "horizon_months": 60, "method": "Exact digital-twin simulation on common random numbers; browser performs 4D multilinear interpolation between grid nodes.",
        "fixed_levers_note": "Non-swept policy levers are held at each archetype's planner-heuristic baseline; selected insurance plan applies to initial underwriting.",
        "elapsed_seconds": time.time() - t0, "archetypes": grid_data,
    }
    save_json(TABLES_DIR / "stage_explorer_grid.json", out)
    return out


def make_policy_base_vector() -> np.ndarray:
    from .policies import make_policy_vector
    return make_policy_vector()


STAGE_ORDER = [
    "calibrate", "baseline", "optimize_ce", "optimize_oos", "stochastic",
    "dro", "causal", "policy_design", "sensitivity", "explorer_grid",
]


def run_stage_by_name(name: str, **kwargs) -> Any:
    mapping = {
        "calibrate": run_stage_calibrate,
        "baseline": run_stage_baseline,
        "optimize_ce": run_stage_optimize_ce,
        "optimize_oos": run_stage_optimize_oos,
        "stochastic": run_stage_stochastic,
        "dro": run_stage_dro,
        "causal": run_stage_causal,
        "policy_design": run_stage_policy_design,
        "sensitivity": run_stage_sensitivity,
        "explorer_grid": run_stage_explorer_grid,
    }
    if name not in mapping:
        raise KeyError(f"Unknown stage '{name}'. Available: {list(mapping)}")
    return mapping[name](**kwargs)
