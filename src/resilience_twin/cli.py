"""Command-line interface for Household Resilience Twin.

Usage examples:
  python -m resilience_twin calibrate
  python -m resilience_twin baseline
  python -m resilience_twin optimize-ce --arch 3 2 0
  python -m resilience_twin optimize-oos --arch 3
  python -m resilience_twin stochastic --arch 3
  python -m resilience_twin dro
  python -m resilience_twin causal --r-assignments 24
  python -m resilience_twin policy-design
  python -m resilience_twin sensitivity
  python -m resilience_twin explorer-grid
  python -m resilience_twin audit
  python -m resilience_twin figures
  python -m resilience_twin report
  python -m resilience_twin all --mode full        # full reproduction (or --mode quick for smoke run)
"""
from __future__ import annotations

import os

# Keep BLAS/OpenMP thread pools modest to avoid oversubscription on small vectorized matrices.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from pathlib import Path

from .pipeline import (
    RESULTS_DIR,
    run_stage_baseline,
    run_stage_calibrate,
    run_stage_causal,
    run_stage_dro,
    run_stage_explorer_grid,
    run_stage_optimize_ce,
    run_stage_optimize_oos,
    run_stage_policy_design,
    run_stage_sensitivity,
    run_stage_stochastic,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="resilience_twin", description="Household Resilience Twin experiment CLI")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("calibrate", help="Calibrate HMM macro regimes, EVT tails, life tables and public OOP share from real data")
    s.add_argument("--download", action="store_true", help="Refresh public snapshots from World Bank / FRED APIs")

    sub.add_parser("baseline", help="Run 10-year baseline rollouts and fan-chart summaries across 7 household archetypes")

    s = sub.add_parser("optimize-ce", help="Cross-entropy optimization of 14-dimensional private policy vector")
    s.add_argument("--arch", type=int, nargs="+", default=[3, 2, 0])
    s.add_argument("--pop", type=int, default=24)
    s.add_argument("--iters", type=int, default=10)
    s.add_argument("--s-scen", type=int, default=256)

    s = sub.add_parser("optimize-oos", help="Out-of-sample comparison of MPC, CE policy and heuristic rules")
    s.add_argument("--arch", type=int, nargs="+", default=[3])
    s.add_argument("--banks", type=int, default=3)
    s.add_argument("--s-per-bank", type=int, default=384)
    s.add_argument("--no-mpc", action="store_true", help="Skip MPC rollouts (static policy benchmark only)")

    s = sub.add_parser("stochastic", help="Two-stage MILP stochastic programming (CVaR, chance constraint, VSS/EVPI)")
    s.add_argument("--arch", type=int, nargs="+", default=[3, 2])
    s.add_argument("--s-scen", type=int, default=32)

    sub.add_parser("dro", help="Wasserstein and KL distributionally robust stress-world optimization")

    s = sub.add_parser("causal", help="Cross-fitted AIPW causal benchmark and DR-learner targeting curves")
    s.add_argument("--r-assignments", type=int, default=24)
    s.add_argument("--n", type=int, default=8000)

    sub.add_parser("policy-design", help="Budget/fairness constrained policy portfolio MILP with Empirical Bayes shrinkage")

    s = sub.add_parser("sensitivity", help="Morris + direct Sobol (24D) + structural model ensemble study")
    s.add_argument("--n-sobol", type=int, default=256)
    s.add_argument("--s-scen", type=int, default=48)
    s.add_argument("--step", choices=["all", "morris", "main", "half", "assemble"], default="all",
                   help="Run all steps at once, or run resumable sub-steps ('main'/'half' by part, 'assemble' to finalize)")
    s.add_argument("--part", type=int, default=0, help="Part index when --step is main or half")
    s.add_argument("--n-parts", type=int, default=None, help="Number of parts (default: 4 for main, 2 for half)")

    sub.add_parser("explorer-grid", help="Precompute 4D policy response grid for offline interactive explorer")

    s = sub.add_parser("audit", help="Independent cross-checks of ledgers, invariants, strong duality and analytic benchmarks")
    s.add_argument("--output", type=str, default=None)

    f_p = sub.add_parser("figures", help="Render publication-grade figures (Chinese and/or English) from persisted stage JSON results")
    f_p.add_argument("--lang", choices=["both", "zh", "en"], default="both")
    r_p = sub.add_parser("report", help="Build self-contained interactive HTML reports (English at docs/index.html, Chinese at docs/zh/index.html)")
    r_p.add_argument("--lang", choices=["both", "zh", "en"], default="both")

    s = sub.add_parser("all", help="Run the complete pipeline in dependency order")
    s.add_argument("--mode", choices=["full", "quick"], default="full", help="quick runs smaller sample sizes for smoke testing")
    s.add_argument("--download", action="store_true")
    return p


def _run_all(mode: str, download: bool) -> None:
    from .audit import run_independent_audit
    from .figures import generate_all_figures
    from .report import build_all_reports

    t0 = time.time()
    print("[1/13] calibrate", flush=True)
    run_stage_calibrate(allow_download=download)
    print("[2/13] baseline", flush=True)
    run_stage_baseline()
    arch_opt = [3, 2, 0] if mode == "full" else [3]
    print("[3/13] optimize-ce", flush=True)
    run_stage_optimize_ce(arch_ids=arch_opt, pop_size=24 if mode == "full" else 12, n_iter=10 if mode == "full" else 4, S_scen=256 if mode == "full" else 96)
    print("[4/13] optimize-oos", flush=True)
    oos_arch = [3, 2, 0] if mode == "full" else [3]
    run_stage_optimize_oos(arch_ids=oos_arch, S_per_bank=384 if mode == "full" else 192, n_banks=3 if mode == "full" else 2, run_mpc=True)
    print("[5/13] stochastic MILP", flush=True)
    run_stage_stochastic(arch_ids=[3, 2] if mode == "full" else [3], S_scen=32 if mode == "full" else 16)
    print("[6/13] DRO", flush=True)
    run_stage_dro()
    print("[7/13] causal benchmark", flush=True)
    run_stage_causal(R_assignments=24 if mode == "full" else 6, N=8000 if mode == "full" else 3000)
    print("[8/13] policy portfolio design", flush=True)
    run_stage_policy_design()
    print("[9/13] global sensitivity", flush=True)
    run_stage_sensitivity(N_sobol=256 if mode == "full" else 64, S_scen=48 if mode == "full" else 24, r_morris=12 if mode == "full" else 6, n_boot=100 if mode == "full" else 30)
    print("[10/13] explorer response grid", flush=True)
    run_stage_explorer_grid()
    print("[11/13] independent audit & verification", flush=True)
    audit = run_independent_audit()
    print("[12/13] figures (zh + en)", flush=True)
    generate_all_figures("zh")
    generate_all_figures("en")
    print("[13/13] HTML reports (en + zh)", flush=True)
    paths = build_all_reports()
    print(f"Done in {time.time() - t0:.1f}s. Audit passed={audit['all_checks_passed']}. Reports: en={paths['en']}, zh={paths['zh']}", flush=True)
    if not audit["all_checks_passed"]:
        raise SystemExit(2)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    cmd = args.command
    if cmd == "calibrate":
        res = run_stage_calibrate(allow_download=args.download)
        print(f"Calibrated K={res['macro']['selected_k']} regimes; OOP target achieved={res['public_health_calibration'].get('achieved_oop_share', res['public_health_calibration'])}; audit/params saved.")
    elif cmd == "baseline":
        res = run_stage_baseline()
        print(f"Baseline complete: max ledger audit error across mixed rollouts = {res['mixed']['planner']['overall']['audit_max_abs_err']:.3e}")
    elif cmd == "optimize-ce":
        res = run_stage_optimize_ce(arch_ids=args.arch, pop_size=args.pop, n_iter=args.iters, S_scen=args.s_scen)
        for a in args.arch:
            e = res["by_archetype"][str(a)]
            print(f"arch {a} ({e['name_cn']}): best score = {e['best_score_cny_month_eq']:.1f} CNY/mo eq, evals = {e['evaluations']}")
    elif cmd == "optimize-oos":
        res = run_stage_optimize_oos(arch_ids=args.arch, n_banks=args.banks, S_per_bank=args.s_per_bank, run_mpc=not args.no_mpc)
        for a in args.arch:
            s = res["by_archetype"][str(a)]["summary"]
            for k, v in s.items():
                print(f"arch {a} {k:22s}: welfare/mo={v['welfare_monthly_eq_mean']:.0f}, distress={v['distress_mean']:.4f}, audit={v['audit_max_abs_err']:.1e}")
    elif cmd == "stochastic":
        res = run_stage_stochastic(arch_ids=args.arch, S_scen=args.s_scen)
        for a in args.arch:
            st = res["by_archetype"][str(a)]
            print(f"arch {a}: VSS={st['vss_expected']:.1f}, EVPI={st['evpi_expected']:.1f}, identity_res={st['vss_evpi_identity_residual']:.3e}, checks={res['optimality_and_ordering_checks'][str(a)]}")
    elif cmd == "dro":
        res = run_stage_dro()
        for k, v in res["selections"].items():
            print(f"DRO {k:16s}: chosen #{v['chosen_candidate_index']}, mean stress regret={v['mean_stress_regret']:.1f}, worst={v['worst_case_stress_regret']:.1f}")
    elif cmd == "causal":
        res = run_stage_causal(R_assignments=args.r_assignments, N=args.n)
        for row in res["benchmark"]["estimator_comparison_binary_distress_pp"]:
            print(f"option {row['option']}: true={row['true_ate_distress_reduction_pp']:+.3f}pp, naive bias={row['naive_unadjusted']['bias_pp']:+.3f}pp (cov {row['naive_unadjusted']['coverage_95']:.2f}), AIPW bias={row['aipw_crossfit']['bias_pp']:+.3f}pp (cov {row['aipw_crossfit']['coverage_95']:.2f})")
    elif cmd == "policy-design":
        res = run_stage_policy_design()
        print("Policy design complete. Curve-level comparison:", res["curve_level_causal_vs_naive_comparison"])
    elif cmd == "sensitivity":
        if args.step == "all":
            res = run_stage_sensitivity(N_sobol=args.n_sobol, S_scen=args.s_scen)
            for k in ("distress", "hardship_mean", "welfare"):
                o = res["outputs"][k]
                print(f"Sobol {k:14s}: sumS1={o['sum_first_order_S1_raw']:.3f}, sumST={o['sum_ST_raw']:.3f}, halfN_rank={o['sobol_half_N_rank_corr_ST']:.3f}")
        else:
            from .pipeline import CACHE_DIR, build_twin
            from .sensitivity import assemble_sobol_parts_to_cache, run_morris_step_only, run_sobol_design_part
            cdir = CACHE_DIR / "sensitivity_steps"
            if args.step == "morris":
                run_morris_step_only(build_twin(months=60), S_scen=args.s_scen, r_morris=12, seed=123, n_jobs=8, cache_dir=cdir)
                print("Morris step cached.")
            elif args.step in ("main", "half"):
                nparts = args.n_parts or (4 if args.step == "main" else 2)
                kind = "sobol_main" if args.step == "main" else "sobol_half"
                t0p = time.time()
                p = run_sobol_design_part(build_twin(months=60), kind, args.part, nparts, N_sobol=args.n_sobol, S_scen=args.s_scen, r_morris=12, seed=123, n_jobs=8, cache_dir=cdir)
                print(f"Saved {p.name} ({time.time()-t0p:.1f}s)")
            elif args.step == "assemble":
                nmain = args.n_parts or 4
                nhalf = 2
                written = assemble_sobol_parts_to_cache(N_sobol=args.n_sobol, S_scen=args.s_scen, n_boot=100, n_parts_main=nmain, n_parts_half=nhalf, cache_dir=cdir)
                res = run_stage_sensitivity(N_sobol=args.n_sobol, S_scen=args.s_scen, r_morris=12, n_boot=100)
                print(f"Assembled {written}; saved stage_sensitivity.json.")
                for k in ("distress", "hardship_mean", "hardship_cvar95", "welfare"):
                    o = res["outputs"][k]
                    print(f"Sobol {k:15s}: sumS1={o['sum_first_order_S1_raw']:.3f}, sumST={o['sum_ST_raw']:.3f}, s1>st={o['s1_exceeds_st_fraction']:.2f}, halfN_rank={o['sobol_half_N_rank_corr_ST']:.3f}, morris_sp={o['spearman_rank_corr_morris_mu_star_vs_sobol_ST']:.3f}")
    elif cmd == "explorer-grid":
        res = run_stage_explorer_grid()
        print(f"Explorer grid simulated ({res['shape']}) in {res['elapsed_seconds']:.1f}s")
    elif cmd == "audit":
        from .audit import run_independent_audit
        res = run_independent_audit(output_path=Path(args.output) if args.output else None)
        la = res["ledger_audit"]
        print(f"Independent audit all_checks_passed={res['all_checks_passed']}; max internal cash residual={la.get('max_internal_cash_residual_cny', float('nan')):.2e} CNY, external BS-vs-accrual NW diff={la.get('max_external_nw_vs_accrual_abs_cny', float('nan')):.2e} CNY")
        if not res["all_checks_passed"]:
            return 2
    elif cmd == "figures":
        from .figures import generate_all_figures
        langs = ["zh", "en"] if args.lang == "both" else [args.lang]
        for lg in langs:
            figs = generate_all_figures(lg)
            print(f"Generated {len(figs)} {lg} figures -> {figs[0].parent}/")
    elif cmd == "report":
        from .report import build_all_reports, build_html_report
        if args.lang == "both":
            paths = build_all_reports()
            print(f"Interactive reports built: en={paths['en']}, zh={paths['zh']}")
        else:
            path = build_html_report(args.lang)
            print(f"Interactive report built ({args.lang}): {path}")
    elif cmd == "all":
        _run_all(args.mode, args.download)
    print(f"[{cmd}] finished in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
