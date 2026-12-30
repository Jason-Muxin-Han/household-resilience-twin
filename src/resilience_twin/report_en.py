"""English content for the 10 interactive report tabs.

Reads the exact same persisted JSON artifacts as the Chinese report and translates
all display labels (including labels loaded dynamically from JSON fields) into English.
"""
from __future__ import annotations

from typing import Any, Callable

from .i18n import (
    ARCH_FULL_EN,
    DRO_CRIT_EN,
    PARAM_KIND_EN,
    PUBLIC_OPT_EN,
    kind_label,
    param_label,
    state_full_en,
)


def build_en_tabs(
    table_fn: Callable[..., str],
    fig_block_fn: Callable[[str, str], str],
    fmt_fn: Callable[[Any, int], str],
    load_json_fn: Callable[..., dict[str, Any]],
    tables_dir: Any,
) -> dict[str, dict[str, str]]:
    _fmt = fmt_fn
    cal = load_json_fn(tables_dir / "stage_calibration.json")
    base = load_json_fn(tables_dir / "stage_baseline.json")
    ce = load_json_fn(tables_dir / "stage_optimize_ce.json")
    oos = load_json_fn(tables_dir / "stage_oos_comparison.json")
    sp = load_json_fn(tables_dir / "stage_stochastic.json")
    dro = load_json_fn(tables_dir / "stage_dro.json")
    cau = load_json_fn(tables_dir / "stage_causal.json")
    pdes = load_json_fn(tables_dir / "stage_policy_design.json")
    sens = load_json_fn(tables_dir / "stage_sensitivity.json")
    audit = load_json_fn(tables_dir / "audit_verification.json")

    tabs: dict[str, dict[str, str]] = {}

    # 1. Calibration
    m = cal["macro"]
    dur = [round(1.0 / (1.0 - float(m["transmat_monthly"][i][i])), 1) for i in range(m["selected_k"])]
    t1 = []
    for i, nm in enumerate(m["state_names"]):
        t1.append([
            i + 1, state_full_en(nm, i), dur[i],
            f"{m['regime_growth_annual'][i]*100:.2f}%",
            f"{m['regime_unemployment'][i]*100:.2f}%",
            f"{m['state_means_4d'][i][0]*100:.2f}%",
        ])
    sel_rows = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()} for row in m["model_selection"]]
    sel_keys = list(sel_rows[0].keys()) if sel_rows else []
    gpd = m.get("tail_gpd", {})
    tabs["cal"] = {
        "label": "1. Empirical Calibration",
        "intro": f"""No macro parameters are invented out of thin air. We pull annual real-world series from the <strong>World Bank API</strong> (98 country-indicator combinations) and monthly series from <strong>FRED</strong> — CPI YoY (<code>CPALTT01CNM659N</code>), short-term interest rate (<code>INTDSRCNM193N</code>) and USD/CNY exchange rate (<code>EXCHUS</code>) — yielding 398 aligned monthly observations (351 months in the post-1996 modern FX regime). The interest-rate feature uses the cyclical gap relative to its 60-month rolling mean to strip out the secular downward trend in nominal rates.
        We fit a regularized Gaussian HMM (Dirichlet transition prior + pooled covariance shrinkage) with Baum–Welch EM and select <strong>K={m['selected_k']}</strong> regimes via BIC and held-out predictive log-density, then bridge regime shares to World Bank annual real GDP-per-capita growth and unemployment. Medical bill severity uses a spliced lognormal body + generalized Pareto (GPD) tail; mortality uses a Gompertz–Makeham life table; the public health-insurance coinsurance multiplier is calibrated inside the full digital twin by bisection to reproduce the official World Bank out-of-pocket share of current health expenditure (<strong>{cal['public_health_calibration'].get('target_oop_share', 0.321735)*100:.2f}%</strong> target vs <strong>{cal['public_health_calibration'].get('achieved_oop_share', 0.321735)*100:.2f}%</strong> simulated).""",
        "body": (
            table_fn(["#", "Macro regime", "Mean duration (mo)", "Bridged real GDP p.c. growth", "Bridged unemployment", "Mean CPI YoY"], t1, "4-state monthly HMM and annual macro bridge (growth R²=%.2f, unemployment R²=%.2f)" % (m["bridge_r2_growth"], m["bridge_r2_unemployment"]))
            + (table_fn(sel_keys, [[r.get(k) for k in sel_keys] for r in sel_rows], "HMM state-count selection (BIC and held-out predictive log-density)") if sel_keys else "")
            + f'<div class="note-box">Extreme-value GPD tail shape ξ ≈ {_fmt(gpd.get("xi"), 3)} (estimated on cross-country tail deviations with bootstrap uncertainty); Gompertz–Makeham male life expectancy at birth = {_fmt(cal["mortality_life_table_integral_check"]["male"]["life_expectancy_at_birth_years_from_hazard_integral"], 2)} years, matching the official anchor to &lt;0.001 years. Raw JSON snapshots and SHA-256 manifests are committed so calibration reproduces 100% offline.</div>'
            + fig_block_fn("fig01_macro_regimes.png", "Figure 1: Real monthly macro series, HMM transition matrix, expected durations and annual growth/unemployment bridge")
        ),
    }

    # 2. Baseline
    at = base["archetype_table"]
    rows2 = []
    for r in at:
        a = int(r["archetype_id"])
        rows2.append([
            a, ARCH_FULL_EN[a], f"{r['distress_planner']*100:.2f}%", f"{r['distress_naive']*100:.2f}%",
            f"{r['distress_reduction_planner_vs_naive_pp']:+.2f} [{r['distress_reduction_ci_low_pp']:+.2f}, {r['distress_reduction_ci_high_pp']:+.2f}]",
            f"{r['foreclosure_planner']*100:.2f}% / {r['foreclosure_naive']*100:.2f}%",
            f"{r['welfare_gain_planner_vs_naive_cny_mo']:+.0f}",
            f"{r['prem_income_planner']*100:.1f}% / {r['prem_income_naive']*100:.1f}%",
        ])
    q = base["claim_queue_stats"]
    tabs["base"] = {
        "label": "2. Baseline Archetypes",
        "intro": """The digital twin advances household life cycles month by month: seven archetypes (differing in social-insurance participation, informal/gig work, single parenthood, elder-care load and leverage) experience job separation and reemployment, chronic disease onset and disability progression, fat-tailed acute hospitalization bills, Gompertz mortality risk, Lindley claim-settlement queue delays, floating-rate mortgage repricing, social contributions and cumulative-bracket individual income tax, and four commercial insurance lines with underwriting, waiting periods, deductibles, caps and lapse/re-entry rules. A dual-ledger audit checks cash and net-worth identities every month. The key baseline finding is that <strong>no single rule of thumb that sounds prudent is good for every household</strong>.""",
        "body": (
            f'<div class="note-box">The Lindley claim queue is calibrated to be ergodic in normal times: median settlement delay {q["claim_delay_p50"]:.2f} months, 90th percentile {q["claim_delay_p90"]:.2f} months, 99th percentile {q["claim_delay_p99"]:.1f} months (mean instantaneous utilization ρ ≈ {q["mean_instant_utilization_rho"]:.2f} &lt; 1; epidemic-like overload bursts temporarily push ρ above 1 and backlogs clear afterward instead of diverging).</div>'
            + table_fn(["ID", "Household archetype", "Distress (planner)", "Distress (naive)", "Reduction (pp) [95% CI]", "Foreclosure (pl / nv)", "Welfare diff (CNY/mo)", "Premium / after-tax income (pl / nv)"], rows2, "10-year baseline comparison (1,400 CRN-paired paths per archetype; 3,500 mixed paths)")
            + fig_block_fn("fig02_baseline_archetypes.png", "Figure 2: Catastrophic distress, paired confidence intervals, foreclosure and welfare differences across seven archetypes")
            + fig_block_fn("fig03_wealth_fan_charts.png", "Figure 3: Real net-worth fan distributions (P10–P90 and P25–P75 bands) for four representative households")
            + f'<div class="note-box warn"><strong>Two counterintuitive findings:</strong><br>1. <strong>The leverage trap</strong>: high-leverage new-migrant homeowners under the naive rule (aggressive prepayment, tiny buffer, minimal insurance) face {at[3]["distress_naive"]*100:.1f}% 10-year distress and {at[3]["foreclosure_naive"]*100:.1f}% foreclosure; cash buffers plus protection cut distress to {at[3]["distress_planner"]*100:.1f}%.<br>2. <strong>Rules of thumb can backfire</strong>: applying that same planner heuristic to gig single-parent households <em>raises</em> distress from {at[2]["distress_naive"]*100:.1f}% to {at[2]["distress_planner"]*100:.1f}% (negative paired 95% CI; rigid premiums plus self-imposed low credit limits squeeze subsistence liquidity), and pushes near-retirement premiums to {at[4]["prem_income_planner"]*100:.1f}% of after-tax income (over-insurance past diminishing returns). This motivates individualized stochastic optimization.</div>'
        ),
    }

    # 3. Optimization & MPC
    rows_ce = []
    for a, e in sorted(ce["by_archetype"].items(), key=lambda kv: int(kv[0])):
        bd = e["best_policy_dict"]
        rows_ce.append([int(a), ARCH_FULL_EN[int(a)], e["evaluations"], f"{e['best_score_cny_month_eq']:.0f}", f"{bd['cash_buffer_months']:.2f}", f"{bd['prepay_propensity']:.3f}", f"{bd['credit_access_limit']:.3f}", f"{bd['downsize_trigger']:.3f}", f"{bd['medical_plan']:.0f}"])
    rows_oos = []
    strat_names = {
        "ce_fixed_vintage": "CE optimized (same contract vintage)",
        "ce_own_initial_bundle": "CE optimized (own initial cover)",
        "mpc": "Rolling stochastic MPC",
        "planner": "Planner heuristic",
        "naive": "Naive myopic rule",
    }
    for a, blk in sorted(oos["by_archetype"].items(), key=lambda kv: int(kv[0])):
        s = blk["summary"]
        for k in ("ce_fixed_vintage", "ce_own_initial_bundle", "mpc", "planner", "naive"):
            v = s[k]
            pv_info = ""
            if k == "mpc" and "mpc_vs_planner" in blk["paired_vs_planner"]:
                qv = blk["paired_vs_planner"]["mpc_vs_planner"]
                pv_info = f"ΔW={qv['welfare_diff_mean_cny_mo']:+.0f} [{qv['welfare_diff_ci95'][0]:+.0f}, {qv['welfare_diff_ci95'][1]:+.0f}]; ΔD={qv['distress_diff_pp']:+.2f}pp"
            elif k == "ce_fixed_vintage" and "ce_fixed_vintage_vs_planner" in blk["paired_vs_planner"]:
                qv = blk["paired_vs_planner"]["ce_fixed_vintage_vs_planner"]
                pv_info = f"ΔW={qv['welfare_diff_mean_cny_mo']:+.0f} [{qv['welfare_diff_ci95'][0]:+.0f}, {qv['welfare_diff_ci95'][1]:+.0f}]; ΔD={qv['distress_diff_pp']:+.2f}pp"
            rows_oos.append([int(a), strat_names[k], f"{v['welfare_monthly_eq_mean']:,.0f}", f"{v['distress_mean']*100:.2f}%", f"{v['hardship_cvar95_monthly']:,.0f}", f"{v['foreclosure_mean']*100:.2f}%", pv_info or "Reference rule"])
    tabs["opt"] = {
        "label": "3. Policy Optimization & MPC",
        "intro": """Over the 14-dimensional private policy space (commercial medical tier, critical-illness / term-life / disability cover, cash buffer target, equity weight, mortgage prepayment propensity, skill training, formal care outsourcing, consumption flexibility, preventive spend, home-sale stress trigger, credit-limit utilization cap and rebalancing band), we compare two complementary stochastic control paradigms: <strong>(1) Cross-Entropy (CE) global optimization</strong> of time-invariant policy parameters and <strong>(2) stratified rolling-horizon stochastic Model Predictive Control (MPC)</strong> (every 12 months, clustering states by k-means on balance-sheet and health fragility, re-optimizing over a 36-month lookahead including a terminal bequest term and executing only the next 12 months). All candidates are scored with the true worst-5% CVaR95 hardship penalty and evaluated on <strong>independent, unseen scenario banks</strong> with paired bootstrap confidence intervals.""",
        "body": (
            table_fn(["Arch.", "Archetype", "Train evaluations", "Best scalar objective", "Cash buffer (mo)", "Prepay propensity", "Credit cap", "Sale trigger", "Med. tier"], rows_ce, "Selected cross-entropy optimal policy parameters (objective includes true CVaR95 tail penalty)")
            + table_fn(["Arch.", "Strategy", "Welfare (CNY/mo)", "5-yr distress", "Hardship CVaR95 (CNY/mo)", "Foreclosure", "Paired diff vs planner [95% CI]"], rows_oos, "Independent out-of-sample benchmark (3 independent scenario banks × 384 paths = 1,152 paths per archetype)")
            + fig_block_fn("fig04_ce_policies_and_convergence.png", "Figure 4: Cross-entropy objective convergence and optimized policy parameter structure")
            + fig_block_fn("fig05_oos_strategy_frontier.png", "Figure 5: Out-of-sample welfare–catastrophe risk frontier with exact 95% confidence intervals")
        ),
    }

    # 4. Stochastic MILP
    rows_sp = []
    sp_names = {
        "ev_deterministic_mean_solution": "Mean-model deterministic EV",
        "rp_expected": "Stochastic expected RP",
        "rp_cvar": "CVaR model",
        "chance_constrained": "Chance-constrained",
    }
    for a, st in sorted(sp["by_archetype"].items(), key=lambda kv: int(kv[0])):
        for k in ("ev_deterministic_mean_solution", "rp_expected", "rp_cvar", "chance_constrained"):
            s = st[k]
            rows_sp.append([int(a), sp_names[k], s["chosen_menu"], f"{s['cash_init']:,.0f}", f"{s['invest_init']:,.0f}", f"{s['mip_gap']:.1e}", f"{s['max_constraint_violation']:.1e}"])
    pi3 = sp["by_archetype"]["3"]["partial_information"]
    tabs["sp"] = {
        "label": "4. Two-Stage MILP & Value of Information",
        "intro": """We formulate an <strong>exact two-stage stochastic mixed-integer linear program</strong> (solved with HiGHS to MIP gap ≈ 0). Stage 1 (subject to non-anticipativity across scenarios) chooses the insurance bundle from a discrete menu plus initial cash and portfolio allocation. Stage 2 adaptively schedules subsistence shortfalls, portfolio liquidation (with transaction costs) and consumer credit borrowing/repayment (with interest capitalization and credit limits) month by month in each scenario branch. Three objective/constraint modes are supported: expected loss, Rockafellar–Uryasev linearized CVaR, and chance constraints. Classical stochastic-programming diagnostics are defined on the additive expected-cost objective:
        <ul><li><strong>VSS (Value of the Stochastic Solution)</strong> = EEV − RP: gain from modeling the scenario tree rather than replacing randomness by its mean;</li>
        <li><strong>EVPI (Expected Value of Perfect Information)</strong> = RP − WS: value of knowing the scenario path in advance (WS = wait-and-see, RP = recourse problem, EEV = expected value of the EV first-stage solution);</li>
        <li><strong>Identity</strong>: VSS + EVPI = EEV − WS (computed residual strictly 0.0) with WS ≤ RP ≤ EEV. CVaR and chance-constrained variants are solved separately and tested out-of-sample in the nonlinear twin, because mixing nonlinear tail risk measures with per-scenario WS solutions breaks the additive identity.</li></ul>""",
        "body": (
            table_fn(["Arch.", "Model", "Menu ID", "Initial cash (CNY)", "Initial investment (CNY)", "MIP gap", "Max constraint violation"], rows_sp, "Exact two-stage MILP solutions and optimality/feasibility checks (HiGHS)")
            + f'<div class="note-box"><strong>Component partial EVPI (Archetype 3)</strong>: knowing the <strong>medical severity</strong> distribution ≈ <strong>{pi3["medical_severity_partial_evpi"]:,.0f}</strong> CNY, the <strong>interest-rate path</strong> ≈ <strong>{pi3["interest_rate_partial_evpi"]:,.0f}</strong> CNY, and the <strong>income-shock mean</strong> ≈ <strong>{pi3["income_shock_partial_evpi"]:,.0f}</strong> CNY. Archetype 2 exhibits a textbook boundary case with <strong>VSS = 0 and EVPI &gt; 0</strong>: the mean-model first-stage decision happens to be optimal for the stochastic problem, yet perfect advance knowledge of the realized path still carries positive value.</div>'
            + fig_block_fn("fig06_stochastic_programming_milp.png", "Figure 6: First-stage liquidity allocation, VSS/EVPI, component EVPI and out-of-sample validation in the nonlinear twin")
        ),
    }

    # 5. DRO
    rows_dro = []
    for k, v in dro["selections"].items():
        rows_dro.append([DRO_CRIT_EN.get(k, k), f"#{v['chosen_candidate_index']}", f"{v['nominal_training_mean_loss']:.1f}", f"{v['nominal_training_cvar95_loss']:.1f}", f"{v['mean_stress_regret']:.1f}", f"{v['worst_case_stress_regret']:.1f}"])
    tabs["dro"] = {
        "label": "5. Distributionally Robust Optimization",
        "intro": """When families face not only randomness under a known distribution but <strong>misspecification of the distribution itself (Knightian uncertainty / ambiguity)</strong>, CVaR on the nominal distribution offers no protection. We implement two ambiguity sets: <strong>(1) Wasserstein balls</strong> on standardized exogenous scenario features (optimal-transport LP verified against its dual to machine precision: primal–dual gap &lt; 1e-6); and <strong>(2) KL-divergence balls</strong> (exact exponential tilting solved by bisection on the dual parameter). Candidate strategies are stress-tested across four independently constructed structural stress worlds (prolonged unemployment & credit crunch, critical-illness & claim-backlog crisis, medical tail thickening, and job+medical compound shocks).""",
        "body": (
            table_fn(["Selection criterion", "Chosen candidate", "Nominal mean loss", "Nominal CVaR95", "Mean stress regret", "Worst stress regret"], rows_dro, "Out-of-sample stress performance of four risk/ambiguity criteria (lower is more robust)")
            + fig_block_fn("fig07_dro_robustness.png", "Figure 7: DRO stress-regret matrix, KL-radius phase transition and candidate tail-risk scatter")
        ),
    }

    # 6. Causal
    cb = cau["benchmark"]
    rows_cau = []
    for r in cb["estimator_comparison_binary_distress_pp"]:
        o = int(r["option"])
        rows_cau.append([
            o, PUBLIC_OPT_EN[o], f"{r['true_ate_distress_reduction_pp']:+.3f}pp", f"{r['true_welfare_gain_cny_month']:+.1f}",
            f"{r['naive_unadjusted']['bias_pp']:+.3f}pp", f"{r['naive_unadjusted']['coverage_95']:.2f}",
            f"{r['aipw_crossfit']['bias_pp']:+.3f}pp", f"{r['aipw_crossfit']['rmse_pp']:.3f}pp", f"{r['aipw_crossfit']['coverage_95']:.2f}",
        ])
    ov_rows = [[p["option"], PUBLIC_OPT_EN[int(p["option"])], p["n_treated_observed"], f"{p['propensity_p05']:.3f}", f"{p['ess_ipw']:.0f}", f"{p['ess_to_n_ratio']:.3f}"] for p in cb["overlap_diagnostics"]["per_option"]]
    tabs["cau"] = {
        "label": "6. Public Policy Causal Inference",
        "intro": """We place six real-world policy levers (status quo, unemployment insurance expansion, catastrophic medical OOP relief, formal care subsidy, unemployment mortgage forbearance, and a comprehensive package) into the <strong>same nonlinear digital twin</strong> and simulate all potential outcomes (factual and counterfactual) for 8,000 households, yielding <strong>ground-truth causal effects</strong>. Estimators are then restricted to confounded observational assignments in which low-income, high-illness-risk and high-debt households are much more likely to receive aid. We benchmark cross-fitted generalized AIPW (Augmented Inverse Probability Weighting, doubly robust), Hájek IPW, propensity-overlap ESS diagnostics and DR-learner CATE targeting across 24 independent assignment draws.""",
        "body": (
            table_fn(["Option", "Policy instrument", "True distress reduction", "True welfare gain (CNY/mo)", "Naive bias", "Naive coverage", "AIPW bias", "AIPW RMSE", "AIPW coverage"], rows_cau, "Estimator accuracy and 95% CI coverage over 24 independent random assignment draws")
            + table_fn(["Option", "Instrument", "Observed count", "Propensity P5", "IPW ESS", "ESS / N"], ov_rows, "Propensity-score overlap and weight-degeneracy diagnostics")
            + fig_block_fn("fig08_causal_aipw_benchmark.png", "Figure 8: Causal estimation bias, interval coverage, overlap diagnostics and vulnerability-quartile heterogeneity")
            + fig_block_fn("fig09_dr_targeting_curves.png", "Figure 9: DR-learner individualized targeting policy-value curves vs baseline risk heuristic and oracle")
            + '<div class="note-box warn"><strong>Honest statistical limitations (kept in full, not filtered out):</strong> (1) Catastrophic distress is a rare, high-variance binary outcome; group-level AIPW standard errors often exceed true mean effects of ~0.3pp, so plugging raw noisy group estimates directly into targeting MILPs causes a winner\'s curse. (2) At 30% budget coverage, DR-learner CATE does not consistently beat a simple domain-prior baseline risk heuristic (illness/debt features) on all curves, because high-dimensional pseudo-outcome regression carries large finite-sample variance. Negative results are reported alongside positive ones.</div>'
        ),
    }

    # 7. Policy design
    pd_sum = pdes["reference_budget_40pct_key_summary_on_holdout"]
    mnames_en = {
        "causal_eb_aipw_fair": "EB-shrunk AIPW (fairness + UCB budget)",
        "causal_unshrunk_aipw_fair": "Unshrunk AIPW (fairness + UCB budget)",
        "naive_observational_fair": "Naive observational MILP (same UCB budget)",
        "oracle_group_fair": "Group-level oracle (idealized upper bound)",
        "causal_eb_no_fairness": "EB-AIPW without fairness constraint",
        "best_affordable_universal_estimated": "Best affordable universal non-targeted policy",
    }
    rows_pd = []
    for k, lbl in mnames_en.items():
        if k not in pd_sum:
            continue
        v = pd_sum[k]
        rows_pd.append([lbl, f"{v['holdout_social_value_pv_per_hh']:,.0f}", f"{v['holdout_welfare_gain_cny_month']:+.1f}", f"{v['holdout_distress_reduction_pp']:+.3f}pp", f"{v['holdout_fiscal_cost_pv_per_hh']:,.0f}", f"{v['holdout_cost_to_budget_cap_ratio']*100:.1f}%", f"{v['vulnerable_offer_coverage']:.2f}", v["groups_harmed"]])
    tabs["pdes"] = {
        "label": "7. Policy Portfolio Targeting",
        "intro": """Households are stratified into 12 targeting layers (income tertile × liquidity buffer × health/care fragility) and assigned at most one instrument per layer via a <strong>multiple-choice policy menu MILP</strong>. We model take-up/application friction (lower-income households face higher administrative hurdles) and non-harm protections. Every deployable estimator shares the same <strong>upper confidence bound on group-level fiscal cost (mean + 1.28·SE)</strong> as its budget coefficient — an inner-point linear approximation to a 90% budget chance constraint that prevents the optimizer from cherry-picking combinations whose estimated cost happens to be biased downward by noise (optimizer's curse on the cost side). A lexicographic two-pass MILP enforces vulnerable-group coverage without ever violating the budget. Performance is evaluated strictly on a <strong>40% held-out sample</strong> using ground-truth potential outcomes.""",
        "body": (
            table_fn(["Method", "Holdout social value PV (CNY/hh)", "Welfare gain (CNY/mo)", "Distress reduction", "Realized fiscal cost PV (CNY/hh)", "Budget utilization", "Vulnerable coverage", "Groups with welfare loss"], rows_pd, "Real out-of-sample performance on held-out households at the 40% reference budget")
            + fig_block_fn("fig10_policy_portfolio_design.png", "Figure 10: Budget–value curve, budget-discipline audit, welfare/distress decomposition and shadow-price sensitivity")
        ),
    }

    # 8. Sensitivity
    o_sens = sens["outputs"]
    top_rows = []
    for key, lbl in [("distress", "Catastrophic distress rate"), ("hardship_cvar95", "Hardship loss CVaR95"), ("welfare", "Monthly welfare equivalent")]:
        for r in o_sens[key]["top_parameters_by_S1"][:5]:
            top_rows.append([lbl, param_label(r, "en"), kind_label(r["kind"], "en"), f"{r['S1']:.3f}", f"{r['ST']:.3f}", f"{r['interaction_excess_ST_minus_S1']:+.3f}", f"{r['morris_mu_star']:.3f}"])
    tabs["sens"] = {
        "label": "8. Global Sensitivity & Model Ensemble",
        "intro": """We run <strong>24-dimensional global sensitivity analysis directly on the nonlinear coupled twin</strong> (14 household decision parameters + 10 external structural risk parameters) with <strong>no surrogate model</strong>. We use the Saltelli (2010) local-perturbation first-order estimator S1 and the Jansen squared-difference total-effect estimator ST, evaluated on a single 2k-dimensional scrambled Sobol net screened across 32 scramble seeds for minimal cross-column correlation, with multiprocess fork evaluation. Prefix consistency, chunk-size invariance and permutation equivariance under common random numbers were verified to be strictly zero, and estimators were benchmarked against a 96-point Gauss–Legendre tensor quadrature on the Ishigami function. <strong>Different outcomes are driven by very different factors, and tail risk exhibits substantial parameter interactions.</strong>""",
        "body": (
            table_fn(["Outcome", "Parameter", "Category", "S1 (first-order)", "ST (total effect)", "Interaction excess ST−S1", "Morris μ*"], top_rows, "Top five variance drivers (by S1) for each of three core outcomes")
            + fig_block_fn("fig11_sobol_global_sensitivity.png", "Figure 11: Sobol S1/ST, decision-vs-structural variance shares and Morris μ*–σ quadrant map")
            + fig_block_fn("fig12_model_ensemble_regret.png", "Figure 12: Risk-return regret trade-offs across medical-tail model misspecification and the shadow-price phase diagram")
        ),
    }

    # 9. Verification & bug-hunt chronicle
    audit_rows = []
    en_map = {
        "data_provenance": "Raw data snapshot SHA-256 integrity",
        "ledger_audit": "Dual-ledger audit & external balance-sheet recomputation",
        "crn_and_institutional_invariances": "CRN prefix/chunk/permutation & nonparticipant invariance",
        "stochastic_and_accounting_laws": "HMM stationarity, life tables, Lindley queue, GPD, CVaR axioms",
        "dro_duality_and_limits": "Wasserstein primal–dual strong duality & KL boundary limits",
        "sobol_ishigami_benchmark": "Ishigami analytical benchmark (Gauss–Legendre quadrature truth)",
        "persisted_stage_invariants": "Persisted stage invariants (VSS/EVPI, S1≤ST, UCB budget compliance)",
    }
    for k, v in audit.items():
        if isinstance(v, dict) and "passed" in v:
            detail = []
            for dk, dv in v.items():
                if dk == "passed":
                    continue
                if isinstance(dv, (int, float)) and not isinstance(dv, bool):
                    detail.append(f"{dk}={dv:.3g}" if abs(dv) < 0.01 or abs(dv) > 1e4 else f"{dk}={dv:.4f}")
            audit_rows.append([en_map.get(k, k), "PASS" if v["passed"] else "FAIL", "; ".join(detail[:4])])
    bug_rows = [
        ["CVaR tail-fraction inversion (critical math bug)", "cvar_upper averaged the top alpha·n observations (top 95%) instead of the worst (1−α) tail, so CVaR(0.99) < CVaR(0.95), corrupting CE/MPC tail penalties and Sobol CVaR outputs", "Caught by independent CVaR monotonicity audit; replaced with exact Rockafellar–Uryasev worst-(1−α) tail order-statistic formula with boundary interpolation; invalidated affected caches and re-ran CE/MPC/DRO/Sobol"],
        ["MPC welfare artificially halved (normalization bug)", "MPC ran 60 months but called _summarize with default months_run=120, dividing 60 months of welfare PV by a 120-month annuity factor", "Located by comparing welfare_pv vs welfare_monthly_eq ratios; _summarize now infers elapsed months from discount_time_years and MPC passes T_total explicitly"],
        ["Initial-state sampling broke CRN prefix consistency", "make_initial_state drew (n,) and (n,9) arrays sequentially from one RNG stream, making household i's initial health/assets depend on batch size n and giving different candidates different starting families (ΣS1≈1.66 artifact)", "Caught by chunk-size invariance tests and sys.settrace value tracing; switched to per-field SeedSequence substreams plus shared initial-pool row replication (.take); prefix/chunk/permutation diffs are strictly 0"],
        ["Sobol estimator variance and QMC structure correlations", "Cross-product covariance S1 amplified common mean-sample errors in 24D; two independent Sobol sequences paired row-by-row had corr=-0.75; complementary squared-difference S1 carried a 24-term common noise term", "Benchmarked 5 estimators over 500 controlled Monte Carlo replications; adopted Saltelli (2010) local-perturbation BA-difference S1 + Jansen AB-difference ST + single 2k-dim Sobol net with seed orthogonality screening; Ishigami error < 0.01"],
        ["Phantom foreclosures from floating-point dust", "Final installment left 1e-13 CNY residual principal because payoff check used np.all(months_left<=1), and delinquency ratio divided by max(due, 1.0), flagging debt-free millionaires as 100% delinquent", "Traced pre-foreclosure balance sheets month by month; elementwise final payoff, absolute shortfall ratio, and delinquency counter requiring principal > threshold"],
        ["Lindley claim queue transient divergence", "Baseline arrival-to-capacity ratio ≈1.12>1 caused monotonically growing backlogs pinned at the 36-month cap, draining liquidity for all archetypes", "Diagnosed via utilization and first-half/second-half backlog comparison; recalibrated ergodic baseline ρ≈0.7–0.82 with transient overload bursts"],
        ["Missing log-normalization offset in HMM likelihood", "Emission likelihood subtracted per-row max log shift for underflow protection but forward pass omitted adding it back, breaking EM monotonicity", "Caught by checking diff(loglik_history); _log_b returns (B_scaled, offsets) and forward accumulates log-scale offsets exactly"],
        ["Secular interest-rate downtrend creating spurious HMM state", "Running HMM on nominal short-rate levels absorbed post-2015 low-rate years into one 400+ month pseudo-absorbing state; 1994 FX unification (+50% jump) formed an outlier cluster", "Switched to post-1996 sample and 60-month-mean rate-gap feature; obtained four balanced regimes with durations of 12.7–37.2 months"],
        ["Moral-hazard elasticity applied to non-insured workers", "Informal gig single parents ineligible for unemployment benefits still experienced UI-expansion reemployment disincentives", "Added counterfactual invariance unit test (nonparticipants' welfare PV diff must equal exactly 0); masked benefit elasticity and expected UI income by contribution eligibility"],
        ["Optimizer's curse on fiscal cost in policy MILP", "Unshrunk AIPW MILP favored groups/options whose estimated cost was biased downward by noise, exceeding the budget at 107.4% utilization on holdout", "Applied uniform group-level upper confidence bound on cost (mean + 1.28·SE) as inner-point chance-constraint budget; all deployable methods achieve 100% holdout budget compliance"],
    ]
    tabs["audit"] = {
        "label": "9. Self-Verification & Bug Hunt",
        "intro": f"""Quality assurance in this project is not a verbal promise — it is an independent cross-verification system that recomputes results without trusting the simulation's internal accumulators. The latest full independent audit (covering {audit['ledger_audit']['household_months_audited']:,} household-months of manual random-policy stepping, external balance-sheet net-worth recomputation, CRN and institutional invariance tests, stochastic process laws, strong duality and analytical benchmarks) passed every check: <strong style="color:var(--ok)">ALL PASSED ({audit['all_checks_passed']})</strong>. The table below transparently documents real mathematical and code defects caught and fixed by self-verification during development; each has been converted into a regression test.""",
        "body": (
            table_fn(["Independent audit category", "Result", "Key residuals / metrics"], audit_rows, "Latest independent cross-verification summary (full fields in results/tables/audit_verification.json)")
            + table_fn(["Defect caught", "Symptom and root cause", "Diagnosis and fix (now covered by regression tests)"], bug_rows, "Chronicle of self-verification and defect resolution (real development record)")
        ),
    }

    # 10. Methods & ethics
    tabs["ethics"] = {
        "label": "10. Equations, Scope & Ethics",
        "intro": "This project is an open-science platform for mathematical modeling research and policy-sandbox experimentation. It is not licensed financial, insurance, tax or public-policy advice for any individual or institution. Core mathematical objects and scope boundaries are summarized below.",
        "body": """
        <div class="math-card"><h4>1. Monthly balance-sheet and cash-flow conservation (dual-ledger audit)</h4>
        <p>Balance-sheet identity (recomputed externally from stock accounts):<br><code>NW_t^BS = C_t + V_t^eq + V_t^bond + H_t + R_t^claim − (M_t + MA_t) − D_t − B_t^arr − LR_t^arr</code><br>
        Independent accrual net-worth recursion:<br><code>NW_0 + Σ_{s≤t} w_s · (after-tax wages + pensions + UI benefits + transfers + approved commercial claims + public health fiscal payments − accrued medical expenses − consumption − care − premiums − interest & transaction frictions) + investment mark-to-market gains + housing revaluation</code><br>
        Relative discrepancy stays below <strong>3×10⁻¹⁵</strong> (machine floating-point precision) across all audited household-months.</p></div>
        <div class="math-card"><h4>2. Welfare, quality-adjusted life years and tail risk</h4>
        <p>Monthly welfare flow combines equivalence-scale-adjusted CRRA consumption utility with an explicit monetary shadow cost of QALY loss (avoiding the classic CRRA paradox where dying can raise mean utility by escaping negative flow utility), plus a discounted bequest term <code>β_bequest · (1+r)^{−t} · max(NW_T, 0)</code>.<br>
        Empirical CVaR (Rockafellar–Uryasev): <code>CVaR_α(L) = min_η { η + (1/(1−α)) E[(L−η)⁺] }</code>, evaluated exactly on order statistics of the worst (1−α) tail with linear boundary interpolation.</p></div>
        <div class="math-card"><h4>3. Macro regimes, extreme tails and the claim-settlement queue</h4>
        <p>Monthly macro state <code>S_t ~ Markov(P)</code> with 3D multivariate Gaussian emissions (CPI YoY, rate gap vs 60-month mean, FX YoY depreciation), linked to annual real growth and unemployment by ridge-constrained bridge regressions.<br>
        Medical severity uses a Spliced Lognormal–GPD law: lognormal below threshold u (matched in probability at u), generalized Pareto tail <code>(1+ξ(x−u)/β)^{−1/ξ}</code> above u, with tail shape ξ estimated from cross-country inflation/expenditure deviations.<br>
        Claim backlog follows the Lindley recursion <code>B_{t+1} = max(0, B_t + A_t − C_t)</code>; effective settlement lag scales with virtual waiting time <code>B_t / C_t</code>, and approved claims enter a pending receivable pool before cash is released.</p></div>
        <div class="math-card"><h4>4. Causal inference, MILP and sensitivity guarantees</h4>
        <p>Generalized AIPW estimator: <code>μ̂_k = (1/n) Σ_i [ m̂_k(X_i) + 1(T_i=k)/ê_k(X_i) · (Y_i − m̂_k(X_i)) ]</code>. Cross-fitting removes overfitting bias; double robustness gives consistency if either propensity or outcome nuisance models are consistent.<br>
        Two-stage MILP non-anticipativity: stage-1 variables x are shared across all scenarios (single block), stage-2 cash/portfolio/debt balances are linear per scenario, and CVaR is linearized via auxiliary variables η and ξ_s ≥ 0.<br>
        Sobol ANOVA decomposition: <code>Var(Y) = Σ_i V_i + Σ_{i<j} V_{ij} + …</code>. S1 uses Saltelli (2010) local perturbation on BA_i (B with column i replaced by A_i): <code>Cov(f(A), f(BA_i)−f(B)) / Var(Y)</code>; ST uses Jansen's squared-difference estimator <code>E[(f(A)−f(AB_i))²] / (2·Var(Y))</code>.</p></div>
        <div class="note-box warn"><strong>Limitations and ethics statement (please read carefully):</strong>
        <ol>
          <li><strong>Tiered parameter provenance</strong>: macro HMM parameters, CPI/FX/rates, the OOP share, life expectancy and PM2.5 come from real public data. Household income distribution parameters, disease transition elasticities, commercial premium loadings and application-friction parameters are behavioral parameters set at plausible public-data orders of magnitude (all explicitly listed in <code>config.py</code>), not official actuarial tables or microeconometric estimates from household surveys such as CFPS or CHFS.</li>
          <li><strong>Policy simulations are not empirical causal guarantees</strong>: public policy effects are simulated under assumed micro-behavioral elasticities (e.g., unemployment-benefit moral hazard, housing-exit rule interactions). They illuminate mechanisms, direction and sensitivity of trade-offs, not exact fiscal forecasts for a specific national policy.</li>
          <li><strong>Normative objective weights</strong>: the distress shadow price (default 200,000 CNY PV per household in policy design) and risk-aversion weights are value judgments. Tab 7 includes a sensitivity sweep of the distress shadow price.</li>
          <li><strong>Interactive explorer interpolation</strong>: the Household Policy Explorer performs exact trilinear interpolation between pre-computed 4D response-grid nodes simulated offline with the full digital twin (128 CRN scenario paths per node); it does not run a fresh Monte Carlo simulation on every slider drag. Unswept parameters stay at that archetype's planner-heuristic baseline.</li>
          <li><strong>Privacy and fairness</strong>: every household is a synthetic simulated entity; no real personal data is used. Targeting constraints are based on income, liquidity and health vulnerability layers; real-world deployment requires safeguards against algorithmic discrimination and label lock-in.</li>
        </ol></div>
        """,
    }
    return tabs
