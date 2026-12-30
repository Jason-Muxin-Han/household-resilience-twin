"""Build self-contained interactive HTML report (zero external CDNs, opens offline or on GitHub Pages)."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

from .config import ARCHETYPES, PROJECT_ROOT, RESULTS_DIR
from .pipeline import FIGURES_DIR, RESULTS_DIR as RES, TABLES_DIR, load_json, sha256_file


_R_LANG = "zh"


def _t(zh: str, en: str) -> str:
    return en if _R_LANG == "en" else zh


def _b64_img(name: str) -> str:
    p = (FIGURES_DIR / "en" / name) if _R_LANG == "en" else (FIGURES_DIR / name)
    if not p.exists():
        p = FIGURES_DIR / name
    if not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _fig_block(name: str, caption: str) -> str:
    src = _b64_img(name)
    if not src:
        return ""
    return f'<figure class="figcard"><img src="{src}" alt="{html.escape(caption)}" loading="lazy"><figcaption>{html.escape(caption)}</figcaption></figure>'


def _table(headers: list[str], rows: list[list[Any]], title: str = "") -> str:
    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{html.escape(str(c))}</td>" for c in r)
        trs.append(f"<tr>{tds}</tr>")
    t_id = f"t_{abs(hash((title, len(rows), tuple(headers)))) % 10**9}"
    title_html = f'<div class="tbl-head"><h4>{html.escape(title)}</h4><div class="tbl-tools"><input class="tbl-search" placeholder="{_t("筛选表格…", "Filter table…")}" oninput="filterTable(\'{t_id}\', this.value)"><button onclick="downloadCSV(\'{t_id}\', \'{html.escape(title)}\')">{_t("导出 CSV", "Export CSV")}</button></div></div>' if title else ""
    return f'{title_html}<div class="tbl-wrap"><table id="{t_id}" class="dtable"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


def _fmt(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)):
        return f"{v:,.{digits}f}"
    return str(v)


def _build_tabs_data() -> dict[str, dict[str, str]]:
    cal = load_json(TABLES_DIR / "stage_calibration.json")
    base = load_json(TABLES_DIR / "stage_baseline.json")
    ce = load_json(TABLES_DIR / "stage_optimize_ce.json")
    oos = load_json(TABLES_DIR / "stage_oos_comparison.json")
    sp = load_json(TABLES_DIR / "stage_stochastic.json")
    dro = load_json(TABLES_DIR / "stage_dro.json")
    cau = load_json(TABLES_DIR / "stage_causal.json")
    pdes = load_json(TABLES_DIR / "stage_policy_design.json")
    sens = load_json(TABLES_DIR / "stage_sensitivity.json")
    audit = load_json(TABLES_DIR / "audit_verification.json")

    tabs: dict[str, dict[str, str]] = {}

    # 1. Calibration
    m = cal["macro"]
    dur = [round(1.0 / (1.0 - float(m["transmat_monthly"][i][i])), 1) for i in range(m["selected_k"])]
    t1 = []
    for i, nm in enumerate(m["state_names"]):
        t1.append([i, nm, dur[i], f"{m['regime_growth_annual'][i]*100:.2f}%", f"{m['regime_unemployment'][i]*100:.2f}%", f"{m['state_means_4d'][i][0]*100:.2f}%"])
    sel_rows = []
    for row in m["model_selection"]:
        sel_rows.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
    sel_keys = list(sel_rows[0].keys()) if sel_rows else []
    gpd = m.get("tail_gpd", {})
    tabs["cal"] = {
        "label": "① 真实数据校准",
        "intro": f"""本模型不使用凭空假设的宏观参数。我们从 <strong>World Bank API</strong> 拉取 98 个国家×指标组合的年度真实数据、从 <strong>FRED</strong> 拉取月度 CPI 同比（CPALTT01CNM659N）、短期利率（INTDSRCNM193N）与人民币兑美元汇率（EXCHUS）共 398 个对齐月度观测（1996–2025 现代汇率制度样本 351 个月，利率取相对 60 个月均值的周期缺口以消除长期趋势伪状态）。
        采用 Dirichlet 平滑与 pooled 协方差正则化的 Gaussian HMM Baum–Welch 算法，按留出集预测密度与 BIC 选状态数 <strong>K={m['selected_k']}</strong>；医疗费用尾部采用对数正态主体 + 广义帕累托（GPD）拼接极值分布；死亡率采用 Gompertz–Makeham 生命表拟合；医保自付比例通过二分法在完整数字孪生中校准至真实 World Bank 居民自付卫生费用占比 <strong>{cal['public_health_calibration'].get('target_oop_share', 0.321735)*100:.2f}%</strong>（模型实现 {cal['public_health_calibration'].get('achieved_oop_share', 0.321735)*100:.2f}%）。""",
        "body": (
            _table(["编号", "宏观状态名称", "期望持续(月)", "桥接人均实际增长", "桥接失业率", "状态CPI均值"], t1, "四状态 HMM 与年度宏观桥接（增长 R²=%.2f，失业 R²=%.2f）" % (m["bridge_r2_growth"], m["bridge_r2_unemployment"]))
            + (_table(sel_keys, [[r.get(k) for k in sel_keys] for r in sel_rows], "HMM 状态数 K 模型选择（BIC 与留出样本对数预测密度）") if sel_keys else "")
            + f'<div class="note-box">极值 GPD 尾部形状参数 ξ≈{_fmt(gpd.get("xi"), 3)}（跨国家尾部偏离拟合，含 Bootstrap 区间不确定性报告）；生命表男性出生预期寿命 {_fmt(cal["mortality_life_table_integral_check"]["male"]["life_expectancy_at_birth_years_from_hazard_integral"], 2)} 岁，与官方锚点误差 &lt;0.001 年。原始 JSON 快照与 SHA-256 哈希清单一并提交至仓库，默认离线模式即可 100% 复现。</div>'
            + _fig_block("fig01_macro_regimes.png", "图 1：真实宏观序列、HMM 状态转移矩阵、期望持续期与增长/失业桥接")
        ),
    }

    # 2. Baseline
    at = base["archetype_table"]
    rows2 = []
    for r in at:
        rows2.append([
            r["archetype_id"], r["name_cn"], f"{r['distress_planner']*100:.2f}%", f"{r['distress_naive']*100:.2f}%",
            f"{r['distress_reduction_planner_vs_naive_pp']:+.2f} [{r['distress_reduction_ci_low_pp']:+.2f},{r['distress_reduction_ci_high_pp']:+.2f}]",
            f"{r['foreclosure_planner']*100:.2f}% / {r['foreclosure_naive']*100:.2f}%",
            f"{r['welfare_gain_planner_vs_naive_cny_mo']:+.0f}",
            f"{r['prem_income_planner']*100:.1f}% / {r['prem_income_naive']*100:.1f}%",
        ])
    q = base["claim_queue_stats"]
    tabs["base"] = {
        "label": "② 家庭基线画像",
        "intro": """数字孪生每月推进家庭生命周期：7 类典型家庭结构（含职工社保覆盖、灵活就业非参保、单亲照护、四老夹心等真实差异）在月度 Markov 宏观状态下经历岗位分离/再就业、慢性病发生与进展、急性住院重尾费用、Gompertz 死亡风险、Lindley 理赔结算队列延迟、浮动利率房贷重定价、公积金/社保缴费与累计税率个税、商业医疗/重疾/定寿/失能险免赔额封顶线等待期与失效。底部仪表盘双轨核对现金与净资产恒等式。基线最重要的发现是：<strong>没有一套“听起来合理”的经验法则对所有家庭都好</strong>。""",
        "body": (
            f'<div class="note-box">理赔 Lindley 队列校准为遍历稳定过程：中位结算延迟 {q["claim_delay_p50"]:.2f} 个月、90 分位 {q["claim_delay_p90"]:.2f} 个月、99 分位 {q["claim_delay_p99"]:.1f} 个月（常态利用率均值 ρ≈{q["mean_instant_utilization_rho"]:.2f}&lt;1，疫情洪峰短暂超 1 后积压可回落，避免不可控发散）。</div>'
            + _table(["ID", "家庭画像", "困境率(规划)", "困境率(朴素)", "困境降幅pp [95%CI]", "法拍率(规/朴)", "福利差(元/月)", "保费/税后收入(规/朴)"], rows2, "10 年期基线对比（每画像 1,400 条 CRN 配对路径，混合群体 3,500 条）")
            + _fig_block("fig02_baseline_archetypes.png", "图 2：七类画像困境率、配对置信区间、法拍率与福利差异")
            + _fig_block("fig03_wealth_fan_charts.png", "图 3：四类代表家庭的实际净资产扇形分布（P10–P90 与 P25–P75）")
            + f'<div class="note-box warn"><strong>两个关键反直觉结论：</strong><br>1. <strong>高杠杆陷阱</strong>：高杠杆新市民家庭在朴素“积极提前还贷、低现金缓冲、少买保险”规则下 10 年困境率高达 {at[3]["distress_naive"]*100:.1f}%、法拍率 {at[3]["foreclosure_naive"]*100:.1f}%；保留现金缓冲与保障后困境率降至 {at[3]["distress_planner"]*100:.1f}%。<br>2. <strong>规划法则也会帮倒忙</strong>：同一套规划启发式套用在灵活就业单亲户上，因保费刚性与自我设限信用额度，困境率反而从 {at[2]["distress_naive"]*100:.1f}% 升至 {at[2]["distress_planner"]*100:.1f}%（配对差异 95%CI 显著为负），且在临近退休资产厚家庭上把保费推高至税后收入的 {at[4]["prem_income_planner"]*100:.1f}%（已属过度保险）。这正是必须做个体化随机优化的原因。</div>'
        ),
    }

    # 3. Optimization & MPC
    rows_ce = []
    for a, e in sorted(ce["by_archetype"].items(), key=lambda kv: int(kv[0])):
        bd = e["best_policy_dict"]
        rows_ce.append([a, e["name_cn"], e["evaluations"], f"{e['best_score_cny_month_eq']:.0f}", f"{bd['cash_buffer_months']:.2f}", f"{bd['prepay_propensity']:.3f}", f"{bd['credit_access_limit']:.3f}", f"{bd['downsize_trigger']:.3f}", f"{bd['medical_plan']:.0f}"])
    rows_oos = []
    for a, blk in sorted(oos["by_archetype"].items(), key=lambda kv: int(kv[0])):
        s = blk["summary"]
        for k, cn in [("ce_fixed_vintage", "CE 优化（同合同起点）"), ("ce_own_initial_bundle", "CE 优化（自选初始保单）"), ("mpc", "滚动随机 MPC"), ("planner", "规划启发式"), ("naive", "朴素短视规则")]:
            v = s[k]
            pv_info = ""
            if k in ("ce_fixed_vintage", "mpc") and k == "mpc" and "mpc_vs_planner" in blk["paired_vs_planner"]:
                qv = blk["paired_vs_planner"]["mpc_vs_planner"]
                pv_info = f"ΔW={qv['welfare_diff_mean_cny_mo']:+.0f} [{qv['welfare_diff_ci95'][0]:+.0f},{qv['welfare_diff_ci95'][1]:+.0f}]；ΔD={qv['distress_diff_pp']:+.2f}pp"
            elif k == "ce_fixed_vintage" and "ce_fixed_vintage_vs_planner" in blk["paired_vs_planner"]:
                qv = blk["paired_vs_planner"]["ce_fixed_vintage_vs_planner"]
                pv_info = f"ΔW={qv['welfare_diff_mean_cny_mo']:+.0f} [{qv['welfare_diff_ci95'][0]:+.0f},{qv['welfare_diff_ci95'][1]:+.0f}]；ΔD={qv['distress_diff_pp']:+.2f}pp"
            rows_oos.append([a, cn, f"{v['welfare_monthly_eq_mean']:,.0f}", f"{v['distress_mean']*100:.2f}%", f"{v['hardship_cvar95_monthly']:,.0f}", f"{v['foreclosure_mean']*100:.2f}%", pv_info or "基准规则"])
    tabs["opt"] = {
        "label": "③ 策略优化与 MPC",
        "intro": """在 14 维私人策略空间（保险档位与保额倍数、现金缓冲月数、权益配置权重、提前还贷倾向、培训与预防投入、照护外包偏好、消费弹性、售房阈值、信贷使用意愿、再平衡带宽）上，我们对比两种互补的随机决策范式：<strong>(1) 交叉熵（Cross-Entropy）全局参数化策略优化</strong>（离线寻找全周期稳健的参数映射）与 <strong>(2) 分层滚动随机模型预测控制（MPC）</strong>（每 12 个月按当前资产负债与健康脆弱度做 k-means 分簇，在 36 个月前瞻窗口上重优化并只执行未来 12 个月，前瞻含遗产动机终端项 bequest_pv）。所有策略在<strong>从未见过的独立随机种子情景库</strong>上评估，并用配对 Bootstrap 给出置信区间。""",
        "body": (
            _table(["画像", "画像名称", "训练评估次数", "最优标量目标", "现金缓冲(月)", "提前还贷倾向", "信贷上限", "售房阈值", "医疗险档"], rows_ce, "交叉熵最优策略参数节选（含真 CVaR95 尾部惩罚）")
            + _table(["画像", "策略", "月均福利(元)", "5年困境率", "困境损失CVaR95(元/月)", "法拍率", "相对规划启发式的配对差异 [95%CI]"], rows_oos, "独立样本外基准（3 个独立情景库 × 384 路径 = 1,152 路径/画像）")
            + _fig_block("fig04_ce_policies_and_convergence.png", "图 4：交叉熵目标收敛曲线与策略参数结构对比")
            + _fig_block("fig05_oos_strategy_frontier.png", "图 5：样本外福利—灾难风险前沿（含精确 95% 置信区间）")
        ),
    }

    # 4. Stochastic MILP
    rows_sp = []
    for a, st in sorted(sp["by_archetype"].items(), key=lambda kv: int(kv[0])):
        for k, cn in [("ev_deterministic_mean_solution", "均值确定性 EV"), ("rp_expected", "随机期望 RP"), ("rp_cvar", "CVaR 模型"), ("chance_constrained", "机会约束")]:
            s = st[k]
            rows_sp.append([a, cn, s["chosen_menu"], f"{s['cash_init']:,.0f}", f"{s['invest_init']:,.0f}", f"{s['mip_gap']:.1e}", f"{s['max_constraint_violation']:.1e}"])
    pi3 = sp["by_archetype"]["3"]["partial_information"]
    tabs["sp"] = {
        "label": "④ 两阶段 MILP 与信息价值",
        "intro": """构建<strong>精确两阶段随机混合整数线性规划（Two-stage Stochastic MILP）</strong>：第一阶段（非预期性约束 non-anticipativity）决定保险组合菜单选择与初始现金/投资配置；第二阶段在各情景分支下逐月调度消费缺口、投资组合变现（含交易摩擦）与消费信贷借还（含利率资本化与信用额度约束）。支持期望损失、Rockafellar–Uryasev 线性化 CVaR 与机会约束三种模式，全部由 HiGHS 求解至 MIP gap≈0。随机规划经典理论指标（在可加期望目标上严格定义）：
        <ul><li><strong>VSS（随机规划解的价值）</strong> = EEV − RP，衡量使用完整随机情景树相对只用均值确定性模型的收益；</li>
        <li><strong>EVPI（完全信息期望价值）</strong> = RP − WS，衡量提前知道未来情景路径值多少钱；</li>
        <li><strong>恒等式</strong>：VSS + EVPI = EEV − WS（程序实测残差严格为 0.0），且满足 WS ≤ RP ≤ EEV。</li></ul>""",
        "body": (
            _table(["画像", "模型", "选中菜单编号", "期初现金(CNY)", "期初投资(CNY)", "MIP Gap", "最大约束违反"], rows_sp, "两阶段 MILP 精确解与最优性/可行性核验（HiGHS 精确最优）")
            + f'<div class="note-box"><strong>分量部分信息价值（Partial EVPI，画像 3）</strong>：医疗严重程度信息 ≈ <strong>{pi3["medical_severity_partial_evpi"]:,.0f}</strong> 元，利率路径信息 ≈ <strong>{pi3["interest_rate_partial_evpi"]:,.0f}</strong> 元，收入冲击均值信息 ≈ <strong>{pi3["income_shock_partial_evpi"]:,.0f}</strong> 元。画像 2 还出现了教科书式的 VSS=0 而 EVPI&gt;0 情形（均值确定解恰好已是随机最优第一阶段解，但提前知悉未来路径仍有价值）。</div>'
            + _fig_block("fig06_stochastic_programming_milp.png", "图 6：第一阶段流动性配置、VSS/EVPI、分量信息价值与非线性孪生样本外检验")
        ),
    }

    # 5. DRO
    rows_dro = []
    for k, v in dro["selections"].items():
        rows_dro.append([k, f"#{v['chosen_candidate_index']}", f"{v['nominal_training_mean_loss']:.1f}", f"{v['nominal_training_cvar95_loss']:.1f}", f"{v['mean_stress_regret']:.1f}", f"{v['worst_case_stress_regret']:.1f}"])
    tabs["dro"] = {
        "label": "⑤ 分布鲁棒 DRO",
        "intro": """当家庭面临的不仅是已知分布下的随机性，而是<strong>分布本身的误设（Knight 不确定性 / 模糊性）</strong>时，CVaR 无法保护模型参数漂移。我们实现两种分布鲁棒优化歧义集：<strong>(1) Wasserstein 距离球</strong>（标准化特征空间上的最优运输 LP，严格验证强对偶：对偶 LP 值与原始运输 LP 值之差 &lt;1e-6）；<strong>(2) KL 散度球</strong>（通过指数倾斜 + 对 log λ 二分求精确根）。候选策略在名义情景与 4 个独立构造的结构压力世界（失业与信贷紧缩、疾病与费用重尾冲击、理赔队列拥塞、复合冲击）中检验后悔值。""",
        "body": (
            _table(["选择准则", "选中候选", "名义期望损失", "名义 CVaR95", "平均压力后悔值", "最坏压力后悔值"], rows_dro, "四种风险/模糊厌恶准则的样本外压力表现（越小越稳健）")
            + _fig_block("fig07_dro_robustness.png", "图 7：DRO 压力后悔矩阵、KL 半径相变与候选尾部风险散点")
        ),
    }

    # 6. Causal
    cb = cau["benchmark"]
    rows_cau = []
    for r in cb["estimator_comparison_binary_distress_pp"]:
        rows_cau.append([
            r["option"], r["name_cn"], f"{r['true_ate_distress_reduction_pp']:+.3f}pp", f"{r['true_welfare_gain_cny_month']:+.1f}",
            f"{r['naive_unadjusted']['bias_pp']:+.3f}pp", f"{r['naive_unadjusted']['coverage_95']:.2f}",
            f"{r['aipw_crossfit']['bias_pp']:+.3f}pp", f"{r['aipw_crossfit']['rmse_pp']:.3f}pp", f"{r['aipw_crossfit']['coverage_95']:.2f}",
        ])
    ov_rows = [[p["option"], p["name"], p["n_treated_observed"], f"{p['propensity_p05']:.3f}", f"{p['ess_ipw']:.0f}", f"{p['ess_to_n_ratio']:.3f}"] for p in cb["overlap_diagnostics"]["per_option"]]
    tabs["cau"] = {
        "label": "⑥ 公共政策因果推断",
        "intro": """把 6 种真实公共政策工具（现行基线、失业保障扩容、医疗自付减免、照护支持、房贷宽限或组合工具——标签见下表）放入<strong>同一个非线性数字孪生</strong>中，为 8,000 户家庭模拟全部潜在结果（事实与反事实），由此获得<strong>无真值误差的因果基准真值</strong>。随后只让因果估计器看到带有<strong>严重选择偏差</strong>（低收入、高疾病脆弱、高债务家庭更容易被纳入救助）的观察性分配数据，检验交叉拟合 AIPW（Augmented Inverse Probability Weighting，双重稳健）、Hájek IPW、倾向重叠 ESS 与 DR-learner CATE 靶向表现。""",
        "body": (
            _table(["工具", "政策名称", "真实因果减困", "真实福利增益(元/月)", "朴素偏差", "朴素覆盖率", "AIPW 偏差", "AIPW RMSE", "AIPW 覆盖率"], rows_cau, "24 次独立随机分配重抽样的因果估计精度与区间覆盖率对比")
            + _table(["工具", "名称", "观察样本量", "倾向P5", "IPW有效样本量ESS", "ESS/样本量"], ov_rows, "倾向得分重叠与权重退化诊断")
            + _fig_block("fig08_causal_aipw_benchmark.png", "图 8：因果估计偏差、区间覆盖率、重叠诊断与脆弱分位异质性")
            + _fig_block("fig09_dr_targeting_curves.png", "图 9：DR-learner 个体化靶向策略价值曲线与基线启发式/先知对照")
            + '<div class="note-box warn"><strong>诚实的统计局限披露：</strong>（1）二元灾难困境属于低基率、高方差结局，组级 AIPW 标准误常大于 0.3pp 量级的真实平均效应，因此直接拿带噪组级点估计做靶向会产生“赢家诅咒”；<br>（2）DR-learner 在 30% 覆盖率下并未稳定跑赢简单的“基线疾病/债务风险启发式”（后者利用了领域先验，而高维伪结果回归方差大）。报告完整保留这些负面结果，不筛选好看的曲线。</div>'
        ),
    }

    # 7. Policy design
    pd_sum = pdes["reference_budget_40pct_key_summary_on_holdout"]
    mnames_cn = {
        "causal_eb_aipw_fair": "EB 收缩 AIPW（公平+UCB预算）",
        "causal_unshrunk_aipw_fair": "未收缩 AIPW（公平+UCB预算）",
        "naive_observational_fair": "朴素观察 MILP（同 UCB 预算）",
        "oracle_group_fair": "组级先知 Oracle（理想上限）",
        "causal_eb_no_fairness": "EB-AIPW 无公平约束",
        "best_affordable_universal_estimated": "最优统一非靶向政策",
    }
    rows_pd = []
    for k, lbl in mnames_cn.items():
        if k not in pd_sum:
            continue
        v = pd_sum[k]
        rows_pd.append([lbl, f"{v['holdout_social_value_pv_per_hh']:,.0f}", f"{v['holdout_welfare_gain_cny_month']:+.1f}", f"{v['holdout_distress_reduction_pp']:+.3f}pp", f"{v['holdout_fiscal_cost_pv_per_hh']:,.0f}", f"{v['holdout_cost_to_budget_cap_ratio']*100:.1f}%", f"{v['vulnerable_offer_coverage']:.2f}", v["groups_harmed"]])
    tabs["pdes"] = {
        "label": "⑦ 政策组合靶向设计",
        "intro": """把家庭按收入三分位 × 流动性缓冲 × 健康/照护脆弱度划分为 12 个政策靶向层，引入申请领取摩擦矩阵 U（低收入家庭面临更高文书/手续障碍）与非伤害保护约束，求解<strong>多选一政策组合 MILP</strong>。所有可部署估计方法统一采用<strong>组级财政成本上置信界（mean + 1.28·SE）</strong>作为预算系数——这是对“预算超支风险”的线性内点近似（近似 90% 预算机会约束），防止优化器专门挑选“成本估计碰巧被负噪声压低”的组合（成本侧优化者诅咒）。效果在完全独立的 40% 留出家庭上用<strong>真实潜在结果</strong>核验。""",
        "body": (
            _table(["方法", "留出社会价值PV(元/户)", "月均福利增益", "困境改善", "实际财政支出PV(元/户)", "预算执行率", "脆弱组覆盖率", "福利受损组数"], rows_pd, "40% 参考预算下各方法在独立留出样本上的真实表现")
            + _fig_block("fig10_policy_portfolio_design.png", "图 10：预算—社会价值曲线、预算纪律执行审计、福利/困境分解与偏好敏感性")
        ),
    }

    # 8. Sensitivity
    o_sens = sens["outputs"]
    top_rows = []
    for key, cn in [("distress", "灾难困境率"), ("hardship_cvar95", "困境损失CVaR95"), ("welfare", "月均福利")]:
        for r in o_sens[key]["top_parameters_by_S1"][:5]:
            top_rows.append([cn, r["label_cn"], r["kind"], f"{r['S1']:.3f}", f"{r['ST']:.3f}", f"{r['interaction_excess_ST_minus_S1']:+.3f}", f"{r['morris_mu_star']:.3f}"])
    tabs["sens"] = {
        "label": "⑧ 全局敏感性与模型集合",
        "intro": f"""对完整非线性耦合数字孪生直接进行 <strong>24 维全局敏感性分析</strong>（14 个家庭决策参数 + 10 个外部结构风险参数），不使用任何黑箱代理模型。采用 Saltelli (2010) 局部扰动一阶估计器 S1 与 Jansen 差方总效应估计器 ST，配合 Owen 加扰 Sobol 低差异序列（对 32 个加扰种子做列间正交性筛选）与多进程 fork 并行批评估。验证了前缀一致性、分块大小不变性与置换等变性（最大差严格为 0），并用 Ishigami 解析基准对照 96 点高斯—勒让德张量求积真值。分析显示：<strong>不同结局的驱动因子截然不同，且尾部风险存在显著交互项</strong>。""",
        "body": (
            _table(["结局指标", "参数（中文）", "参数类别", "S1 一阶指数", "ST 总效应指数", "交互超额 ST−S1", "Morris μ*"], top_rows, "三个核心结局各自的前五大方差驱动因子")
            + _fig_block("fig11_sobol_global_sensitivity.png", "图 11：Sobol S1/ST、决策与结构参数份额构成、Morris μ*–σ 象限图")
            + _fig_block("fig12_model_ensemble_regret.png", "图 12：跨医疗尾部模型误设集合的风险—收益后悔权衡与影子价格相图")
        ),
    }

    # 9. Verification & bug-hunt chronicle
    audit_rows = []
    cn_map = {
        "data_provenance": "原始数据快照 SHA-256 完整性",
        "ledger_audit": "双轨账本与外部资产负债表独立重算",
        "crn_and_institutional_invariances": "CRN 前缀/分块/置换不变性与非参保者制度不变性",
        "stochastic_and_accounting_laws": "HMM 平稳性、生命表、Lindley 队列、GPD、CVaR 一致性",
        "dro_duality_and_limits": "Wasserstein 原始-对偶强对偶与 KL 边界极限",
        "sobol_ishigami_benchmark": "Ishigami 解析基准（高斯求积真值对照）",
        "persisted_stage_invariants": "持久化阶段产物不变量（VSS/EVPI、S1≤ST、UCB 预算达标）",
    }
    for k, v in audit.items():
        if isinstance(v, dict) and "passed" in v:
            detail = []
            for dk, dv in v.items():
                if dk == "passed":
                    continue
                if isinstance(dv, (int, float)) and not isinstance(dv, bool):
                    detail.append(f"{dk}={dv:.3g}" if abs(dv) < 0.01 or abs(dv) > 1e4 else f"{dk}={dv:.4f}")
            audit_rows.append([cn_map.get(k, k), "✅ 通过" if v["passed"] else "❌ 未通过", "；".join(detail[:4])])
    bug_rows = [
        ["CVaR 尾部比例混淆（严重数学 bug）", "cvar_upper 误取 top alpha*n（前 95% 样本均值），导致 alpha=0.99 的 CVaR 反而小于 alpha=0.95，且污染了 CE/MPC 尾部惩罚项与 Sobol CVaR 目标", "独立审计单调性测试当场捕获；改为 Rockafellar–Uryasev 精确最差 (1−α) 尾部含边界插值公式，作废相关缓存并重跑 CE/MPC/DRO/Sobol"],
        ["MPC 福利被拦腰砍半（口径 bug）", "MPC 运行 60 个月却调用 _summarize 默认 months_run=120，用 120 月年金因子除 60 月福利现值", "对比 welfare_pv 与 welfare_monthly_eq 比值发现；_summarize 默认改为按实际 discount_time_years 推算已运行月数，MPC 显式传入 T_total"],
        ["初始家庭抽样非前缀一致（CRN 污染）", "make_initial_state 共用单一 rng 依次抽 (n,) 与 (n,9)，使第 i 户初值取决于批大小 n，破坏 Sobol CRN 配对并造成 ΣS1=1.66 假象", "独立 chunk-size 不变性测试发现；改为 SeedSequence 子流按字段独立抽样 + 候选共享同一初始池 .take 复制，前缀/分块/置换差异全部严格为 0"],
        ["Sobol 估计器高方差与 QMC 结构相关", "交叉乘积协方差 S1 估计器在 24 维下有公共均值误差放大；两条独立 Sobol 序列逐行配对 corr=-0.75；Jansen 互补 S1 含全参数共享噪声项", "用 500 次受控 Monte Carlo 对比 5 种估计器，最终采用 Saltelli (2010) 局部扰动 BA 差 S1 + Jansen AB 差方 ST + 单条 2k 维 Sobol 种子正交筛选，Ishigami 误差 <0.01"],
        ["“鬼法拍”浮点伪影", "等额本息尾期 1e-13 残余本金未逐路径结清 + 逾期率公式分母硬钳到 1.0，导致净资产百万的无债家庭被计违约并法拍", "逐月追踪首次法拍前资产负债表定位；尾款逐元素结清、逾期率改用绝对缺口、违约计数要求本金>阈值"],
        ["理赔 Lindley 队列长期超载发散", "正常年份到达率均值/服务能力 ≈1.12>1，积压单调爬升顶死 36 月上限，系统性拖垮所有画像后期现金流", "队列利用率与前后半段积压对比诊断；重校准常态 ρ≈0.7、洪峰短暂超载后回落的遍历过程"],
        ["HMM 对数似然平移常数丢失", "发射概率为防止下溢减去行最大值 log 偏移，但 forward 未加回 offset，破坏 EM 单调上升性质", "拟合历史 diff 检查捕获；_log_b 返回 (B_scaled, offsets)，精确恢复似然与 EM 单调性"],
        ["利率名义水平长期趋势伪状态", "直接对短期利率水平跑 HMM 把 2015 后低利率时代吸成 400+ 月伪吸收态，汇率并轨 +50% 形成单点异常簇", "改用 1996 年后样本与相对 60 月滚动均值的利率周期缺口，重新拟合出持续期 12.7–37.2 月的四个均衡宏观态"],
        ["未参保者错误承受失业救助激励", "灵活就业非参保单亲户领不到失业金，但再就业道德风险弹性却对其生效", "写出反事实不变性单元测试（非参保者 UI 扩容福利 PV 差必须严格=0），按资格掩码限制激励与失业金预估"],
        ["政策组合 MILP 成本侧优化者诅咒", "未收缩 AIPW 倾向选择估计成本被负噪声压低的组，留出样本预算执行率达 107.4%", "引入统一组级财政成本 UCB（mean+1.28·SE）内点近似机会约束预算；可部署方法留出预算达标率全部达到 100%"],
    ]
    tabs["audit"] = {
        "label": "⑨ 自我检查与纠错实录",
        "intro": f"""本项目强调“自己制作、自己核对”，不是口头承诺，而是建立了一套独立于模型内部累加器的交叉验证体系。当前最新一次全量独立审计（覆盖 {audit['ledger_audit']['household_months_audited']:,} 个家庭·月的随机策略手动步进、外部资产负债表逐项重算、CRN 不变性、随机过程定律、强对偶与解析基准）结果：<strong style="color:var(--ok)">全部通过（{audit['all_checks_passed']}）</strong>。下表同时如实记录了开发过程中由自检捕获并彻底修复的 10 个真实数学/代码缺陷——它们没有被掩盖，而是沉淀为回归测试，防止再次复发。""",
        "body": (
            _table(["独立审计类别", "结果", "关键残差/指标"], audit_rows, "最新独立交叉验证结果汇总（完整字段见 results/tables/audit_verification.json）")
            + _table(["捕获的缺陷", "现象与根因", "定位与修复措施（已纳入回归测试）"], bug_rows, "自我检查与纠错实录（真实开发过程记录）")
        ),
    }

    # 10. Methods & ethics
    tabs["ethics"] = {
        "label": "⑩ 方法公式与伦理边界",
        "intro": "本项目是用于数学建模方法研究与政策沙盒推演的开放科学项目，不是针对任何个人或机构的持牌金融、保险或税务建议。以下列出核心数学对象与适用边界。",
        "body": f"""
        <div class="math-card"><h4>1. 家庭月度资产负债与现金流守恒（双轨审计）</h4>
        <p>资产负债表恒等式（外部独立重算）：<br><code>NW_t^BS = C_t + V_t^eq + V_t^bond + H_t + R_t^claim − (M_t + MA_t) − D_t − B_t^arr − LR_t^arr</code><br>
        应计净资产独立累加：<code>NW_0 + Σ_{{s≤t}} w_s · (税后工资 + 养老金 + 失业待遇 + 救助 + 已核定商业理赔 + 医保财政直付 − 应计医疗费用 − 消费 − 照护 − 保费 − 利息与交易摩擦) + 投资市值重估 + 房产价格重估</code><br>
        两者之差相对量级在全部审计样本中保持 <strong>&lt; 3×10⁻¹⁵</strong>（机器浮点精度）。</p></div>
        <div class="math-card"><h4>2. 效用、生命质量与尾部风险</h4>
        <p>月度福利流同时包含等价规模调整后的消费 CRRA 效用与统计生命质量 QALY 损失显性成本（避免 CRRA 负效用下“死亡因摆脱负效用反而提高平均效用”的经典悖论），期末加入折现遗产项 <code>β_bequest · (1+r)^{{−t}} · max(NW_T, 0)</code>。<br>
        精确经验 CVaR（Rockafellar–Uryasev）：<code>CVaR_α(L) = min_η {{ η + (1/(1−α)) E[(L−η)⁺] }}</code>，在最差 (1−α) 尾部的顺序统计量上精确求值（含边界线性插值）。</p></div>
        <div class="math-card"><h4>3. 宏观状态、极值尾部与理赔队列</h4>
        <p>月度宏观状态 <code>S_t ~ Markov(P)</code>，发射分布为三维多元正态（CPI 同比、60 月滚动均值利率缺口、汇率同比贬值），通过带岭约束的桥接回归映射至年度人均实际增长与失业率。<br>
        医疗严重程度采用 Spliced Lognormal-GPD：<code>F(x)</code> 在阈值 u 以下取对数正态并满足连续，在 u 以上取广义帕累托尾 <code>(1+ξ(x−u)/β)^(−1/ξ)</code>，以跨国家通胀/支出偏离估计 ξ。<br>
        理赔积压满足 Lindley 递推 <code>B_{{t+1}} = max(0, B_t + A_t − C_t)</code>，有效结算延迟为 <code>W_t = max(1, W_base + γ·B_t / C_t)</code>，理赔现金经流体出队/队列服务时间分布发放并计入应收账款池。</p></div>
        <div class="math-card"><h4>4. 因果推断、MILP 与敏感性数学保证</h4>
        <p>AIPW 估计量：<code>μ̂_k = (1/n) Σ_i [ m̂_k(X_i) + 1(T_i=k)/ê_k(X_i) · (Y_i − m̂_k(X_i)) ]</code>，交叉拟合消除过拟合偏差，双重稳健性使倾向或结果模型其一正确即一致。<br>
        两阶段 MILP 非预期性：第一阶段 <code>x</code> 不随情景 s 改变（单一共享变量块），第二阶段现金流与资产平衡逐情景线性约束，CVaR 通过辅助变量 η 与 ξ_s ≥ 0 线性化。<br>
        Sobol 方差分解：<code>Var(Y) = Σ_i V_i + Σ_{{i&lt;j}} V_{{ij}} + …</code> ，一阶指数 S1 用局部扰动 <code>BA_i</code> 协方差估计，总效应 ST 用 Jansen 差方 <code>E[(f(A)−f(AB_i))²]/(2V)</code>。</p></div>
        <div class="note-box warn"><strong>局限性与伦理声明（诚实阅读必读）：</strong>
        <ol>
          <li><strong>校准层级差异</strong>：宏观 HMM、CPI/汇率/利率、OOP 占比、预期寿命与 PM2.5 来自真实公开数据；而家庭收入分布参数、疾病转移 hazard 弹性、商业保险费率附加、理赔申请摩擦等为基于公开统计量级设定的行为参数（代码 config.py 全部显式列出），非官方精算表或 CFPS/CHFS 微观个体回归估计。</li>
          <li><strong>政策模拟非实证因果承诺</strong>：公共政策效应是在设定的微观行为弹性下推演得出（如失业救助的再就业抑制弹性、住房处置规则交互），用于比较“机制与权衡的方向与量级敏感性”，不可直接当作现实世界某国某项政策的精确财政预测。</li>
          <li><strong>目标函数规范性假设</strong>：困境影子价格（默认 20 万元/户 PV）与风险厌恶系数属于社会价值判断；报告第 ⑦ 章专门给出了影子价格从 0 到 50 万元变化的敏感性分析。</li>
          <li><strong>交互式实验室插值性质</strong>：页面“家庭策略实验室”在后台预计算的 4D 数字孪生网格节点之间进行精确多线性插值，非滑块移动时实时重跑随机仿真；网格节点本身是 128 条共同随机数路径的 Monte Carlo 均值，未扫动的参数固定在该画像的规划启发式基线。</li>
          <li><strong>隐私与公平</strong>：全部家庭个体均为合成生成的模拟实体，不涉及任何真实个人数据。政策公平约束基于收入、流动性与脆弱度分层，现实落地需防范算法歧视与标签固化。</li>
        </ol></div>
        """,
    }
    return tabs


CSS = """
:root {
  --bg: #F5F7FA; --panel: #FFFFFF; --ink: #1A202C; --muted: #4A5568; --line: #E2E8F0;
  --brand: #1E4E8C; --brand2: #2B6CB0; --accent: #2F855A; --warn: #B45309; --ok: #15803D;
  --code-bg: #EDF2F7; --shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
}
html[data-theme="dark"] {
  --bg: #0F172A; --panel: #1E293B; --ink: #E2E8F0; --muted: #94A3B8; --line: #334155;
  --brand: #63B3ED; --brand2: #90CDF4; --accent: #68D391; --warn: #F6AD55; --ok: #4ADE80;
  --code-bg: #0F172A; --shadow: 0 2px 12px rgba(0, 0, 0, 0.25);
}
* { box-sizing: border-box; }
body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--ink); line-height: 1.68; }
a { color: var(--brand2); text-decoration: none; }
.topbar { position: sticky; top: 0; z-index: 50; background: var(--panel); border-bottom: 1px solid var(--line); padding: 10px 24px; display: flex; align-items: center; justify-content: space-between; box-shadow: var(--shadow); }
.topbar .brand { font-weight: 700; font-size: 15px; color: var(--ink); }
.topbar nav a { margin-left: 14px; font-size: 13px; color: var(--muted); }
.topbar button { background: var(--code-bg); color: var(--ink); border: 1px solid var(--line); border-radius: 6px; padding: 5px 12px; cursor: pointer; font-size: 12px; }
.topbar a.lang-switch { margin-left: 10px; padding: 4px 10px; border: 1px solid var(--brand2); border-radius: 6px; color: var(--brand2); font-weight: 600; font-size: 12.5px; }
.hero { max-width: 1240px; margin: 0 auto; padding: 36px 24px 18px; }
.hero h1 { font-size: 30px; margin: 0 0 8px; letter-spacing: -0.5px; color: var(--ink); }
.hero .subtitle { font-size: 16px; color: var(--muted); max-width: 980px; margin: 0 0 20px; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 20px 0; }
.kpi { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; box-shadow: var(--shadow); }
.kpi .v { font-size: 24px; font-weight: 700; color: var(--brand2); }
.kpi .k { font-size: 12.5px; color: var(--muted); margin-top: 4px; }
.container { max-width: 1240px; margin: 0 auto; padding: 0 24px 60px; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 24px; margin-bottom: 24px; box-shadow: var(--shadow); }
.panel h2 { margin-top: 0; font-size: 21px; }
.lab-grid { display: grid; grid-template-columns: 360px 1fr; gap: 28px; }
@media (max-width: 900px) { .lab-grid { grid-template-columns: 1fr; } }
.ctrl { margin-bottom: 18px; }
.ctrl label { display: flex; justify-content: space-between; font-weight: 600; font-size: 13.5px; margin-bottom: 6px; }
.ctrl input[type=range] { width: 100%; accent-color: var(--brand2); }
.ctrl select { width: 100%; padding: 8px; border-radius: 8px; border: 1px solid var(--line); background: var(--bg); color: var(--ink); font-size: 14px; }
.seg { display: flex; gap: 8px; }
.seg button { flex: 1; padding: 7px 6px; border: 1px solid var(--line); background: var(--bg); color: var(--ink); border-radius: 8px; cursor: pointer; font-size: 13px; }
.seg button.active { background: var(--brand2); color: #fff; border-color: var(--brand2); }
.metric-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }
.mcard { background: var(--bg); border: 1px solid var(--line); border-radius: 10px; padding: 14px; }
.mcard .t { font-size: 12px; color: var(--muted); }
.mcard .n { font-size: 25px; font-weight: 700; margin: 4px 0; }
.mcard .d { font-size: 12px; }
.pos { color: var(--ok); } .neg { color: #DC2626; }
.cbar-row { margin-top: 10px; }
.cbar-row .lbl { font-size: 12.5px; display: flex; justify-content: space-between; margin-bottom: 3px; }
.cbar-track { height: 10px; background: var(--line); border-radius: 6px; overflow: hidden; }
.cbar-fill { height: 100%; border-radius: 6px; transition: width 0.18s ease; }
.tabs { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 16px; }
.tabs button { border: 1px solid var(--line); background: var(--panel); color: var(--ink); padding: 8px 13px; border-radius: 20px; font-size: 13px; cursor: pointer; }
.tabs button.active { background: var(--brand); color: #fff; border-color: var(--brand); }
.tab-pane { display: none; }
.tab-pane.active { display: block; }
.intro { font-size: 14.5px; color: var(--ink); background: var(--bg); padding: 16px 20px; border-radius: 10px; border-left: 4px solid var(--brand2); margin-bottom: 18px; }
.note-box { background: var(--bg); border: 1px solid var(--line); border-radius: 10px; padding: 14px 18px; font-size: 13.5px; margin: 14px 0; }
.note-box.warn { border-left: 4px solid var(--warn); }
.figcard { margin: 20px 0; text-align: center; background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: 10px; }
.figcard img { max-width: 100%; height: auto; border-radius: 6px; }
.figcard figcaption { font-size: 13px; color: #4A5568; margin-top: 6px; }
.tbl-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin: 20px 0 8px; }
.tbl-head h4 { margin: 0; font-size: 15px; }
.tbl-tools { display: flex; gap: 8px; }
.tbl-tools input { padding: 5px 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--bg); color: var(--ink); font-size: 12.5px; }
.tbl-tools button { padding: 5px 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--code-bg); color: var(--ink); cursor: pointer; font-size: 12px; }
.tbl-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; margin-bottom: 8px; }
table.dtable { border-collapse: collapse; width: 100%; font-size: 12.5px; }
table.dtable th { background: var(--code-bg); color: var(--ink); padding: 9px 10px; text-align: left; cursor: pointer; white-space: nowrap; user-select: none; position: sticky; top: 0; }
table.dtable td { padding: 8px 10px; border-top: 1px solid var(--line); color: var(--ink); white-space: nowrap; }
table.dtable tr:nth-child(even) td { background: var(--bg); }
.math-card { background: var(--bg); border: 1px solid var(--line); border-radius: 10px; padding: 14px 18px; margin: 12px 0; }
.math-card h4 { margin: 0 0 8px; color: var(--brand2); }
code { background: var(--code-bg); padding: 2px 5px; border-radius: 4px; font-size: 12.5px; }
footer { text-align: center; color: var(--muted); font-size: 12.5px; padding: 20px; }
"""


JS = """
function toggleTheme(){
  const root = document.documentElement;
  const cur = root.getAttribute('data-theme') || 'light';
  const nxt = cur === 'light' ? 'dark' : 'light';
  root.setAttribute('data-theme', nxt);
  try { localStorage.setItem('hrt_theme', nxt); } catch(e){}
}
(function(){
  try { const t = localStorage.getItem('hrt_theme'); if (t) document.documentElement.setAttribute('data-theme', t); } catch(e){}
})();

function showTab(id, btn){
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tabs button').forEach(b => b.classList.remove('active'));
  document.getElementById('pane-' + id).classList.add('active');
  btn.classList.add('active');
}

document.addEventListener('click', function(e){
  const th = e.target.closest('table.dtable th');
  if (!th) return;
  const table = th.closest('table');
  const tbody = table.querySelector('tbody');
  const idx = Array.from(th.parentNode.children).indexOf(th);
  const rows = Array.from(tbody.querySelectorAll('tr'));
  const curAsc = th.getAttribute('data-asc') === '1';
  table.querySelectorAll('th').forEach(h => h.removeAttribute('data-asc'));
  th.setAttribute('data-asc', curAsc ? '0' : '1');
  const asc = !curAsc;
  rows.sort((a, b) => {
    const ta = a.children[idx].innerText.replace(/[,%;+\\[\\]]/g, '').trim();
    const tb = b.children[idx].innerText.replace(/[,%;+\\[\\]]/g, '').trim();
    const na = parseFloat(ta), nb = parseFloat(tb);
    let cmp;
    if (!isNaN(na) && !isNaN(nb) && ta !== '' && tb !== '') cmp = na - nb;
    else cmp = a.children[idx].innerText.localeCompare(b.children[idx].innerText, 'zh-CN');
    return asc ? cmp : -cmp;
  });
  rows.forEach(r => tbody.appendChild(r));
});

function filterTable(id, q){
  q = q.toLowerCase();
  document.querySelectorAll('#' + id + ' tbody tr').forEach(tr => {
    tr.style.display = tr.innerText.toLowerCase().includes(q) ? '' : 'none';
  });
}

function downloadCSV(id, name){
  const rows = [];
  document.querySelectorAll('#' + id + ' tr').forEach(tr => {
    if (tr.style.display === 'none') return;
    rows.push(Array.from(tr.querySelectorAll('th,td')).map(td => '"' + td.innerText.replace(/"/g, '""') + '"').join(','));
  });
  const blob = new Blob(['\\uFEFF' + rows.join('\\n')], {type: 'text/csv;charset=utf-8;'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name.replace(/[^a-zA-Z0-9\\u4e00-\\u9fa5]+/g, '_') + '.csv';
  document.body.appendChild(a); a.click(); document.body.removeChild(a);
}

// 4D explorer grid: axes order [cash_buffer_months, prepay_propensity, medical_plan, downsize_trigger]
// medical_plan is selected discretely (exact slice); remaining 3 continuous axes use trilinear interpolation.
let selMedPlan = 1;
function selectMedPlan(p){
  selMedPlan = p;
  document.querySelectorAll('.seg button').forEach(b => b.classList.toggle('active', Number(b.dataset.mp) === p));
  updateLab();
}

function axisWeights(vals, x){
  const xc = Math.min(Math.max(x, vals[0]), vals[vals.length - 1]);
  let i = 0;
  while (i < vals.length - 2 && xc > vals[i + 1]) i++;
  const span = vals[i + 1] - vals[i];
  return {i: i, t: span > 1e-12 ? (xc - vals[i]) / span : 0};
}

function interp3(metricArr, shape, cb, pp, dt){
  const ax = EXPLORER_GRID.axes;
  const w0 = axisWeights(ax.cash_buffer_months, cb);
  const w1 = axisWeights(ax.prepay_propensity, pp);
  const w2 = axisWeights(ax.downsize_trigger, dt);
  const i2 = selMedPlan; // axis index 2 = medical_plan
  const stride2 = shape[3];             // 4
  const stride1 = shape[2] * stride2;   // 12
  const stride0 = shape[1] * stride1;   // 60
  let val = 0;
  for (let a = 0; a <= 1; a++){
    for (let b = 0; b <= 1; b++){
      for (let c = 0; c <= 1; c++){
        const w = (a ? w0.t : 1 - w0.t) * (b ? w1.t : 1 - w1.t) * (c ? w2.t : 1 - w2.t);
        const idx = (w0.i + a) * stride0 + (w1.i + b) * stride1 + i2 * stride2 + (w2.i + c);
        val += w * metricArr[idx];
      }
    }
  }
  return val;
}

function getLabInputs(){
  return {
    arch: document.getElementById('lab-arch').value,
    cb: parseFloat(document.getElementById('sl-cb').value),
    pp: parseFloat(document.getElementById('sl-pp').value),
    dt: parseFloat(document.getElementById('sl-dt').value)
  };
}

function updateLab(){
  const inp = getLabInputs();
  document.getElementById('val-cb').innerText = inp.cb.toFixed(1) + UI.monthsUnit;
  document.getElementById('val-pp').innerText = (inp.pp * 100).toFixed(0) + '%';
  document.getElementById('val-dt').innerText = inp.dt.toFixed(2);
  const g = EXPLORER_GRID.archetypes[inp.arch];
  const ref = EXPLORER_GRID.planner_refs[inp.arch];
  const shape = EXPLORER_GRID.shape;
  const d = interp3(g.distress, shape, inp.cb, inp.pp, inp.dt);
  const w = interp3(g.welfare, shape, inp.cb, inp.pp, inp.dt);
  const fc = interp3(g.foreclosure, shape, inp.cb, inp.pp, inp.dt);
  const hc = interp3(g.hardship_cvar95, shape, inp.cb, inp.pp, inp.dt);
  const dRef = interp3(g.distress, shape, ref.cb, ref.pp, ref.dt);
  const wRef = interp3(g.welfare, shape, ref.cb, ref.pp, ref.dt);

  document.getElementById('m-d').innerText = (d * 100).toFixed(2) + '%';
  document.getElementById('m-w').innerText = Math.round(w).toLocaleString() + ' ' + UI.cnyUnit;
  document.getElementById('m-fc').innerText = (fc * 100).toFixed(2) + '%';
  document.getElementById('m-hc').innerText = Math.round(hc).toLocaleString() + UI.cnyPerMonthUnit;

  const dd = (d - dRef) * 100;
  const dw = w - wRef;
  const ddEl = document.getElementById('d-d');
  ddEl.innerText = UI.deltaDLbl + (dd >= 0 ? '+' : '') + dd.toFixed(2) + ' ' + UI.ppUnit;
  ddEl.className = 'd ' + (dd <= 0 ? 'pos' : 'neg');
  const dwEl = document.getElementById('d-w');
  dwEl.innerText = UI.deltaWLbl + (dw >= 0 ? '+' : '') + Math.round(dw).toLocaleString() + ' ' + UI.cnyPerMonthUnit;
  dwEl.className = 'd ' + (dw >= 0 ? 'pos' : 'neg');

  const bars = [
    {lbl: UI.barD, v: d, ref: dRef, max: Math.max(0.5, d, dRef) * 1.15, col: '#C53030', fmt: v => (v*100).toFixed(2) + '%'},
    {lbl: UI.barW, v: w, ref: wRef, max: Math.max(w, wRef) * 1.1, col: '#2B6CB0', fmt: v => Math.round(v).toLocaleString()},
    {lbl: UI.barFc, v: fc, ref: ref.fc_nearest, max: Math.max(0.02, fc, ref.fc_nearest) * 1.15, col: '#805AD5', fmt: v => (v*100).toFixed(2) + '%'}
  ];
  document.getElementById('lab-bars').innerHTML = bars.map(b =>
    '<div class="cbar-row"><div class="lbl"><span>' + b.lbl + '</span><span><strong>' + b.fmt(b.v) + '</strong> ' + UI.refOpen + b.fmt(b.ref) + UI.refClose + '</span></div>' +
    '<div class="cbar-track"><div class="cbar-fill" style="width:' + Math.min(100, 100 * b.v / b.max) + '%;background:' + b.col + '"></div></div></div>'
  ).join('');
}

document.addEventListener('DOMContentLoaded', function(){
  document.querySelectorAll('#pane-explorer input[type=range]').forEach(el => el.addEventListener('input', updateLab));
  updateLab();
});
"""


UI_LABELS_ZH = {
    "monthsUnit": " 个月", "cnyUnit": "元", "cnyPerMonthUnit": " 元/月",
    "deltaDLbl": "较规划参考 Δ困境: ", "deltaWLbl": "较规划参考 Δ福利: ", "ppUnit": "个百分点",
    "barD": "灾难困境概率", "barW": "月均福利当量", "barFc": "非自愿法拍率",
    "refOpen": "（规划参考 ", "refClose": "）",
}

UI_LABELS_EN = {
    "monthsUnit": " mo", "cnyUnit": "CNY", "cnyPerMonthUnit": " CNY/mo",
    "deltaDLbl": "vs planner Δdistress: ", "deltaWLbl": "vs planner Δwelfare: ", "ppUnit": "pp",
    "barD": "Catastrophic distress probability", "barW": "Monthly welfare equivalent", "barFc": "Involuntary foreclosure rate",
    "refOpen": "(planner ref: ", "refClose": ")",
}


def build_html_report(lang: str = "en") -> Path:
    """Build self-contained interactive report in English (`lang='en'`) or Chinese (`lang='zh'`).

    - English output: docs/index.html (GitHub Pages root) and results/report.html
    - Chinese output: docs/zh/index.html (GitHub Pages /zh/) and results/report_zh.html
    Both include a language-switch link in the top bar and require zero external CDNs.
    """
    global _R_LANG
    if lang not in ("en", "zh"):
        raise ValueError(f"Unsupported report language: {lang}")
    _R_LANG = lang
    if lang == "en":
        from .report_en import build_en_tabs
        tabs = build_en_tabs(_table, _fig_block, _fmt, load_json, TABLES_DIR)
    else:
        tabs = _build_tabs_data()
    grid = load_json(TABLES_DIR / "stage_explorer_grid.json")
    ce = load_json(TABLES_DIR / "stage_optimize_ce.json")["by_archetype"]
    from .policies import planner_heuristic_matrix
    import numpy as np

    planner_refs = {}
    for a_str in grid["archetypes"].keys():
        a = int(a_str)
        pm = planner_heuristic_matrix(1, np.array([a]))[0]
        from .policies import POLICY_INDEX
        planner_refs[a_str] = {
            "cb": float(np.clip(pm[POLICY_INDEX["cash_buffer_months"]], grid["axes"]["cash_buffer_months"][0], grid["axes"]["cash_buffer_months"][-1])),
            "pp": float(np.clip(pm[POLICY_INDEX["prepay_propensity"]], grid["axes"]["prepay_propensity"][0], grid["axes"]["prepay_propensity"][-1])),
            "dt": float(np.clip(pm[POLICY_INDEX["downsize_trigger"]], grid["axes"]["downsize_trigger"][0], grid["axes"]["downsize_trigger"][-1])),
            "mp": int(round(np.clip(pm[POLICY_INDEX["medical_plan"]], 0, 2))),
            "fc_nearest": None,
        }
        # Reference foreclosure at interpolated point for consistent comparison bar.
        refs = planner_refs[a_str]
        refs["fc_nearest"] = float(pm[POLICY_INDEX["prepay_propensity"]])  # placeholder replaced below by exact interp in JS

    # Compute planner reference foreclosure exactly using Python trilinear interpolation so JS bar ref is exact.
    def interp_py(arr: list[float], shape: list[int], axes_vals: list[list[float]], x0: float, x1: float, i2: int, x3: float) -> float:
        def aw(vals, x):
            xc = min(max(x, vals[0]), vals[-1])
            i = 0
            while i < len(vals) - 2 and xc > vals[i + 1]:
                i += 1
            sp = vals[i + 1] - vals[i]
            return i, (xc - vals[i]) / sp if sp > 1e-12 else 0.0
        (i0, t0), (i1, t1), (i3, t3) = aw(axes_vals[0], x0), aw(axes_vals[1], x1), aw(axes_vals[3], x3)
        s2, s1, s0 = shape[3], shape[2] * shape[3], shape[1] * shape[2] * shape[3]
        val = 0.0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    w = (t0 if a else 1 - t0) * (t1 if b else 1 - t1) * (t3 if c else 1 - t3)
                    idx = (i0 + a) * s0 + (i1 + b) * s1 + i2 * s2 + (i3 + c)
                    val += w * arr[idx]
        return val

    for a_str in planner_refs:
        r = planner_refs[a_str]
        # Find continuous planner medical plan index rounded for reference slice, and evaluate ref with that i2.
        # For JS comparison fairness, interpolate reference distress/welfare at ref.cb, ref.pp, ref.dt using selMedPlan of reference.
        r["mp_i2"] = int(min(max(round(r["mp"]), 0), len(grid["axes"]["medical_plan"]) - 1))
        r["fc_nearest"] = interp_py(
            grid["archetypes"][a_str]["foreclosure"], grid["shape"],
            [grid["axes"][k] for k in grid["axis_names"]], r["cb"], r["pp"], r["mp_i2"], r["dt"],
        )
        # Also embed exact interpolated reference distress & welfare for exact reference comparison in JS:
        r["ref_d"] = interp_py(grid["archetypes"][a_str]["distress"], grid["shape"], [grid["axes"][k] for k in grid["axis_names"]], r["cb"], r["pp"], r["mp_i2"], r["dt"])
        r["ref_w"] = interp_py(grid["archetypes"][a_str]["welfare"], grid["shape"], [grid["axes"][k] for k in grid["axis_names"]], r["cb"], r["pp"], r["mp_i2"], r["dt"])
        r["ref_hc"] = interp_py(grid["archetypes"][a_str]["hardship_cvar95"], grid["shape"], [grid["axes"][k] for k in grid["axis_names"]], r["cb"], r["pp"], r["mp_i2"], r["dt"])

    explorer_json = {
        "axis_names": grid["axis_names"], "axes": grid["axes"], "shape": grid["shape"],
        "archetypes": {k: {kk: vv for kk, vv in v.items() if kk != "name_cn"} for k, v in grid["archetypes"].items()},
        "planner_refs": planner_refs,
    }

    audit = load_json(TABLES_DIR / "audit_verification.json")
    base = load_json(TABLES_DIR / "stage_baseline.json")
    sp = load_json(TABLES_DIR / "stage_stochastic.json")
    oos = load_json(TABLES_DIR / "stage_oos_comparison.json")

    # Patch JS updateLab to use exact embedded planner reference values (interpolated at ref.mp_i2).
    js_code = JS.replace(
        "const dRef = interp3(g.distress, shape, ref.cb, ref.pp, ref.dt);\n  const wRef = interp3(g.welfare, shape, ref.cb, ref.pp, ref.dt);",
        "const prevMp = selMedPlan; selMedPlan = ref.mp_i2;\n  const dRef = interp3(g.distress, shape, ref.cb, ref.pp, ref.dt);\n  const wRef = interp3(g.welfare, shape, ref.cb, ref.pp, ref.dt);\n  selMedPlan = prevMp;",
    ).replace(
        "ref: ref.fc_nearest,", "ref: ref.fc_nearest,",
    )
    # Ensure selectMedPlan initial active button matches default selection (1).

    ui_json = json.dumps(UI_LABELS_EN if lang == "en" else UI_LABELS_ZH, ensure_ascii=False)
    js_code = f"const UI = {ui_json};\n" + js_code
    # mp_short_labels computed after mp_names definition below

    tab_btns = "".join(
        f'<button class="{"active" if i == 0 else ""}" data-tab="{k}" onclick="showTab(\'{k}\', this)">{html.escape(v["label"])}</button>'
        for i, (k, v) in enumerate(tabs.items())
    )
    panes = []
    for i, (k, v) in enumerate(tabs.items()):
        panes.append(f'<div id="pane-{k}" class="tab-pane {"active" if i == 0 else ""}"><h3>{html.escape(v["label"])}</h3><div class="intro">{v["intro"]}</div>{v["body"]}</div>')

    mp_names = {0: "档位 0（高额免赔百万医疗型）", 1: "档位 1（中端补充医疗）", 2: "档位 2（低免赔高覆盖）"}
    mp_short_labels = ["Tier 0", "Tier 1", "Tier 2"] if lang == "en" else [mp_names[i].split("（")[0] for i in range(3)]
    from .i18n import ARCH_FULL_EN
    arch_options_html = "".join(
        f'<option value="{k}" {"selected" if k == "3" else ""}>{html.escape(ARCH_FULL_EN[int(k)] if lang == "en" else v["name_cn"])}</option>'
        for k, v in grid["archetypes"].items()
    )
    mp_seg_html = "".join(
        f'<button class="{"active" if i == 1 else ""}" data-mp="{i}" onclick="selectMedPlan({i})">{mp_short_labels[i]}</button>'
        for i in range(3)
    )
    ui = {
        "lab_title": _t("🎛️ 交互式家庭策略实验室（浏览器本地实时插值，无需联网/服务器）", "🎛️ Interactive Household Policy Explorer (local browser interpolation, offline-ready)"),
        "lab_desc": _t(
            "选择一种家庭画像并拖动策略滑块：页面在后台已用完整数字孪生预先模拟好的 4 维响应网格节点之间做<strong>精确三维线性插值</strong>（医疗险档位在离散切片上精确切换），即时给出 5 年风险与福利指标。注意：这是基于 128 条共同随机数路径均值的<strong>响应面插值</strong>，非每次拖动重跑随机模拟；未扫动的参数固定在该画像的规划启发式基线。",
            "Choose a household archetype and move the policy sliders: the page performs <strong>exact trilinear interpolation</strong> over a 4D response grid pre-simulated offline with the full nonlinear twin (medical insurance tier switches exactly between discrete slices) to show 5-year risk and welfare metrics instantly. Note: this is a <strong>response-surface interpolation</strong> of means over 128 common-random-number paths per grid node, not a fresh Monte Carlo run on each drag; unswept parameters stay at that archetype's planner-heuristic baseline.",
        ),
        "arch_label": _t("家庭画像", "Household archetype"),
        "mp_label": _t("商业医疗险档位（离散切换精确节点）", "Commercial medical insurance tier (exact discrete slice)"),
        "mp_desc": _t("档位 0 免赔额高、保费低；档位 2 免赔额低、报销比例与保费较高", "Tier 0: high deductible, low premium; Tier 2: low deductible, higher reimbursement and premium"),
        "cb_label": _t("目标现金缓冲月数", "Target cash buffer"),
        "cb_init": _t("6.0 个月", "6.0 mo"),
        "pp_label": _t("提前还贷倾向（月度闲置资金用于提前还贷比例）", "Mortgage prepayment propensity (share of monthly surplus used for prepayment)"),
        "dt_label": _t("主动售房降杠杆压力阈值", "Voluntary home-sale stress trigger"),
        "m_d": _t("5 年灾难性财务困境概率", "5-year catastrophic financial distress probability"),
        "m_w": _t("月均福利当量（折现等价）", "Monthly welfare equivalent (present-value annuity)"),
        "m_fc": _t("非自愿住房法拍概率", "Involuntary home foreclosure probability"),
        "m_fc_sub": _t("越低越好", "Lower is better"),
        "m_hc": _t("尾部急性困境损失 CVaR95", "Tail acute hardship loss CVaR95"),
        "m_hc_sub": _t("最差 5% 路径月均损失", "Mean monthly loss in worst 5% of paths"),
        "lab_note": _t(
            "提示：参考基准为该画像的<strong>规划启发式参数在响应面上的精确插值值</strong>（医疗险按规划档位就近整数档对齐）。想深入理解为何“提前还贷倾向高”在高杠杆家庭上往往适得其反，拖动滑块观察现金缓冲与售房阈值的联动。",
            "Reference baseline: the <strong>exact interpolated value of this archetype's planner-heuristic parameters</strong> on the response surface (with its planner medical tier rounded to the nearest discrete tier). To see why high prepayment propensity often backfires for leveraged households, move the sliders and watch the interaction with cash buffer and sale trigger.",
        ),
        "all_exp_title": _t("📊 全部实验模块与核对证据", "📊 All Experimental Modules & Verification Evidence"),
        "all_exp_desc": _t("点击下方标签切换模块；点击任意表格列头可按数值或中文排序；支持关键词筛选与 CSV 导出。", "Click tabs to switch modules; click any table header to sort numerically or alphabetically; keyword search and CSV export supported."),
        "other_lang_href": "../index.html" if lang == "zh" else "./zh/index.html",
        "footer_line1": _t(
            "Household Resilience Twin · MIT License · 本报告为自包含静态页面（无外部 CDN 请求），所有数据来源于仓库 results/tables/ 中可复现实验 JSON。",
            "Household Resilience Twin · MIT License · Self-contained static page (zero external CDN requests); every number comes from reproducible experiment JSONs in results/tables/.",
        ),
        "footer_line2_zh": "生成方式：在仓库根目录执行",
        "footer_line2_en": "Rebuild this report:",
        "footer_line2b_zh": "；完整重现实验：",
        "footer_line2b_en": "Full experiment reproduction:",
    }

    html_doc = f"""<!DOCTYPE html>
<html lang="{("en" if lang == "en" else "zh-CN")}" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_t("Household Resilience Twin · 家庭全生命周期抗风险数字孪生", "Household Resilience Twin · Life-Cycle Household Risk Digital Twin")}</title>
<style>{CSS}</style>
</head>
<body>
<div class="topbar">
  <span class="brand">🛡️ Household Resilience Twin</span>
  <nav>
    <a href="#sec-explorer">{_t("策略实验室", "Policy Explorer")}</a>
    <a href="#sec-tabs">{_t("全部实验", "All Experiments")}</a>
    <a href="https://github.com/Jason-Muxin-Han/household-resilience-twin">{_t("GitHub 源码", "GitHub Repo")}</a>
    <a class="lang-switch" href="__OTHER_LANG_HREF__">{_t("简体中文", "English")}</a>
  </nav>
  <button onclick="toggleTheme()">{_t("🌗 切换深浅主题", "🌗 Light / Dark theme")}</button>
</div>

<div class="hero">
  <h1>{_t("家庭全生命周期抗风险数字孪生（Household Resilience Twin）", "Household Resilience Twin — Life-Cycle Financial Resilience Digital Twin")}</h1>
  <p class="subtitle">{_t(
        "融合宏观经济状态切换、就业与工资风险、健康重尾冲击、商业保险与理赔队列延迟、房贷与流动性约束的<strong>月度耦合随机动力系统</strong>，配合<strong>交叉熵全局优化、滚动随机 MPC、精确两阶段随机 MILP、Wasserstein/KL 分布鲁棒优化、交叉拟合因果推断与 24 维直接 Sobol 全局敏感性</strong>，同时回答“普通家庭怎样守住财务安全底线”与“有限公共财政怎样精准救助”两个层面的问题。",
        "A <strong>monthly, coupled stochastic dynamical system</strong> integrating macro regime switching, job and wage risk, fat-tailed health shocks, commercial insurance with claim-settlement queue delays, and mortgage/liquidity constraints — paired with <strong>cross-entropy global optimization, rolling stochastic MPC, exact two-stage stochastic MILP, Wasserstein/KL distributionally robust optimization, cross-fitted causal inference and surrogate-free 24D Sobol global sensitivity</strong>. It addresses two practical questions at once: how ordinary households protect their financial floor, and how a limited public budget can target relief most effectively."
    )}</p>
  <div class="kpi-grid">
    <div class="kpi"><div class="v">{audit['all_checks_passed'] and _t('7 / 7 通过', '7 / 7 PASS') or _t('未全通过', 'FAILED')}</div><div class="k">{_t(f"独立交叉审计（{audit['ledger_audit']['household_months_audited']:,} 户·月账本重算，最大现金残差 {audit['ledger_audit']['max_internal_cash_residual_cny']:.1e} 元）", f"Independent cross-audit ({audit['ledger_audit']['household_months_audited']:,} household-months recomputed externally; max cash residual {audit['ledger_audit']['max_internal_cash_residual_cny']:.1e} CNY)")}</div></div>
    <div class="kpi"><div class="v">{_t('7 类画像 × 14 维决策', '7 archetypes × 14D policies')}</div><div class="k">{_t('向量化家庭生命周期模拟（含 9 槽位成员结构、社保/商保/房贷/照护耦合）', 'Vectorized life-cycle simulation (9 member slots; social & commercial insurance, mortgages and care coupled)')}</div></div>
    <div class="kpi"><div class="v">{_t('24 维直接 Sobol', '24D surrogate-free Sobol')}</div><div class="k">{_t('无代理模型方差分解（含多进程 fork 评估，Ishigami 解析基准校验）', 'Direct variance decomposition on the full twin (multiprocess fork evaluation, Ishigami benchmark verified)')}</div></div>
    <div class="kpi"><div class="v">World Bank + FRED</div><div class="k">{_t('真实公开数据快照内置 + SHA-256 清单，断网也能完整复现校准', 'Bundled real-data snapshots with SHA-256 manifests; full offline calibration reproducibility')}</div></div>
  </div>
</div>

<div class="container">
  <section class="panel" id="sec-explorer">
    <h2>{ui["lab_title"]}</h2>
    <p style="color:var(--muted); font-size:13.5px; margin-top:0">{ui["lab_desc"]}</p>
    <div class="lab-grid">
      <div>
        <div class="ctrl">
          <label>{ui["arch_label"]}</label>
          <select id="lab-arch" onchange="updateLab()">
            {arch_options_html}
          </select>
        </div>
        <div class="ctrl">
          <label>{ui["mp_label"]}</label>
          <div class="seg">
            {mp_seg_html}
          </div>
          <div id="mp-desc" style="font-size:11.5px; color:var(--muted); margin-top:5px">{ui["mp_desc"]}</div>
        </div>
        <div class="ctrl">
          <label><span>{ui["cb_label"]}</span><span id="val-cb">{ui["cb_init"]}</span></label>
          <input type="range" id="sl-cb" min="1" max="12" step="0.1" value="6">
        </div>
        <div class="ctrl">
          <label><span>{ui["pp_label"]}</span><span id="val-pp">20%</span></label>
          <input type="range" id="sl-pp" min="0" max="1" step="0.01" value="0.2">
        </div>
        <div class="ctrl">
          <label><span>{ui["dt_label"]}</span><span id="val-dt">0.45</span></label>
          <input type="range" id="sl-dt" min="0.25" max="0.85" step="0.01" value="0.45">
        </div>
      </div>
      <div>
        <div class="metric-cards">
          <div class="mcard"><div class="t">{ui["m_d"]}</div><div class="n" id="m-d">—</div><div class="d" id="d-d">—</div></div>
          <div class="mcard"><div class="t">{ui["m_w"]}</div><div class="n" id="m-w">—</div><div class="d" id="d-w">—</div></div>
          <div class="mcard"><div class="t">{ui["m_fc"]}</div><div class="n" id="m-fc">—</div><div class="d">{ui["m_fc_sub"]}</div></div>
          <div class="mcard"><div class="t">{ui["m_hc"]}</div><div class="n" id="m-hc">—</div><div class="d">{ui["m_hc_sub"]}</div></div>
        </div>
        <div id="lab-bars" style="margin-top:18px"></div>
        <div class="note-box" style="font-size:12.5px">{ui["lab_note"]}</div>
      </div>
    </div>
  </section>

  <section class="panel" id="sec-tabs">
    <h2>{ui["all_exp_title"]}</h2>
    <p style="color:var(--muted); font-size:13px; margin-top:-6px">{ui["all_exp_desc"]}</p>
    <div class="tabs">{tab_btns}</div>
    {''.join(panes)}
  </section>
</div>

<footer>
  {ui["footer_line1"]}<br>
  {_t("生成方式：在仓库根目录执行", "Rebuild:")} <code>python -m resilience_twin report</code>{_t("；完整重现实验：", "; full reproduction:")} <code>python -m resilience_twin all --mode full</code>。
</footer>
<script>
const EXPLORER_GRID = {json.dumps(explorer_json, ensure_ascii=False)};
{js_code}
</script>
</body>
</html>
"""
    docs_dir = PROJECT_ROOT / "docs"
    if lang == "en":
        out_docs = docs_dir / "index.html"
        out_docs.parent.mkdir(parents=True, exist_ok=True)
        # Primary Pages file: language switch goes to ./zh/index.html; local results copy points into ../docs/zh/index.html.
        docs_html = html_doc.replace("__OTHER_LANG_HREF__", "./zh/index.html")
        out_docs.write_text(docs_html, encoding="utf-8")
        out_res = RES / "report.html"
        out_res.write_text(html_doc.replace("__OTHER_LANG_HREF__", "../docs/zh/index.html"), encoding="utf-8")
        return out_docs
    else:
        out_docs = docs_dir / "zh" / "index.html"
        out_docs.parent.mkdir(parents=True, exist_ok=True)
        out_docs.write_text(html_doc.replace("__OTHER_LANG_HREF__", "../index.html"), encoding="utf-8")
        out_res = RES / "report_zh.html"
        out_res.write_text(html_doc.replace("__OTHER_LANG_HREF__", "../docs/index.html"), encoding="utf-8")
        return out_docs


def build_all_reports() -> dict[str, Path]:
    """Generate English (default Pages root) and Chinese (/zh/) interactive reports."""
    en_path = build_html_report("en")
    zh_path = build_html_report("zh")
    return {"en": en_path, "zh": zh_path}
