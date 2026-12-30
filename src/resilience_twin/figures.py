"""Publication-grade figures generated strictly from persisted stage JSON artifacts."""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .config import ARCHETYPES, RESULTS_DIR
from .pipeline import TABLES_DIR, load_json
from .i18n import (
    ARCH_FULL_EN, ARCH_SHORT_EN, DRO_CRIT_EN, DRO_WORLD_EN,
    ENS_POLICY_FULL_EN, ENS_POLICY_SHORT_EN, STATE_SHORT_EN,
    kind_label, param_label,
)

FIG_DIR = RESULTS_DIR / "figures"
_LANG = "zh"
_FIG_DIR = FIG_DIR


def tr(zh: str, en: str) -> str:
    return en if _LANG == "en" else zh


def _arch_name(a: int, full: bool = False) -> str:
    if _LANG == "en":
        return ARCH_FULL_EN[a] if full else ARCH_SHORT_EN[a]
    return ARCHETYPES[a].name_cn if full else SHORT_ARCH[a]


PALETTE = {
    "planner": "#2B6CB0",
    "naive": "#DD6B20",
    "mpc": "#805AD5",
    "ce": "#2F855A",
    "ce_own": "#38A169",
    "oracle": "#1A202C",
    "accent": "#C53030",
    "gray": "#718096",
    "teal": "#2C7A7B",
}

SHORT_ARCH = {
    0: "青年首套", 1: "二孩四老", 2: "单亲灵活就业", 3: "高杠杆新市民",
    4: "临近退休照护", 5: "高收入双职工", 6: "租房新市民",
}


def _setup_style(lang: str = "zh") -> None:
    fonts = ["DejaVu Sans", "Arial", "Helvetica"] if lang == "en" else ["PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams.update({
        "font.sans-serif": fonts,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFC",
        "savefig.facecolor": "white",
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "axes.unicode_minus": False,
    })
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def _save(fig: plt.Figure, name: str) -> Path:
    _FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = _FIG_DIR / name
    fig.savefig(p)
    plt.close(fig)
    return p


def _bar_labels(ax, bars, fmt="{:.1f}", dy=3, fontsize=8.5) -> None:
    for b in bars:
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        offset = dy if h >= 0 else -dy
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2.0, h),
                    textcoords="offset points", xytext=(0, offset), ha="center", va=va, fontsize=fontsize)


# ---------------------------------------------------------------------------

def fig01_macro_regimes() -> Path:
    from .data import load_fred_monthly, load_world_bank, series_table
    from .calibration import macro_calibration_from_saved
    mc = macro_calibration_from_saved(RESULTS_DIR / "macro_calibration.json")
    fred, _ = load_fred_monthly(allow_download=False)
    df = fred.loc["1996-01-01":].copy()
    X = df[["inflation", "rate_gap", "fx_dep_yoy"]].to_numpy()
    hmm = mc.hmm

    # Viterbi path via log-space DP.
    B_scaled, _ = hmm._log_b(X)
    logB = np.log(np.maximum(B_scaled, 1e-300))
    logP = np.log(np.maximum(hmm.transmat, 1e-12))
    T, K = logB.shape
    delta = np.zeros((T, K))
    psi = np.zeros((T, K), dtype=int)
    delta[0] = np.log(hmm.pi + 1e-300) + logB[0]
    for t in range(1, T):
        m = delta[t - 1][:, None] + logP
        psi[t] = np.argmax(m, axis=0)
        delta[t] = m[psi[t], np.arange(K)] + logB[t]
    states = np.empty(T, dtype=int)
    states[-1] = int(np.argmax(delta[-1]))
    for t in range(T - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]
    # Map states to canonical order stored in mc.state_names (hmm already canonicalized during fit/save? Ensure mean-match).
    state_names = list(mc.hmm.state_names)

    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1.0, 1.0], hspace=0.48, wspace=0.24)
    ax1 = fig.add_subplot(gs[0, :])
    short_names = (STATE_SHORT_EN if _LANG == "en" else ["低通胀宽松", "温和常态", "通胀偏热", "外部贬值压力"])[:K]
    ax1.axhline(0, color="#A0AEC0", lw=0.8)
    colors = ["#2F855A", "#2B6CB0", "#DD6B20", "#805AD5"]
    # Background shaded bands for each contiguous regime segment (clean, never obscures legend).
    start_seg = 0
    for t in range(1, T + 1):
        if t == T or states[t] != states[start_seg]:
            k_seg = states[start_seg]
            ax1.axvspan(df.index[start_seg], df.index[min(t, T - 1)], color=colors[k_seg % 4], alpha=0.065, lw=0)
            start_seg = t
    ax1.plot(df.index, df["inflation"] * 100, color="#1F4E79", lw=1.25, label=tr("CPI 同比 (%)", "CPI YoY inflation (%)"), zorder=4)
    ax1.plot(df.index, df["fx_dep_yoy"] * 100, color="#C53030", lw=1.0, alpha=0.85, label=tr("人民币兑美元同比贬值 (%)", "CNY/USD YoY depreciation (%)"), zorder=3)
    handles_k = [plt.Rectangle((0, 0), 1, 1, color=colors[k % 4], alpha=0.28, label=(f"Band: {short_names[k]}" if _LANG == "en" else f"底色：{short_names[k]}")) for k in range(K)]
    h1, l1 = ax1.get_legend_handles_labels()
    ax1.legend(handles=h1 + handles_k, ncol=3, fontsize=8, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)
    ax1.set_title(tr("1996–2025 年月度宏观序列与四状态 HMM 最优解码（背景色带 = Viterbi 状态）", "Monthly macro series and 4-state HMM decoding, 1996–2025 (shaded bands = Viterbi regime)"))

    ax2 = fig.add_subplot(gs[1, 0])
    im = ax2.imshow(hmm.transmat, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax2.text(j, i, f"{hmm.transmat[i, j]:.3f}", ha="center", va="center",
                     color="white" if hmm.transmat[i, j] > 0.5 else "#1A202C", fontsize=9)
    ax2.set_xticks(range(K), short_names, rotation=20, ha="right", fontsize=8.5)
    ax2.set_yticks(range(K), short_names, fontsize=8.5)
    ax2.set_title(tr("月度状态转移矩阵 P(s'|s)", "Monthly transition matrix P(s'|s)"))
    ax2.grid(False)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)

    ax3 = fig.add_subplot(gs[1, 1])
    dur = 1.0 / np.maximum(1.0 - np.diag(hmm.transmat), 1e-6)
    bars = ax3.bar(range(K), dur, color=[colors[k % 4] for k in range(K)], alpha=0.85, width=0.6)
    _bar_labels(ax3, bars, "{:.1f}")
    ax3.set_xticks(range(K), short_names, rotation=15, ha="right", fontsize=8.5)
    ax3.set_ylabel(tr("期望持续月数", "Expected duration (months)"))
    ax3.set_title(tr("各宏观状态平均持续期（校准桥接 R²：增长 %.2f，失业 %.2f）", "Expected regime duration (bridge R²: growth %.2f, unemployment %.2f)") % (mc.bridge_r2_growth, mc.bridge_r2_unemployment), fontsize=10.5 if _LANG == "en" else 12)

    ax4 = fig.add_subplot(gs[2, :])
    g_reg = np.array(mc.regime_growth_annual) * 100
    u_reg = np.array(mc.regime_unemployment) * 100
    x = np.arange(K)
    w = 0.34
    b1 = ax4.bar(x - w / 2, g_reg, width=w, color="#2B6CB0", label=tr("桥接人均实际增长 (%)", "Bridged real GDP p.c. growth (%)"))
    b2 = ax4.bar(x + w / 2, u_reg, width=w, color="#DD6B20", label=tr("桥接失业率 (%)", "Bridged unemployment rate (%)"))
    _bar_labels(ax4, b1, "{:.1f}", fontsize=8)
    _bar_labels(ax4, b2, "{:.2f}", fontsize=8)
    ax4.set_xticks(x, short_names if _LANG == "en" else state_names, fontsize=9)
    ax4.set_ylim(0, max(max(g_reg), max(u_reg)) * 1.22)
    ax4.set_title(tr("隐状态到年度宏观基本面桥接结果（World Bank 年度序列约束）", "Bridging latent regimes to annual fundamentals (World Bank annual constraints)"))
    ax4.legend()
    return _save(fig, "fig01_macro_regimes.png")


def fig02_baseline_archetypes() -> Path:
    d = load_json(TABLES_DIR / "stage_baseline.json")
    rows = d["archetype_table"]
    K = len(rows)
    labels = [_arch_name(a, full=False) for a in range(K)]
    x = np.arange(K)
    w = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    ax = axes[0, 0]
    b1 = ax.bar(x - w / 2, [r["distress_planner"] * 100 for r in rows], w, color=PALETTE["planner"], label=tr("规划启发式", "Planner heuristic"))
    b2 = ax.bar(x + w / 2, [r["distress_naive"] * 100 for r in rows], w, color=PALETTE["naive"], label=tr("朴素短视规则", "Naive myopic rule"))
    _bar_labels(ax, b1, "{:.1f}", fontsize=8)
    _bar_labels(ax, b2, "{:.1f}", fontsize=8)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel(tr("10 年灾难性财务困境概率 (%)", "10-year catastrophic distress prob. (%)"))
    ax.set_title(tr("A. 灾难性财务困境率：两类启发式并非全面占优", "A. Catastrophic distress rate: neither rule dominates"))
    ax.legend()

    ax = axes[0, 1]
    red = [r["distress_reduction_planner_vs_naive_pp"] for r in rows]
    lo = [r["distress_reduction_ci_low_pp"] for r in rows]
    hi = [r["distress_reduction_ci_high_pp"] for r in rows]
    cols = ["#2F855A" if v > 0 else ("#C53030" if v < 0 else "#718096") for v in red]
    bars = ax.bar(x, red, color=cols, alpha=0.85, width=0.58)
    ax.errorbar(x, red, yerr=[np.array(red) - np.array(lo), np.array(hi) - np.array(red)], fmt="none", ecolor="#1A202C", capsize=3, lw=1.1)
    ax.axhline(0, color="#2D3748", lw=1)
    for xi, (v, l, h) in enumerate(zip(red, lo, hi)):
        ax.annotate(f"{v:+.2f}", (xi, v), xytext=(0, 10 if v >= 0 else -16), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel(tr("困境率下降百分点 (naive − planner)", "Distress reduction (pp, naive − planner)"))
    ax.set_title(tr("B. 规划启发式相对朴素的配对降幅与 95% CI（单亲户反而受损）", "B. Paired planner-vs-naive reduction and 95% CI (single parents harmed)"), fontsize=10.5 if _LANG == "en" else 12)
    ax.set_ylim(min(lo) - 3, max(hi) + 4)

    ax = axes[1, 0]
    b1 = ax.bar(x - w / 2, [r["foreclosure_planner"] * 100 for r in rows], w, color=PALETTE["planner"], label=tr("规划启发式", "Planner heuristic"))
    b2 = ax.bar(x + w / 2, [r["foreclosure_naive"] * 100 for r in rows], w, color=PALETTE["naive"], label=tr("朴素短视规则", "Naive myopic rule"))
    _bar_labels(ax, b1, "{:.1f}", fontsize=8)
    _bar_labels(ax, b2, "{:.1f}", fontsize=8)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel(tr("非自愿法拍发生率 (%)", "Involuntary foreclosure incidence (%)"))
    ax.set_title(tr("C. 住房法拍风险：高杠杆家庭受提前还贷倾向影响最大", "C. Foreclosure risk: high-leverage households most exposed"))

    ax = axes[1, 1]
    wg = [r["welfare_gain_planner_vs_naive_cny_mo"] for r in rows]
    wlo = [r["welfare_gain_ci_low"] for r in rows]
    whi = [r["welfare_gain_ci_high"] for r in rows]
    ax.bar(x, wg, color=PALETTE["teal"], alpha=0.85, width=0.58)
    ax.errorbar(x, wg, yerr=[np.array(wg) - np.array(wlo), np.array(whi) - np.array(wg)], fmt="none", ecolor="#1A202C", capsize=3, lw=1.1)
    ax.axhline(0, color="#2D3748", lw=1)
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel(tr("月均福利等价差 (planner − naive, CNY)", "Monthly welfare gain (planner − naive, CNY)"))
    ax.set_title(tr("D. 规划启发式同时提高多数画像的平均福利当量（但保费负担不同）", "D. Planner heuristic raises mean welfare for most groups"))
    fig.suptitle(tr("七类典型家庭十年期基线风险画像（各 1,400 条共同随机数配对路径）", "10-year baseline risk profile of seven household archetypes (1,400 CRN-paired paths each)"), fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, "fig02_baseline_archetypes.png")


def fig03_wealth_fan_charts() -> Path:
    d = load_json(TABLES_DIR / "stage_baseline.json")
    fan = d["fan_charts"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharex=True)
    for ax, a in zip(axes.flat, [0, 2, 3, 4]):
        f = fan[str(a)]
        months = np.array(f["planner"]["month_index"]) / 12.0
        for key, label, col in [("planner", tr("规划启发式", "Planner heuristic"), PALETTE["planner"]), ("naive", tr("朴素规则", "Naive rule"), PALETTE["naive"])]:
            qs = f[key]["net_worth_real_10k_quantiles"]
            q10, q25, q50, q75, q90 = [np.array(qs[k]) for k in ("0.1", "0.25", "0.5", "0.75", "0.9")]
            ax.fill_between(months, q10, q90, color=col, alpha=0.12, label=f"{label} P10–P90")
            ax.fill_between(months, q25, q75, color=col, alpha=0.22, label=f"{label} P25–P75")
            ax.plot(months, q50, color=col, lw=2.2, label=(f"{label} median" if _LANG == "en" else f"{label} 中位数"))
        ax.axhline(0, color="#A0AEC0", lw=0.9)
        ax.set_title(f"{_arch_name(int(a), full=True)}: {tr('实际净资产轨迹分布', 'real net worth')}" if _LANG == "zh" else f"{_arch_name(int(a), full=True)}\nreal net worth distribution", fontsize=10.5 if _LANG == "en" else 12)
        ax.set_xlabel(tr("年份", "Years from start"))
        ax.set_ylabel(tr("实际净资产（万元，2026 基期价格）", "Real net worth (10,000 CNY, 2026 prices)"))
        ax.legend(fontsize=8, ncol=2, loc="best")
    fig.suptitle(tr("十年家庭实际净资产扇形图：路径不确定性远大于均值差异", "Ten-year real net worth fan charts: path dispersion dwarfs mean shifts"), fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig03_wealth_fan_charts.png")


def fig04_ce_policies_and_convergence() -> Path:
    d = load_json(TABLES_DIR / "stage_optimize_ce.json")["by_archetype"]
    archs = sorted(d.keys(), key=int)
    fig = plt.figure(figsize=(14, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    for a in archs:
        h = d[a]["history"]
        iters = [int(hh.get("iteration", i + 1)) for i, hh in enumerate(h)]
        best_sofar = [float(hh.get("best_so_far", hh.get("iter_best", np.nan))) for hh in h]
        mean_s = [float(hh.get("population_mean_score", hh.get("elite_mean_score", np.nan))) for hh in h]
        ax1.plot(iters, mean_s, linestyle=":", alpha=0.65, color=None, label=None)
        ax1.plot(iters, best_sofar, marker="o", lw=2, label=(f"Arch {a} ({ARCH_SHORT_EN[int(a)]})" if _LANG == "en" else f"画像 {a}（{SHORT_ARCH[int(a)]}）"))
    ax1.set_title(tr("交叉熵优化目标收敛（越小越优）", "Cross-entropy convergence (lower is better)"))
    ax1.set_xlabel(tr("迭代代数", "Iteration"))
    ax1.set_ylabel(tr("标量化目标（元/月等价）", "Scalarized objective (CNY/month eq.)"))
    ax1.legend(fontsize=9)

    ax2 = fig.add_subplot(gs[0, 1])
    # Heatmap of selected key parameters for CE vs planner vs naive.
    from .policies import POLICY_SPECS
    show_params = ["cash_buffer_months", "prepay_propensity", "credit_access_limit", "downsize_trigger", "preventive_spend_share", "equity_share", "consumption_flexibility", "formal_care_share", "ci_multiple", "life_multiple"]
    from .policies import POLICY_INDEX
    ranges = {sp[0]: (sp[1], sp[2]) for sp in POLICY_SPECS}
    rows_lbl = []
    mat_rows = []
    kind_lbl = []
    for a in archs:
        pd_ce = d[a]["best_policy_dict"]
        pd_pl = d[a]["planner_policy_dict"]
        for pname in show_params:
            val = pd_ce[pname] / ranges[pname][1] if ranges[pname][1] > 0 else 0
            # Store relative ratio CE / planner normalized for heatmap of CE minus planner in fraction of range.
            hi_v = max(ranges[pname][1], pd_ce[pname], pd_pl[pname], 1e-9)
            mat_rows.append([(pd_ce[pname] - pd_pl[pname]) / hi_v, (pd_pl[pname]) / hi_v])
    # Cleaner: single heatmap of (CE - planner) / planner_max_range.
    mat = []
    ylabels = []
    for a in archs:
        pd_ce, pd_pl = d[a]["best_policy_dict"], d[a]["planner_policy_dict"]
        for pname in show_params:
            hi_v = max(ranges[pname][1], 1.0)
            mat.append([(pd_ce[pname] - pd_pl[pname]) / hi_v])
            ylabels.append(f"画像{a} · {pname}")
    mat_arr = np.array(mat)
    # Show grouped by archetype as columns instead (rows=params, cols=arch CE/planner/naive = 9 cols).
    mat2 = np.zeros((len(show_params), len(archs) * 3))
    col_labels = []
    for ci, a in enumerate(archs):
        for si, (sname, pkey) in enumerate([("CE优化", "best_policy_dict"), ("规划启发", "planner_policy_dict"), ("朴素", "naive_policy_dict")]):
            for ri, pname in enumerate(show_params):
                lo_v, hi_v = ranges[pname]
                rng = max(hi_v - lo_v, 1e-9)
                mat2[ri, ci * 3 + si] = (d[a][pkey][pname] - lo_v) / rng
            col_labels.append(f"{a}·{['CE', 'Plan', 'Naive'][si] if _LANG == 'en' else sname[:3]}")
    im = ax2.imshow(mat2, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax2.set_xticks(range(len(col_labels)), col_labels, rotation=45, ha="right", fontsize=8)
    ax2.set_yticks(range(len(show_params)), show_params, fontsize=8.5)
    for i in range(len(show_params)):
        for j in range(len(col_labels)):
            v = mat2[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "#1A202C")
    ax2.set_title(tr("策略参数在单位区间 [0,1] 内的相对位置", "Policy parameter positions on normalized [0,1] scale"))
    ax2.grid(False)
    fig.colorbar(im, ax=ax2, fraction=0.025, pad=0.02)
    fig.suptitle(tr("14 维私人策略全局优化结果与参数结构", "Global optimization over 14D private policies and parameter structure"), fontsize=14, fontweight="bold")
    return _save(fig, "fig04_ce_policies_and_convergence.png")


def fig05_oos_strategy_frontier() -> Path:
    d = load_json(TABLES_DIR / "stage_oos_comparison.json")["by_archetype"]
    archs = [a for a in ("3", "2", "0") if a in d]
    fig, axes = plt.subplots(1, max(len(archs), 1), figsize=(5.0 * len(archs), 5.0), squeeze=False)
    styles = [
        ("ce_fixed_vintage", tr("CE 优化（同合同起点）", "CE optimized (same contract start)"), PALETTE["ce"], "s"),
        ("ce_own_initial_bundle", tr("CE 优化（自选初始保单）", "CE optimized (own initial cover)"), PALETTE["ce_own"], "P"),
        ("mpc", tr("滚动随机 MPC", "Rolling stochastic MPC"), PALETTE["mpc"], "D"),
        ("planner", tr("规划启发式", "Planner heuristic"), PALETTE["planner"], "o"),
        ("naive", tr("朴素短视规则", "Naive myopic rule"), PALETTE["naive"], "^"),
    ]
    for ax, a in zip(axes[0], archs):
        blk = d[a]
        s = blk["summary"]
        xs_pts = []
        for key, lbl, col, mk in styles:
            v = s[key]
            xs_pts.append(v["distress_mean"] * 100)
            ax.errorbar(v["distress_mean"] * 100, v["welfare_monthly_eq_mean"],
                        xerr=v["distress_ci95_halfwidth"] * 100, yerr=v["welfare_se"] * 1.96,
                        fmt=mk, markersize=9, color=col, capsize=4, lw=1.3, label=lbl)
        xmin, xmax = min(xs_pts), max(xs_pts)
        span = max(xmax - xmin, 0.4)
        ax.set_xlim(max(-0.03, xmin - 0.22 * span), xmax + 0.28 * span)
        ax.set_title((f"{ARCH_FULL_EN[int(a)]}\n({blk['total_oos_paths']:,} OOS paths)" if _LANG == "en" else f"{blk['name_cn']}（{blk['total_oos_paths']} 条独立样本外路径）"), fontsize=10.5 if _LANG == "en" else 12)
        ax.set_xlabel(tr("5 年灾难困境概率 (%)，线性轴", "5-year catastrophic distress prob. (%)"))
        ax.set_ylabel(tr("月均福利等价（CNY/月）", "Monthly welfare equivalent (CNY/month)"))
        pv = blk["paired_vs_planner"]
        txt_lines = []
        for k, tag in [("ce_fixed_vintage_vs_planner", "CE"), ("mpc_vs_planner", "MPC")]:
            if k in pv:
                q = pv[k]
                txt_lines.append(f"{tag} vs {tr('规划', 'Planner')}: ΔW={q['welfare_diff_mean_cny_mo']:+.0f} [{q['welfare_diff_ci95'][0]:+.0f},{q['welfare_diff_ci95'][1]:+.0f}]")
        ax.text(0.03, 0.04, "\n".join(txt_lines), transform=ax.transAxes, fontsize=8, va="bottom",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CBD5E0", alpha=0.92))
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(tr("样本外独立情景检验：福利—灾难风险前沿与 95% 置信区间（越靠左上越优）", "Out-of-sample welfare–catastrophe frontier with 95% CIs (upper-left is better)"), fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig05_oos_strategy_frontier.png")


def fig06_stochastic_programming_milp() -> Path:
    d = load_json(TABLES_DIR / "stage_stochastic.json")["by_archetype"]
    a3 = d["3"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    ax = axes[0, 0]
    models = [("ev_deterministic_mean_solution", tr("EV 均值确定解", "EV mean model")), ("rp_expected", tr("RP 随机期望", "RP expected")), ("rp_cvar", tr("CVaR 风险厌恶", "CVaR risk-averse")), ("chance_constrained", tr("机会约束", "Chance-constr."))]
    x = np.arange(len(models))
    cash = [a3[k]["cash_init"] for k, _ in models]
    inv = [a3[k]["invest_init"] for k, _ in models]
    w = 0.36
    b1 = ax.bar(x - w / 2, cash, w, color="#2B6CB0", label=tr("期初现金储备", "Initial cash reserve"))
    b2 = ax.bar(x + w / 2, inv, w, color="#38A169", label=tr("期初风险/债券投资", "Initial portfolio investment"))
    _bar_labels(ax, b1, "{:.0f}", fontsize=7.5)
    _bar_labels(ax, b2, "{:.0f}", fontsize=7.5)
    ax.set_xticks(x, [lbl for _, lbl in models], fontsize=9)
    ax.set_ylabel(tr("第一阶段投入（CNY）", "First-stage allocation (CNY)"))
    ax.set_title(tr("A. 第一阶段流动性配置决策（高杠杆家庭，S=%d 情景）", "A. First-stage liquidity allocation (high-leverage arch., S=%d) ") % a3["S_scenarios"], fontsize=10.5 if _LANG == "en" else 12)
    ax.legend(fontsize=8.5)

    ax = axes[0, 1]
    archs = [k for k in ("3", "2") if k in d]
    xa = np.arange(len(archs))
    vss = [d[a]["vss_expected"] for a in archs]
    evpi = [d[a]["evpi_expected"] for a in archs]
    b1 = ax.bar(xa - 0.18, vss, 0.36, color="#805AD5", label=tr("VSS 随机规划价值", "VSS (value of stochastic solution)"))
    b2 = ax.bar(xa + 0.18, evpi, 0.36, color="#DD6B20", label=tr("EVPI 完全信息价值", "EVPI (expected value of perfect info)"))
    _bar_labels(ax, b1, "{:.1f}", fontsize=8.5)
    _bar_labels(ax, b2, "{:.1f}", fontsize=8.5)
    ax.set_xticks(xa, [f"{tr('画像', 'Arch.')} {a}" for a in archs])
    ax.set_ylabel(tr("期望目标改善（最小化损失口径，CNY）", "Expected objective improvement (CNY)"))
    ax.set_title("B. VSS / EVPI (WS ≤ RP ≤ EEV, residual = 0)")
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    pi = a3["partial_information"]
    labels = [tr("医疗严重程度信息", "Medical severity"), tr("利率路径信息", "Interest-rate path"), tr("收入冲击均值信息", "Income-shock mean")]
    vals = [pi["medical_severity_partial_evpi"], pi["interest_rate_partial_evpi"], pi["income_shock_partial_evpi"]]
    bars = ax.barh(np.arange(3), vals, color=["#2F855A", "#2B6CB0", "#718096"], height=0.55)
    ax.set_yticks(np.arange(3), labels)
    ax.invert_yaxis()
    for b, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.01, b.get_y() + b.get_height() / 2, f"{v:,.0f}", va="center", fontsize=9)
    ax.set_xlabel(tr("部分信息 EVPI（元）", "Partial EVPI (CNY)"))
    ax.set_title(tr("C. 分量信息价值：提前获知什么风险最值钱？", "C. Component EVPI: which risk signal is most valuable?"))

    ax = axes[1, 1]
    oos = a3["oos_nonlinear_twin"]
    names_map = [
        ("ev_deterministic_policy", tr("EV 均值模型选方", "EV policy")), ("rp_expected_policy", tr("随机期望 RP", "RP expected")),
        ("rp_cvar_policy", tr("CVaR 模型选方", "CVaR policy")), ("chance_policy", tr("机会约束选方", "Chance policy")),
        ("planner_rule", tr("规划启发式", "Planner")), ("naive_rule", tr("朴素规则", "Naive")),
    ]
    vals_d = [oos[k]["distress_prob"] * 100 for k, _ in names_map]
    vals_w = [oos[k]["welfare_monthly_eq_mean"] for k, _ in names_map]
    bars = ax.bar(range(len(names_map)), vals_d, color=["#2B6CB0", "#805AD5", "#2F855A", "#38B2AC", "#DD6B20", "#C53030"], alpha=0.88)
    _bar_labels(ax, bars, "{:.2f}", fontsize=8)
    ax.set_xticks(range(len(names_map)), [lbl for _, lbl in names_map], rotation=28, ha="right", fontsize=8)
    ax.set_ylabel(tr("样本外非线性孪生困境率 (%)", "OOS nonlinear twin distress (%)"))
    ax.set_title(tr("D. MILP 第一阶段方案映射回非线性耦合孪生的样本外检验", "D. OOS test of MILP stage-1 choices in nonlinear twin"), fontsize=10.5 if _LANG == "en" else 12)
    return _save(fig, "fig06_stochastic_programming_milp.png")


def fig07_dro_robustness() -> Path:
    d = load_json(TABLES_DIR / "stage_dro.json")
    sels = d["selections"]
    raw_worlds = [(w.get("world_name") or w.get("name_cn") or w.get("name") or str(i)) if isinstance(w, dict) else str(w) for i, w in enumerate(d["stress_worlds"])] if isinstance(d["stress_worlds"], list) else list(d["stress_worlds"].keys())
    import textwrap
    if _LANG == "en":
        short_w = {
            "就业与医疗尾部双杀": "Job & medical\ndouble shock",
            "重症发生与理赔积压危机": "Illness & claim\nbacklog crisis",
            "长期失业与信用收缩情景": "Prolonged job loss\n& credit crunch",
            "医疗费用极端厚尾情景": "Extreme medical\nthick tail",
        }
        worlds = [short_w.get(w, textwrap.fill(DRO_WORLD_EN.get(w, w), 13)) for w in raw_worlds]
    else:
        worlds = [w[:6] for w in raw_worlds]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    ax = axes[0]
    crits = list(sels.keys())
    reg_mat = np.array([sels[c]["regret_vs_world_best_by_world"] for c in crits])
    im = ax.imshow(reg_mat, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(worlds)), worlds, rotation=0 if _LANG == "en" else 25, ha="center" if _LANG == "en" else "right", fontsize=7.8 if _LANG == "en" else 8.5)
    ax.set_yticks(range(len(crits)), [(f"{DRO_CRIT_EN.get(c, c)}\n(pick #{sels[c]['chosen_candidate_index']})" if _LANG == "en" else f"{c}\n(选 #{sels[c]['chosen_candidate_index']})") for c in crits], fontsize=8.5)
    for i in range(reg_mat.shape[0]):
        for j in range(reg_mat.shape[1]):
            ax.text(j, i, f"{reg_mat[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if reg_mat[i, j] > reg_mat.max() * 0.55 else "#1A202C")
    ax.set_title(tr("A. 压力世界后悔矩阵（相对各世界最优策略）", "A. Stress-world regret matrix (vs world best)"))
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = axes[1]
    m = d["ambiguity_radius_sensitivity"]
    r_kl = [float(k) for k in m["kl_argmin_by_radius"].keys()]
    v_kl = [m["kl_argmin_by_radius"][k] for k in m["kl_argmin_by_radius"].keys()]
    ax.step(r_kl, v_kl, where="post", color="#805AD5", lw=2.4, label=tr("KL-DRO 最优候选编号", "KL-DRO chosen candidate ID"))
    ax.scatter(r_kl, v_kl, color="#805AD5", s=40, zorder=4)
    ax.set_xlabel(tr("KL 散度歧义半径 ρ", "KL divergence ambiguity radius ρ"))
    ax.set_ylabel(tr("被选中的候选策略编号", "Selected candidate index"))
    ax.set_title(tr("B. KL-DRO 的相变式策略切换", "B. Phase-transition policy switching in KL-DRO"))
    ax.legend(fontsize=9)

    ax = axes[2]
    cands = d["candidate_nominal_summary"]
    mx = [c["nominal_mean_loss"] for c in cands]
    cv = [c["nominal_cvar95"] for c in cands]
    ks = [c["k"] for c in cands]
    ax.scatter(mx, cv, s=45, color="#A0AEC0", alpha=0.8, label=tr("候选池其他策略", "Other candidates"))
    for crit, col, mk in [("nominal_mean", "#2B6CB0", "o"), ("kl_dro", "#C53030", "D")]:
        ch = sels[crit]["chosen_candidate_index"]
        ax.scatter([mx[ch]], [cv[ch]], s=110, color=col, marker=mk, zorder=5, label=(f"{DRO_CRIT_EN.get(crit, crit)}: #{ch}" if _LANG == "en" else f"{crit} 选中 #{ch}"))
        ax.annotate(f"#{ch}", (mx[ch], cv[ch]), xytext=(6, 6), textcoords="offset points", fontweight="bold")
    ax.set_xlabel(tr("名义情景期望损失（元/月等价）", "Nominal mean loss (CNY/month eq.)"))
    ax.set_ylabel(tr("名义情景 CVaR95（元/月等价）", "Nominal CVaR95 (CNY/month eq.)"))
    ax.set_title(tr("C. 名义尾部风险与期望损失的候选分布", "C. Nominal mean loss vs tail CVaR95 of candidates"))
    ax.legend(fontsize=8)
    fig.suptitle(tr("分布鲁棒优化（DRO）与 CVaR：风险厌恶 ≠ 分布误设模糊厌恶", "DRO vs CVaR: ambiguity aversion is not the same as risk aversion"), fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig07_dro_robustness.png")


def fig08_causal_aipw_benchmark() -> Path:
    b = load_json(TABLES_DIR / "stage_causal.json")["benchmark"]
    rows = b["estimator_comparison_binary_distress_pp"]
    opts = [r["option"] for r in rows]
    x = np.arange(len(opts))
    names = {0: "0", **{o: str(o) for o in opts}}
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    ax = axes[0, 0]
    w = 0.2
    methods = [("naive_unadjusted", tr("朴素未调整", "Naive unadjusted"), PALETTE["naive"]), ("hajek_ipw_estimated_e", "Hájek IPW", "#718096"), ("aipw_crossfit", tr("交叉拟合 AIPW", "Cross-fitted AIPW"), PALETTE["ce"])]
    for i, (mk, lbl, col) in enumerate(methods):
        vals = [r[mk]["bias_pp"] for r in rows]
        ax.bar(x + (i - 1) * w, vals, w, color=col, label=lbl, alpha=0.9)
    ax.axhline(0, color="#2D3748", lw=1)
    ax.set_xticks(x, [(f"Opt {o}" if _LANG == "en" else f"工具 {o}") for o in opts])
    ax.set_ylabel(tr("平均偏差（百分点）", "Mean bias (percentage points)"))
    ax.set_title(tr("A. 24 次独立随机分配下的估计偏差（存在混杂时）", "A. Estimation bias under confounded assignment (24 draws)"))
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    cov_mat = np.array([[r[mk]["coverage_95"] for mk, _, _ in methods] for r in rows])
    im = ax.imshow(cov_mat, cmap="RdYlGn", vmin=0, vmax=1)
    for i in range(len(rows)):
        for j in range(len(methods)):
            ax.text(j, i, f"{cov_mat[i, j]:.2f}", ha="center", va="center", fontweight="bold",
                    color="#1A202C")
    ax.set_xticks(range(len(methods)), [lbl for _, lbl, _ in methods])
    ax.set_yticks(range(len(rows)), [(f"Opt {o} (true {r['true_ate_distress_reduction_pp']:+.2f}pp)" if _LANG == "en" else f"工具 {o}（真值 {r['true_ate_distress_reduction_pp']:+.2f}pp）") for o, r in zip(opts, rows)], fontsize=8.5)
    ax.set_title(tr("B. 95% 置信区间覆盖率（朴素在工具 2/4/5 上接近 0）", "B. 95% CI coverage (naive near 0 on several options)"))
    ax.grid(False)

    ax = axes[1, 0]
    po = b["overlap_diagnostics"]["per_option"]
    ess_r = [p["ess_to_n_ratio"] for p in po]
    bars = ax.bar(range(len(po)), ess_r, color="#2C7A7B", alpha=0.85)
    _bar_labels(ax, bars, "{:.3f}", fontsize=8)
    ax.set_xticks(range(len(po)), [(f"Opt {p['option']}" if _LANG == "en" else f"工具 {p['option']}") for p in po])
    ax.set_ylabel(tr("倾向得分加权有效样本量 / 实际样本量 (ESS/N)", "Effective sample size ratio (ESS / N)"))
    ax.set_title(tr("C. 共同支撑与重叠诊断（ESS/N 越小说明加权越吃力）", "C. Positivity & overlap diagnostics (lower ESS/N = harder weighting)"), fontsize=10.5 if _LANG == "en" else 12)

    ax = axes[1, 1]
    gc = b["group_cate_by_vulnerability_quartile"]
    # Plot option 2 (medical relief) across 4 vulnerability quartiles.
    opt_idx = 2
    g_idx = np.arange(len(gc))
    tv = [g["true_distress_reduction_pp_by_option"][opt_idx] for g in gc]
    av = [g["aipw_distress_reduction_pp_by_option"][opt_idx] for g in gc]
    nv = [g["naive_distress_reduction_pp_by_option"][opt_idx] for g in gc]
    se = [g["aipw_se_pp_by_option"][opt_idx] for g in gc]
    ax.errorbar(g_idx - 0.18, av, yerr=np.array(se) * 1.96, fmt="o", color=PALETTE["ce"], capsize=3, lw=1.3, label="AIPW ±95%CI")
    ax.plot(g_idx - 0.18, av, color=PALETTE["ce"], alpha=0.4)
    ax.plot(g_idx, tv, "s--", color=PALETTE["oracle"], lw=1.6, label=tr("真实因果效应（全潜在结果）", "True causal effect (potential outcomes)"))
    ax.plot(g_idx + 0.12, nv, "^:", color=PALETTE["naive"], lw=1.4, label=tr("组内朴素对比", "Within-group naive contrast"))
    ax.axhline(0, color="#A0AEC0", lw=0.8)
    ax.set_xticks(g_idx, ["Q1 lowest", "Q2 mid-low", "Q3 mid-high", "Q4 highest"] if _LANG == "en" else ["最低脆弱四分位", "中低脆弱", "中高脆弱", "最高脆弱四分位"], fontsize=8.5)
    ax.set_ylabel(tr(f"工具 {opt_idx} 降低困境概率（pp）", f"Distress reduction from Option {opt_idx} (pp)"))
    ax.set_title(tr(f"D. 异质性效应：工具 {opt_idx} 的脆弱分位 CATE（信噪比对照）", f"D. Heterogeneity: Option {opt_idx} CATE by vulnerability quartile"), fontsize=10.5 if _LANG == "en" else 12)
    ax.legend(fontsize=8.5)
    fig.suptitle(tr("公共政策因果评估基准：为什么朴素观察对比会得出反向结论", "Causal policy benchmark: why naive comparisons give the wrong sign"), fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig08_causal_aipw_benchmark.png")


def fig09_dr_targeting_curves() -> Path:
    curves = load_json(TABLES_DIR / "stage_causal.json")["dr_learner_policy_value_curves"]
    items = list(curves.items())[:3]
    fig, axes = plt.subplots(1, len(items), figsize=(15, 4.8))
    cmap = {"DR_learner_CATE": ("#805AD5", "-", "DR-learner CATE"), "baseline_risk_heuristic": ("#2B6CB0", "-", tr("基线风险启发式", "Baseline risk heuristic")),
            "random_targeting": ("#A0AEC0", ":", tr("同预算随机分配", "Random at same budget")), "oracle_CATE": ("#1A202C", "--", tr("先知 CATE 上限", "Oracle CATE bound"))}
    for ax, (k, blk) in zip(axes, items):
        use_dist = "distress_reduction_vs_status_quo" in next(iter(blk["curves"].values()))[0]
        for name, pts in blk["curves"].items():
            col, ls, lbl = cmap.get(name, ("#2F855A", "-", name))
            xs = [p["treat_fraction"] * 100 for p in pts]
            ys = [(p["distress_reduction_vs_status_quo"] * 100 if use_dist else p["welfare_gain_cny_month"]) for p in pts]
            ax.plot(xs, ys, color=col, ls=ls, lw=2 if name != "random_targeting" else 1.5, marker="o" if name in ("DR_learner_CATE", "baseline_risk_heuristic") else None, ms=4, label=lbl)
        ax.axhline(0, color="#CBD5E0", lw=0.8)
        from .i18n import PUBLIC_OPT_EN
        opt_title = PUBLIC_OPT_EN.get(int(blk.get("option", 0)), str(blk.get("option_name", ""))) if _LANG == "en" else blk.get("option_name", "工具 " + str(blk.get("option", "")))
        metric_tag = (tr("困境率改善", "distress reduction") if use_dist else tr("月均福利增益", "welfare gain"))
        title = f"{opt_title}\n{metric_tag}" if _LANG == "en" else f"{opt_title} · {metric_tag}"
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(tr("政策预算覆盖率（% 目标人群）", "Budget coverage (% of target population)"))
        ax.set_ylabel(tr("困境率下降（pp）", "Distress reduction (pp)") if use_dist else tr("月均福利增益（CNY/月）", "Welfare gain (CNY/month)"))
        ax.legend(fontsize=8)
    fig.suptitle(tr("个体化处理效应（CATE）靶向策略价值曲线（留出半样本真实潜在结果评估）", "CATE targeting policy-value curves (evaluated on held-out ground-truth potential outcomes)"), fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig09_dr_targeting_curves.png")


def fig10_policy_portfolio_design() -> Path:
    d = load_json(TABLES_DIR / "stage_policy_design.json")
    curve = d["budget_allocation_curve"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    mstyles = [
        ("causal_eb_aipw_fair", tr("EB 收缩 AIPW + 公平 + UCB 预算", "EB-shrunk AIPW + fairness + UCB budget"), "#2F855A", "-o"),
        ("causal_unshrunk_aipw_fair", tr("未收缩 AIPW + 公平 + UCB 预算", "Unshrunk AIPW + fairness + UCB budget"), "#805AD5", "--s"),
        ("naive_observational_fair", tr("朴素观察 MILP（同预算纪律）", "Naive observational MILP (same budget)"), "#DD6B20", "-.^"),
        ("oracle_group_fair", tr("组级先知 Oracle（理想上限）", "Group-level oracle (upper bound)"), "#1A202C", ":d"),
        ("best_affordable_universal_estimated", tr("最优统一非靶向政策（可负担）", "Best affordable universal policy"), "#718096", "-"),
    ]
    for mk, lbl, col, ls in mstyles:
        xs = [r["budget_ratio_to_universal_comprehensive"] * 100 for r in curve]
        ys = [r["holdout_performance"][mk]["social_value_pv_per_hh_cny"] for r in curve]
        axes[0, 0].plot(xs, ys, ls, color=col, lw=2 if mk in ("causal_eb_aipw_fair", "best_affordable_universal_estimated") else 1.6, ms=5, label=lbl)
    axes[0, 0].set_title(tr("A. 留出样本真实社会价值 PV vs 预算比例", "A. Holdout social value PV vs budget ratio"))
    axes[0, 0].set_xlabel(tr("预算占全民综合包人均成本比例 (%)", "Budget (% of universal package cost p.c.)"))
    axes[0, 0].set_ylabel(tr("户均社会价值 PV（元，含福利与困境影子价值）", "Social value PV per household (CNY)"))
    axes[0, 0].legend(fontsize=8)

    for mk, lbl, col, _ in mstyles[:4]:
        xs = [r["budget_ratio_to_universal_comprehensive"] * 100 for r in curve if r["budget_ratio_to_universal_comprehensive"] > 0]
        ys = [100 * r["holdout_performance"][mk]["mean_fiscal_cost_pv_per_hh_cny"] / max(r["budget_pv_cny_per_household"], 1.0) for r in curve if r["budget_ratio_to_universal_comprehensive"] > 0]
        axes[0, 1].plot(xs, ys, "-o", color=col, lw=1.8, ms=5, label=(mk.replace("causal_", "").replace("_fair", "") if _LANG == "en" else lbl[:10]))
    axes[0, 1].axhline(100, color="#C53030", ls="--", lw=1.2, label=tr("预算硬上限 100%", "Hard budget cap (100%)"))
    axes[0, 1].set_title(tr("B. 留出样本实际财政成本占预算上限比例（纪律审计）", "B. Holdout realized spend as % of budget cap"), fontsize=10.5 if _LANG == "en" else 12)
    axes[0, 1].set_xlabel(tr("名义预算比例 (%)", "Nominal budget ratio (%)"))
    axes[0, 1].set_ylabel(tr("实际财政执行率 (%)", "Realized budget utilization (%)"))
    axes[0, 1].legend(fontsize=8)

    ref = d["reference_budget_40pct_key_summary_on_holdout"]
    mnames = ["naive_observational_fair", "causal_eb_aipw_fair", "causal_unshrunk_aipw_fair", "oracle_group_fair"]
    short_lbl = ["Naive MILP", "EB-AIPW", "Unshrunk AIPW", "Oracle"] if _LANG == "en" else ["朴素观察 MILP", "EB-AIPW 因果", "未收缩 AIPW", "组级 Oracle"]
    wvals = [ref[m]["holdout_welfare_gain_cny_month"] for m in mnames]
    dvals = [ref[m]["holdout_distress_reduction_pp"] for m in mnames]
    x = np.arange(len(mnames))
    ax = axes[1, 0]
    b = ax.bar(x, wvals, color="#2B6CB0", width=0.5)
    _bar_labels(ax, b, "{:.1f}", fontsize=9)
    ax.set_xticks(x, short_lbl, fontsize=8.5)
    ax.set_ylabel(tr("月均福利改善（元/月）", "Welfare gain (CNY/month)"))
    ax2 = ax.twinx()
    ax2.plot(x, dvals, "o--", color="#C53030", lw=2, markersize=8)
    for xi, dv in zip(x, dvals):
        ax2.annotate(f"{dv:+.3f}pp", (xi, dv), xytext=(0, 9), textcoords="offset points", color="#C53030", ha="center", fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))
    ax2.set_ylabel(tr("灾难困境率下降（pp，红点虚线）", "Distress reduction (pp, dashed red)"), color="#C53030")
    ax2.grid(False)
    ax.set_title(tr("C. 40% 参考预算点的福利增益与困境改善分解", "C. Welfare vs distress reduction at 40% budget"), fontsize=10.5 if _LANG == "en" else 12)

    ax = axes[1, 1]
    ss = d["shadow_price_sensitivity"]
    xs = [r["shadow_lump_pv_cny"] / 1e4 for r in ss]
    ys = [r["holdout_eval_at_own_shadow"]["social_value_evaluated_at_base_shadow_pv"] for r in ss]
    bars = ax.bar(range(len(xs)), ys, color="#2C7A7B", alpha=0.85, width=0.55)
    _bar_labels(ax, bars, "{:.0f}", fontsize=9)
    ax.set_xticks(range(len(xs)), [(f"{v:.0f}×10k" if _LANG == "en" else f"{v:.0f} 万元") for v in xs])
    ax.set_xlabel(tr("建模时采用的避免一次困境影子价值 λ", "Assumed shadow value λ per averted distress (10k CNY)") if _LANG == "en" else "建模时采用的避免一次困境影子价值 λ")
    ax.set_ylabel(tr("统一按基准影子价格重估的留出社会价值 PV", "Holdout social value PV revalued at base λ"))
    ax.set_title(tr("D. 社会价值观偏好敏感性（影子价格 λ 变化的影响）", "D. Sensitivity to social welfare weights (λ)"), fontsize=10.5 if _LANG == "en" else 12)
    fig.suptitle(tr("公共政策组合 MILP：Empirical-Bayes 收缩、因果去混杂、预算机会约束与靶向效率", "Public policy menu MILP: empirical-Bayes shrinkage, deconfounding, UCB budgets and targeting"), fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig10_policy_portfolio_design.png")


def fig11_sobol_global_sensitivity() -> Path:
    d = load_json(TABLES_DIR / "stage_sensitivity.json")
    outs = d["outputs"]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

    for ax, key, title in [(axes[0, 0], "hardship_cvar95", tr("A. 尾部困境损失 CVaR95：Top-10 S1 / ST", "A. Hardship CVaR95: Top-10 S1 / ST")),
                           (axes[0, 1], "distress", tr("B. 灾难困境概率：Top-10 S1 / ST", "B. Catastrophic distress prob.: Top-10 S1 / ST"))]:
        top = sorted(outs[key]["all_parameters"], key=lambda r: -r["S1"])[:10][::-1]
        y = np.arange(len(top))
        s1 = [r["S1"] for r in top]
        st = [r["ST"] for r in top]
        ax.barh(y + 0.18, st, height=0.34, color="#805AD5", alpha=0.8, label=tr("总效应指数 ST", "Total-effect ST"))
        ax.barh(y - 0.18, s1, height=0.34, color="#2B6CB0", alpha=0.9, label=tr("一阶主效应 S1", "First-order S1"))
        ax.set_yticks(y, [(param_label(r, _LANG)[:31] + ("…" if len(param_label(r, _LANG)) > 31 else "")) if _LANG == "en" else r["label_cn"][:13] for r in top], fontsize=8.5)
        ax.set_xlabel(tr("Sobol 方差贡献指数", "Sobol variance index"))
        ax.set_title(title)
        ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    keys = ["welfare", "hardship_mean", "hardship_cvar95", "distress"]
    klbl = ["Welfare", "Mean hardship", "Hardship CVaR95", "Distress prob."] if _LANG == "en" else ["月均福利", "平均急性困境损失", "困境损失 CVaR95", "灾难困境率"]
    p_sh = np.array([max(0.0, outs[k]["policy_main_effect_share_sumS1"]) for k in keys])
    s_sh = np.array([max(0.0, outs[k]["structural_main_effect_share_sumS1"]) for k in keys])
    resid = np.array([max(0.0, 1.0 - outs[k]["sum_first_order_S1_raw"]) for k in keys])
    denom = np.maximum(p_sh + s_sh + resid, 1e-9)
    p_n, s_n, r_n = 100.0 * p_sh / denom, 100.0 * s_sh / denom, 100.0 * resid / denom
    x = np.arange(len(keys))
    ax.bar(x, p_n, color="#2F855A", label=tr("家庭决策参数（一阶正份额归一）", "Decision params (normalized S1)"))
    ax.bar(x, s_n, bottom=p_n, color="#2B6CB0", label=tr("外部/结构风险参数（一阶正份额归一）", "Structural params (normalized S1)"))
    ax.bar(x, r_n, bottom=p_n + s_n, color="#DD6B20", alpha=0.85, label=tr("交互/非加性方差残余（1−ΣS1）", "Interaction residual (1−ΣS1)"))
    ax.set_xticks(x, klbl, fontsize=9)
    ax.set_ylabel(tr("归一化方差构成 (%)", "Normalized variance composition (%)"))
    ax.set_ylim(0, 118)
    ax.set_title((f"C. Decision vs structural drivers (max col |r|={d['sobol_design_max_abs_AB_correlation']:.3f})" if _LANG == "en" else f"C. 决策参数 vs 外部风险参数：谁能改变结局？（设计最大列间 |r|={d['sobol_design_max_abs_AB_correlation']:.3f}）"), fontsize=10 if _LANG == "en" else 11)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    allp = outs["distress"]["all_parameters"]
    for kind, col, mk in [("家庭决策参数", "#2F855A", "o"), ("外部/结构风险参数", "#2B6CB0", "s")]:
        pts = [r for r in allp if r["kind"] == kind]
        ax.scatter([r["morris_mu_star"] for r in pts], [r["morris_sigma"] for r in pts], c=col, marker=mk, s=55, alpha=0.8, label=kind_label(kind, _LANG))
    labeled_pts = []
    for r in sorted(allp, key=lambda r: -r["morris_mu_star"]):
        mx_p, my_p = r["morris_mu_star"], r["morris_sigma"]
        if any(abs(mx_p - qx) < 0.018 and abs(my_p - qy) < 0.018 for qx, qy in labeled_pts):
            continue
        short_l = (r["name"].split("_")[0][:9] if _LANG == "en" else r["label_cn"].split(" ")[0][:9])
        ax.annotate(short_l, (mx_p, my_p), xytext=(6, 5), textcoords="offset points", fontsize=8)
        labeled_pts.append((mx_p, my_p))
        if len(labeled_pts) >= 6:
            break
    ax.set_xlabel(tr("Morris μ*（标准化基本效应绝对均值）", "Morris μ* (mean absolute elementary effect)"))
    ax.set_ylabel(tr("Morris σ（基本效应标准差，衡量交互/非线性）", "Morris σ (interaction / nonlinearity)"))
    ax.set_title(f"D. Morris–Sobol rank agreement (Spearman ρ={outs['distress']['spearman_rank_corr_morris_mu_star_vs_sobol_ST']:.3f})" if _LANG == "en" else f"D. Morris 筛选与 Sobol 秩一致性（Spearman ρ={outs['distress']['spearman_rank_corr_morris_mu_star_vs_sobol_ST']:.3f}）")
    ax.legend(fontsize=8.5)
    fig.suptitle(tr("直接作用于完整耦合数字孪生的 24 维全局敏感性（无代理模型、共同随机数配对、多进程评估）", "Surrogate-free 24D global sensitivity on the full coupled twin (CRN-paired, multiprocess)"), fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig11_sobol_global_sensitivity.png")


def fig12_model_ensemble_regret() -> Path:
    from .sensitivity import summarize_ensemble_decision
    d = load_json(TABLES_DIR / "stage_sensitivity.json")
    ens = d["model_ensemble"]
    ds = ens.get("decision_summary") or summarize_ensemble_decision(ens["regret_summary"], ens["cells"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    lambdas = np.linspace(0, 30_000, 301)
    colors_p = {"naive_high_prepay_low_buffer": "#DD6B20", "planner_rule": "#2B6CB0", "resilient_balanced": "#2F855A", "heavy_self_insurance": "#805AD5"}
    labels_p = (ENS_POLICY_FULL_EN if _LANG == "en" else {
        "naive_high_prepay_low_buffer": "朴素高提前还贷/低缓冲",
        "planner_rule": "规划启发式",
        "resilient_balanced": "韧性均衡型（8月现金+低提前还贷）",
        "heavy_self_insurance": "厚自我保险型（12月现金）",
    })
    models = ens["models_tested"]
    for r in ens["regret_summary"]:
        pname = r["policy"]
        # Worst-regret over models for shadow price lambda: max_m (w_m + lambda * d_excess_m)
        # Recompute exact per-model distress excess from cells.
        w_by_m = list(r["welfare_regret_by_model_cny_month"])
        d_by_m = []
        for m in models:
            d_min = min(c["distress_prob"] for c in ens["cells"] if c["model"] == m)
            d_p = next(c["distress_prob"] for c in ens["cells"] if c["model"] == m and c["policy"] == pname)
            d_by_m.append(d_p - d_min)
        wr = [max(w + lam * de for w, de in zip(w_by_m, d_by_m)) for lam in lambdas]
        ax.plot(lambdas / 1e4, wr, lw=2.3, color=colors_p.get(pname, "#333"), label=labels_p.get(pname, pname))
    ax.axvline(ds["distress_shadow_price_cny_per_month"] / 1e4, color="#C53030", ls="--", lw=1.2, label=tr("报告基准影子价格 λ=0.2 万元", "Baseline shadow price λ = 2,000 CNY"))
    ax.set_xlabel(tr("灾难困境影子价格 λ（万元 / 单位困境概率 / 月）", "Distress shadow price λ (10,000 CNY per unit distress prob. / month)") if _LANG == "en" else "灾难困境影子价格 λ（万元 / 单位困境概率 / 月）")
    ax.set_ylabel(tr("跨医疗尾部模型的最坏风险调整后悔值（元/月）", "Worst risk-adjusted regret across models (CNY/mo)"))
    ax.set_title(tr("A. 风险偏好的“相图”：λ 越大，抗尾部保单组合越占优", "A. Risk-preference phase diagram over shadow price λ"), fontsize=10.5 if _LANG == "en" else 12)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    tbl = ds["policy_tradeoff_table"]
    x = np.arange(len(tbl))
    w_mean = [t["mean_welfare_regret"] for t in tbl]
    d_ex = [t["mean_distress_excess"] * 100 for t in tbl]
    ax.bar(x - 0.18, w_mean, 0.36, color="#2B6CB0", label=tr("跨模型平均福利损失（元/月）", "Mean welfare regret (CNY/month)"))
    ax2 = ax.twinx()
    ax2.plot(x, d_ex, "o--", color="#C53030", lw=2.2, markersize=8, label=tr("困境率超额（百分点，右轴）", "Mean excess distress (pp, right axis)"))
    ax.set_xticks(x, [ENS_POLICY_SHORT_EN.get(t["policy"], t["policy"]) for t in tbl] if _LANG == "en" else [labels_p.get(t["policy"], t["policy"])[:7] for t in tbl], fontsize=8 if _LANG == "en" else 8.5, rotation=12, ha="right")
    ax.set_title(tr("B. 期望福利与尾部困境的错位（为何不能只看均值效用）", "B. Mean welfare vs tail distress mismatch"), fontsize=10.5 if _LANG == "en" else 12)
    ax.set_ylim(0, max(w_mean) * 1.32 + 1e-6)
    ax2.set_ylim(0, max(d_ex) * 1.35 + 1e-6)
    ax2.set_ylabel(tr("困境概率超额（百分点）", "Excess distress probability (pp)"), color="#C53030")
    ax2.tick_params(axis="y", colors="#C53030")
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.suptitle(tr("结构模型误设集合检验（薄尾对数正态 vs GPD 拼接 vs 极重尾 ξ=0.40）", "Structural model-misspecification ensemble (thin lognormal vs spliced GPD vs heavy GPD ξ=0.40)"), fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "fig12_model_ensemble_regret.png")


def generate_all_figures(lang: str = "zh") -> list[Path]:
    """Generate all 12 publication figures in Chinese (`lang='zh'`) or English (`lang='en'`).

    Chinese figures are written to `results/figures/`; English figures to `results/figures/en/`.
    """
    global _LANG, _FIG_DIR
    if lang not in ("zh", "en"):
        raise ValueError(f"Unsupported figure language: {lang}")
    _LANG = lang
    _FIG_DIR = FIG_DIR if lang == "zh" else FIG_DIR / "en"
    _setup_style(lang)
    figs = [
        fig01_macro_regimes(), fig02_baseline_archetypes(), fig03_wealth_fan_charts(),
        fig04_ce_policies_and_convergence(), fig05_oos_strategy_frontier(), fig06_stochastic_programming_milp(),
        fig07_dro_robustness(), fig08_causal_aipw_benchmark(), fig09_dr_targeting_curves(),
        fig10_policy_portfolio_design(), fig11_sobol_global_sensitivity(), fig12_model_ensemble_regret(),
    ]
    return figs


def generate_both_language_figures() -> dict[str, list[Path]]:
    return {"zh": generate_all_figures("zh"), "en": generate_all_figures("en")}
