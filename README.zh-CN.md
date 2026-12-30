# Household Resilience Twin（家庭全生命周期抗风险数字孪生）

> 🌐 **语言 / Language**：**简体中文** | [English](README.md)

[![CI](https://github.com/Jason-Muxin-Han/household-resilience-twin/actions/workflows/ci.yml/badge.svg)](https://github.com/Jason-Muxin-Han/household-resilience-twin/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Pytest-66%20passed-brightgreen)
![Audit](https://img.shields.io/badge/Independent%20Audit-7%2F7%20PASS-brightgreen)

> **一句话概括**：把一个普通家庭一生中最害怕同时发生的事——**失业断薪、重病住院、理赔拖延、房价波动、浮动利率房贷重定价、老人照护与商业保险断保**——放进同一个按月推进、现金流严格守恒的随机数字孪生里，再把它与**宏观状态切换、极值重尾理论、排队论、交叉熵全局优化、滚动随机 MPC、两阶段随机 MILP、CVaR 与分布鲁棒优化（DRO）、交叉拟合因果推断和 24 维直接 Sobol 敏感性**耦合起来，同时回答两个现实问题：
> 1. **普通家庭**的钱应该放在现金缓冲、提前还贷、买保险、学技能还是卖房降杠杆上？为什么“听起来很稳健”的理财常识在某些家庭身上反而害人？
> 2. **有限的公共财政**应当把钱给失业金扩容、医疗自付减免、照护补贴还是房贷宽限？给哪些家庭？面对混杂偏差、申请摩擦与超支风险时，怎样用数据找到兼顾效率、预算纪律与公平的靶向组合？

---

## 📑 目录

- [为什么这个课题与现实生活息息相关](#为什么这个课题与现实生活息息相关)
- [交互式报告与可视化（零依赖离线打开）](#交互式报告与可视化零依赖离线打开)
- [核心真实实验结果摘要](#核心真实实验结果摘要)
- [系统架构与耦合机制](#系统架构与耦合机制)
- [仓库结构与模块索引](#仓库结构与模块索引)
- [快速开始与完整复现](#快速开始与完整复现)
- [数据真实性与可复现承诺](#数据真实性与可复现承诺)
- [自我检查核对与纠错实录](#自我检查核对与纠错实录)
- [文档导航、伦理边界与免责声明](#文档导航伦理边界与免责声明)
- [English Summary](#english-summary)

---

## 为什么这个课题与现实生活息息相关

大多数金融/精算模型把“工作”“生病”“保险赔付”“房贷”当成彼此独立的模块：工资生病停了就按比例停，保险出事就立刻赔钱，失业金和再就业永远不影响家庭卖房时机。但真实生活里的家庭破产从来不是单点故障，而是**风险叠加的连锁反应（cascade）**：

- 生一场大病 → 不仅有大额自付账单，照护者还要辞职或请护工（收入减少 + 照护支出增加）→ 商业医疗险核定理赔了，但理赔系统遇到洪峰**拖延数月才打款** → 家庭只能刷信用卡或借消费贷垫付 → 浮动利率房贷刚好进入重定价 → 现金缓冲耗尽后，是**咬牙继续提前还贷保持“无债一身轻”**，还是**保留现金/暂停还贷/主动卖房降杠杆**？不同选择会把家庭推向完全不同的结局。
- 而对政策制定者来说，把失业保障金发得更慷慨，短期消费平滑一定更好吗？如果家庭因此推迟处理本就难以维持的高杠杆房贷，几个月后跌入折价法拍怎么办？把救助预算“一刀切”给全民，还是根据收入、缓冲和脆弱度精准发放？在存在混杂数据（最需要救助的人本来就最容易出事）的情况下，朴素统计模型甚至会得出**“救助导致贫困”**的荒谬结论。

本项目用一个统一的、可审计的双层数字孪生系统把这些问题放在一起做压力测试。

---

## 交互式报告与可视化（零依赖离线打开，中英双语）

- **中文在线交互报告（GitHub Pages，已上线）**：**https://jason-muxin-han.github.io/household-resilience-twin/zh/**（对应文件 [`docs/zh/index.html`](docs/zh/index.html)）。
- **英文在线交互报告（GitHub Pages 默认首页，已上线）**：**https://jason-muxin-han.github.io/household-resilience-twin/**（对应文件 [`docs/index.html`](docs/index.html)）。
- 两版页面顶部导航栏均有醒目的语言切换按钮（`简体中文` / `English`），一键互相跳转；同时都是**自包含单文件 HTML**（内嵌全部 12 张对应语言的高清图与交互数据，无任何外部 CDN 请求），下载后直接双击即可离线打开。
- 报告包含 10 个可切换实验标签页（支持表格列头排序、关键词筛选、一键导出 CSV）、深浅主题切换，以及一个**交互式家庭策略实验室**（拖动现金缓冲、提前还贷倾向与主动售房阈值滑块、切换医疗险档位，浏览器本地实时插值给出 5 年困境率、福利、法拍率与尾部 CVaR95 的变化）。
- 12 张出版级高清 PNG 图：中文版位于 [`results/figures/`](results/figures/)，英文版位于 [`results/figures/en/`](results/figures/en/)。

---

## 核心真实实验结果摘要

以下所有数字均直接来自仓库中持久化的实验结果文件（`results/tables/stage_*.json`），代码默认离线复现，没有任何手工挑选或事后润色。

### 1. 私人策略优化：静态 CE 全局优化与滚动 MPC 各有胜负，但都能大幅跑赢单一经验法则

在从未参与训练的 3 个独立随机种子情景库上（每画像 **1,152 条样本外路径**），对 14 维私人策略进行 5 年期评估（目标含真实最差 5% CVaR95 尾部惩罚）：

| 画像 | 策略 | 月均福利当量（元/月） | 5 年灾难困境率 | 相对规划启发式的配对差异 [95% Bootstrap CI] |
|---|---|---|---|---|
| **高杠杆新市民**（画像 3） | **CE 全局优化（同合同起点）** | 14,091 | **0.87%** | 福利 Δ = −45 [−176, +81]（无显著差异），**困境 Δ = −4.08pp [−5.21, −2.87]** |
| | **滚动随机 MPC** | 14,323 | **3.39%** | **福利 Δ = +187 [+131, +242]**，**困境 Δ = −1.56pp [−2.35, −0.69]** |
| | 规划启发式 | 14,136 | 4.95% | 基准 |
| | 朴素高提前还贷规则 | 14,316 | **17.36%** | 困境率约为 CE 策略的 **20 倍** |
| **灵活就业单亲带娃**（画像 2） | **CE 全局优化（同合同起点）** | **7,781** | **18.49%** | **福利 Δ = +472 [+400, +551]，困境 Δ = −5.56pp [−7.03, −4.17]（严格帕累托改进）** |
| | 滚动随机 MPC | 7,434 | 21.96% | **福利 Δ = +125 [+95, +157]，困境 Δ = −2.08pp [−3.04, −1.22]** |
| | 规划启发式 | 7,309 | 24.05% | 基准 |
| | 朴素规则 | 7,461 | 19.79% | CE 在福利上高于朴素约 +320 元/月，困境点估计也更低 |
| **城市青年首套房**（画像 0） | **CE 全局优化** | **26,306** | **0.00%** | **福利 Δ = +457 [+409, +507]**，困境同为 0 |

![样本外福利—灾难风险前沿](results/figures/fig05_oos_strategy_frontier.png)

### 2. 为什么“一刀切”理财常识会害人：七类家庭基线对照

在 10 年期（1,400 条/画像 CRN 配对路径）下对比“规划启发式”（预留现金缓冲、保障优先、限制信贷透支、降低提前还贷）与“朴素规则”（积极提前还贷、低缓冲、少买保险）：

- **高杠杆新市民家庭**受益巨大：10 年灾难困境率从 **28.1% 降到 9.2%**（降幅 +18.93pp，95%CI [+16.86, +21.39]），非自愿法拍率从 **25.6% 降到 5.9%**。
- **同一套规划法则用在灵活就业单亲户身上却帮了倒忙**：规划启发式困境率 **30.7%**，反而高于朴素规则的 **27.4%**（差异 −3.36pp，95%CI [−4.61, −1.96] 显著为负）——原因是该规则在购买组合保险保费的同时把可用信用额度自我限制在低位，刚性保费支出在冲击期挤压了基本生活流动性。而交叉熵优化器为这个画像找到的另一套参数组合（较低提前还贷、更灵活的缓冲与信贷匹配）则同时击败了两者。
- **临近退休家庭被过度保险**：两类规则下灾难困境率本已接近 0%，规划启发式却把保费推高到家庭税后收入的 **16.8%**（朴素仅 3.4%），边际保障收益饱和但保费拖累显著。

![七类家庭基线画像](results/figures/fig02_baseline_archetypes.png)

### 3. 24 维直接 Sobol 全局敏感性：决定灾难风险的往往不是保险档位本身

不使用任何代理模型，直接对完整非线性数字孪生做 24 维方差分解（14 个决策参数 + 10 个外部结构风险参数，Saltelli 2010 S1 + Jansen ST，8 进程 fork 并行）：

| 结局指标 | ΣS1（一阶方差份额） | ΣST | 半样本（N/2）ST 秩相关 | 第一大驱动参数（S1 / ST） |
|---|---|---|---|---|
| **灾难困境率** | 0.800 | 1.265 | 0.965 | **主动售房压力阈值**（S1=0.704，ST=0.882） |
| **困境损失 CVaR95** | 0.874 | 1.489 | 0.958 | **主动售房压力阈值**（S1=0.711，ST=0.925） |
| **月均福利当量** | 0.972 | 1.140 | 0.988 | **住房价格年化超额收益偏移**（S1=0.818，ST=0.866） |

**深刻启示**：灾难困境率约 **20% 的方差来自参数交互项**（`1 − ΣS1 ≈ 0.20`，且头部参数的 `ST − S1` 远超其他参数），单变量“控制其他变量只看一个”的分析会严重误判——**住房退出时点阈值与现金/信贷约束之间的非线性联动，比单纯多买一点重疾险对尾部命运的影响更大**；而 5 年期平均福利更受住房价格周期影响。Morris 筛选与 Sobol ST 的 Spearman 秩相关达 0.79–0.97，交叉验证一致。

### 4. 两阶段随机 MILP：信息到底值多少钱？

精确两阶段 MILP（HiGHS 全局求解，`mip_gap ≈ 0`）在期望目标上严格验证 `WS ≤ RP ≤ EEV` 与 `VSS + EVPI = EEV − WS`（恒等式残差 **`0.0`**）：

- **画像 3（高杠杆新市民，S=32）**：`VSS = 650.7` 元、`EVPI = 6,456.1` 元。分量部分信息价值显示：提前知道**医疗严重程度**（4,589 元）和**收入冲击分布**（3,616 元）的价值远高于提前知道**利率路径**（1,430 元）——对脆弱家庭而言，研究 LPR 走势不如对冲大病与失业尾部风险。
- **画像 2（灵活就业单亲，S=28）**：出现教科书式的 **`VSS = 0` 而 `EVPI = 610.9 > 0`** 边界案例（均值确定模型给出的第一阶段方案恰好已是随机规划最优解，但提前预知未来情景仍有价值）。

### 5. 分布鲁棒优化（DRO）vs CVaR：风险厌恶 ≠ 模糊厌恶

当外部世界发生结构性分布偏移（长期失业与信贷紧缩、疾病与费用重尾冲击、理赔队列拥塞、复合冲击 4 个独立压力世界）时：

| 选择准则 | 选中候选 | 名义期望损失（元/月） | 平均压力后悔值 | 最坏压力后悔值 |
|---|---|---|---|---|
| 名义均值 / 名义 CVaR95 / 外生几何 Wasserstein | #7 | **94.8**（名义最优） | 819.1 | **2,573.3** |
| **KL-DRO（歧义半径 ρ=0.5）** | #6 | 348.6（名义较高） | **423.8（−48%）** | **639.1（−75%）** |

KL-DRO 在最坏压力世界中的后悔值不到名义最优的一半；KL 半径从 `0 → 0.15 → 0.40 → 0.80` 扫描时，最优策略发生清晰相变（`#7 → #7 → #6 → #20`）。

### 6. 公共政策因果推断与预算靶向：朴素统计为何给出反向结论？

把 6 种公共政策工具放进数字孪生，为 8,000 户家庭生成全部反事实潜在结果（获得真实因果效应），再让估计器只看存在严重选择偏差（脆弱家庭更易被救助）的观察性分配，重复 24 次独立随机分配检验：

- **朴素未调整对比**在医疗自付减免（工具 2）上的偏差高达 **−4.04pp**（真实效应是降低困境 +0.29pp，朴素却误判为增加困境！），置信区间覆盖率仅 **0.04**；在综合支持包（工具 5）上偏差 **−6.29pp**，覆盖率 **0.00**。
- **交叉拟合 AIPW** 将各工具偏差压缩至 `±0.25pp` 以内，95% 置信区间覆盖率全部达到 **0.92–1.00**。

在**多选一政策组合 MILP**（12 个靶向层 × 6 个工具，含申请领取摩擦 `U`、非伤害保护、Empirical-Bayes 收缩、字典序脆弱组公平约束，以及所有可部署方法统一的**上置信成本 UCB 预算约束**）下，对 40% 完全独立留出家庭用真实潜在结果评估：

- 在 40% 参考预算点，**EB-AIPW 因果靶向 MILP** 产生户均社会价值 PV **3,501 元**（月均福利 +58.2 元、脆弱组覆盖率 **100%**、实际预算执行率 **91.4%**），而**朴素观察 MILP** 因误判工具收益而“不敢花钱”，预算执行率仅 **36.7%**、脆弱组覆盖率仅 **48.8%**，社会价值 PV 仅 **2,854 元**；在该紧预算与 UCB 成本纪律下，最优统一非靶向（全民一刀切）政策因平均收益为负选择了基线 0（社会价值 0），而靶向组合通过选择性投放创造了正净收益。
- 在整条正预算曲线上，EB-AIPW 相对朴素平均社会价值高出约 **+595 PV/户**；全部可部署估计方法的留出预算上限达标率均为 **100%**（修复了早期未做 UCB 时成本侧优化者诅咒导致的 107% 超支）。
- **诚实的局限同样写入报告**：未收缩 AIPW 在单一 40% 点上的社会价值点估计与 EB 非常接近（3,504 vs 3,501，但支出略高、脆弱覆盖略低、困境改善略弱）；公平覆盖率约束在本模型参数下**实际公平价格（Price of Fairness）为 0**（因为无公平约束最优解本身就已覆盖 100% 脆弱人群），不能外推为现实中公平与效率永不冲突。

---

## 系统架构与耦合机制

```mermaid
flowchart TB
    subgraph D["真实公开数据源（快照+SHA256 落盘）"]
        WB["World Bank API<br/>CPI/增长/失业/预期寿命/45q15/OOP占比/PM2.5"]
        FRED["FRED 月度序列<br/>CPI同比/短期利率/USDCNY汇率"]
    end

    subgraph C["参数校准层 calibration.py"]
        HMM["月度 4 状态 Gaussian HMM<br/>Baum-Welch + Dirichlet正则 + 匈牙利标签规范"]
        BR["岭约束桥接回归<br/>状态份额 -> 年度增长/失业"]
        EVT["Lognormal-GPD 拼接极值尾部<br/>ξ≈0.34 + Bootstrap CI"]
        MT["Gompertz-Makeham 生命表<br/>LE0 误差 < 0.001 岁"]
        PCAL["公共医保共付二分校准<br/>精确匹配 OOP = 32.17%"]
    end

    D --> C
    WB --> EVT
    WB --> MT
    FRED --> HMM --> BR
    WB --> BR
    WB --> PCAL

    subgraph S["CRN 情景库 scenarios.py"]
        MC["Markov 宏观状态路径"]
        COP["高斯 Copula + Student-t 肥尾冲击<br/>失业/健康/资产相关联动"]
        LQ["Lindley 理赔工作量积压队列<br/>常态遍历稳定 + 洪峰脉冲超载"]
    end

    C --> S

    subgraph T["家庭全生命周期耦合引擎 twin.py（按月向量化）"]
        DEM["人口/健康转移<br/>慢病-失能-死亡 + 脆弱度"]
        LAB["就业/失业持续期/技能工资<br/>社保缴费/累计个税/养老金"]
        INS["商保核保/等待期/免赔额封顶<br/>失效重购与理赔核定-到账分离"]
        FIN["现金预算瀑布 alloc_priority<br/>欠费分期/消费信贷/浮动房贷重定价"]
        HOUSE["主动售房实物期权 vs 非自愿法拍<br/>房租/驱逐/搬家成本"]
        AUD["双轨恒等式审计<br/>现金轨 + 应计净资产轨 vs 资产负债表"]
        DEM --> LAB --> INS --> FIN --> HOUSE --> AUD
    end

    S --> T
    C --> T

    subgraph M["决策、因果与不确定性工具箱（全部直接调用同一 twin.py）"]
        CE["交叉熵 CE 14维全局策略优化"]
        MPC["分层 k-means 滚动随机 MPC"]
        MILP["精确两阶段随机 MILP<br/>CVaR / 机会约束 / VSS / EVPI / Partial EVPI"]
        DRO["Wasserstein 对偶 LP 与 KL 指数倾斜 DRO"]
        CAU["交叉拟合 AIPW / DR-learner CATE<br/>EB 收缩 + UCB预算-公平政策组合 MILP"]
        SOB["Morris + 24维直接 Sobol S1/ST<br/>结构模型集合后悔相图"]
    end

    T --> M
    M --> OUT["results/tables/*.json + 12张PNG + 自包含交互报告 docs/index.html"]
    AUD --> VER["独立审计 audit.py + 66项pytest定理与不变量测试"]
    T --> VER
```

---

## 仓库结构与模块索引

```text
household-resilience-twin/
├── README.md                         # 英文主 README
├── README.zh-CN.md                   # 中文 README（本文件）
├── LICENSE                           # MIT License
├── Makefile                          # make test / audit / smoke / reproduce / figures / report
├── pyproject.toml                    # 打包与 pytest 配置（含 src 路径、告警过滤）
├── requirements.txt                  # 依赖列表
├── .github/workflows/ci.yml          # GitHub Actions：双 Python 版本 pytest+audit & 清洁室 quick 全流程
├── src/resilience_twin/
│   ├── config.py                     # 全部制度、保险、税社保、家庭画像参数（显式可调）
│   ├── data.py                       # World Bank / FRED 下载、并发抓取、离线快照与溯源
│   ├── calibration.py                # Gaussian HMM (Baum-Welch)、桥接、GPD 极值、生命表、OOP 二分校准
│   ├── distributions.py              # Lognormal-GPD 拼接分布（ppf/cdf/expected shortfall）
│   ├── queueing.py                   # Lindley 积压、虚拟等待时间、M/M/1 P-K、Erlang-C
│   ├── scenarios.py                  # CRN 情景库（Markov、Copula、Student-t、理赔队列、压力扭曲）
│   ├── policies.py                   # 14维策略编码/解码、启发式规则、6种公共政策环境
│   ├── twin.py                       # 核心月度耦合仿真、双轨审计、CRN 联合评估与多进程 fork 接口
│   ├── metrics.py                    # 精确 CVaR（RU 公式）、Wilson 区间、Gini、配对 Bootstrap
│   ├── optimize.py                   # 交叉熵全局策略优化（CE）
│   ├── mpc.py                        # k-means 分层滚动随机模型预测控制（MPC）
│   ├── stochastic_programming.py     # 两阶段随机 MILP（期望/CVaR/机会约束、VSS/EVPI、部分 EVPI、OOS 映射）
│   ├── dro.py                        # Wasserstein DRO（对偶+可选原始强对偶核验）与 KL DRO（指数倾斜二分）
│   ├── causal.py                     # 潜在结果反事实模拟、交叉拟合 AIPW、IPW、重叠 ESS、DR-learner
│   ├── policy_design.py              # 12层靶向、EB 收缩、UCB 预算、字典序公平 MILP 与留出真实评估
│   ├── sensitivity.py                # Morris、Saltelli-2010/Jansen Sobol、模型集合与风险调整后悔
│   ├── pipeline.py                   # 模块化可断点续跑流水线（各阶段独立落盘）
│   ├── audit.py                      # 独立交叉验证审计（外部重算资产负债表等 7 大类）
│   ├── figures.py                    # 12 张出版级图表生成器（支持 lang='zh' / 'en' 双语，严格读取持久化 JSON）
│   ├── i18n.py                       # 共享中英标签映射字典（画像/宏观态/参数/政策工具）
│   ├── report.py / report_en.py      # 自包含离线交互式 HTML 报告生成器（中文 + 英文标签页内容）
│   ├── cli.py / __main__.py           # 命令行入口（python -m resilience_twin ...）
├── tests/                            # 6 个测试文件，66 项单元/定理/不变量/双语测试
├── scripts/
│   ├── run_all.py                    # 便捷脚本入口
│   └── verify_all.py                 # 一键编译检查 + pytest + 独立审计
├── data/
│   ├── raw/                          # 原始 World Bank / FRED JSON 快照与 provenance manifest（入库）
│   └── processed/                    # 整理后的 CSV 指标表（含中国宏观序列）
├── docs/
│   ├── index.html                    # 英文自包含交互报告（GitHub Pages 默认首页）
│   ├── zh/index.html                 # 中文自包含交互报告（GitHub Pages /zh/ 子路径）
│   ├── MATHEMATICAL_MODEL.md         # 完整数学建模技术说明书（与代码逐行对应）
│   ├── VALIDATION_AND_VERIFICATION.md# 独立审计实测数据与 14 个真实纠错案例全过程
│   └── ETHICS_AND_LIMITATIONS.md     # 伦理声明、参数边界与模型局限
└── results/
    ├── macro_calibration.json        # 宏观 HMM/EVT/桥接校准结果
    ├── mortality_calibration.json    # 生命表拟合参数与诊断
    ├── public_health_calibration.json# 公共医保自付比例校准结果
    ├── tables/                       # 全部阶段 JSON 结果、基线 CSV、独立审计 JSON（入库）
    └── figures/                      # 12 张中文高清实验图（入库）；figures/en/ 为英文版
```

---

## 快速开始与完整复现

### 1. 环境安装（Python ≥ 3.11，已在 3.13 上开发测试）

推荐使用项目内隔离虚拟环境，不污染系统 Python：

```bash
git clone https://github.com/Jason-Muxin-Han/household-resilience-twin.git
cd household-resilience-twin

python3 -m venv .venv
source .venv/bin/activate

# 标准 PyPI 安装；国内用户可加镜像参数加速：-i https://pypi.tuna.tsinghua.edu.cn/simple
pip install --upgrade pip
pip install -e ".[dev]"
```

依赖均为成熟开源科学计算包：`numpy`、`scipy`（含 HiGHS MILP 求解器）、`pandas`、`matplotlib`、`scikit-learn`，开发依赖 `pytest`。

### 2. 一键测试与核对（秒级完成）

```bash
# 运行 66 项单元、统计定理、物理不变量与双语输出测试（约 12 秒）
pytest -q

# 运行独立交叉审计（外部资产负债表重算、CRN/制度不变性、强对偶、Ishigami 求积基准）
python -m resilience_twin audit

# 或一键运行编译检查 + pytest + 独立审计
python scripts/verify_all.py
```

### 3. 使用命令行分阶段运行或全流程复现

所有命令默认**离线运行**（使用仓库自带的 `data/raw/` 真实数据快照），无需翻墙或访问外部 API：

| 命令 | 功能 | 典型耗时（参考） |
|---|---|---|
| `python -m resilience_twin calibrate` | 重新校准月度 HMM 状态、桥接、GPD 尾部与医保自付比例（加 `--download` 刷新 API 最新数据） | <10 秒（离线） |
| `python -m resilience_twin baseline` | 7 类家庭 10 年基线对比、预防消融臂、净资产扇形图数据 | ~30 秒 |
| `python -m resilience_twin optimize-ce --arch 3 2 0` | 对画像 3/2/0 做 14 维交叉熵策略优化 | ~26–60 秒 |
| `python -m resilience_twin optimize-oos --arch 3` | 单画像独立 OOS 对比：MPC vs CE（两种起点协议）vs 启发式，含配对 Bootstrap CI | ~15–20 秒/画像 |
| `python -m resilience_twin stochastic --arch 3` | 两阶段随机 MILP（VSS/EVPI、CVaR、机会约束、部分 EVPI 及非线性 OOS 检验） | ~15–25 秒 |
| `python -m resilience_twin dro` | Wasserstein / KL DRO 压力世界后悔分析 | ~15–35 秒 |
| `python -m resilience_twin causal --r-assignments 24` | 因果估计基准（24 次随机分配）+ DR-learner 靶向曲线（复用潜在结果缓存） | ~1 秒（有缓存）/ ~50 秒（无缓存） |
| `python -m resilience_twin policy-design` | EB 收缩 + UCB 预算 + 公平 MILP 政策组合设计及留出真实评估 | ~2 秒 |
| `python -m resilience_twin sensitivity --step all` | 24 维 Morris + Sobol + 模型集合（默认 8 进程 fork 并行） | 视核数 ~60–200 秒 |
| `python -m resilience_twin explorer-grid` | 预计算交互式策略实验室所需的 4 维响应网格 | ~20 秒 |
| `python -m resilience_twin figures [--lang both\|zh\|en]` | 从持久化 JSON 渲染 12 张图（默认中英双语两套） | ~5–10 秒 |
| `python -m resilience_twin report [--lang both\|en\|zh]` | 生成双语交互报告 `docs/index.html`（英）与 `docs/zh/index.html`（中） | <1 秒 |

**Sobol 断点续跑分片模式**（适合受限环境）：
```bash
python -m resilience_twin sensitivity --step morris
python -m resilience_twin sensitivity --step main --part 0   # 依次运行 --part 0,1,2,3
python -m resilience_twin sensitivity --step half --part 0   # 依次运行 --part 0,1
python -m resilience_twin sensitivity --step assemble
```

**完整一键复现与 Make 命令**：
```bash
make smoke       # 精简规模清洁跑通全流程（约 3–4 分钟，适合 CI/新机器快速验收）
make reproduce   # 全尺寸正式实验复现（全部默认规模）
make report      # 重新生成 HTML 报告

# 或直接使用脚本
python scripts/run_all.py --mode full
```

> 提示：并行全局敏感性与部分仿真在多核机器上表现更佳；代码在 CLI 中默认将 BLAS/OpenMP 设为单线程（`OMP_NUM_THREADS=1`），避免大量小矩阵运算时的线程同步抖动，同时用进程级 fork 并行跑参数批次以获得近线性加速。若 CPU 核数较少，可在 `sensitivity.py` 调用时调整 `n_jobs`。

---

## 数据真实性与可复现承诺

- **真实数据内置**：`data/raw/worldbank_snapshot.json`（包含 World Bank 多国多指标 1990–2025 原始 JSON 响应，共 98 个国家×指标组合，下载过程零失败）与 `data/raw/fred_monthly_snapshot.json`（FRED 中国月度 CPI、短期利率、汇率）均已随仓库分发，并附抓取时间戳与接口 URL 溯源清单（`provenance_manifest.json`、`fred_provenance_manifest.json`）及 SHA-256 哈希。独立审计会重新计算文件哈希与校准记录核对。
- **因果与政策跨阶段数据一致性**：`stage_causal.json` 与 `stage_policy_design.json` 均带有同一潜在结果数据集的 `potential_outcomes_dataset_sha256` 指纹，测试强制断言两者相等。
- **结果零手抄**：图表（`figures.py`）和交互报告（`report.py`）只从持久化 JSON 读取数字，不硬编码实验输出值。
- **负面结果不删改**：报告中完整保留了“规划启发式伤害单亲户”“DR-learner 跑输基线启发式”“朴素规则在某些画像平均福利不低但尾部极惨”“公平价格在本参数下为 0”等不符合直觉或不符合预期叙事的实验结果。

---

## 自我检查核对与纠错实录

本项目的质量不依赖“相信作者代码写得对”，而是建立在**主动攻击自己代码**的验证机制上。开发过程中由自检测试与独立审计共捕获并修复了 **14 个真实缺陷**，其中最典型的几个：

1. **CVaR 尾部方向写反（严重数学 bug）**：误取了最大的前 α 比例（前 95%）数据均值而非最差 `(1−α)` 尾部，导致单调性公理被破坏并削弱了优化器尾部惩罚。由独立 CVaR 单调性审计捕获，修复后 CE 对画像 3 的困境压制从 3.12% 进一步降到 0.87%。
2. **MPC 被错误除以 120 月分母**：MPC 运行 60 个月却用了默认 120 月年金折现因子，导致福利看起来被拦腰砍半。对比 PV 分子与月均值分母比值当场定位。
3. **初始抽样批大小依赖污染 CRN**：共用单一随机流按 `(n,)`、`(n,9)` 顺序抽样使第 i 户初值取决于批次大小，让不同候选策略面对不同初始家庭。通过分块不变性测试与 `sys.settrace` 逐行值追踪定位，改为子种子流 + 初始池复制，相关不变量差异全部降到严格 `0.0`。
4. **Sobol 三层采样与估计陷阱**：两条独立 Sobol 序列逐行配对相关达 −0.75；GF(2) 方向数高维低样本列相关在任意加扰下固定；互补差方 S1 的 24 维公共波动项——全部通过理论推导与 500 次受控 Monte Carlo 定位，最终用局部扰动 Saltelli-2010 + Jansen ST + 种子正交筛选达到解析基准误差 < 0.01。
5. **无债百万资产家庭的“鬼法拍”**：浮点尾差 `1e-13` 元与分母 `max(应付,1)` 钳制制造 100% 逾期伪影——逐户追踪结清前资产负债表揪出。

完整清单与逐项修复前/后数据对比请阅读 **[`docs/VALIDATION_AND_VERIFICATION.md`](docs/VALIDATION_AND_VERIFICATION.md)**。

---

## 文档导航、伦理边界与免责声明

- 📐 **[数学建模技术说明书](docs/MATHEMATICAL_MODEL.md)**：11 章完整推导与公式，覆盖 HMM/EVT/生命表校准、Lindley 队列、家庭月度状态转移与预算瀑布、双轨账本恒等式、福利与 CVaR、CE/MPC、两阶段随机 MILP 与 VSS/EVPI 定理、Wasserstein/KL 强对偶与指数倾斜恒等式、AIPW/EB 收缩/字典序公平 MILP、Saltelli/Jansen Sobol 公式及并行 CRN 工程。
- ✅ **[验证与纠错报告](docs/VALIDATION_AND_VERIFICATION.md)**：三层验证体系、全部实测残差与不变量指标、14 个真实缺陷复盘。
- ⚖️ **[伦理声明、局限与负责任使用](docs/ETHICS_AND_LIMITATIONS.md)**：**必读**。明确区分了“真实公开数据校准的参数”与“按公开量级设定但未做微观调查识别的行为参数”；说明公共政策模拟的内部有效性不等于现实外部因果有效性；披露目标函数偏好权重、离散结局方差分解与 DRO 歧义集几何的局限性。
- **免责声明**：本仓库仅用于数学建模方法研究与教育目的，不构成针对任何个人或机构的金融、保险、税务、医疗或公共政策专业建议。

---

## English Summary

> 📖 Full English documentation has moved to the root [`README.md`](README.md). The English abstract below is kept for convenience.


**Household Resilience Twin** is a coupled, auditable, monthly microsimulation and stochastic decision platform for studying household financial fragility over the life cycle and public safety-net policy design.

- **Unified nonlinear dynamics**: Seven diverse household archetypes (mortgage-burdened young families, sandwich-generation caregivers, gig single parents without formal social insurance, near-retirees with care burdens, high-income dual earners, formal-worker renters, etc.) evolve under a calibrated 4-state monthly macro HMM, correlated employment/health shocks with Student-t fat tails, a spliced Lognormal–GPD medical severity law, Gompertz–Makeham mortality matched to World Bank life tables to <0.001 years error, Lindley claim-settlement backlog queues (ergodic baseline with epidemic-like overload bursts), commercial insurance underwriting/waiting-periods/deductibles/caps/lapses with delayed cash settlement, floating-rate mortgage repricing and prepayment, credit constraints and priority-based budget allocation. Every simulated month satisfies dual-track cash and accrual net-worth identities to machine precision (max external balance-sheet vs accrual difference ≈ `1.7e-8` CNY over 43,200 household-months).
- **Decision & inference toolkit** (all calling the *same* nonlinear twin):
  - Cross-entropy global optimization over a 14D policy vector and stratified rolling-horizon stochastic MPC with k-means vulnerability clustering and terminal bequest valuation;
  - Exact two-stage stochastic MILP via HiGHS (expected cost, Rockafellar–Uryasev CVaR, chance constraints, rigorous `WS ≤ RP ≤ EEV` bounds, VSS/EVPI with identity residual `0.0`, and component partial EVPI);
  - Distributionally robust optimization over Wasserstein transport (dual LP verified against primal LP to `<1e-5`) and KL-divergence (exact exponential tilting via bisection);
  - Causal policy benchmarking on digital-twin potential outcomes with confounded assignment: cross-fitted generalized AIPW (bias ±0.25pp, 95% CI coverage 0.92–1.00 vs naive biases up to −6.3pp and coverage 0.00), overlap ESS diagnostics, DR-learner CATE policy-value curves, Empirical-Bayes group shrinkage, and a lexicographic fairness + UCB chance-budget multiple-choice MILP evaluated strictly on a 40% holdout using ground-truth potential outcomes;
  - Surrogate-free 24D Morris + Sobol global sensitivity (Saltelli-2010 local-perturbation S1 and Jansen ST on screened single-sequence 2k-dimensional Sobol designs, multi-process fork evaluation with verified prefix/chunk/permutation CRN invariance), plus a structural medical-tail model ensemble regret analysis.
- **Verification & honesty**: 66 pytest tests covering mathematical theorems, physical invariants and bilingual outputs, an independent audit module recomputing balance sheets externally from stock fields, a clean-room end-to-end smoke CI job on GitHub Actions, and an openly documented chronicle of 14 real bugs caught and fixed by self-verification.

```bash
pip install -e ".[dev]"
pytest -q
python -m resilience_twin audit
python -m resilience_twin all --mode quick   # offline clean-room reproduction in minutes
```

**License**: MIT. For research and methodological demonstration only — not financial, insurance, or policy advice.
