# 数学建模技术说明书（Mathematical Model Specification）

> **English readers**: A complete English exposition of all equations, estimators and model limitations is available in the [online interactive report](https://jason-muxin-han.github.io/household-resilience-twin/) (Tab 10: *Equations, Scope & Ethics*), and a full English project overview is in the root [README.md](../README.md). The detailed 11-chapter derivation below is written in Chinese.

> 项目：**Household Resilience Twin（家庭全生命周期抗风险数字孪生）**  
> 版本：v1.0.0 · 与 `src/resilience_twin/` 代码逐行对应  
> 本说明书中的每个符号、参数名、公式形式均可在对应源码文件中找到直接实现；实验数字一律由流水线实时写入 `results/tables/*.json` 与 `docs/index.html`，不在文档中手工编造。

---

## 目录

1. [问题形式化：双层决策与统一数字孪生](#1-问题形式化双层决策与统一数字孪生)
2. [真实世界数据校准：HMM、EVT、生命表与医保自付比例](#2-真实世界数据校准hmm evt-生命表与医保自付比例)
3. [随机情景库：Markov 状态、相关结构、肥尾与理赔 Lindley 队列](#3-随机情景库markov-状态相关结构肥尾与理赔-lindley-队列)
4. [家庭微观状态转移与资产负债动力学](#4-家庭微观状态转移与资产负债动力学)
5. [福利指数、QALY 显性定价、CVaR 与灾难困境定义](#5-福利指数qaly-显性定价cvar-与灾难困境定义)
6. [私人策略优化：交叉熵全局优化与分层滚动随机 MPC](#6-私人策略优化交叉熵全局优化与分层滚动随机-mpc)
7. [精确两阶段随机 MILP：CVaR、机会约束、VSS/EVPI 与分量信息价值](#7-精确两阶段随机-milpcvar机会约束vssevpi-与分量信息价值)
8. [分布鲁棒优化（DRO）：Wasserstein 运输对偶与 KL 指数倾斜](#8-分布鲁棒优化drowasserstein-运输对偶与-kl-指数倾斜)
9. [公共政策因果推断、Empirical-Bayes 收缩与预算-公平组合 MILP](#9-公共政策因果推断empirical-bayes-收缩与预算-公平组合-milp)
10. [全局敏感性分析（Morris + 直接 Sobol）与结构模型集合](#10-全局敏感性分析morris--直接-sobol与结构模型集合)
11. [计算复杂度、随机数工程与可复现性保证](#11-计算复杂度随机数工程与可复现性保证)

---

## 1. 问题形式化：双层决策与统一数字孪生

### 1.1 微观家庭决策问题

设模拟时间为离散月份 $t = 0, 1, \dots, T-1$（基线 $T=120$ 即 10 年，策略优化与政策评估主分析期 $T=60$ 即 5 年）。家庭 $i$ 在月末状态为 $s_{i,t}$，观测月度宏观隐状态 $z_{i,t}^{\text{macro}} \in \{1,\dots,K\}$（$K=4$），并受到公共政策环境向量 $\mathbf{e}_{i,t}^{\text{pub}}$ 调节。

家庭选择 **14 维参数化策略向量** $\theta \in \Theta \subset \mathbb{R}^{14}$（定义见 `policies.py: POLICY_SPECS`）：

| 索引 | 参数名 | 经济含义 |
|---|---|---|
| 0 | `medical_plan` | 商业补充医疗险档位（0=无商业医疗、1=百万医疗高免赔、2=中端补充、3=低免赔高覆盖） |
| 1 | `ci_multiple` | 重疾险保额相对年收入基准倍数 |
| 2 | `life_multiple` | 定期寿险保额倍数 |
| 3 | `di_ratio` | 失能收入险月度给付替代比例 |
| 4 | `cash_buffer_months` | 目标现金缓冲（相当于月基本支出的月数） |
| 5 | `equity_share` | 金融资产中权益类资产目标权重（其余为债券/类固收） |
| 6 | `prepay_propensity` | 闲置流动性用于提前偿还房贷的倾向（0–1） |
| 7 | `training_budget_share` | 技能与职业培训预算占收入比例 |
| 8 | `formal_care_share` | 未补贴价格下正式照护外包的基准偏好份额 |
| 9 | `consumption_flexibility` | 压力情境下非必需消费可调弹性 |
| 10 | `preventive_spend_share` | 预防保健与健康管理支出占比 |
| 11 | `downsize_trigger` | 主动售房降杠杆的流动性压力触发阈值 |
| 12 | `credit_access_limit` | 自我设定的消费信贷额度使用上限比例 |
| 13 | `rebalance_band` | 资产组合再平衡触发偏离带宽 |

策略作用于每月决策映射 $\theta \mapsto \mathbf{a}_{i,t} = A(\theta, \hat{\mathbf{x}}_{i,t})$，其中 $\hat{\mathbf{x}}_{i,t}$ 为家庭当期可观测流动性、失业、医疗账单、欠费与宏观利率等状态摘要。

### 1.2 目标分层

1. **家庭层（策略搜索）**：在给定私人风险态度标量化权重下最小化期望标量损失
   $$J(\theta) = \mathbb{E}\big[-\bar{W}(\theta)\big] + \lambda_D\,\mathbb{E}\big[D(\theta)\big] + \omega_{\text{CVaR}}\,\mathrm{CVaR}_{0.95}\big(H_{\text{m}}(\theta)\big)$$
   其中 $\bar{W}$ 为月均福利等价（元/月），$D\in\{0,1\}$ 为模拟期内是否发生过灾难性财务困境，$H_{\text{m}}$ 为月均急性困境损失等价。默认 $\lambda_D = 2000$ 元/月、$\omega_{\text{CVaR}}=0.25$（`pipeline.py: DEFAULT_OBJ_CFG`）。
2. **公共政策层（机制设计与资源分配）**：在财政人均预算上限 $B$、申请领取摩擦与脆弱群体公平/非伤害约束下，为 $G$ 个异质性人群层各选择一个政策工具 $k_g \in \{0,1,\dots,5\}$，最大化留出人群上的期望社会福利当量。

---

## 2. 真实世界数据校准：HMM、EVT、生命表与医保自付比例

### 2.1 数据源与离线快照

所有校准数据在构建时通过公开 HTTP API 一次性获取，原始响应 JSON 及 SHA-256 哈希清单持久化于 `data/raw/`（`worldbank_snapshot.json`、`fred_monthly_snapshot.json` 及对应 provenance manifest）。默认离线运行 `allow_download=False` 直接读取快照，保证无网络环境下逐位复现。

**World Bank 年度指标（CHN，并做跨国家面板尾部校准）**包括：`FP.CPI.TOTL.ZG`（CPI 通胀）、`NY.GDP.PCAP.KD.ZG`（人均实际 GDP 增速）、`SL.UEM.TOTL.ZS`（失业率）、`SP.DYN.LE00.IN` / `SP.DYN.LE00.MA.IN` / `SP.DYN.LE00.FE.IN`（出生预期寿命总/男/女）、`SP.DYN.AMRT.MA` / `SP.DYN.AMRT.FE`（15–60 岁成人死亡概率 45q15）、`SH.XPD.OOPC.CH.ZS`（居民自付卫生费用占比）、`SH.XPD.CHEX.PC.CD`（人均卫生费用现价美元）、`EN.ATM.PM25.MC.M3`（PM2.5 年均浓度）、`SP.POP.65UP.TO.ZS`（65 岁及以上人口占比）、`PA.NUS.FCRF`（汇率）、`NY.GDP.PCAP.CD` 等。

**FRED 月度序列**：
- `CPALTT01CNM659N`：中国月度 CPI 同比（%），除以 100 得到 $I_t$；
- `INTDSRCNM193N`：短期利率（%，月频），除以 100 得到 $r_t$；定义**利率周期缺口** $g^{\text{rate}}_t = r_t - \frac{1}{60}\sum_{j=0}^{59} r_{t-j}$（最小窗口 24 个月），消除 1990–2025 年长期名义利率下行的非平稳趋势；
- `EXCHUS`：人民币兑美元汇率（月度均值），定义同比贬值率 $d^{\text{fx}}_t = E_t / E_{t-12} - 1$。

样本区间截取 **1996 年 1 月以后**（1994 年汇率并轨一次性产生约 50% 的制度性同比跳变，若纳入会把 HMM 单状态吸成极小汇率并轨簇）。三个特征组成向量 $\mathbf{X}_t = (I_t, g^{\text{rate}}_t, d^{\text{fx}}_t)^\top \in \mathbb{R}^3$，共 351 个对齐月度观测。

### 2.2 多元高斯隐马尔可夫模型（Gaussian HMM）与 EM

设隐状态 $z_t \in \{1,\dots,K\}$ 服从马尔可夫链：
$$P(z_1 = k) = \pi_k, \qquad P(z_{t+1} = j \mid z_t = i) = P_{ij}$$
给定状态的发射密度为多元正态 $\mathbf{X}_t \mid z_t = k \sim \mathcal{N}(\boldsymbol{\mu}_k, \Sigma_k)$。

**防下溢缩放与精确对数似然**：前向算法中对每行发射似然减去 $\text{shift}_t = \max_k \log b_{t,k}$ 再取指数得到 $B_{t,k}$。递推 $\alpha_t \propto (\alpha_{t-1}^\top P) \odot B_t$ 得到缩放因子 $c_t$，并**加回行偏移常数**恢复精确对数似然：
$$\ell = \sum_{t=1}^{T}\left(\log c_t + \text{shift}_t\right)$$
这保证 Baum–Welch EM 的目标函数严格对应真实观测似然而非平移量被丢弃的伪似然（开发与测试中验证 EM 30 次迭代目标函数最小步差 $\ge -10^{-5}$）。

**M 步正则化**：
- 转移矩阵：$P^{\text{new}}_{ij} = \frac{\xi^{\text{sum}}_{ij} + \alpha^{\text{dir}}_{ij}}{\sum_j (\xi^{\text{sum}}_{ij} + \alpha^{\text{dir}}_{ij})}$，Dirichlet 先验向对角线集中（`prior_diagonal_concentration=0.85`，`prior_strength` 控制伪计数），抑制短样本虚假高频跳转；
- 协方差：向全状态 pooled 协方差收缩 $\Sigma_k^{\text{new}} \leftarrow 0.88\,\hat{\Sigma}_k + 0.12\,\Sigma_{\text{pool}}$，并保证特征值不低于各维度最小标准差下限平方（保证正定性）；
- 标签规范化（消除标签置换不确定性）：用匈牙利算法（`linear_sum_assignment`）将拟合出的状态均值与 4 个经济语义模板（低通胀宽松/防通缩、温和增长常态、需求与通胀偏热、外部汇率贬值与增长压力）在量纲归一化距离下做最小代价匹配，保证不同种子/Bootstrap 下状态索引含义一致。

**模型选择**：在 $K \in \{2,3,4\}$ 上于前 80% 历史拟合、后 20% 计算单观测对数预测密度 $\frac{1}{T_{\text{test}}}\log P(\mathbf{X}_{\text{test}})$ 并计算全样本 BIC。最终 BIC 最优为 $K=4$（BIC≈-6221.0）。平滑后各状态期望持续期 $d_k = \frac{1}{1-P_{kk}}$ 约为 **12.7–37.2 个月**。

### 2.3 隐状态到年度基本面的桥接方程

仅有月度价格/利率/汇率序列不足以唯一识别收入增速与失业率，因此使用月度平滑后验概率矩阵 $\Gamma \in [0,1]^{T_m \times K}$ 聚合为各年状态份额 $\bar{\gamma}_{y,k}$，与 World Bank 年度人均实际增长 $g_y$ 和失业率 $u_y$ 做**带先验收缩的岭回归桥接**：
$$g_y \approx \beta_{0,g} + \sum_{k=1}^{K}\beta_{g,k}\bar{\gamma}_{y,k} + \varepsilon_y, \qquad u_y \approx \beta_{0,u} + \sum_{k=1}^{K}\beta_{u,k}\bar{\gamma}_{y,k} + \nu_y$$
岭惩罚系数向历史均值方向收缩（代码 `_bridge_regression`），拟合决定系数 $R^2$（增长约 0.48、失业约 0.54）显式记录于 `macro_calibration.json` 并在报告中披露，不外推为“精确因果律”。模拟中初始宏观连续向量 `initial_macro_y` 取最近 12 个月真实数据锚点而非历史均值。

### 2.4 医疗费用重尾：Lognormal–GPD 拼接极值分布

常规对数正态分布在高额住院/大病费用下尾部过薄。采用超阈值极值理论（POT-GPD）：设定阈值分位 $q_u$ 对应绝对阈值 $u = Q_{\text{LN}}(q_u)$，主体为对数正态 $\mathrm{LN}(\mu_{\text{ln}}, \sigma_{\text{ln}})$，尾部为广义帕累托分布 $\mathrm{GPD}(\xi, \beta)$，拼接分布满足分布函数连续：
$$F(x) = \begin{cases}
(1 - p_u)\,\dfrac{F_{\text{LN}}(x)}{F_{\text{LN}}(u)}, & x \le u \\[8pt]
(1 - p_u)\left[1 - \left(1 + \xi\,\dfrac{x-u}{\beta}\right)^{-1/\xi}\right]_{\!+} + p_u\, \mathbf{1}_{\dots}\text{（尾部权重组合，见代码）} & x > u
\end{cases}$$
精确实现见 `distributions.py: SplicedLognormalGPD`，由给定目标均值 $\mathbb{E}[X]$、变异系数 CV 与尾部参数 $\xi$ 反解 $\mu_{\text{ln}}, \sigma_{\text{ln}}, \beta$。在模拟前用 `draws = dist.ppf(U)` 逆变换抽样并乘以缩放因子使实现均值与理论均值一致（`severity_mean_scale`）。

跨国家通胀/支出异常偏离的超阈值观测用极大似然拟合 GPD（对 $\xi$ 做弱先验防小样本爆炸），得到 $\xi \approx 0.34$（95% Bootstrap CI 见 `results/mortality_calibration.json` 与 `stage_calibration.json`），同时在 `tail_gpd` 中保留区间宽度以展示尾部参数本身的不确定性（后续 DRO 与模型集合专门检验这一点）。

### 2.5 Gompertz–Makeham 生命表与医保自付比例

**死亡率**：力（死亡率 hazard）为 $\mu(x) = A + B e^{Cx}$，离散年度死亡概率 $q(x) = 1 - \exp(-\mu(x))$（月度近似 $\mu(x)/12$）。对男女分别拟合 $(A, B, C)$ 使生命表积分得到的出生预期寿命 $e_0 = \sum_{x=0}^{110} l_x - \frac{1}{2}$ 与 15–60 岁成人死亡概率 $45q15$ 匹配 World Bank 中国真实值，并给斜率 $C$ 极弱正则（防止重参数化病态）。拟合后男女预期寿命误差 **均小于 0.001 年**。家庭成员个体死亡 hazard 再乘以 frailty 脆弱性因子 $\exp(\eta \cdot \text{frailty})$、健康状态乘数、未支付医疗账单的压力乘数与预防投入保护因子（预防投入降低 hazard 为乘性因子 $\exp(-\text{系数}\times\text{prev})$）。

**医保自付比例**：模型内政策内费用按起付线（年度累计免赔额）、目录内共付比例与年度封顶线逐层计算；设定公共医保报销基准参数的全局乘数 `public_coinsurance_mult`，用二分法在完整耦合数字孪生上迭代（每次重跑真实模拟），使群体口径 $\frac{\sum \text{PV}(\text{居民自付医疗})}{\sum \text{PV}(\text{总医疗费用})}$ 精确收敛到 World Bank 中国最新真实自付占比 **32.1735%**（实测误差 $< 10^{-14}$）。这避免了直接拍脑袋设定报销比例导致总体医疗费用负担偏离现实。

---

## 3. 随机情景库：Markov 状态、相关结构、肥尾与理赔 Lindley 队列

`ScenarioBank.build` 一次性生成固定长度 $S \times T$ 的共同随机数（Common Random Numbers, CRN）情景库，所有策略与政策工具在同一情景库（`scen_idx` 索引）上评估，从而消除 Monte Carlo 抽样噪声对策略比较的污染。

1. **宏观状态链**：初始状态按最近宏观分布锚定（支持 `initial_regimes` 条件化采样，用于 MPC 按当前截面宏观状态生成前瞻分支），按月度转移矩阵 $P$ 逐月递推。由状态参数 `(regime_growth_annual, regime_unemployment, rate/inflation means)` 插值得到逐月名义增长、政策利率变动、失业与再就业基准概率乘数。
2. **相关性尾部冲击**：
   - 宏观创新使用**单位方差多元 Student-$t$** 分布（共享卡方径向缩放产生厚尾与跨维度尾部共动）；
   - 权益收益与房价收益通过**高斯 copula + Student-$t(df=5)$ 边缘分布**耦合，并缩放为标准单位方差，既保留资产收益厚尾又保持相关系数结构；
   - 家庭层面的失业分离/再就业采用带宏观相关的 copula 均匀数，医疗事件跨成员（家庭成员间共享家庭环境暴露）采用相关矩阵 `HEALTH_CORR` 的高斯 copula 均匀数 $U \in (0,1)$，再经 $U^{\text{warp}}$ 形状变换支持压力情景扭曲（`with_stress(job_warp, morbidity_warp, severity_warp, delay_mult)`，其中 `severity_warp < 1` 使 $U^{w} > U$ 从而推向更高费用分位）。
3. **理赔 Lindley 工作量积压队列**：为模拟“大病/疫情理赔洪峰时保险公司/经办系统处理能力受限导致理赔款拖欠数月乃至一年以上”的现实瓶颈，情景库生成到达工作量 $A_t^{\text{q}}$ 与服务能力 $C_t^{\text{q}}$（二者在同一疫情/灾害脉冲中负相关，洪峰时到达激增同时人手下降）：
   $$B_{t+1}^{\text{q}} = \max\big(0,\, B_t^{\text{q}} + A_t^{\text{q}} - C_t^{\text{q}}\big)$$
   该过程被刻意校准为**常态遍历稳定**（平均到达/能力比约 0.7–0.9 < 1），但允许由泊松型脉冲触发的洪峰月份瞬时利用率 $\rho_t = A_t^{\text{q}}/C_t^{\text{q}}$ 超过 1，使积压在洪峰后 1–2 年内消化，而不是不可控线性发散（开发早期曾设 $\mathbb{E}[\rho]\approx 1.12$，导致 90 分位理赔延迟在第 9 年顶死 36 个月上限，审计中及时修正）。模拟中有效结算延迟由队列积压折算：$W_t^{\text{eff}} = \max\big(1.05,\, W_{\text{base}} + \gamma \frac{B_t^{\text{q}}}{C_t^{\text{q}}}\big) \times d_{\text{mult}}$，当前实测中位延迟约 1.05 个月、90 分位约 6 个月、99 分位约 19 个月。

---

## 4. 家庭微观状态转移与资产负债动力学

### 4.1 状态维度与固定成员槽位向量化

为在同一 NumPy 批次中混合模拟不同家庭结构，采用固定槽位矩阵表示：
- 成员槽位 $M_{\max}=9$（2 个成年劳动力槽位 $w \in \{0,1\}$、子女槽位、老人槽位），每个槽位含：存活标志 `member_active`、年龄 `base_age + t/12`、健康状态 $h \in \{0\text{ 健康}, 1\text{ 慢性病}, 2\text{ 失能/ADL 受限}, 3\text{ 死亡}\}$、脆弱度 `frailty`；
- 家庭资产/负债标量向量：现金 $C_t$、权益市值 $V_t^{\text{eq}}$、债券市值 $V_t^{\text{bond}}$、房产市值 $H_t$、理赔应收款 $R_t^{\text{claim}}$（已核定/审核中未到账权益）、房贷本金 $M_t$、房贷逾期欠息/欠款 $MA_t$、消费信贷负债 $D_t$、账单欠费 $B_t^{\text{arr}}$、房租欠费 $LR_t^{\text{arr}}$；贷款余额状态含剩余期数 `mortgage_months_left`、当前执行利率 `mortgage_rate_current`、固定/浮动占比、连续逾期计数器 `mortgage_delinq_streak`。

### 4.2 健康与就业状态转移

- **健康转移**：健康→慢性年概率由年龄曲线与 frailty 指数因子 $\exp(\cdot)$ 及预防投入减免决定；慢性→失能（进展）、失能→部分康复、健康→急性住院均有显式转移概率（均用 hazard 连续近似 $p = 1 - e^{-\lambda \Delta t}$ 保持随时间步长一致性），成员死亡概率由生命表基准 hazard 乘以健康状态乘数与未获治疗压力因子得到。
- **就业与失业持续期**：每个成年劳动力槽位按岗位分离概率 $p^{\text{sep}}$（宏观失业冲击乘数 × 健康状态因子 × 收入行业波动）与再就业概率 $p^{\text{re}}$（失业持续期衰减 $d^{\text{months}}$ 负指数折扣 × 宏观乘数 × 健康因子 × **资格掩码约束的失业金道德风险弹性**）转移。特别地：**失业待遇申领资格与道德风险弹性严格限定于参加职工社会保险且满足最低缴费年限的劳动者**——未参保灵活就业者领不到职工失业金，也不承受由失业金水平变化引起的再就业激励变化（由精确制度不变性测试保证福利 PV 差异严格为 0）。
- **工资、社保与个税**：工资水平含自回归 AR(1) 冲击、技能累积（由培训投入按幂次弹性提升 `skill`）与宏观增长/通胀调整；退休金在达到退休年龄时按职业生涯平均实际工资、缴费年限比例（最长 300 个月权重）与替代率核定，之后按部分物价指数化调整。社保个人缴费与累计预扣个税按年内累计收入 `cum_gross_ytd` 与基本减除费用计算（1 月清零并重置医保/商保年度免赔额与封顶线累计器）。

### 4.3 商业保险：核保、等待期、免赔额、封顶线、理赔核定与到账分离

四类商业保险产品均在月度闭环内运行（配置见 `config.py`）：
- **补充医疗险**：有 4 档产品（免赔额、报销比例、年度封顶额度、基础月保费与年龄斜率各异）。年度免赔额累加器 `comm_ded_used` 与封顶累加器 `comm_cap_used` 在 1 月重置。赔付条件要求保单有效且已过**等待期**（新购或重购存在等待期月数）；发生理赔后形成**已核定理赔应收款**并进入 Lindley 队列决定的**现金到账延迟**——即**权责发生上的赔付不等于当月现金到账**，积压期间家庭只能动用储蓄或借款垫付医院账单。这一区分是模型现金流紧张机制的核心来源之一。
- **重疾险 / 定期寿险 / 失能收入险**：年度续保检查（`_annual_renewal_and_lapse`）按健康状态与候选保额倍数调整承保保额；健康恶化后新保额受限或核保加价因子 `med_underwriting_factor` 上升；家庭现金流极端紧张且优先次序靠后时保费欠缴，经宽限期进入 `lapse_pending` 与**保单失效（lapse）**，失效后商业医疗险回退到无商业保障档 0，后续重新投保需重新核保与计算等待期。这内生地产生了“越穷越买不起保险—断保—失去保障”的贫困陷阱路径。

### 4.4 预算优先级瀑布（`alloc_priority`）与债务重组

每月可动用现金先计入税后工资、失业金、养老金、低保/临时救助、当月理赔到账与利息/投资调整，再按优先级顺序通过**比例分配函数** `alloc_priority(obligation_vector)` 满足支出义务（优先级满足但现金不足时按比例受偿，不允许透支成负现金）：
1. **P0 基本食物与生存性消费**优先保障（因此食物短缺缺口 `sub_shortfall` 只在现金极度枯竭时出现）；
2. **P1 居民基本医保保费与刚性居住成本（自住房月供预算/租金基本需求）**；
3. **P2 当期医疗/照护/维护账单 + 历史欠费的分期协商摊还**（欠费不按 100% 当月全额清偿以免“欠费滚雪球挤压月供”：账单欠费按约定月度比例如 15%–25% 摊还，剩余欠费保留在负债科目并在后续现金盈余时加速清偿）；
4. **P3 房租及租金欠费**、**P4 消费信贷还本付息**及弹性消费；
5. 现金盈余阶段执行**缓冲补充与资产再平衡、预防与培训投入、提前还贷**（受现金缓冲目标约束，且提前还贷部分计入负债本金减少并产生合同约定罚金/摩擦）。若现金仍不足且家庭策略允许信贷且未触及自我信用上限，则在信用额度约束内新增消费借款 $B_t$ 弥补部分现金流缺口；负债端资本化利息按高消费信贷年化利率（`consumer_credit_spread`）月度复利滚存。

### 4.5 浮动利率房贷重定价、宽限、主动降杠杆与违约法拍

- **月供重算（等额本息）**：在当前剩余本金 $b$、执行月利率 $r_m$（LPR 锚定宏观政策利率 + 基准加点，浮动部分随政策利率变动按月重定价）与剩余期数 $n$ 下：
  $$P_{\text{pmt}}(b, r_m, n) = \begin{cases} b \cdot \dfrac{r_m}{1 - (1+r_m)^{-n}}, & r_m > 10^{-10} \\ b/n, & r_m \le 10^{-10} \end{cases}$$
  且最后一期（`months_left <= 1`，**逐路径元素判断**而非全批次共享）强制按剩余本金结清，避免浮点残余 $10^{-13}$ 元导致后续“鬼逾期”。
- **失业房贷宽限（公共政策工具 4）**：对符合失业状态与政策期限条件的家庭豁免当期部分/全部月供本金与利息支出预算（`forbear_active`），宽限利息由财政补贴或递延规则按政策参数处理。
- **主动售房降杠杆（实物期权行为规则）**：当家庭流动性压力指标（刚性支出/税后收入比、缓冲耗尽程度与欠费信号合成）超过阈值参数 `downsize_trigger` 时，触发**主动出售房产**：房产按小幅折价变现，优先清偿剩余房贷本金与逾期款，余款进入现金/投资组合，家庭此后转为租房。触发越早，避免尾部房价/收入冲击法拍的能力越强，但牺牲了住房资产升值与居住稳定性（这解释了全局敏感性中 `downsize_trigger` 为什么是困境率与尾部损失的第一主导参数，且交互项 ST−S1 很大）。
- **非自愿法拍与驱逐**：连续逾期月数 `mortgage_delinq_streak` 达到阈值且房贷本金仍大于阈值（>$10 元）时触发非自愿法拍，房产按清算折价变现、清偿抵押债权后剩余归属家庭（若为负则转为无担保/核销规则处理，账务上在应计与现金流双轨同时反映），并计一次法拍事件。长期欠租对应租房驱逐与搬迁成本（计入当期账单负债并在资产负债表两侧同时记账，保证应计恒等式）。

### 4.6 双轨会计恒等式审计

代码每月同时维护两套完全独立的记账轨道：
1. **现金账本轨**：现金期末余额等于期初现金加上所有现金流入减去所有现金流出（包括债权人现金收款——它在现金轨表现为借款人现金流出、在负债轨表现为负债减少，从而在家庭合并资产负债表上**同时减少现金与负债，净资产不受本金偿还影响**）。模型内部记录 `audit_cash_err`（每月期初现金 + 明细现金流 − 期末现金的最大绝对偏差）。
2. **应计净资产轨**：`nw_accrued` 独立累加每月经济收入（含医保财政支付、社保养老金、已核定商业赔付、财政直付）减经济费用（含全部应计账单与欠费新增、消费、照护、保费、利息、税费、交易摩擦、售房折价损失、搬迁费用）加投资市值收益与房产价格变动。

外部独立审计函数（`audit.py: balance_sheet_net_worth`）不信任模型内部 `audit_nw_err`，而是直接用期末资产负债表科目重算：
$$NW_t^{\text{BS}} = C_t + V_t^{\text{eq}} + V_t^{\text{bond}} + H_t + R_t^{\text{claim}} - (M_t + MA_t) - D_t - B_t^{\text{arr}} - LR_t^{\text{arr}}$$
在 **43,200 个随机策略家庭·月**样本上实测：$\max |NW^{\text{BS}} - NW^{\text{accrued}}| \approx 1.68 \times 10^{-8}$ 元（相对误差 $\approx 2.6\times 10^{-15}$），最大现金残差 $3.5\times 10^{-10}$ 元，非负资产/负债约束违反为 $0$。

---

## 5. 福利指数、QALY 显性定价、CVaR 与灾难困境定义

### 5.1 月均福利等价指数 $\bar{W}$

我们采用**参考点依赖的货币等价福利指数**，避免直接用未平移的负 CRRA 效用做加减比较时的尺度与符号歧义，同时避免“死亡因终止负效用而提高平均效用”的悖论：

每月福利流（名义元）为：
$$w_{\text{flow},t} = \underbrace{\Big[ C_t^{\text{cons}} + S_t^{\text{hous}} - \frac{\gamma_{\text{curv}}}{2\,c_t^{\text{ref}}}\big(\max(0, c_t^{\text{ref}} - (C_t^{\text{cons}} + S_t^{\text{hous}}))\big)^2 \Big]}_{\text{消费及下行损失厌恶（元）}} - \underbrace{\frac{V_{\text{QALY}}}{12}\sum_{j=1}^{M_{\max}} m_{j}\big(1 - q_{\text{wt}}(h_{j,t})\big)}_{\text{QALY 健康与寿命损失显性影子成本（元）}}$$
其中：
- $C_t^{\text{cons}}$ 为当期非房消费实际支出，$S_t^{\text{hous}}$ 为住房服务流（租房者为实付房租，自住房者为估算租金价值），体现住房服务的非现金福利；
- $c_t^{\text{ref}} = 1.3 \times \text{等价规模} \times \text{人均基准消费} \times \text{CPI}$ 为参考生活水平阈值；低于参考水平的缺口按曲率参数 `crra_gamma`（配置字段名）施以二次凸惩罚，体现损失厌恶与生存底线；
- $V_{\text{QALY}}$ 为每个完整健康生命年（QALY）的货币等价价值；健康权重 $q_{\text{wt}}(h)$ 对健康/慢病/失能/死亡分别赋不同效用权重（死亡槽位仍计入当期生命质量损失，杜绝“死亡提高福利”伪结论）。

期末现值加入遗产动机项并除以 $T$ 个月年金折现因子 $A(T, r_{\text{disc}}) = \sum_{m=0}^{T-1}(1+r_{\text{disc}})^{-m/12}$：
$$W_{\text{PV}} = \sum_{t=0}^{T-1} (1+r_{\text{disc}})^{-t/12} w_{\text{flow},t} + \beta_{\text{beq}}\,(1+r_{\text{disc}})^{-T/12}\max(NW_T, 0), \qquad \bar{W} = \frac{W_{\text{PV}}}{A(T, r_{\text{disc}})}$$
$\bar{W}$ 的单位是元/月等价，因此可直接与困境影子价格（元/月）和尾部损失（元/月）线性相加。**注**：由于遗产项对净资产是线性的，单纯“多存钱/多还贷”能提高 $\bar{W}$ 的均值，因此评估策略时必须同时考察尾部风险（CVaR、困境率）——这也是本研究反复强调的核心方法论点。

### 5.2 精确经验 CVaR（Rockafellar–Uryasev）

对于损失变量 $L$（越大越坏）与置信水平 $\alpha \in (0,1)$：
$$\mathrm{CVaR}_{\alpha}(L) = \min_{\eta \in \mathbb{R}} \left\{ \eta + \frac{1}{1-\alpha}\,\mathbb{E}\big[(L - \eta)^+\big] \right\}$$
其含义是**最差 $(1-\alpha)$ 尾部损失的期望**（例如 $\alpha=0.95$ 对应最糟糕的 5% 情景）。在有限样本经验分布上，`metrics.py: cvar_upper` 对升序排列样本 $x_{(1)} \le \dots \le x_{(n)}$ 取尾部质量 $s = (1-\alpha)n$，令 $k = \lfloor s \rfloor, f = s - k$，精确计算：
$$\mathrm{CVaR}_{\alpha}^{\text{emp}} = \frac{\sum_{j=n-k+1}^{n} x_{(j)} + f \cdot x_{(n-k)}}{s}$$
（对 $s$ 在 $10^{-9}$ 内接近整数的情况做整数对齐消除浮点残差。）该公式保证对 $\alpha$ 单调不减、满足平移不变性、正齐次性与 $\mathrm{CVaR}_{\alpha} \ge \mathbb{E}[L]$，并与 MILP 中 Rockafellar–Uryasev 线性约束的解完全一致。

### 5.3 灾难性财务困境与急性困境损失

- **月度困境标志** `stress_flag` 在以下任一情况触发：基本生存消费缺口严重且持续、非自愿法拍/驱逐发生、消费信贷与账单欠费达到不可持续阈值等。
- **二元灾难困境 `distress`**：模拟期内（5 年或 10 年）是否出现过灾难性困境事件或持续多个月（如 $\ge 3$ 个月）基本生存短缺。它是一个**低基率、非线性路径指标**。
- **急性困境月损失流** `hardship_month_loss`（元/月）：聚焦于真正的财务痛苦而非重复惩罚正常必要医疗消费——包含基本生存消费缺口的高倍放大（如 $12\times \text{sub\_shortfall}$）、超过参考水平 $1.5$ 倍基本生活支出阈值的灾难性自付医疗超额部分、非自愿法拍引致的净财富/清算折价损失、驱逐搬迁成本与保单失效损失；其折现和除以年金因子得到 `hardship_monthly_eq`（元/月），用于计算 $\mathrm{CVaR}_{0.95}$。

---

## 6. 私人策略优化：交叉熵全局优化与分层滚动随机 MPC

### 6.1 单位超立方体编码与离散网格

所有 14 维策略参数归一化到单位立方体 $x^{\text{u}} \in [0,1]^{14}$，`decode_policy_matrix` 对每个参数映射回物理区间 $[\ell_j, h_j]$ 并按步长 $\Delta_j$ 对齐（如商业医疗险档位对齐到整数 $0,1,2,3$），从而兼容高斯交叉熵连续采样而输出严格合法的离散档位与平滑参数组合。

### 6.2 交叉熵（Cross-Entropy, CE）方法

在 $m=1,\dots,M$ 代迭代中：
1. 从高斯分布 $x^{\text{u},(m)} \sim \prod_{j=1}^{14}\text{clip}\big(\mathcal{N}(\mu_j^{(m)}, (\sigma_j^{(m)})^2), 0, 1\big)$ 采样 $P$ 个候选策略向量，并将上一代最优精英解 `best_x_unit` 显式保留在候选集中（保证最优解单调不退化）；
2. 在训练共同随机数库（固定种子，避免优化器追逐特定随机种子过拟合）上评估所有候选 × $S_{\text{scen}}$ 条五年路径的标量目标 $J(\theta)$；
3. 取目标最小的前 $\rho_{\text{elite}} = 25\%$ 精英样本，更新均值与标准差并做平滑：
   $$\mu^{(m+1)} = \alpha_s\,\hat{\mu}_{\text{elite}} + (1-\alpha_s)\,\mu^{(m)}, \qquad \sigma^{(m+1)} = \max\big(\alpha_s\,\hat{\sigma}_{\text{elite}} + (1-\alpha_s)\,\sigma^{(m)},\ \sigma_{\min}\big)$$
   并额外向历史最优解 `best_x_unit` 做小幅吸引（代码 `optimize.py`），提高非凸不连续目标（含法拍跳跃与档位离散跳变）上的收敛稳定性。

### 6.3 分层滚动随机 MPC（Model Predictive Control）

不同于一次性离线定参，MPC 在模拟推进过程中根据家庭**当期已实现的**资产负债、健康与就业状态动态调参：

1. **检查点分层**：每 $\Delta_{\text{exec}}=12$ 个月为一个执行块。在当前所有路径的真实状态 $s_{\text{real}, cp}$ 上，提取标准化特征向量（实际流动资产、实际净资产、剩余房贷、消费贷、慢病/失能人数负担、失业人数、欠费），运行带 k-means++ 初始化的 k-means（$K_{\text{cl}}=4$ 簇），并把每簇质心最近的真实家庭行选为该簇**代表状态 medoid**。
2. **条件前瞻情景**：以当前真实路径所处宏观状态作为初始隐状态，独立生成 $S_{\text{fut}}$ 条未来长度 $H = \min(36, T_{\text{tot}} - cp)$ 个月的前瞻情景分支。
3. **代表状态前瞻评估**：从代表家庭的**真实克隆状态**出发，通过 `fork_lookahead=True` 重置流量统计累加器（保留资产、负债、免赔额进度、就业与欠费 streak 等存量状态），把策略参数应用到各簇候选上进行局部 CE 搜索。前瞻目标包含遗产动机终端项，避免“无终端价值的短视 MPC 把储蓄吃光”。
4. **有限块执行与状态反馈**：每个簇选出的最优策略只应用到属于该簇的真实家庭路径上并执行未来 12 个月，下个月用真实随机数继续推进，到下一检查点重新聚类重规划。这模拟了现实家庭“遇到失业/生病等真实冲击后动态调整预算与还贷计划”的适应性。

样本外对比严格区分两种起点协议：
- **同初始合同 vintage（`fixed_vintage`）**：所有策略共用完全相同的期初在保合同（规划启发式 vintage），差异完全来自滚动过程中的现金/信贷/照护/培训/提前还贷/售房与续保动态——这是与 MPC 公平对比的基准协议；
- **自选期初保单承保（`own_underwritten_initial_bundle`）**：静态策略在 $t=0$ 直接按自身保单参数承保初始保额（设为 12 个月已存续 tenure 以剥离“人为初始等待期惩罚”，聚焦长期合同组合价值）。

---

## 7. 精确两阶段随机 MILP：CVaR、机会约束、VSS/EVPI 与分量信息价值

### 7.1 为什么需要单独的线性两阶段 MILP 而不直接对非线性黑箱优化？

交叉熵与 MPC 在黑箱上搜索参数化策略，无法给出全局最优性界（dual bound），也难以严格施加机会约束概率不等式。两阶段随机规划把**第一阶段决策**（$t=0$ 保险菜单选择与期初现金/投资配置，必须在不知道未来情景时确定，即满足**非预期性 non-anticipativity**）与**第二阶段追索（recourse）决策**（情景揭示后逐月现金与投资组合/信贷调度）分离，可以用 HiGHS 分支定界求得**全局精确最优解与 MIP gap**。随后再把 MILP 选出的第一阶段方案映射回完整非线性耦合数字孪生做样本外测试，量化线性近似误差。

### 7.2 集合、参数与决策变量

情景集 $s = 1,\dots,S$ 概率 $p_s$（等权 $1/S$），月份 $m = 0,\dots,T-1$，固定菜单 $j = 1,\dots,J$（24 个去重保险组合策略，其应急收入 `cash_income[j,s,m]`、其他流出 `other_outflow[j,s,m]`、基本生存需求 `essential_subs[j,s,m]` 与组合收益率 `port_return[s,m]` 由孪生预模拟提取）。

- 第一阶段变量（**各情景共享同一组变量列索引**从而实现非预期性）：$x_j \in \{0,1\}$（菜单选择，$\sum_j x_j = 1$），$c_{\text{init}} \ge 0$（初始现金），$v_{\text{init}} \ge 0$（初始投资）。期初预算约束：$c_{\text{init}} + v_{\text{init}} = L_0$（可用初始流动性全额配置）。
- 第二阶段变量（情景 $s$、月 $m$ 专有）：$C_{s,m} \ge 0$（期末现金）、$V_{s,m} \ge 0$（期末投资组合）、$Q_{s,m} \in [0, Q^{\max}_{s,m}]$（期末消费信贷余额）、$W_{s,m} \ge 0$（投资变现额）、$B_{s,m} \ge 0$（新借款）、$R_{s,m} \ge 0$（偿还信贷本金）、$U_{s,m} \in [0, \text{subs}_{s,m}]$（基本生存需求未满足缺口）、$z_s \in \{0,1\}$（情景模型内困境指示变量），以及 CVaR 辅助变量 $\eta \in \mathbb{R}, \xi_s \ge 0$。

### 7.3 约束方程

1. **现金流动态平衡**（设 $f=0.003$ 交易摩擦率、现金月收益率 $r^{\text{cash}}$）：
   $$C_{s,m} - (1+r^{\text{cash}})C_{s,m-1} - U_{s,m} - (1-f)W_{s,m} - B_{s,m} + R_{s,m} + \sum_{j} x_j\big(-\text{inc}_{j,s,m} + \text{other}_{j,s,m} + \text{subs}_{j,s,m}\big) = 0$$
   边界期 $C_{s,-1} \equiv c_{\text{init}}, V_{s,-1} \equiv v_{\text{init}}$。
2. **投资组合动态与变现约束**：$V_{s,m} - (1+r^V_{s,m})V_{s,m-1} + W_{s,m} = 0$，且变现不能超过变现前市值 $W_{s,m} \le (1+r^V_{s,m}) V_{s,m-1}$。
3. **信贷余额与信用额度动态收紧**：$Q_{s,m} = (1+r^{\text{cr}})Q_{s,m-1} + B_{s,m} - R_{s,m}$（$m=0$ 时 $Q_{s,-1}$ 替换为初始消费债务），还款上限 $R_{s,m} \le \text{期初信贷余额}$，信用上限 $Q_{s,m} \le Q^{\max}_{s,m}$（其中 $Q^{\max}_{s,m}$ 随情景失业率冲击动态收缩，防止“借便宜信用额度投资套利”失真）。
4. **缺口上界**：$U_{s,m} \le \sum_j x_j\,\text{subs}_{j,s,m}$。
5. **模型内困境二元变量**：令年累计缺口超阈值 $T^{\text{thr}}_s$ 时强制 $z_s = 1$（Big-M 约束 $\sum_m U_{s,m} - M_{\text{big}} z_s \le T^{\text{thr}}_s$，$M_{\text{big}}$ 取所有菜单最大总需求上界严格保证紧致有效）。
6. **机会约束模式**（`mode="chance"`）：$\sum_s p_s z_s \le \varepsilon_{\text{chance}}$（如 $\varepsilon=0.08$）。
7. **情景损失定义（统一口径）**：
   $$L_s = -\big(C_{s,T-1} + V_{s,T-1} - Q_{s,T-1}\big) + \lambda_U \sum_m U_{s,m} + r^{\text{cr}} \sum_{m=1}^{T-1} Q_{s,m-1}$$
   其中 $\lambda_U = 10$（每 1 元基本生存缺口等价于 10 元福利损失惩罚），所有 CNY 量纲统一（单位时间因子一致），信贷利息已通过余额资本化进入期末负债，避免重复计息。

### 7.4 三种优化模式与 VSS/EVPI 理论

CVaR 约束（或目标）使用 Rockafellar–Uryasev 线性化：约束 $\eta + \frac{1}{1-\alpha}\sum_s p_s \xi_s \le K$ 或目标加权，且 $\xi_s \ge L_s - \eta,\ \xi_s \ge 0$（通过 $\xi_s - (L_s - \eta) \ge 0$ 的线性不等式加入，见 `stochastic_programming.py`）。

- `mode="expected"`：最小化 $\mathbb{E}[L] = \sum_s p_s L_s$（CVaR 变量权重置 0）；
- `mode="cvar"`：最小化 $\mathbb{E}[L]$ 的线性代理与 $\mathrm{CVaR}_{\alpha}(L)$ 的加权和；
- `mode="chance"`：CVaR 目标叠加灾难概率机会约束。

**VSS 与 EVPI（严格在期望目标 $L^{\text{exp}}_s$ 下定义，避免对非线性风险度量 CVaR 混用导致的理论不等式失效）**：
- **RP（Recourse Problem）**：随机规划最优期望成本 $\text{RP} = \min_{x} \mathbb{E}_s[Q(x, s)]$；
- **EEV（Expected result of using Expected Value solution）**：先求解把所有随机量替换为期望值 $\mathbb{E}[s]$ 的均值确定性单情景 MILP 得第一阶段方案 $(x^{\text{EV}}, c^{\text{EV}}_{\text{init}}, v^{\text{EV}}_{\text{init}})$，再固定该第一阶段方案在各随机情景上求解追索并取期望得 $\text{EEV}$；
- **WS（Wait-and-See）**：若每个情景都能提前知道未来并各自独立选择最优第一阶段决策，期望成本 $\text{WS} = \sum_{s=1}^{S} p_s \min_{x^{(s)}} L^{\text{exp}}(x^{(s)}, s)$。

**经典定理**：因为“提前知道情景再选第一阶段”的可行域包含了“统一选一个第一阶段”的可行域（第一阶段非预期约束是额外限制），而均值模型忽略追索代价，故有
$$\text{WS} \le \text{RP} \le \text{EEV} \quad (\text{最小化成本口径}), \qquad \text{VSS} := \text{EEV} - \text{RP} \ge 0, \quad \text{EVPI} := \text{RP} - \text{WS} \ge 0$$
且恒等式 $\text{VSS} + \text{EVPI} = \text{EEV} - \text{WS}$ 恒成立。代码实测残差为 `0.0`。VSS=0 是合法边界情形（当 EV 第一阶段恰好也是最优随机第一阶段时），说明该画像在均值情景下的约束结构已能代表随机耦合特征。

**分量部分信息价值（Component Partial EVPI）**：将全部情景路径按某单一外生分量（如利率路径、收入冲击聚类标签、医疗严重程度标签）分组，组内共享第一阶段决策（即只允许提前知道该分量信息、不知道其余噪声），解分组 MILP 得到部分信息下的期望成本 $\text{EEV}_{\text{part}}$，部分信息价值定义为 $\mathbb{E}[L]_{\text{RP,exp}} - \text{EEV}_{\text{part}}$（注意比较同一期望成本基准以保证非负与可比）。

---

## 8. 分布鲁棒优化（DRO）：Wasserstein 运输对偶与 KL 指数倾斜

### 8.1 Wasserstein DRO（Kantorovich–Rubinstein 强对偶）

给定名义经验分布 $\hat{P} = \sum_{i=1}^{S} p_i \delta_{\xi_i}$（$\xi_i$ 为标准化外生特征向量，损失函数值 $L_j$ 对应支撑点 $j$ 的损失），定义歧义集 $\mathcal{P}_\epsilon = \{Q : W_c(Q, \hat{P}) \le \epsilon\}$，运输成本 $c_{ij}$ 为标准欧氏特征距离 $\|\xi_i - \xi_j\|_2$（特征预先 z-score 标准化使半径 $\epsilon$ 无量纲可比）。

原始问题（寻找最坏分布 $Q$ 最大化期望损失）：
$$\sup_{T_{ij} \ge 0} \sum_{i,j} T_{ij} L_j \quad \text{s.t.}\quad \sum_j T_{ij} = p_i,\ \sum_{i,j} c_{ij} T_{ij} \le \epsilon$$
由强对偶定理，其对偶 LP（`dro.py: wasserstein_dro_expectation_dual`）为：
$$\min_{\alpha_i \in \mathbb{R},\, \beta \ge 0}\ \sum_i p_i \alpha_i + \epsilon\,\beta \quad \text{s.t.}\quad \alpha_i + \beta c_{ij} \ge L_j\ \ \forall i,j$$
代码对候选快速评估默认求对偶 LP（变量数仅 $S+1$，远快于原始 $S^2$ 变量），而在独立审计中对随机实例设置 `verify_primal=True` 同时求原始运输 LP，实测 $\max |\text{对偶值} - \text{原始值}| < 10^{-5}$ 且最优运输方案成本满足 $\sum c_{ij} T_{ij} \le \epsilon$。半径极限性质：$\epsilon \to 0$ 时值收敛于名义均值 $\sum p_j L_j$（代码在 $\epsilon=0$ 显式返回精确均值），且随 $\epsilon$ 单调不减。

### 8.2 KL 散度 DRO（指数倾斜精确解）

歧义约束为相对熵 $D_{\text{KL}}(Q \| P) \le \rho$，即 $\sum_j q_j \log(q_j/p_j) \le \rho$。拉格朗日松弛给出最优最坏分布为**指数倾斜（exponential tilting）形式**：
$$q_j(\lambda) = \frac{p_j \exp(L_j / \lambda)}{Z(\lambda)}, \qquad Z(\lambda) = \sum_j p_j \exp(L_j / \lambda), \quad \lambda > 0$$
由于 $\lambda \to 0^+$ 时质量集中于 $\arg\max_j L_j$（KL 趋于最大可达值），$\lambda \to \infty$ 时 $q(\lambda) \to p$ 且 $\mathrm{KL}(q(\lambda)\|p)$ 连续严格递减趋于 0，因此 `dro.py: kl_dro_expectation` 在 $\log\lambda \in \mathbb{R}$ 上做 80 次二分查找满足 $\mathrm{KL}(q(\lambda^*)\|p) = \rho$ 的 $\lambda^*$（数值缩放 $L$ 不影响 KL 与倾斜解的不变性），精确返回 $\sum_j q_j(\lambda^*) L_j$ 与实测 `kl_achieved`。
由包络恒等式可证其等价于经典凸对偶形式 $\min_{\lambda>0}\{\lambda \rho + \lambda \log \sum_j p_j e^{L_j/\lambda}\}$：在对称平稳点 $\lambda^*$ 处 $\mathrm{KL}(q_{\lambda^*}\|p) = \mathbb{E}_{q_{\lambda^*}}[L]/\lambda^* - \log Z(\lambda^*) = \rho$，代入立得 $\lambda^*\rho + \lambda^*\log Z(\lambda^*) = \mathbb{E}_{q_{\lambda^*}}[L]$。

**实验中的核心洞见**：风险厌恶（CVaR）针对**已知分布内的尾部**，而 DRO 针对**分布本身的偏移（ambiguity）**。同时 Wasserstein 是在**外生特征几何空间**搬运概率质量，而 KL 指数倾斜直接在**整条路径的损失尾部**重新加权——所以 KL-DRO 在面对“失业+疾病联合结构 warp”压力世界时能选出比名义最优最坏后悔值低 **75%** 的策略（最坏压力后悔从 2573 降至 639），而外生几何 Wasserstein 在某些半径下仍选择原候选。这从机制上区分了两种歧义集的几何本质。

---

## 9. 公共政策因果推断、Empirical-Bayes 收缩与预算-公平组合 MILP

### 9.1 反事实数据生成与混杂机制（已知真值的因果实验室）

对 $N=8000$ 个合成家庭，用同一组共同随机数与各自的私有策略基线，在 6 个公共政策环境 `PublicPolicyEnv.for_option(k)`（$k=0$ 基线，$1$ 失业保障扩容包，$2$ 灾难性医疗自付减免，$3$ 正式照护补贴与照护者补偿，$4$ 失业房贷宽限与利息补助，$5$ 综合韧性支持包）下各模拟一次，记录完整潜在结果矩阵：
- $Y_{i,d}^{\text{pot}}(k) \in \{0,1\}$（是否发生灾难困境）、$Y_{i,w}^{\text{pot}}(k)$（月均福利当量）、$F_i^{\text{pot}}(k)$（政策财政成本现值）。基线选择偏差下的观察事实处理 $T_i^{\text{obs}} \sim \text{Multinomial}(\mathbf{E}^{\text{true}}(X_i))$，其中倾向概率 $\mathbf{E}^{\text{true}}(X_i)$ 显式设计为依赖干预前特征（低收入、既往病史/frailty、高债务收入比、照护负担、流动性缓冲薄）——使脆弱家庭系统性更可能被分配救助工具（**选择偏差 / 混杂**）。

### 9.2 交叉拟合 AIPW 与双重稳健性

针对工具 $k$ 相对基线 $0$ 的组级因果效应，使用 K 折交叉拟合的潜在结果均值估计（`group_mean_aipw`）：
$$\hat{\mu}_{g,k}^{\text{AIPW}} = \frac{1}{n_g}\sum_{i:\, G_i = g}\left[ \hat{m}_k(X_i) + \frac{\mathbf{1}(T_i^{\text{obs}} = k)}{\hat{e}_k(X_i)}\big(Y_i^{\text{obs}} - \hat{m}_k(X_i)\big) \right]$$
其中 $\hat{e}_k(X_i)$ 用多项逻辑回归（L2 正则）估计并裁剪至 $[0.01, 1]$，$\hat{m}_k(X_i)$ 用梯度提升回归/逻辑分类估计，全部在 5 折交叉拟合的折外预测（保证 nuisance 预测误差不与残差相关）。倾向得分重叠通过有效样本量诊断：
$$\text{ESS}_k = \frac{\big(\sum_i \hat{w}_{i,k}\big)^2}{\sum_i \hat{w}_{i,k}^2}, \qquad \hat{w}_{i,k} = \frac{\mathbf{1}(T_i = k)}{\hat{e}_k(X_i)}$$
当少数样本获得巨大权重时 $\text{ESS}/N \ll 1$。置信区间方差使用子群影响力函数经验方差/样本量（含配对协方差项估计风险差标准误）。

**双重稳健性定理（已在测试中显式验证）**：只要 $\hat{m}$ 或 $\hat{e}$ 其中**至少一个**正确收敛到真实条件期望/倾向函数，AIPW 估计量就一致收敛到真实 $\mathbb{E}[Y(k)|G=g]$。相比之下朴素未调整对比 $\bar{Y}_{T=0} - \bar{Y}_{T=k}$ 在本模型中偏差可达 **−4 至 −6 个百分点**（把最需要救助的高风险人群的高困境率误归因于救助本身），95% 置信区间覆盖率跌至 0–4%，而交叉拟合 AIPW 覆盖率恢复到 0.92–1.00。

### 9.3 异质性效应 CATE 与 DR-learner 靶向策略价值曲线

使用 DR-learner：先在训练半样本内计算伪结果 $\tilde{\tau}_i = (\hat{m}_1 - \hat{m}_0)(X_i) + \frac{T_i}{\hat{e}_1}(Y_i - \hat{m}_1) - \frac{1-T_i}{1-\hat{e}_1}(Y_i - \hat{m}_0)$（其中 $\hat{m}_b$ 为基线工具 0 与目标工具 $k$ 的双臂结果模型），再用梯度提升回归器拟合 $\tilde{\tau}_i \sim X_i$ 得到 $\hat{\tau}(X)$。在独立留出半样本上按 $\hat{\tau}(X)$ 从最优到最差排序，对覆盖率 $f \in [0,1]$ 用真实潜在结果矩阵精确评估前 $f\cdot N$ 人接受工具的真实政策收益曲线，并与基线风险启发式规则、同预算随机分配（理论期望为 $(1-f)\mu(0) + f\mu(k)$）和先知 Oracle CATE 排序比较。报告如实展示了 DR-learner 在低信噪比下可能不优于简单领域启发式的负面结果。

### 9.4 Empirical-Bayes 收缩抑制“组级赢家诅咒”

把家庭按收入三分位 × 流动缓冲中位数 × 健康/照护脆弱中位数划分为 $G=12$ 个互斥层（分组阈值只由设计样本协变量分位数确定，不看结果变量），层权重 $w_g$ 为设计样本占比。对每个工具 $k \ge 1$ 的组级效应 AIPW 估计 $\hat{\mu}_{gk}$ 与标准误 $\text{SE}_{gk}$ 采用 **DerSimonian–Laird 随机效应方差估计**做经验贝叶斯收缩：
$$\hat{\tau}^2 = \max\Big(0,\ \sum_g \tilde{w}_g(\hat{\mu}_{gk} - \bar{\mu}_{\text{prior}})^2 - \sum_g \tilde{w}_g \text{SE}_{gk}^2\Big), \qquad \tilde{\mu}_{gk} = \bar{\mu}_{\text{prior}} + \frac{\hat{\tau}^2}{\hat{\tau}^2 + \text{SE}_{gk}^2}\big(\hat{\mu}_{gk} - \bar{\mu}_{\text{prior}}\big)$$
其中 $\bar{\mu}_{\text{prior}} = \sum_g \tilde{w}_g \hat{\mu}_{gk}$。当观察到的组间离散度主要可用抽样噪声解释时 $\hat{\tau}^2 \approx 0$，估计被强烈收缩回全局均值，防止 MILP 专挑噪声最大的组下重注。取值矩阵进一步乘以组-工具申请领取率矩阵 $U_{gk} \in [0.2, 0.97]$（低收入组因文书/手续障碍领取率更低，失能照护组对补贴申领意愿更高）转化为“对每个提供机会的人均价值” $V^{\text{offer}}_{gk} = U_{gk}\tilde{\mu}_{gk}$。

### 9.5 字典序公平、非伤害与 UCB 预算约束的多选一 MILP

决策变量 $z_{gk} \in \{0,1\}$，每组恰好选择一个政策工具 $\sum_{k=0}^{5} z_{gk} = 1\ \forall g$。

1. **上置信成本预算约束（内点近似机会约束）**：由于财政成本本身存在估计不确定性，仅用点估计均值 $\mu_{F,gk}$ 放进 MILP 会触发成本侧的“优化者诅咒”（挑选成本被负噪声低估的组，导致实际超支）。因此所有可部署方法统一以组级财政成本的**均值加标准误上界** $c^{\text{UCB}}_{gk} = U_{gk}\big(\max(0,\hat{\mu}_{F,gk}) + z_{0.90}\,\text{SE}_{F,gk}\big)$（其中 $z_{0.90} \approx 1.2816$）作为预算约束系数：
   $$\sum_{g=1}^{G}\sum_{k=0}^{5} w_g\, c^{\text{UCB}}_{gk}\, z_{gk} \le B$$
   这构成 $\Pr(\text{实际财政支出} \le B) \ge 0.90$ 保守线性内近似的一种鲁棒形式。实际留出财政成本按相同领取摩擦口径计算：对工具 $k>0$ 支付 $u \cdot F^{\text{pot}}(k)$、未领取部分保持基线 $F^{\text{pot}}(0)$。
2. **非伤害保护约束**：对脆弱层 `vulnerable_mask` 中估计价值低于 `-max_estimated_harm_pv`（默认 −8,000 元 PV）的非基线选项，直接固定上界 $z_{gk}^{\max} = 0$（结构性禁止在脆弱群体上采用估计严重有害的工具）。
3. **字典序（Lexicographic）公平约束**：绝不为公平而放松硬预算。定义脆弱层活跃覆盖率 $\text{Cov}_{\text{vuln}} = \frac{\sum_{g \in \text{vuln}} w_g \sum_{k\ge 1} z_{gk}}{\sum_{g \in \text{vuln}} w_g}$：
   - **第一遍 MILP**：在严格预算、非伤害与单选约束下最大化 $\text{Cov}_{\text{vuln}}$，求得最大可达覆盖率 $\text{Cov}^{\max}$；
   - **第二遍 MILP**：在原社会福利目标最大化上添加覆盖率下限约束 $\text{Cov}_{\text{vuln}} \ge \min(0.80,\ \text{Cov}^{\max} - 10^{-5})$，若目标覆盖率因紧预算不可达，显式记录 `fairness_floor_relaxed_for_budget_feasibility=True` 并保证求解结果仍严格满足预算（绝不静默回退到违反预算的方案）。

### 9.6 完全独立的留出验证

全部样本按固定随机种子划分为 **60% 设计集**与 **40% 留出集**。nuisance 模型交叉拟合、EB 收缩、MILP 求解、最优统一非靶向政策选择（在 UCB 预算纪律下可负担的单工具 $k$ 中按 AIPW/EB 估计选最大者）都只在设计集上进行。最后把各方法得到的分配向量映射到留出家庭上，用留出家庭的真实潜在结果矩阵评估福利增益、困境改善、真实兑现的财政支出 PV 与“社会价值 PV / 财政支出”效率，同时评估社会价值函数中困境影子价格 $\lambda_{\text{lump}}$ 从 0 到 50 万元变化时的偏好敏感性。

---

## 10. 全局敏感性分析（Morris + 直接 Sobol）与结构模型集合

### 10.1 联合参数空间与直接评估（无代理模型）

联合输入为 24 维向量 $\mathbf{x} \in [0,1]^{24}$：前 14 维映射到家庭策略参数，后 10 维映射到外部/结构风险参数（失业 hazard 倍率、再就业 hazard 倍率、急性住院 hazard 倍率、慢性病 hazard 倍率、住院费用重尾尺度倍率、护理正式市场价格倍率、权益收益超额偏移、房价超额收益偏移、理赔结算延迟倍率、商业保费附加费率倍率）。每个参数组合 $\mathbf{x}$ 直接在完整非线性数字孪生上用固定共同随机数库和统一初始家庭池模拟（5 年、$S_{\text{scen}}=48$ 条情景路径），输出 4 个结局指标：期望灾难困境率、期望月均急性困境损失、其 $\mathrm{CVaR}_{0.95}$ 以及期望月均福利。不进行线性/多项式代理拟合，避免了代理模型本身截断交互项而扭曲高阶敏感性的缺陷。

### 10.2 Morris 基本效应筛选

生成 $r$ 条轨迹的 Morris 设计（每步仅改变一个参数，步长 $\Delta = 0.2$，参数在 4 水平网格上抽样）。对参数 $j$ 的第 $\ell$ 个基本效应 $EE_{j,\ell} = \frac{f(\mathbf{x}^{(j\text{ after})}) - f(\mathbf{x}^{(j\text{ before})})}{\Delta}$，计算均值 $\mu_j$、绝对均值 $\mu_j^* = \frac{1}{r}\sum_\ell |EE_{j,\ell}|$（衡量总体影响力）与标准差 $\sigma_j$（衡量参数效应的非线性或与其他参数的交互作用）。测试已验证对线性函数 $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$，`mu == w` 且 `mu_star == |w|` 精确成立。

### 10.3 Saltelli/Jansen Sobol 方差分解与数值陷阱防范

设模型输出 $Y = f(X_1,\dots,X_k)$，方差分解 $\operatorname{Var}(Y) = \sum_i V_i + \sum_{i<j} V_{ij} + \dots$。一阶指数 $S_{1,i} = V_i / \operatorname{Var}(Y)$，总效应指数 $ST_i = \frac{\mathbb{E}[\operatorname{Var}(Y \mid X_{\sim i})]}{\operatorname{Var}(Y)}$，满足 $S_{1,i} \le ST_i$，交互方差占比为 $1 - \sum_i S_{1,i}$。

开发自检过程中通过受控 Monte Carlo（500 次独立重复）对比 5 种估计器发现：传统交叉乘积协方差型 $S1$（如 $\text{Cov}(f(A), f(AB_i))/\operatorname{Var}$）方差大、且 24 项共享样本均值误差高度正相关，可导致 $\sum S_1$ 达 2.4 以上；而错误使用互补差方 `1 - (fB-fAB)^2/(2V)` 又会让 `fB - fA` 全参数大波动作为公共常数加到全部 24 个 $S1$ 上。

最终采用的 **(2k+2)N 设计 + 纯局部扰动/差方配对**（单次共同随机数函数评估共 $(2k+2)N$ 组参数组合）：
- 构造 $A, B$ 来自**同一条维度 $2k$ 的加扰 Sobol 序列**的前 $k$ 列与后 $k$ 列（避免两条独立 $k$ 维 Sobol 网一维分层对齐产生如 $-0.75$ 的巨大伪相关）；
- 预筛选 32 个 Owen scramble 种子，选择 $\max_{i,j}(|\operatorname{corr}(A_i, B_j)|, |\operatorname{corr}(A_i, A_j)|, |\operatorname{corr}(B_i, B_j)|)$ 最小者（缓解 Sobol 方向数在 GF(2) 上的线性相关在特定小样本量下造成的固定偏移）；
- $AB_i$：矩阵 $A$ 的第 $i$ 列替换为 $B_i$；$BA_i$：矩阵 $B$ 的第 $i$ 列替换为 $A_i$（对应行序 $[A, B, AB_1..k, BA_1..k]$）：
  - **Saltelli (2010) 局部扰动 $S_1$**：由于 $BA_i$ 与 $A$ 共享全部坐标、只差第 $i$ 个坐标用 $A_i$ 替换 $B_i$（$BA_i = (B_{\sim i}, A_i)$，与 $f(B)$ 只差第 $i$ 列），采用 $f(A)$ 与 $(f(BA_i) - f(B))$ 的样本协方差：
    $$\hat{V}_i = \frac{1}{N}\sum_{n=1}^{N} f(A^{(n)})\big(f(BA_i^{(n)}) - f(B^{(n)})\big) - \bar{f}_A\,\overline{\big(f(BA_i)-f(B)\big)}, \qquad \hat{S}_{1,i} = \frac{\hat{V}_i}{\hat{\operatorname{Var}}(Y)}$$
    因为 $f(BA_i) - f(B)$ 本身只是第 $i$ 个变量的局部变化幅度（正比于 $\sqrt{V_i}$），彻底消除了全参数大波动公共项与 $\mu^2$ 放大；
  - **Jansen (1999) 差方 $ST$**：$f(A)$ 与 $f(AB_i)$ 仅共享 $A_{\sim i}$，故 $\mathbb{E}[(f(A)-f(AB_i))^2] = 2\,\mathbb{E}[\operatorname{Var}(Y \mid X_{\sim i})]$，因此
    $$\hat{ST}_i = \frac{\frac{1}{N}\sum_{n=1}^{N}\big(f(A^{(n)}) - f(AB_i^{(n)})\big)^2}{2\,\hat{\operatorname{Var}}(Y)}$$
    平方差在括号内直接消去均值，无交叉乘积放大。
- **Bootstrap 置信区间**：按行索引同步重采样（同一组随机索引同时抽取 $A, B, AB, BA$ 行，保持每行内部配对结构不变），取 2.5% 与 97.5% 分位数作为 95% 区间。
- **收敛性核验**：同时计算半样本（$N/2$）设计的 ST 与全样本 ST 的 Spearman 秩相关系数，以及 Morris $\mu^*$ 与 Sobol ST 的秩相关；在解析函数 Ishigami 上与 96 点 Gauss–Legendre 张量求积真值 $S_1=[0.31391, 0.44241, 0]$、$ST=[0.55759, 0.44241, 0.24368]$ 对照（实测最大误差 < 0.01）。

### 10.4 结构模型集合与风险调整后悔

将医疗严重程度分布替换为三种模型规格（基准 GPD 拼接尾、纯对数正态薄尾 $\mathrm{LN}(\text{mean}=18{,}000, \text{cv}=1.10)$、极重尾 GPD 拼接 $\xi=0.40$），对 4 个固定候选策略（朴素高提前还贷低缓冲、规划启发式、韧性均衡型、厚自我保险型）评估月均福利与困境率。对每个医疗尾部模型 $s$，策略 $p$ 的福利后悔 $w_{p,s} = \max_{q} W_{q,s} - W_{p,s}$、困境超额 $d_{p,s} = D_{p,s} - \min_q D_{q,s}$。在显式困境影子价格 $\lambda$（元/月）下，跨模型最坏风险调整后悔为：
$$R_{\text{worst}}(p, \lambda) = \max_{s} \big(w_{p,s} + \lambda\, d_{p,s}\big)$$
它是 $\lambda$ 的凸分段线性函数，随 $\lambda$ 增大最优策略发生切换：在只看均值福利（$\lambda=0$）时朴素高提前还贷策略后悔为 0（尽管它导致约 14.7 个百分点的额外困境概率！）；而随着 $\lambda$ 增大，“厚自我保险型”或“韧性均衡型”依次成为风险调整后悔最小者。这从模型集合层面再次证明**仅优化期望货币福利会系统性低估灾难风险尾部**。

---

## 11. 计算复杂度、随机数工程与可复现性保证

1. **向量化家庭状态转移**：一次 NumPy 步进更新整个批次 $n$ 户家庭 × 9 个成员槽位 × 2 个劳动者槽位的全部矩阵，核心运算复杂度为 $O(n \cdot M_{\max})$ 且无 Python 级家庭循环。单进程实测吞吐在约 20 万–39 万“家庭路径·月 / 秒”量级。
2. **CRN 纯度与前缀一致性**：`make_initial_state` 对 frailty 公共冲击、个体冲击、初始健康、初始就业等随机矩阵使用由 `SeedSequence` 派生的**独立子种子流**抽样。由于 C-order 展平的矩阵按行优先排布，第 $i$ 行各列的子流起始位置与批总大小 $n$ 无关，保证任意批大小 $n_1 < n_2$ 的前 $n_1$ 户初始状态逐位完全相同（测试断言严格 `== 0`）。批量评估 `evaluate_joint_unit_sets` 只生成一份基准初始人口池并用 `.take` 按块复制给所有候选参数组，配合相同 `scen_idx` 序列，保证不同候选策略面对**完全相同的健康、工资与资产冲击路径**。
3. **分块与置换不变性**：评估结果与 `sets_per_chunk` 分块大小无关、与候选参数集输入排列顺序等变（实测最大数值差异 `< 1e-9`），保证了多进程并行拆批、断点续跑与样本外复算的数学等价性。
4. **多进程 fork 并行**：24 维 Sobol 涉及 $(2k+2)\times 256 = 12{,}800$ 组参数评估（含半样本核验共 19,200 组），通过 `multiprocessing.get_context("fork")` 的 `Pool` 利用写时复制共享只读孪生对象与情景库，在 8 个工作进程上获得约 **3.8 倍**实际加速；Windows/macOS 无 fork 环境时自动回退到等价顺序路径。
5. **分阶段落盘与断点续跑**：每个实验阶段独立写入 `results/tables/stage_*.json`，重型中间产物（因果潜在结果数据集、HMM 校准、CE 最优策略参数、MILP 单画像解、Sobol 分片原始输出）存入 `results/cache/`（不入库，可用 CLI `--step` 重新生成）。任何阶段重跑都不会因为中断而丢失已完成工作。
6. **GitHub Actions 双层验证**：CI 包含多版本 Python（3.11、3.12）的 pytest 定理与不变量测试套件 + 独立审计 CLI，以及从零开始在干净 Linux 虚拟机上离线运行 `all --mode quick` 全流程（校准 → 仿真 → CE/MPC/MILP/DRO → 因果与政策设计 → Sobol → 图表与 HTML 报告）的清洁室冒烟测试。
