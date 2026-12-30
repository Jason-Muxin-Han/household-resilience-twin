# Household Resilience Twin — Life-Cycle Financial Resilience Digital Twin

> 🌐 **Language**: **English** | [简体中文](README.zh-CN.md)

[![CI](https://github.com/Jason-Muxin-Han/household-resilience-twin/actions/workflows/ci.yml/badge.svg)](https://github.com/Jason-Muxin-Han/household-resilience-twin/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Pytest-66%20passed-brightgreen)
![Audit](https://img.shields.io/badge/Independent%20Audit-7%2F7%20PASS-brightgreen)

> **In one sentence**: Put the events a family fears most happening at the same time — **job loss, critical illness hospitalization, delayed insurance claim settlement, housing-price swings, floating-rate mortgage repricing, elder care and policy lapse** — inside one auditable monthly stochastic digital twin, then couple it with **regime-switching macro HMMs, extreme value theory, queueing theory, cross-entropy optimization, rolling stochastic MPC, two-stage stochastic MILP, CVaR and distributionally robust optimization (DRO), cross-fitted causal inference and 24-dimensional surrogate-free Sobol sensitivity analysis**. It answers two practical questions simultaneously:
> 1. **For households**: Should money go into cash buffers, mortgage prepayment, insurance, skill training or selling down the home to deleverage? Why do "sound-sounding" personal-finance rules of thumb actively hurt some families?
> 2. **For policymakers**: Under budget limits, application friction and confounded administrative data, should public money fund unemployment benefits, medical out-of-pocket relief, care subsidies or mortgage forbearance — and which households should receive each instrument?

---

## Table of Contents

- [Live Interactive Reports & Visualizations](#live-interactive-reports--visualizations)
- [Why This Matters in Everyday Life](#why-this-matters-in-everyday-life)
- [Headline Results from Real Runs](#headline-results-from-real-runs)
- [System Architecture & Coupling Mechanisms](#system-architecture--coupling-mechanisms)
- [Repository Layout & Module Index](#repository-layout--module-index)
- [Quick Start & Full Reproduction](#quick-start--full-reproduction)
- [Data Provenance & Reproducibility Guarantees](#data-provenance--reproducibility-guarantees)
- [Self-Verification & Bug-Hunt Chronicle](#self-verification--bug-hunt-chronicle)
- [Documentation, Scope & Ethics](#documentation-scope--ethics)

---

## Live Interactive Reports & Visualizations

| Deliverable | English | Chinese (简体中文) |
|---|---|---|
| **Online interactive report (GitHub Pages, live)** | **[https://jason-muxin-han.github.io/household-resilience-twin/](https://jason-muxin-han.github.io/household-resilience-twin/)** | **[https://jason-muxin-han.github.io/household-resilience-twin/zh/](https://jason-muxin-han.github.io/household-resilience-twin/zh/)** |
| **Offline self-contained HTML file** | [`docs/index.html`](docs/index.html) | [`docs/zh/index.html`](docs/zh/index.html) |
| **12 publication-grade figures (PNG)** | [`results/figures/en/`](results/figures/en/) | [`results/figures/`](results/figures/) |
| **README** | `README.md` (this file) | [`README.zh-CN.md`](README.zh-CN.md) |

Both online reports include a **`简体中文` / `English` language-switch button** in the top navigation bar. Each HTML file is **completely self-contained** (all 12 figures and the explorer response grid embedded inline, zero external CDN requests) — you can download it and open it offline by double-clicking in any modern browser.

Each report provides:
- **Interactive Household Policy Explorer**: switch household archetype and medical insurance tier, drag sliders for cash buffer months, mortgage prepayment propensity and voluntary home-sale stress trigger; exact trilinear interpolation over a pre-simulated 4D response grid updates 5-year distress probability, monthly welfare equivalent, foreclosure probability and hardship CVaR95 in real time (client-side JavaScript, verified with Node DOM tests).
- **10 experimental tabs** covering calibration, baseline archetypes, CE & MPC optimization, two-stage MILP and value of information, DRO, causal inference, policy portfolio targeting, global sensitivity and model ensembles, self-verification chronicle, and mathematical equations & ethical boundaries — with sortable/searchable tables and one-click CSV export, plus a light/dark theme toggle.

Regenerate both languages locally:
```bash
python -m resilience_twin figures --lang both   # writes results/figures/ (zh) and results/figures/en/ (en)
python -m resilience_twin report  --lang both   # writes docs/index.html (en) and docs/zh/index.html (zh)
```

---

## Why This Matters in Everyday Life

Most personal-finance or actuarial models treat "having a job", "getting sick", "receiving an insurance payout" and "paying a mortgage" as independent modules: sick workers lose wages proportionally, insurers pay immediately after diagnosis, and unemployment insurance never alters the timing of a home sale. In reality, household financial ruin is rarely a single-point failure — it is a **cascading interaction of risks**:

- **A severe illness** triggers not only large out-of-pocket bills, but also a family member cutting work hours or paying for formal care (income falls *and* care costs rise) → the commercial insurer **approves** the claim, yet claim-system congestion delays **cash settlement** by months → the family bridges the gap with consumer credit or credit cards → the floating-rate mortgage reprices upward → once the cash buffer is exhausted, should the family keep prepaying principal to feel "debt-free", conserve cash, pause prepayments, or **voluntarily sell the home before forced foreclosure**? Different choices lead to radically different outcomes.
- **For policymakers**, does making unemployment benefits more generous always smooth consumption? If short-term cash relief causes households to **delay resolving unsustainable mortgage leverage**, some may later fall into discounted forced foreclosure instead. Is universal "one-size-fits-all" spending better than targeting by income, liquidity and vulnerability? And when administrative data suffer from confounding (households in greatest need are already most likely to experience distress), naive statistical comparisons can conclude **"aid causes poverty"**.

This project stress-tests both the household and policy questions inside one unified, ledger-audited dual-layer digital twin.

---

## Headline Results from Real Runs

Every number below comes directly from persisted JSON artifacts in `results/tables/stage_*.json` produced by the full nonlinear twin (not hand-tuned or cherry-picked).

### 1. Private Policy Optimization: Cross-Entropy (CE) and Rolling MPC Serve Different Strengths

Evaluated over 5 years on **3 independent, unseen scenario banks per archetype (1,152 out-of-sample paths per archetype)** with true worst-5% CVaR95 tail-risk penalties in the objective:

| Archetype | Strategy | Monthly welfare (CNY/mo eq.) | 5-yr catastrophic distress | Paired difference vs planner heuristic [95% bootstrap CI] |
|---|---|---|---|---|
| **High-leverage new-migrant homeowner** (Arch. 3) | **CE global optimization (same contract start)** | 14,091 | **0.87%** | Welfare Δ = −45 [−176, +81] (statistically indistinguishable), **distress Δ = −4.08pp [−5.21, −2.87]** |
| | **Rolling stochastic MPC** | **14,323** | **3.39%** | **Welfare Δ = +187 [+131, +242]**, **distress Δ = −1.56pp [−2.35, −0.69]** |
| | Planner heuristic | 14,136 | 4.95% | Reference |
| | Naive aggressive-prepayment rule | 14,316 | **17.36%** | Distress rate ≈ **20×** that of CE |
| **Gig / informal single parent** (Arch. 2) | **CE global optimization (same contract start)** | **7,781** | **18.49%** | **Welfare Δ = +472 [+400, +551], distress Δ = −5.56pp [−7.03, −4.17] (strict Pareto improvement)** |
| | **Rolling stochastic MPC** | 7,434 | 21.96% | **Welfare Δ = +125 [+95, +157], distress Δ = −2.08pp [−3.04, −1.22]** |
| | Planner heuristic | 7,309 | 24.05% | Reference |
| | Naive rule | 7,461 | 19.79% | CE beats naive on both welfare (+320/mo) and distress point estimate |
| **Urban young first-home family** (Arch. 0) | **CE global optimization** | **26,306** | **0.00%** | **Welfare Δ = +457 [+409, +507]**, distress 0 in both |

![Out-of-sample welfare–catastrophe frontier](results/figures/en/fig05_oos_strategy_frontier.png)

### 2. Why One-Size-Fits-All Financial Advice Hurts: Seven-Archetype Baseline

Over 10 years (1,400 CRN-paired paths per archetype), comparing the **planner heuristic** (cash buffer, insurance first, limited credit draw, low prepayment) with the **naive rule** (aggressive prepayment, small buffer, minimal coverage):

- **High-leverage new-migrant homeowners benefit substantially**: 10-year distress falls from **28.1% to 9.2%** (paired reduction +18.93pp, 95% CI [+16.86, +21.39]), and involuntary foreclosure drops from **25.6% to 5.9%**.
- **The very same planner rule backfires for gig single parents**: distress rises from **27.4% (naive) to 30.7% (planner)** (difference −3.36pp, 95% CI [−4.61, −1.96], significantly negative). Rigid premium commitments combined with self-imposed low credit limits squeeze subsistence liquidity during shocks. The CE optimizer instead finds a different parameter mix (lower prepayment, better-matched liquidity and credit use) that beats both rules.
- **Near-retirement households get over-insured**: both rules already have near-zero catastrophic distress, yet the planner rule pushes premium payments to **16.8%** of after-tax household income (vs 3.4% naive), paying for saturated marginal risk protection.

![Seven-archetype baseline](results/figures/en/fig02_baseline_archetypes.png)

### 3. Surrogate-Free 24D Sobol Sensitivity: Tail Risk Is Not Driven by Insurance Tiers Alone

Direct ANOVA variance decomposition on the full nonlinear twin — **no surrogate model** (14 private decision parameters + 10 external structural risk parameters, Saltelli-2010 local-perturbation S1 + Jansen ST, 8-process fork evaluation):

| Outcome | ΣS1 (first-order share) | ΣST | Half-sample (N/2) ST rank corr. | #1 variance driver (S1 / ST) |
|---|---|---|---|---|
| **Catastrophic distress rate** | 0.800 | 1.265 | 0.965 | **Voluntary home-sale stress trigger** (S1=0.704, ST=0.882) |
| **Hardship loss CVaR95** | 0.874 | 1.489 | 0.958 | **Voluntary home-sale stress trigger** (S1=0.711, ST=0.925) |
| **Monthly welfare equivalent** | 0.972 | 1.140 | 0.988 | **Housing annual excess return shift** (S1=0.818, ST=0.866) |

**Takeaway**: roughly **20% of the variance in catastrophic distress comes from parameter interactions** (`1 − ΣS1 ≈ 0.20`, with `ST − S1` far above first-order shares for leading parameters). One-factor-at-a-time analysis can seriously mislead: **the nonlinear coupling between the housing-exit timing threshold and cash/credit constraints matters far more for tail survival than buying slightly more critical-illness cover**, whereas average 5-year welfare is dominated by the housing-price cycle. Morris screening agrees strongly with Sobol ST (Spearman rank correlation 0.79–0.97 depending on outcome).

### 4. Exact Two-Stage Stochastic MILP: How Much Is Information Worth?

Exact MILP via HiGHS (`mip_gap ≈ 0`) on the additive expected-cost objective satisfies `WS ≤ RP ≤ EEV` and `VSS + EVPI = EEV − WS` with identity residual **`0.0`**:

- **Archetype 3 (high leverage, S=32 scenarios)**: `VSS = 650.7` CNY, `EVPI = 6,456.1` CNY. Component partial EVPI shows that advance knowledge of **medical severity** (4,589 CNY) and the **income-shock distribution** (3,616 CNY) is worth far more than knowing the **interest-rate path** (1,430 CNY) — for fragile households, hedging health and job-loss tails beats trying to predict LPR movements.
- **Archetype 2 (gig single parent, S=28)**: a textbook boundary case with **`VSS = 0` and `EVPI = 610.9 > 0`** (the mean-model first-stage decision is already optimal for the stochastic problem, yet advance knowledge of the realized scenario still has positive value).
- CVaR and chance-constrained MILP variants are solved separately and mapped back into the nonlinear twin for out-of-sample testing, because CVaR is nonlinear in scenario probabilities and does not preserve additive `WS ≤ RP ≤ EEV` identities when naively combined with per-scenario WS solves.

### 5. Distributionally Robust Optimization vs CVaR: Ambiguity Aversion ≠ Risk Aversion

Stress-tested across 4 independent structural stress worlds (job + medical tail double shock, illness & claim backlog crisis, prolonged job loss & credit crunch, extreme medical thick tail):

| Selection criterion | Chosen candidate | Nominal mean loss (CNY/mo) | Mean stress regret | Worst-case stress regret |
|---|---|---|---|---|
| Nominal mean / Nominal CVaR95 / feature-geometry Wasserstein DRO | #7 | **94.8** (best nominal) | 819.1 | **2,573.3** |
| **KL-DRO (ambiguity radius ρ=0.5)** | #6 | 348.6 (higher nominal) | **423.8 (−48%)** | **639.1 (−75%)** |

KL-DRO cuts worst-world regret by nearly three-quarters relative to the nominal optimum; sweeping the KL radius `0 → 0.15 → 0.40 → 0.80` produces a sharp phase transition in the optimal policy (`#7 → #7 → #6 → #20`).

### 6. Causal Inference & Budget-Constrained Policy Targeting: Why Naive Statistics Get the Sign Wrong

Six public policy instruments are simulated inside the twin to generate **all counterfactual potential outcomes for 8,000 households** (exact ground-truth causal effects). Estimators only see heavily confounded observational assignments (fragile households are far more likely to receive aid), repeated over 24 independent assignment draws:

- **Naive unadjusted comparisons** exhibit a bias of **−4.04pp** on medical OOP relief (Option 2; true effect reduces distress by ~0.29pp, yet naive comparison claims it *increases* distress), with **0.04** 95% CI coverage. On the comprehensive package (Option 5), naive bias reaches **−6.29pp** with **0.00** coverage.
- **Cross-fitted generalized AIPW** compresses biases to within `±0.25pp` and achieves **0.92–1.00** empirical 95% CI coverage across all instruments.

Under a **multiple-choice policy portfolio MILP** (12 targeting layers × 6 instruments, take-up friction matrix `U`, non-harm protections, Empirical-Bayes group shrinkage, lexicographic vulnerable-coverage fairness and a uniform **upper-confidence-bound cost budget** for all deployable methods), evaluated on **40% held-out households using ground-truth potential outcomes**:

- At the 40% reference budget, **EB-AIPW causal targeting MILP** achieves a social value PV of **3,501 CNY per household** (+58.2 CNY/mo welfare gain, **100%** vulnerable-group offer coverage, **91.4%** realized budget utilization). The **naive observational MILP** — misled into thinking many instruments do harm — spends only **36.7%** of its budget, covers just **48.8%** of vulnerable households, and delivers only **2,854 CNY/household** social value PV. Under tight budget and UCB cost discipline, the best affordable universal non-targeted policy defaults to status quo (0 PV gain), whereas selective targeting creates positive net value.
- Across the positive budget curve, EB-AIPW beats naive by an average of **+595 PV CNY per household**; all deployable methods achieve **100% holdout budget compliance** (fixing the 107% overspend seen before UCB cost bounds).
- **Limitations reported alongside positive findings**: unshrunk AIPW is very close to EB at the single 40% point (3,504 vs 3,501 PV, but spending slightly more with slightly lower vulnerable coverage); the realized **Price of Fairness is 0** in this parameterization (the unconstrained optimum already covers 100% of vulnerable groups), which cannot be extrapolated to claim fairness and efficiency never conflict in reality.

---

## System Architecture & Coupling Mechanisms

```mermaid
flowchart TB
    subgraph D["Real Public Data Sources (offline snapshots + SHA-256 manifests)"]
        WB["World Bank API<br/>CPI / growth / unemployment / life expectancy / 45q15 / OOP share / PM2.5"]
        FRED["FRED monthly series<br/>CPI YoY / short-term interest rate / USD-CNY exchange rate"]
    end

    subgraph C["Calibration Layer (calibration.py)"]
        HMM["Monthly 4-state Gaussian HMM<br/>Baum-Welch + Dirichlet prior + Hungarian label canonicalization"]
        BR["Ridge-regularized bridge regression<br/>regime shares -> annual growth & unemployment"]
        EVT["Spliced Lognormal-GPD extreme tail<br/>xi ~ 0.34 + bootstrap CI"]
        MT["Gompertz-Makeham life tables<br/>life expectancy error < 0.001 yr"]
        PCAL["Public health coinsurance bisection<br/>matches OOP share = 32.17%"]
    end

    D --> C
    WB --> EVT
    WB --> MT
    FRED --> HMM --> BR
    WB --> BR
    WB --> PCAL

    subgraph S["Common-Random-Number Scenario Bank (scenarios.py)"]
        MC["Markov macro regime paths"]
        COP["Gaussian copula + Student-t fat-tail shocks<br/>correlated job / health / asset factors"]
        LQ["Lindley claim workload backlog queue<br/>ergodic baseline + burst overload episodes"]
    end

    C --> S

    subgraph T["Household Life-Cycle Engine (twin.py, vectorized monthly)"]
        DEM["Demographics & health transitions<br/>chronic / disability / mortality + frailty"]
        LAB["Employment spells, wages, skills<br/>social contributions / cumulative tax / pensions"]
        INS["Commercial underwriting, waiting periods, deductibles/caps<br/>lapses, claim approval vs delayed cash settlement"]
        FIN["Priority cash waterfall alloc_priority<br/>arrears workout / consumer credit / floating mortgage repricing"]
        HOUSE["Voluntary home sale real option vs forced foreclosure<br/>rent / eviction / moving costs"]
        AUD["Dual-ledger audit<br/>cash identity + accrual net worth vs balance sheet"]
        DEM --> LAB --> INS --> FIN --> HOUSE --> AUD
    end

    S --> T
    C --> T

    subgraph M["Decision, Causal & Uncertainty Toolkit (all call the SAME twin.py)"]
        CE["Cross-entropy CE over 14D policies"]
        MPC["Stratified k-means rolling stochastic MPC"]
        MILP["Exact two-stage stochastic MILP<br/>CVaR / chance constraints / VSS / EVPI / partial EVPI"]
        DRO["Wasserstein dual transport LP & KL exponential-tilting DRO"]
        CAU["Cross-fitted AIPW / DR-learner CATE<br/>EB shrinkage + UCB-budget & fairness menu MILP"]
        SOB["Morris + 24D surrogate-free Sobol S1/ST<br/>model-ensemble regret phase diagram"]
    end

    T --> M
    M --> OUT["results/tables/*.json + 12 zh & 12 en PNGs + bilingual HTML reports"]
    AUD --> VER["Independent audit (audit.py) + pytest theorem & invariance suite"]
    T --> VER
```

---

## Repository Layout & Module Index

```text
household-resilience-twin/
├── README.md                         # English README (this file)
├── README.zh-CN.md                   # Chinese README (简体中文)
├── LICENSE                           # MIT License
├── Makefile                          # make test / audit / smoke / reproduce / figures / report
├── pyproject.toml                    # Packaging and pytest configuration
├── requirements.txt                  # Dependency list
├── .github/workflows/ci.yml          # CI: py3.11 & py3.12 pytest+audit, clean-room quick pipeline + bilingual checks
├── src/resilience_twin/
│   ├── config.py                     # All institutional, insurance, tax/social and archetype parameters
│   ├── data.py                       # World Bank / FRED concurrent download, offline snapshots & provenance
│   ├── calibration.py                # Gaussian HMM (Baum-Welch), bridge, GPD EVT, life tables, OOP calibration
│   ├── distributions.py              # Spliced Lognormal-GPD distribution (pdf/cdf/ppf/expected shortfall)
│   ├── queueing.py                   # Lindley backlog, virtual waiting time, M/M/1 P-K, Erlang-C
│   ├── scenarios.py                  # CRN scenario bank (Markov, copula, Student-t, claim queue, stress warps)
│   ├── policies.py                   # 14D policy encoding/decoding, heuristic rules, 6 public policy environments
│   ├── twin.py                       # Core monthly coupled simulation, dual ledger, CRN & fork-parallel interfaces
│   ├── metrics.py                    # Exact CVaR (RU formula), Wilson intervals, Gini, paired bootstrap
│   ├── optimize.py                   # Cross-entropy global policy optimization (CE)
│   ├── mpc.py                        # k-means stratified rolling stochastic MPC
│   ├── stochastic_programming.py     # Two-stage stochastic MILP (EV/CVaR/chance, VSS/EVPI, partial EVPI, OOS mapping)
│   ├── dro.py                        # Wasserstein DRO (dual + primal strong-duality check) & KL DRO
│   ├── causal.py                     # Potential-outcome simulation, cross-fitted AIPW, IPW, ESS, DR-learner
│   ├── policy_design.py              # 12-layer targeting, EB shrinkage, UCB budgets, lexicographic fairness MILP
│   ├── sensitivity.py                # Morris, Saltelli-2010/Jansen Sobol, model ensemble & risk-adjusted regret
│   ├── pipeline.py                   # Modular resumable pipeline (independent stage caching)
│   ├── audit.py                      # Independent cross-verification audit (7 categories)
│   ├── i18n.py                       # Shared Chinese–English label dictionaries
│   ├── figures.py                    # 12-figure generator (supports lang='zh' and lang='en')
│   ├── report.py / report_en.py      # Self-contained bilingual interactive HTML report builder
│   ├── cli.py / __main__.py           # CLI entry points (python -m resilience_twin ...)
├── tests/                            # Unit, theorem, invariance, cross-language and artifact tests
├── scripts/
│   ├── run_all.py                    # Convenience pipeline script
│   └── verify_all.py                 # One-shot compile check + pytest + independent audit
├── data/
│   ├── raw/                          # Raw World Bank / FRED JSON snapshots & provenance manifests (committed)
│   └── processed/                    # Processed CSV indicator tables
├── docs/
│   ├── index.html                    # English self-contained interactive report (GitHub Pages root)
│   ├── zh/index.html                 # Chinese self-contained interactive report (GitHub Pages /zh/)
│   ├── MATHEMATICAL_MODEL.md         # Full 11-chapter mathematical model specification (Chinese)
│   ├── VALIDATION_AND_VERIFICATION.md# Audit metrics and 14 real defect case studies (Chinese)
│   └── ETHICS_AND_LIMITATIONS.md     # Ethical statement, parameter boundaries & limitations (Chinese)
└── results/
    ├── macro_calibration.json        # Macro HMM / EVT / bridge calibration output
    ├── mortality_calibration.json    # Life-table fit parameters and diagnostics
    ├── public_health_calibration.json# Public health OOP share calibration
    ├── tables/                       # All stage JSONs, baseline CSVs, audit JSON (committed)
    └── figures/                      # 12 Chinese figures + figures/en/ with 12 English figures (committed)
```

---

## Quick Start & Full Reproduction

### 1. Environment (Python ≥ 3.11, developed and tested on 3.13 and CI-tested on 3.11/3.12)

Use an isolated virtual environment inside the project directory:

```bash
git clone https://github.com/Jason-Muxin-Han/household-resilience-twin.git
cd household-resilience-twin

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"
```

Dependencies are standard scientific Python libraries: `numpy`, `scipy` (bundles the HiGHS MILP solver), `pandas`, `matplotlib`, `scikit-learn`, plus `pytest` for development.

### 2. One-Command Testing & Independent Audit (runs in seconds)

```bash
pytest -q                                    # Unit, statistical theorem & physical invariance tests (~8 s)
python -m resilience_twin audit              # Independent audit (external balance-sheet recomputation, strong duality, quadrature benchmarks)
python scripts/verify_all.py                 # Compile check + pytest + independent audit in one shot
```

### 3. CLI Stages & Full Reproduction

All commands default to **offline execution** using the bundled `data/raw/` real-data snapshots — no API keys or external network calls required.

| Command | Function | Typical runtime (reference) |
|---|---|---|
| `python -m resilience_twin calibrate` | Re-calibrate monthly HMM, bridge, GPD tail and OOP coinsurance (add `--download` to refresh from live APIs) | <10 s (offline) |
| `python -m resilience_twin baseline` | 10-year baseline across 7 archetypes, prevention ablation and fan-chart data | ~30 s |
| `python -m resilience_twin optimize-ce --arch 3 2 0` | 14D cross-entropy optimization for archetypes 3/2/0 | ~26–60 s |
| `python -m resilience_twin optimize-oos --arch 3` | Single-archetype OOS benchmark (MPC vs CE under two starting protocols vs heuristics) with paired bootstrap CIs | ~15–20 s / archetype |
| `python -m resilience_twin stochastic --arch 3` | Two-stage stochastic MILP (VSS/EVPI, CVaR, chance, partial EVPI, nonlinear OOS test) | ~15–25 s |
| `python -m resilience_twin dro` | Wasserstein / KL DRO stress-world regret analysis | ~15–35 s |
| `python -m resilience_twin causal --r-assignments 24` | Causal benchmark (24 random assignment draws) + DR-learner targeting curves | ~1 s (cached) / ~50 s (uncached) |
| `python -m resilience_twin policy-design` | EB shrinkage + UCB budget + fairness policy menu MILP and holdout evaluation | ~2 s |
| `python -m resilience_twin sensitivity --step all` | 24D Morris + Sobol + model ensemble (8-process fork parallelism by default) | ~60–200 s depending on cores |
| `python -m resilience_twin explorer-grid` | Pre-compute the 4D response grid for the interactive explorer | ~20 s |
| `python -m resilience_twin figures [--lang both\|zh\|en]` | Render 12 figures from persisted JSON (`both` = zh + en sets; default `both`) | ~5–10 s |
| `python -m resilience_twin report [--lang both\|en\|zh]` | Build interactive reports `docs/index.html` (English) and `docs/zh/index.html` (Chinese) | <1 s |

**Resumable chunked Sobol mode** (useful in sandboxed or time-limited environments):
```bash
python -m resilience_twin sensitivity --step morris
python -m resilience_twin sensitivity --step main --part 0   # run parts 0, 1, 2, 3
python -m resilience_twin sensitivity --step half --part 0   # run parts 0, 1
python -m resilience_twin sensitivity --step assemble
```

**Full pipeline and Makefile targets**:
```bash
make smoke       # Clean quick-mode run end-to-end (~3–5 min), produces both reports & both figure sets
make reproduce   # Full-scale formal experiments
make report      # Rebuild both interactive HTML reports
python scripts/run_all.py --mode full
```

> **Parallelism note**: The CLI sets BLAS/OpenMP to single-threaded (`OMP_NUM_THREADS=1`) to avoid thread-scheduling jitter on many small matrix operations, and uses process-level `fork` parallelism across parameter batches for near-linear scaling on multi-core machines. Adjust `n_jobs` in `sensitivity.py` for low-core machines.

---

## Data Provenance & Reproducibility Guarantees

- **Bundled real snapshots**: `data/raw/worldbank_snapshot.json` (98 country-indicator combinations, 1990–2025, zero failed series in the original pull) and `data/raw/fred_monthly_snapshot.json` (China monthly CPI, short-term interest rate and FX) ship with the repository together with fetch timestamps, API URLs and SHA-256 manifests (`provenance_manifest.json`, `fred_provenance_manifest.json`). The independent audit re-hashes these files and verifies them against recorded provenance.
- **Cross-stage causal data identity**: both `stage_causal.json` and `stage_policy_design.json` carry the same `potential_outcomes_dataset_sha256` fingerprint, enforced by a pytest assertion.
- **Zero hand-copied outputs**: figures (`figures.py`) and HTML reports (`report.py` / `report_en.py`) read numbers exclusively from persisted JSON results.
- **Unfiltered negative results**: outcomes that contradict neat narratives — planner rules hurting single parents, DR-learner losing to a simple risk heuristic on some curves, naive rules showing decent average welfare alongside terrible tail distress, and Price of Fairness equal to zero in this calibration — are explicitly reported and visualized.

---

## Self-Verification & Bug-Hunt Chronicle

Quality here rests on **actively attacking the code with independent tests**, not trusting internal accumulators. Self-verification caught and fixed **14 real defects** during development (all documented with before/after metrics in `docs/VALIDATION_AND_VERIFICATION.md` and locked in by regression tests). The most consequential examples:

1. **Inverted CVaR tail fraction (critical mathematical bug)**: `cvar_upper` averaged the top `α·n` observations (top 95%) instead of the worst `(1−α)` tail, breaking monotonicity (`CVaR(0.99) < CVaR(0.95)`) and weakening tail penalties in CE and MPC. Caught by an independent CVaR axiom audit; after fixing to the exact Rockafellar–Uryasev tail order-statistic formula and invalidating affected caches, CE distress for Archetype 3 dropped further from 3.12% to **0.87%**.
2. **MPC welfare halved by wrong annuity denominator**: MPC simulated 60 months but called `_summarize` with default `months_run=120`, dividing a 60-month PV by a 120-month annuity factor. Found by comparing `welfare_pv` and `welfare_monthly_eq`; fixed by deriving elapsed months from `discount_time_years` and passing `T_total` explicitly.
3. **Initial-state sampling broke CRN prefix consistency**: drawing `(n,)` and `(n,9)` sequentially from a single RNG stream made household `i`'s initial health and assets depend on batch size `n`, giving different policy candidates different starting families (an artificial `ΣS1≈1.66` variance artifact). Fixed with per-field `SeedSequence` substreams plus shared initial-pool row replication — prefix, chunk-size and permutation differences are now **strictly 0**.
4. **Three distinct Sobol sampling/estimation traps**: pairing two independent Sobol nets row-by-row (correlation −0.75), algebraic GF(2) direction-number correlations in high dimensions, and a 24-term shared noise offset in complementary squared-difference S1. All were isolated with theory and 500-replication controlled Monte Carlo experiments, leading to screened single-sequence 2k-dimensional Sobol designs with Saltelli-2010 local-perturbation S1 and Jansen ST (Ishigami quadrature error < 0.01).
5. **Phantom foreclosures on debt-free millionaires**: `1e-13` CNY floating-point principal dust combined with `max(due, 1.0)` denominator clamping created fake 100% delinquency flags. Located by tracing pre-foreclosure balance sheets month by month.
6. **Optimizer's curse on policy fiscal cost**: without cost uncertainty bounds, MILP targeted options with downward-biased cost noise and overspent to 107.4% on holdout. Uniform cost UCB (`mean + 1.28·SE`) brought holdout budget compliance to **100%**.

---

## Documentation, Scope & Ethics

> **Language note on deep-dive Markdown docs**: The English online report (Tab 10: *Equations, Scope & Ethics*, plus all 10 experiment tabs) provides a complete English exposition of the equations, methods, results and limitations. The three long-form Markdown technical documents below are currently written in Chinese.

- 📐 **[Mathematical Model Specification (Chinese)](docs/MATHEMATICAL_MODEL.md)**: 11 chapters of derivations corresponding line-by-line to code — HMM/EVT/life-table calibration, Lindley queues, monthly household transitions and budget waterfall, dual-ledger identities, welfare & CVaR, CE/MPC, two-stage stochastic MILP and VSS/EVPI theorems, Wasserstein/KL strong duality and exponential tilting, AIPW/EB/lexicographic-fairness MILP, and Saltelli/Jansen Sobol formulas with parallel CRN engineering.
- ✅ **[Verification & Bug-Hunt Report (Chinese)](docs/VALIDATION_AND_VERIFICATION.md)**: three-layer verification framework, measured residuals and invariance metrics, and all 14 real defect case studies.
- ⚖️ **[Ethics, Scope & Responsible Use (Chinese)](docs/ETHICS_AND_LIMITATIONS.md)**: **Important to read.** Distinguishes parameters calibrated from real public data (macro HMM, OOP share, life expectancy, PM2.5) from behavioral parameters set at plausible orders of magnitude but **not econometrically identified from micro household surveys** (e.g., CFPS/CHFS). Explains why internal causal validity in simulated potential outcomes does not equal external empirical causal validity for real-world policy, and discusses normative shadow prices, discrete-outcome variance decomposition and ambiguity-set geometry.
- **Key scope boundary**: Results are best interpreted as **mechanism directions, relative rankings and sensitivity structures**, not as official actuarial predictions of absolute default probabilities for Chinese households.
- **Disclaimer**: For mathematical modeling methodology research and educational purposes only. Nothing in this repository constitutes financial, insurance, tax, medical or public-policy advice.
- **License**: MIT License.
