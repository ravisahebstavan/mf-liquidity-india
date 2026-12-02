# Mutual Fund Ownership and the Microstructure Transmission of Liquidity: Empirical Evidence from the National Stock Exchange of India (`mf-liquidity-india`)

[![Streamlit Live Dashboard](https://img.shields.io/badge/Streamlit-Live%20Dashboard-ff4b4b?logo=streamlit&logoColor=white)](https://mf-liquidity-india-73zjg3o745gdatj5fusrrw.streamlit.app/)
[![Pipeline Audit](https://img.shields.io/badge/Pipeline%20Audit-22%2F22%20Gates%20Passed-success?logo=githubactions&logoColor=white)](https://github.com/ravisahebstavan/mf-liquidity-india)
[![Security Audit](https://img.shields.io/badge/Security-Bandit%20%26%20Zero--Secret%20Passed-00f0ff?logo=shield&logoColor=white)](https://github.com/ravisahebstavan/mf-liquidity-india)
[![Python Version](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)](https://github.com/ravisahebstavan/mf-liquidity-india)
[![Open In Colab: Phase M0](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/00_m0_audit.ipynb)
[![Open In Colab: Phase M1](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/01_m1_pilot.ipynb)
[![Open In Colab: Phase M2](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/02_analysis.ipynb)
[![Open In Colab: Phase M3](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/03_concentration.ipynb)

---

## 1. Executive Summary
This quantitative econometric study evaluates the microstructure transmission of Domestic Institutional Investor (DII) mutual fund flows and equity ownership footprints ($X_{i,t}$) into National Stock Exchange (NSE) order-book liquidity across the **Nifty Large-Cap Anchor Universe** (10 core equities: `LT`, `TCS`, `KOTAKBANK`, `INFY`, `HDFCBANK`, `BHARTIARTL`, `RELIANCE`, `ICICIBANK`, `ITC`, `SBIN`) spanning **May 2019 – July 2025** ($N = 750$ stock-month observations).

Primary empirical alignment strictly enforces the statutory **21-day SEBI LODR Regulation 31 filing lag** as a step function to eliminate look-ahead bias. Addressing the small-cluster inference setting ($G=10$) via **Restricted Wild Cluster Bootstrap (WCR-Webb)** with $B=99,999$ replications, we document that programmatic domestic mutual fund accumulation is strongly associated with deeper order books and tighter effective bid-ask spreads, with no detectable saturation bound across the observable large-cap domain ($X \le 35\%$).

---

## 2. Empirical Architecture & Phase Progression

```mermaid
graph LR
    M0["Phase M0: Data Quality & Signal<br>00_m0_audit.ipynb"] --> M1["Phase M1: Microstructure Pilot<br>01_m1_pilot.ipynb"]
    M1 --> M2["Phase M2: Footprint & 21-Day Lag<br>02_analysis.ipynb"]
    M2 --> M3["Phase M3: AMC Concentration & Horse Race<br>03_concentration.ipynb"]
    M3 --> M4["Phase M4: VAR Dynamics, WCR Bootstrap & Execution<br>app.py | src/analysis/ | src/liquidity/"]
```

### Research Phase Directory
- **Phase M0 (`notebooks/00_m0_audit.ipynb`):** Data quality scorecard, Ravn-Uhlig monthly Hodrick-Prescott decomposition ($\lambda=129,600$), Tail Risk (VaR/CVaR), and Gate 4 stress spell isolation.
- **Phase M1 (`notebooks/01_m1_pilot.ipynb`):** Stock-level Amihud (2002) Illiquidity ($r = -0.411, p < 0.001$), Corwin-Schultz (2012) bid-ask spread cross-validation, ADF unit-root tests, and cluster-robust panel poolability.
- **Phase M2 (`notebooks/02_analysis.ipynb`):** Institutional ownership footprint ($X$), 21-day SEBI filing lag step-function, two-way clustered panel OLS with Restricted Wild Cluster Bootstrap (WCR-Webb, $B=99,999$), and Fieller (1954) saturation inversion (unbounded confidence set confirming continuous linear deepening across $X \le 35\%$).
- **Phase M3 (`notebooks/03_concentration.ipynb`):** Granular AMC-level Herfindahl-Hirschman Index ($HHI$) concentration, Top-$N$ concentration ratios ($CR3, CR5$), and econometric horse race panel regressions ($p_{\text{WCR}} = 0.0192$).
- **Phase M4 (Microstructure & Theoretical Extensions):** Monthly VAR(2) shock decay dynamics ($t_{1/2} \approx 4.0\text{ Mo}$), tri-part placebo falsification battery, Almgren-Chriss & Fredholm optimal execution, Cont et al. (2023) multi-level OFI, Bouchaud propagator kernels, Hawkes point processes, rough volatility scaling, and Monte Carlo L-VaR.

---

## 3. Key Econometric Results

### Primary Panel Regressions ($N = 750$, $G = 10$, May 2019 – July 2025)
$$\ln(Y_{i,t}) = \alpha_i + \beta_1 X_{i,t} + \mathbf{Z}_{i,t}'\boldsymbol{\gamma} + \varepsilon_{i,t}$$

| Model Specification | Dependent Variable ($Y$) | Footprint ($\beta_1$) | Std. Error | $t$-stat | CGM $p$-val | WCR-Webb $p$-val | Within $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1A (Monthly Primary OLS)** | $\ln(\text{Amihud ILIQ})$ | **-0.2534** | 0.0364 | **-6.97** | < 0.0001 | **0.0014** | 0.3785 |
| **Model 2 (Corwin-Schultz Spread)** | $\ln(\text{CS Spread})$ | **-0.1132** | 0.0178 | **-6.35** | < 0.0001 | **0.0012** | 0.1297 |
| **Model 3 (Abdi-Ranaldo Spread)** | $\ln(\text{AR Spread})$ | **-0.1511** | 0.0394 | **-3.83** | 0.0002 | **0.0011** | 0.2812 |
| **Model 4 (AMC HHI Concentration)** | $\ln(\text{Amihud ILIQ})$ | **-0.4869** | 0.1070 | **-4.55** | 0.0014 | **0.0192** | 0.3842 |

*Note: Standard errors are two-way clustered by stock and month (Cameron, Gelbach, & Miller, 2011). Restricted Wild Cluster Bootstrap $p$-values are computed under $H_0: \beta_1 = 0$ using the Webb (2014) 6-point weight distribution ($B=99,999$ replications). In the absence of an exogenous quasi-experimental instrument, panel estimates are reported transparently as robust observational associations supported by falsification diagnostics.*

---

## 4. Falsification Battery & Robustness

1. **Economic Magnitude & Exact Exponential Translation:**
   - **Baseline Spread:** $51.6\text{ bps}$ (representative anchor equity).
   - **1 pp Footprint Expansion:** $51.6 \times (1 - e^{-0.1132}) \approx 5.5\text{ bps}$ spread compression.
   - **$1\sigma$ Expansion ($7.3\text{ pp}$):** $51.6 \times (1 - e^{-0.1132 \times 7.3}) \approx 29.0\text{ bps}$ ($56.2\%$) spread compression.
2. **Tri-Part Placebo Battery (Atanasov & Black, 2016):**
   - **Lead-Ownership Pre-Trends ($\Delta X_{i,t+3}$):** $\beta_{\text{lead}} = -0.0434$ ($t = -0.29, p = 0.77$). Future accumulation innovations do not predict current liquidity.
   - **FII vs. DII Comparative Horse Race:** $\beta_{\text{DII}} = -0.2354$ ($p_{\text{WCR}} = 0.0041$) vs. $\beta_{\text{FII}} = +0.0409$ ($p_{\text{WCR}} = 0.5758$), isolating sticky domestic SIP capital from pro-cyclical foreign flows.
   - **Permutation Placebo (1,000 Draws):** Empirical null distribution centered at zero (mean $= -0.0006$, std $= 0.0015$). True estimate $\hat{\beta}_1 = -0.2534$ falls in the $0.000\%$ extreme tail ($p_{\text{perm}} < 0.001$).
3. **Non-Linearity & Saturation (Fieller 1954 Inversion):**
   Quadratic specification yields linear $\hat{\gamma}_1 = -0.3242$ ($p < 0.001$) and statistically insignificant curvature $\hat{\gamma}_2 = +0.0018$ ($t = 0.97, p = 0.33$). Inverting the Wald test yields an **unbounded confidence set**, confirming a continuous linear deepening regime across the observable large-cap domain ($X \le 35\%$).
4. **Filter & Estimator Invariance:**
   Elasticity estimates remain stable across raw first-difference flows, Ravn-Uhlig monthly HP filtering ($\lambda = 129,600$), Hamilton (2018) linear projections ($h=24, p=4$), zero-floored Corwin-Schultz spreads, and Abdi-Ranaldo close-high-low spreads ($r = 0.776$).

---

## 5. Self-Sufficient Setup, Execution & Verification

### 1. Environment Installation
```bash
git clone https://github.com/ravisahebstavan/mf-liquidity-india.git
cd mf-liquidity-india
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Automated Verification & Security Suite
```bash
# Run full pytest verification suite (econometrics, microstructure, fuzzing, security)
pytest -v

# Run 22-gate quantitative pipeline audit
python scripts/run_pipeline_audit.py

# Run static security and AST functional purity checks
bandit -r src/ scripts/ app.py api/ -ll -ii
python scripts/ast_purity_audit.py
```

### 3. Interactive Dashboard, REST API & Manuscript Compilation
```bash
# Launch interactive Streamlit & DuckDB research dashboard
streamlit run app.py

# Launch FastAPI microstructure analytics service
uvicorn api.main:app --reload --port 8000

# Regenerate Journal of Finance LaTeX manuscript
python scripts/generate_latex_paper.py
```

### 4. Repository Structure
```text
mf-liquidity-india/
├── api/                 # FastAPI microstructure & execution REST service
├── assets/              # Institutional UI stylesheet (styles.css)
├── ci/                  # CI pipeline configuration (ci.yml)
├── config/              # Centralized parameters & universe configuration
├── data/                # Frozen NSE price, AMFI flow, and SEBI filing panels
├── k8s/                 # Kubernetes deployment & HPA manifests
├── notebooks/           # Reproducible M0–M4 research notebooks
├── reports/             # LaTeX manuscript, executive dossier, exhibits, HTML terminal
├── scripts/             # Pipeline audit, manuscript compiler, AST & semantic validators
├── src/                 # Core econometrics, microstructure, DuckDB, and AES-256 vault
├── terraform/           # AWS ECS Fargate IaC with Secrets Manager integration
└── tests/               # Pytest verification suites (bootstrap, placebos, execution, security)
```
