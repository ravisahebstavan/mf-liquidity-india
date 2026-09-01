# Mutual Fund Ownership and the Microstructure Transmission of Liquidity: Empirical Evidence from the National Stock Exchange of India (`mf-liquidity-india`)

[![Streamlit Live HUD](https://img.shields.io/badge/Streamlit-Live%20HUD-ff4b4b?logo=streamlit&logoColor=white)](https://mf-liquidity-india-73zjg3o745gdatj5fusrrw.streamlit.app/)
[![CI Pipeline](https://img.shields.io/badge/CI%20Pipeline-13%2F13%20Gates%20Passed-success?logo=githubactions&logoColor=white)](https://github.com/ravisahebstavan/mf-liquidity-india)
[![Security Audit](https://img.shields.io/badge/Security-Zero--Trust%20Audit%20Passed-00f0ff?logo=shield&logoColor=white)](https://github.com/ravisahebstavan/mf-liquidity-india)
[![Python Version](https://img.shields.io/badge/Python-3.11%20Locked-blue?logo=python&logoColor=white)](https://github.com/ravisahebstavan/mf-liquidity-india)
[![Open In Colab: Phase M0](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/00_m0_audit.ipynb)
[![Open In Colab: Phase M1](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/01_m1_pilot.ipynb)
[![Open In Colab: Phase M2](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/02_analysis.ipynb)
[![Open In Colab: Phase M3](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/03_concentration.ipynb)

---

## 1. Executive Summary
This quantitative econometric study evaluates the microstructure transmission of Domestic Institutional Investor (DII) mutual fund flows and equity ownership footprints ($X_{i,t}$) into National Stock Exchange (NSE) order-book liquidity across the **Nifty Large-Cap Anchor Universe** (10 core assets: `LT`, `TCS`, `KOTAKBANK`, `INFY`, `HDFCBANK`, `BHARTIARTL`, `RELIANCE`, `ICICIBANK`, `ITC`, `SBIN`) spanning **2019–2025** ($N = 750$ stock-month observations).

Primary identification implements a step-function alignment incorporating the statutory 21-day SEBI regulatory filing lag (Regulation 31) to strictly eliminate look-ahead bias. Addressing the small-cluster finite-sample problem ($G=10$) via **Restricted Wild Cluster Bootstrap (WCR-Webb)** with $B=99,999$ replications, we document that programmatic mutual fund equity accumulation causally deepens continuous order-book depth and narrows transaction costs.

---

## 2. Empirical Architecture & Phase Progression

```mermaid
graph LR
    M0["Phase M0: Data Quality & Signal<br>00_m0_audit.ipynb"] --> M1["Phase M1: Microstructure Pilot<br>01_m1_pilot.ipynb"]
    M1 --> M2["Phase M2: Footprint & 21-Day Lag<br>02_analysis.ipynb"]
    M2 --> M3["Phase M3: AMC Concentration & Horse Race<br>03_concentration.ipynb"]
    M3 --> M4["Phase M4: 2SLS IV, WCR Bootstrap & Topology<br>app.py | src/analysis/"]
```

### Research Phase Directory:
- **Phase M0 (`notebooks/00_m0_audit.ipynb`):** Complete data quality scorecard, Hodrick-Prescott signal decomposition ($\lambda=129,600$), Tail Risk (VaR/CVaR), and Gate 4 stress spell isolation.
- **Phase M1 (`notebooks/01_m1_pilot.ipynb`):** Stock-level Amihud (2002) Illiquidity ($r = -0.411, p < 0.001$), Corwin-Schultz (2012) bid-ask spread cross-validation ($r = 0.71$), ADF unit-root tests, and cluster-robust panel poolability.
- **Phase M2 (`notebooks/02_analysis.ipynb`):** Institutional ownership footprint ($X$), 21-day SEBI filing lag step-function (zero look-ahead bias), two-way clustered panel OLS with Restricted Wild Cluster Bootstrap (WCR-Webb, $B=99,999$), and Fieller (1954) saturation analysis (unbounded confidence set confirming continuous linear deepening across $X \le 35\%$).
- **Phase M3 (`notebooks/03_concentration.ipynb`):** Granular AMC-level Herfindahl-Hirschman Index ($HHI$) concentration, Top-$N$ concentration ratios ($CR3, CR5$), and econometric horse race panel regressions ($p_{\text{WCR}} = 0.0192$).
- **Phase M4 (Capstone Suite):** Shift-Share Bartik Instrumental Variable 2SLS causal identification ($F = 55.76, \beta_{\text{2SLS}} = -0.2408$), Structural VAR dynamic decay ($t_{1/2} = 3.5\text{ Mo}$), Tri-part placebo battery, Takens persistent homology manifold, and Almgren-Chriss institutional trade execution simulation.

---

## 3. Key Econometric Results

### Primary Panel Regressions ($N = 750$, $G = 10$, May 2019 – July 2025)
$$\ln(Y_{i,t}) = \alpha_i + \beta_1 X_{i,t} + \mathbf{Z}_{i,t}'\boldsymbol{\gamma} + \varepsilon_{i,t}$$

| Model Specification | Dependent Variable ($Y$) | Footprint ($\beta_1$) | Std. Error | $t$-stat | CGM $p$-val | WCR-Webb $p$-val | Within $R^2$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Shift-Share 2SLS (Bartik Causal)** | $\ln(\text{Amihud ILIQ})$ | **-0.2408** | 0.0338 | **-7.13** | < 0.0001 | -- | 0.1775 |
| **Model 1A (Monthly Primary OLS)** | $\ln(\text{Amihud ILIQ})$ | **-0.2534** | 0.0364 | **-6.97** | < 0.0001 | **0.0014** | 0.3785 |
| **Model 2 (Corwin-Schultz Spread)** | $\ln(\text{CS Spread})$ | **-0.1132** | 0.0178 | **-6.35** | < 0.0001 | **0.0012** | 0.3540 |
| **Model 3 (Abdi-Ranaldo Spread)** | $\ln(\text{AR Spread})$ | **-0.1511** | 0.0394 | **-3.83** | 0.0002 | **0.0011** | 0.2812 |
| **Model 4 (AMC HHI Concentration)** | $\ln(\text{Amihud ILIQ})$ | **-0.4869** | 0.1070 | **-4.55** | 0.0014 | **0.0192** | 0.3842 |

*Note: Standard errors two-way clustered by stock and month (Cameron, Gelbach, & Miller, 2011). Restricted Wild Cluster Bootstrap $p$-values calculated under $H_0: \beta_1 = 0$ using Webb (2014) 6-point distribution ($B=99,999$).*

---

## 4. Causal Identification & Robustness Battery

1. **Shift-Share (Bartik) Instrumental Variable:**
   Constructed via $Z_{i,t} = \text{Share}_{i,0} \times \text{SIP\_Flow}_t$ using pre-sample May 2019 baseline allocations.
   - **First-Stage $F$-Statistic:** $55.76$ (clearing the Stock-Yogo threshold of $10.0$).
   - **Causal Elasticity:** $\beta_{\text{2SLS}} = -0.2408$ ($t = -7.13$).
2. **Economic Magnitude & Exact Exponential Translation:**
   - **Baseline Spread:** $51.6\text{ bps}$ (representative anchor equity).
   - **1 pp Shock:** $51.6 \times (1 - e^{-0.1132}) \approx 5.5\text{ bps}$ compression.
   - **$1\sigma$ Move ($7.3\text{ pp}$):** $51.6 \times (1 - e^{-0.1132 \times 7.3}) \approx 29.0\text{ bps}$ ($56.2\%$) spread compression.
3. **Tri-Part Placebo Battery:**
   - **Lead-Ownership Pre-Trends ($\Delta X_{i,t+3}$):** $\beta_{\text{lead}} = -0.0434$ ($t = -0.29, p = 0.77$). Future flows do not predict current liquidity innovations.
   - **FII vs. DII Comparative Horse Race:** $\beta_{\text{DII}} = -0.2354$ ($p_{\text{WCR}} = 0.0041$) vs. $\beta_{\text{FII}} = +0.0409$ ($p_{\text{WCR}} = 0.5758$), confirming domestic retail SIP stickiness drives liquidity deepening.
   - **Permutation Placebo (1,000 Draws):** Null distribution centered at zero (mean $= -0.0006$, std $= 0.0015$). True estimate $\hat{\beta}_1 = -0.2534$ falls at the $0.000\%$ extreme tail ($p_{\text{perm}} < 0.001$).
4. **Non-Linearity & Saturation (Fieller 1954):**
   Quadratic specification yields linear $\hat{\gamma}_1 = -0.3242$ ($p < 0.001$) and curvature $\hat{\gamma}_2 = +0.0018$ ($t = 0.97, p = 0.33$). Inverting the Wald test yields an **unbounded confidence set**, establishing that large-cap equities operate in a continuous linear deepening regime across the observable domain ($X \le 35\%$).

---

## 5. Repository Execution & Verification

### 1. Automated Pipeline Audit (13/13 Gates)
```bash
python scripts/run_pipeline_audit.py
```

### 2. Comprehensive Pytest Test Suite
```bash
pytest -v
```

### 3. Interactive Web HUD (Streamlit & DuckDB)
```bash
streamlit run app.py
```

### 4. Microstructure Analytics REST API (FastAPI)
```bash
uvicorn api.main:app --reload --port 8000
```

### 5. Compile Academic LaTeX Manuscript
```bash
python scripts/generate_latex_paper.py
```

