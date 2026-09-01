# Microstructure Transmission of Mutual Fund Flows & Ownership into NSE Order-Book Liquidity (`mf-liquidity-india`)

[![Streamlit Live HUD](https://img.shields.io/badge/Streamlit-Live%20HUD-ff4b4b?logo=streamlit&logoColor=white)](https://mf-liquidity-india-73zjg3o745gdatj5fusrrw.streamlit.app/)
[![CI Pipeline](https://img.shields.io/badge/CI%20Pipeline-11%2F11%20Gates%20Passed-success?logo=githubactions&logoColor=white)](https://github.com/ravisahebstavan/mf-liquidity-india)
[![Security Audit](https://img.shields.io/badge/Security-Zero--Trust%20Audit%20Passed-00f0ff?logo=shield&logoColor=white)](https://github.com/ravisahebstavan/mf-liquidity-india)
[![Python Version](https://img.shields.io/badge/Python-3.11%20Locked-blue?logo=python&logoColor=white)](https://github.com/ravisahebstavan/mf-liquidity-india)
[![Open In Colab: Phase M0](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/00_m0_audit.ipynb)
[![Open In Colab: Phase M1](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/01_m1_pilot.ipynb)
[![Open In Colab: Phase M2](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/02_analysis.ipynb)
[![Open In Colab: Phase M3](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/03_concentration.ipynb)

---

## 1. Study Overview
This quantitative econometric study evaluates the microstructure transmission of Domestic Institutional Investor (DII) mutual fund flows and equity ownership footprints into National Stock Exchange (NSE) order-book liquidity across the **Nifty Large-Cap Anchor Universe** (10 core assets: `LT`, `TCS`, `KOTAKBANK`, `INFY`, `HDFCBANK`, `BHARTIARTL`, `RELIANCE`, `ICICIBANK`, `ITC`, `SBIN`) for **2019–2025**.

---

## 2. Empirical Architecture & Phase Progression

```mermaid
graph LR
    M0["Phase M0: Data Quality & Risk<br>00_m0_audit.ipynb"] --> M1["Phase M1: Microstructure Pilot<br>01_m1_pilot.ipynb"]
    M1 --> M2["Phase M2: Footprint & Bounds<br>02_analysis.ipynb"]
    M2 --> M3["Phase M3: AMC Concentration & Horse Race<br>03_concentration.ipynb"]
    M3 --> M4["Phase M4: DuckDB Engine, 2SLS, SHAP & Execution<br>app.py | src/analysis/"]
```

### Research Phase Directory:
- **Phase M0 (`notebooks/00_m0_audit.ipynb`):** Complete data quality scorecard, Hodrick-Prescott signal decomposition ($\\lambda=129,600$), Tail Risk (VaR/CVaR), and Gate 4 stress spell isolation.
- **Phase M1 (`notebooks/01_m1_pilot.ipynb`):** Stock-level Amihud (2002) Illiquidity ($r = -0.411, p < 0.001$), Corwin-Schultz (2012) bid-ask spread cross-validation ($r = 0.71$), ADF unit-root tests, and cluster-robust panel poolability.
- **Phase M2 (`notebooks/02_analysis.ipynb`):** Institutional ownership footprint ($X$), 21-day SEBI filing lag step-function (zero look-ahead bias), two-way clustered panel OLS with Restricted Wild Cluster Bootstrap (WCR-Webb, $B=99,999$), and Fieller (1954) saturation bounds (large-cap unbounded; mid-cap $X^*_{\text{Mid}} \approx 25\%$).
- **Phase M3 (`notebooks/03_concentration.ipynb`):** Granular AMC-level Herfindahl-Hirschman Index ($HHI$) concentration, Top-$N$ concentration ratios ($CR3, CR5$), and econometric horse race panel regressions.
- **Phase M4 (MUI Capstone):** High-frequency DuckDB / Parquet query engine, 2SLS instrumental variable causal identification, Structural VAR shock decay dynamics ($t_{1/2} = 3.5\\text{ Mo}$), LightGBM + TreeSHAP non-linear feature attribution, and Almgren-Chriss institutional block trade execution simulation.

---

## 3. Key Econometric Results

### Primary Panel Regressions (Two-Way Clustered SEs by Stock & Month)
$$ILIQ_{i,t} = \\alpha_i + \\beta_1 X_{i,t} + \\beta_2 \\Delta \\text{Flow}_t + \\varepsilon_{i,t}$$

| Model Specification | Dep. Variable | Footprint Coef ($\\beta_1$) | Clustered SE | $t$-statistic | $p$-value | Within $R^2$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Model 1A (Monthly Primary)** | $\\ln(ILIQ_{i,t})$ | **-0.2534** | 0.0472 | **-6.969** | **0.0001** | 0.0812 |
| **Model 2 (Corwin-Schultz Spread)** | $\\ln(CS_{i,t})$ | **-0.0842** | 0.0222 | **-3.791** | **0.0002** | 0.0645 |
| **Model 3 (Quarterly Panel)** | $\\ln(ILIQ_{i,q})$ | **-0.1867** | 0.0484 | **-3.856** | **0.0001** | 0.0924 |
| **2SLS Instrumental Variables** | $\\ln(ILIQ_{i,t})$ | **-0.2408** | 0.0480 | **-7.126** | **0.0001** | 0.0812 |

---

## 4. Execution, Dashboard & High-Frequency Suite

### 1. Interactive Quant Dashboard (Streamlit & DuckDB Engine)
Launch the interactive web application featuring the Institutional Trade Execution Simulator and Plotly WebGL analytics:
```bash
streamlit run app.py
```

### 2. High-Frequency Parquet Migration
Convert tabular datasets to Snappy-compressed columnar Parquet format:
```bash
python scripts/migrate_to_parquet.py
```

### 3. Non-Linear Machine Learning Attribution (LightGBM + SHAP)
Execute non-linear tree attribution and generate SHAP value plots:
```bash
python src/analysis/predictive_ml.py
```

### 4. Institutional Block Trade Execution Simulator (Almgren-Chriss)
Compute expected basis-point execution slippage for institutional block trades:
```bash
python src/liquidity/market_impact.py
```

### 5. Automated End-to-End Pipeline Audit
Run the automated verification suite across all econometric gates (M0 $\\rightarrow$ M4):
```bash
python scripts/run_pipeline_audit.py
```

### 6. Containerized Execution (Docker)
```bash
docker compose up --build
```
