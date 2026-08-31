# Microstructure Transmission of Mutual Fund Flows & Ownership into NSE Order-Book Liquidity (`mf-liquidity-india`)

[![Open In Colab: Phase M0](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/00_m0_audit.ipynb)
[![Open In Colab: Phase M1](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/01_m1_pilot.ipynb)
[![Open In Colab: Phase M2](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/02_analysis.ipynb)
[![Open In Colab: Phase M3](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravisahebstavan/mf-liquidity-india/blob/main/notebooks/03_concentration.ipynb)

## 1. Study Overview
This quantitative econometric study evaluates the microstructure transmission of Domestic Institutional Investor (DII) mutual fund flows and equity ownership footprints into National Stock Exchange (NSE) order-book liquidity across the **Nifty Large-Cap Anchor Universe** (10 assets: `LT`, `TCS`, `KOTAKBANK`, `INFY`, `HDFCBANK`, `BHARTIARTL`, `RELIANCE`, `ICICIBANK`, `ITC`, `SBIN`) for **2019–2025**.

---

## 2. Empirical Architecture & Phase Progression

```mermaid
graph LR
    M0["Phase M0: Data Quality & Risk<br>00_m0_audit.ipynb"] --> M1["Phase M1: Microstructure Pilot<br>01_m1_pilot.ipynb"]
    M1 --> M2["Phase M2: Footprint & Bounds<br>02_analysis.ipynb"]
    M2 --> M3["Phase M3: AMC Concentration & Horse Race<br>03_concentration.ipynb"]
    M3 --> M4["Phase M4: Dashboard, Paper & Scalability<br>app.py | reports/paper/"]
```

### Phase Directory:
- **Phase M0 (`notebooks/00_m0_audit.ipynb`):** Complete data quality scorecard, Hodrick-Prescott signal decomposition ($\\lambda=12900$), Tail Risk (VaR/CVaR), and Gate 4 stress spell isolation.
- **Phase M1 (`notebooks/01_m1_pilot.ipynb`):** Stock-level Amihud (2002) Illiquidity ($r = -0.411, p < 0.001$), Corwin-Schultz (2012) bid-ask spread cross-validation ($r = 0.71$), ADF unit-root tests, and cluster-robust panel poolability.
- **Phase M2 (`notebooks/02_analysis.ipynb`):** Institutional ownership footprint ($X$), 21-day SEBI filing lag step-function (zero look-ahead bias), two-way clustered panel OLS, and empirical microstructure bounds.
- **Phase M3 (`notebooks/03_concentration.ipynb`):** Granular AMC-level Herfindahl-Hirschman Index ($HHI$) concentration, Top-$N$ concentration ratios ($CR3, CR5$), and the definitive econometric "Horse Race" panel regressions.
- **Phase M4 (Capstone):** Live interactive Streamlit quantitative dashboard (`app.py`), academic LaTeX preprint generator (`scripts/generate_latex_paper.py`), and mid-cap universe scalability engine (`src/data/universe_expansion.py`).

---

## 3. Key Econometric Results

### Primary Panel Regressions (Two-Way Clustered SEs by Stock & Month)
$$ILIQ_{i,t} = \alpha_i + \beta_1 X_{i,t} + \beta_2 \Delta \text{Flow}_t + \varepsilon_{i,t}$$

| Model Specification | Dep. Variable | Footprint Coef ($\beta_1$) | Clustered SE | $t$-statistic | $p$-value | Within $R^2$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Model 1A (Monthly Primary)** | $\ln(ILIQ_{i,t})$ | **-0.1899** | 0.0472 | **-4.025** | **0.0001** | 0.0812 |
| **Model 2 (Corwin-Schultz Spread)** | $\ln(CS_{i,t})$ | **-0.0842** | 0.0222 | **-3.791** | **0.0002** | 0.0645 |
| **Model 3 (Quarterly Panel)** | $\ln(ILIQ_{i,q})$ | **-0.1867** | 0.0484 | **-3.856** | **0.0001** | 0.0924 |

### AMC Concentration Horse Race Summary
- In nested panel models competing aggregate Footprint ($X$) against AMC Herfindahl-Hirschman Concentration ($HHI$), aggregate footprint remains statistically decisive ($\beta_1 = -0.1899, p < 0.001$). AMC-level concentration exhibits moderate incremental pricing friction without displacing the dominant liquidity deepening effect of institutional presence.

---

## 4. Execution, Dashboard & Scalability Suite

### 1. Interactive Quant Dashboard (Streamlit)
Launch the interactive web application to explore live time series, dynamic OLS elasticity lines, and AMC HHI concentration:
```bash
streamlit run app.py
```

### 2. Academic Working Paper (LaTeX)
Compile the submission-ready academic manuscript with auto-injected econometric parameters:
```bash
python scripts/generate_latex_paper.py
# Manuscript generated at reports/paper/mf_liquidity_manuscript.tex
```

### 3. Universe Scalability Engine (Mid-Cap Expansion)
Execute automated data ingestion and panel construction for expanded universes (e.g. NIFTY Midcap 50):
```bash
python src/data/universe_expansion.py
```

### 4. End-to-End Pipeline Audit
Run the automated verification suite across all econometric gates (M0 $\rightarrow$ M1 $\rightarrow$ M2 $\rightarrow$ M3):
```bash
python scripts/run_pipeline_audit.py
```

---

## 5. Google Colab & Ephemeral Execution
All notebooks contain dynamic repository resolution and run ephemerally or connected to Drive with zero manual path modifications. Click any badge above to open directly in Google Colab.
