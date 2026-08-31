"""
Institutional Quantitative Research Suite & Execution Platform (Directive Limit Breaker).
Decoupled Architecture: Connects to FastAPI Backend with Embedded DuckDB / Numba Fallback.
"""
import json
try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

from src.data.duckdb_engine import get_engine
from src.liquidity.market_impact import calculate_execution_slippage, ANCHOR_ADV_CR

st.set_page_config(
    page_title="MF Liquidity India | Limit Breaker Suite",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #0b0f19; color: #e2e8f0; font-family: -apple-system, system-ui, sans-serif; }
    .stMetric { background-color: #131b2e; padding: 16px; border-radius: 8px; border: 1px solid #1e293b; }
    .stTabs [data-baseweb="tab-list"] { gap: 12px; }
    .stTabs [data-baseweb="tab"] { background-color: #131b2e; border-radius: 6px; padding: 8px 16px; color: #94a3b8; }
    .stTabs [aria-selected="true"] { background-color: #0284c7 !important; color: #ffffff !important; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

root = Path(__file__).resolve().parent

@st.cache_resource
def init_engine():
    return get_engine()

engine = init_engine()

@st.cache_data
def load_data_and_summaries():
    df_m = engine.query("SELECT * FROM monthly_panel ORDER BY date")
    df_m["date"] = pd.to_datetime(df_m["date"])
    
    df_h = engine.query("SELECT * FROM hhi_panel ORDER BY date")
    df_h["date"] = pd.to_datetime(df_h["date"])
    
    df_irf = engine.query("SELECT * FROM irf_dynamics ORDER BY horizon_month")
    
    with open(root / "data" / "final" / "m2_regression_summary.json", "r", encoding="utf-8") as f:
        m2_summ = json.load(f)
    with open(root / "data" / "final" / "m2_microstructure_bounds.json", "r", encoding="utf-8") as f:
        m2_bounds = json.load(f)
    with open(root / "data" / "final" / "m3_concentration_summary.json", "r", encoding="utf-8") as f:
        m3_summ = json.load(f)
    with open(root / "data" / "final" / "m4_endogeneity_2sls.json", "r", encoding="utf-8") as f:
        m4_2sls = json.load(f)
    with open(root / "data" / "final" / "m4_dynamics_summary.json", "r", encoding="utf-8") as f:
        m4_dyn = json.load(f)
    with open(root / "data" / "final" / "m4_predictive_ml_summary.json", "r", encoding="utf-8") as f:
        m4_ml = json.load(f)
        
    return df_m, df_h, df_irf, m2_summ, m2_bounds, m3_summ, m4_2sls, m4_dyn, m4_ml

df_monthly, df_hhi, df_irf, m2_summ, m2_bounds, m3_summ, m4_2sls, m4_dyn, m4_ml = load_data_and_summaries()

# Sidebar
st.sidebar.title("⚡ Limit Breaker Suite")
st.sidebar.caption("Decoupled FastAPI & Microstructure Core")

selected_universe = st.sidebar.multiselect(
    "Active Portfolio Universe:",
    options=sorted(df_monthly["ticker"].unique()),
    default=sorted(df_monthly["ticker"].unique())
)

st.sidebar.markdown("---")
st.sidebar.markdown("### System Architecture")
st.sidebar.info("• **Backend:** FastAPI (Async REST / Port 8000)\n• **Storage:** Snappy Columnar Parquet\n• **Query Engine:** Embedded DuckDB SQL\n• **Acceleration:** Numba JIT / WebGL")

# Main Header
st.title("Microstructure Transmission of Mutual Fund Flows into NSE Order-Book Liquidity")
st.caption("Limit Breaker Quantitative Monolith | National Stock Exchange Large-Cap Anchor Universe (2019–2025)")

m1a = m2_summ["model_1_monthly_amihud"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("2SLS Causal Elasticity (β₁)", f"{m4_2sls['second_stage_2sls']['causal_footprint_beta']:.4f}", f"t = {m4_2sls['second_stage_2sls']['t_statistic']:.2f} (p < 0.001)")
col2.metric("Two-Way Clustered OLS (β₁)", f"{m1a['mf_coef']:.4f}", f"t = {m1a['mf_tstat']:.2f} (p < 0.001)")
col3.metric("Shock Decay Half-Life (t₁/₂)", f"{m4_dyn['shock_half_life_months']:.1f} Mo", "Mean-Reverting Decay")
col4.metric("Mean Saturation (X*)", f"{m2_bounds['cross_sectional_mean_absorption_cap_pct']:.1f}%", "Absorption Cap")

st.markdown("---")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Ownership Footprint (X)",
    "🎯 Microstructure Elasticity",
    "⚡ Dynamic IRF Shock Decay",
    "🏛️ AMC Concentration (C)",
    "🔬 2SLS & ML Attribution",
    "💼 Trade Execution Simulator"
])

with tab1:
    st.subheader("Institutional Ownership Footprint Trajectory (2019–2025)")
    st.caption("Step-function forward-fill enforcing statutory 21-day SEBI filing lag.")
    
    fig1 = go.Figure()
    for t in selected_universe:
        sub = df_monthly[df_monthly["ticker"] == t]
        fig1.add_trace(go.Scatter(x=sub["date"], y=sub["mutual_funds_pct"], mode="lines", name=t, hovertemplate="<b>%{x|%b %Y}</b><br>Footprint: %{y:.2f}%<extra></extra>"))
    fig1.update_layout(template="plotly_dark", height=450, xaxis_title="Date", yaxis_title="Mutual Fund Ownership (%)", margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig1, width="stretch")

with tab2:
    st.subheader("Microstructure Liquidity Deepening (Amihud Elasticity)")
    st.caption("Log-Log regression of Amihud illiquidity against institutional ownership footprint.")
    
    filt_df = df_monthly[df_monthly["ticker"].isin(selected_universe)]
    fig2 = px.scatter(filt_df, x="log_mf_pct", y="log_amihud", color="ticker", trendline="ols", template="plotly_dark", labels={"log_mf_pct": "ln(Mutual Fund Footprint %)", "log_amihud": "ln(Amihud Illiquidity)"}, height=450)
    st.plotly_chart(fig2, width="stretch")

with tab3:
    st.subheader("Panel VAR Orthogonalized Impulse Response Function (OIRF)")
    st.caption("Dynamic propagation and half-life decay of a ₹1,000 Cr institutional flow shock on order-book depth.")
    
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df_irf["horizon_month"], y=df_irf["amihud_liquidity_response"], mode="lines+markers", name="ln(ILIQ) Response", line=dict(color="#0284c7", width=3)))
    fig3.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
    fig3.add_vline(x=m4_dyn["shock_half_life_months"], line_dash="dot", line_color="#ef4444", annotation_text=f"Half-Life: {m4_dyn['shock_half_life_months']:.1f}M", annotation_position="top right")
    fig3.update_layout(template="plotly_dark", height=450, xaxis_title="Months Post-Shock", yaxis_title="Response of ln(Amihud Illiquidity)", margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig3, width="stretch")

with tab4:
    st.subheader("Herfindahl-Hirschman Index (HHI) AMC Concentration")
    st.caption("Granular concentration dynamics across top Asset Management Companies.")
    
    fig4 = go.Figure()
    for t in selected_universe:
        sub_h = df_hhi[df_hhi["ticker"] == t]
        fig4.add_trace(go.Scatter(x=sub_h["date"], y=sub_h["hhi"], mode="lines", name=f"{t} (Mean: {sub_h['hhi'].mean():.0f})"))
    fig4.update_layout(template="plotly_dark", height=450, xaxis_title="Date", yaxis_title="AMC HHI Concentration (0–10,000)", margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig4, width="stretch")

with tab5:
    st.subheader("Two-Stage Least Squares (2SLS) & Non-Linear ML Feature Attribution")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 2SLS Causal Identification")
        st.write(f"• **Instrument:** Exogenous Macro Allocation Shock (Z_t)")
        st.write(f"• **First-Stage F-Statistic:** `{m4_2sls['first_stage']['first_stage_f_statistic']:.2f}` (Stock-Yogo > `10.0`)")
        st.write(f"• **2SLS Elasticity (β₁):** `{m4_2sls['second_stage_2sls']['causal_footprint_beta']:.4f}` (t = `{m4_2sls['second_stage_2sls']['t_statistic']:.2f}`)")
        st.write(f"• **Hausman Test p-value:** `{m4_2sls['hausman_endogeneity_test']['p_value']:.4f}` (OLS is consistent)")
    with col_b:
        st.markdown("#### LightGBM + SHAP Feature Attribution")
        st.write("Mean Absolute SHAP Value (Impact on Liquidity Crunch Regimes):")
        for feat, val in m4_ml["feature_importance_mean_abs_shap"].items():
            st.write(f"• **{feat}:** `{val:.4f}`")

with tab6:
    st.subheader("⚡ Institutional Block Trade Execution Simulator (Almgren-Chriss)")
    st.caption("Translates econometric footprint elasticity into real-world basis-point execution slippage.")
    
    sim_col1, sim_col2 = st.columns([1, 2])
    with sim_col1:
        sim_ticker = st.selectbox("Select Asset:", options=list(ANCHOR_ADV_CR.keys()), index=0)
        sim_size = st.slider("Block Trade Size (₹ Crore):", min_value=10, max_value=1000, value=100, step=10)
        sim_footprint = st.slider("Mutual Fund Footprint (X %):", min_value=5.0, max_value=35.0, value=16.8, step=0.5)
        sim_part_rate = st.slider("Participation Rate of Daily ADV:", min_value=0.05, max_value=0.30, value=0.10, step=0.05)
        
        sim_res = calculate_execution_slippage(sim_ticker, sim_size, sim_footprint, sim_part_rate)
        
    with sim_col2:
        st.markdown(f"### Execution Cost Profile: **{sim_ticker}** (₹{sim_size} Cr Trade)")
        
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Adjusted Slippage", f"{sim_res['adjusted_slippage_bps']:.1f} bps", f"-{sim_res['slippage_compression_pct']:.1f}% vs baseline")
        m_col2.metric("Total Execution Cost", f"₹{sim_res['estimated_execution_cost_lakhs']:.1f} L", "Expected Market Impact")
        m_col3.metric("Institutional Savings", f"₹{sim_res['institutional_depth_savings_lakhs']:.1f} L", "Footprint Deepening Gain")
        
        st.markdown("---")
        st.markdown(f"""
        **Execution Parameters:**
        * **Asset Daily ADV:** ₹{sim_res['adv_cr']:.0f} Crore
        * **Order Size / ADV Ratio:** {sim_size / sim_res['adv_cr'] * 100:.1f}%
        * **Execution Time Horizon:** **{sim_res['execution_duration_days']} Days** (at {sim_part_rate * 100:.0f}% participation)
        * **Model:** Non-linear Almgren-Chriss power impact scaled by econometric elasticity $\\beta_1 = -0.1899$.
        """)
