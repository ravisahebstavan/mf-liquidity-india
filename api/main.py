"""
Asynchronous Microstructure Analytics API (FastAPI).
High-performance RESTful service decoupled from Streamlit frontend.
"""
import sys
import json
from pathlib import Path
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
import duckdb
import pandas as pd

def get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / 'data').exists() and (parent / 'src').exists():
            return parent
    return Path('.').resolve()

root_dir = get_repo_root()
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.data.duckdb_engine import get_engine
from src.liquidity.market_impact import calculate_execution_slippage, ANCHOR_ADV_CR

from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

app = FastAPI(
    title="MF Liquidity India Microstructure API",
    version="2.0.0",
    description="High-frequency econometric query engine and execution simulator."
)

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = "default-src 'self'"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        return response

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "https://share.streamlit.io"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class ExecutionRequest(BaseModel):
    ticker: str = Field(default="RELIANCE", description="Asset symbol")
    trade_size_cr: float = Field(default=100.0, ge=0.1, le=10000.0, description="Notional trade in ₹ Cr")
    footprint_pct: float = Field(default=16.8, ge=0.0, le=100.0, description="DII Footprint %")
    participation_rate: float = Field(default=0.10, ge=0.01, le=1.0, description="Target ADV %")

class ExecutionResponse(BaseModel):
    ticker: str
    trade_size_cr: float
    adv_cr: float
    footprint_pct: float
    baseline_slippage_bps: float
    adjusted_slippage_bps: float
    slippage_compression_pct: float
    estimated_execution_cost_lakhs: float
    institutional_depth_savings_lakhs: float
    execution_duration_days: float

@app.get("/health")
def health_check():
    return {"status": "HEALTHY", "engine": "DuckDB/Numba", "version": "2.0.0"}

@app.post("/simulate/execution", response_model=ExecutionResponse)
def simulate_trade_impact(req: ExecutionRequest):
    res = calculate_execution_slippage(
        ticker=req.ticker,
        trade_size_cr=req.trade_size_cr,
        footprint_pct=req.footprint_pct,
        participation_rate=req.participation_rate
    )
    return ExecutionResponse(**res)

@app.get("/data/summary/{ticker}")
def get_ticker_analytics(ticker: str):
    engine = get_engine()
    summ = engine.get_ticker_summary(ticker)
    if not summ:
        raise HTTPException(status_code=404, detail=f"Ticker {ticker} not found in database.")
    return summ

@app.get("/analytics/ml-attribution")
def get_ml_attribution():
    root = get_repo_root()
    p = root / "data" / "final" / "m4_predictive_ml_summary.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "ML summary unavailable"}
