"""
Embedded DuckDB Analytical Query Engine.
Executes vectorized columnar SQL queries directly over Parquet data tables with sub-millisecond latency.
"""
import duckdb
from pathlib import Path
from typing import Optional, List, Dict
import pandas as pd

def get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / 'data').exists() and (parent / 'src').exists():
            return parent
    return Path('.').resolve()

class DuckDBEngine:
    def __init__(self, data_dir: Optional[Path] = None):
        if data_dir is None:
            self.data_dir = get_repo_root() / "data" / "final"
        else:
            self.data_dir = data_dir
        self.con = duckdb.connect(database=":memory:")
        self._register_views()

    def _register_views(self):
        m2_panel = self.data_dir / "m2_monthly_panel.parquet"
        if m2_panel.exists():
            df_m2 = pd.read_parquet(m2_panel)
            self.con.register("monthly_panel", df_m2)
            
        m3_hhi = self.data_dir / "m3_hhi_panel.parquet"
        if m3_hhi.exists():
            df_m3 = pd.read_parquet(m3_hhi)
            self.con.register("hhi_panel", df_m3)
            
        m4_irf = self.data_dir / "m4_dynamics_irf.parquet"
        if m4_irf.exists():
            df_m4 = pd.read_parquet(m4_irf)
            self.con.register("irf_dynamics", df_m4)

    def query(self, sql_query: str, params: Optional[List] = None) -> pd.DataFrame:
        """Execute parameterized vectorized SQL query and return pandas DataFrame."""
        if params:
            return self.con.execute(sql_query, params).df()
        return self.con.execute(sql_query).df()

    def get_ticker_summary(self, ticker: str) -> Dict:
        """Retrieve high-performance aggregate stats for single asset using parameterized query."""
        query_sql = """
        SELECT 
            ticker,
            AVG(mutual_funds_pct) AS avg_mf_pct,
            MAX(mutual_funds_pct) AS max_mf_pct,
            MIN(mutual_funds_pct) AS min_mf_pct,
            AVG(amihud_illiq) AS avg_amihud,
            AVG(corwin_schultz_spread) AS avg_cs_spread,
            AVG(monthly_volume) AS avg_volume
        FROM monthly_panel
        WHERE ticker = ?
        GROUP BY ticker
        """
        df = self.con.execute(query_sql, [ticker]).df()
        if len(df) > 0:
            return df.iloc[0].to_dict()
        return {}

def get_engine() -> DuckDBEngine:
    return DuckDBEngine()
