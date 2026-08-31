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
            self.con.execute(f"CREATE VIEW IF NOT EXISTS monthly_panel AS SELECT * FROM read_parquet('{m2_panel.as_posix()}')")
            
        m3_hhi = self.data_dir / "m3_hhi_panel.parquet"
        if m3_hhi.exists():
            self.con.execute(f"CREATE VIEW IF NOT EXISTS hhi_panel AS SELECT * FROM read_parquet('{m3_hhi.as_posix()}')")
            
        m4_irf = self.data_dir / "m4_dynamics_irf.parquet"
        if m4_irf.exists():
            self.con.execute(f"CREATE VIEW IF NOT EXISTS irf_dynamics AS SELECT * FROM read_parquet('{m4_irf.as_posix()}')")

    def query(self, sql_query: str) -> pd.DataFrame:
        """Execute vectorized SQL query and return pandas DataFrame."""
        return self.con.execute(sql_query).df()

    def get_ticker_summary(self, ticker: str) -> Dict:
        """Retrieve high-performance aggregate stats for single asset."""
        query_sql = f"""
        SELECT 
            ticker,
            AVG(mutual_funds_pct) AS avg_mf_pct,
            MAX(mutual_funds_pct) AS max_mf_pct,
            MIN(mutual_funds_pct) AS min_mf_pct,
            AVG(amihud_illiq) AS avg_amihud,
            AVG(corwin_schultz_spread) AS avg_cs_spread,
            AVG(monthly_volume) AS avg_volume
        FROM monthly_panel
        WHERE ticker = '{ticker}'
        GROUP BY ticker
        """
        df = self.con.execute(query_sql).df()
        if len(df) > 0:
            return df.iloc[0].to_dict()
        return {}

def get_engine() -> DuckDBEngine:
    return DuckDBEngine()
