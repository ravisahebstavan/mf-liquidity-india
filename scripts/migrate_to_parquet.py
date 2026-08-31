"""
Parquet Migration Engine: Converts CSV data stores to Snappy-compressed columnar Parquet tables.
"""
from pathlib import Path
import pandas as pd

def get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / 'data').exists() and (parent / 'src').exists():
            return parent
    return Path('.').resolve()

def migrate_all_to_parquet():
    root = get_repo_root()
    final_dir = root / "data" / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    
    migrated = 0
    for csv_file in final_dir.glob("*.csv"):
        df = pd.read_csv(csv_file)
        pq_file = csv_file.with_suffix(".parquet")
        df.to_parquet(pq_file, compression="snappy", index=False)
        print(f"[PARQUET] Migrated: {csv_file.name} -> {pq_file.name} ({len(df)} rows)")
        migrated += 1
        
    print(f"Migration completed: {migrated} tables converted to columnar Parquet format.")

if __name__ == "__main__":
    migrate_all_to_parquet()
