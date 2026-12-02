import os
import sys
import re
import io
import pytest
from pathlib import Path
import pandas as pd
import duckdb

def get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / 'data').exists() and (parent / 'src').exists():
            return parent
    return Path('.').resolve()

repo_root = get_repo_root()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

def test_no_hardcoded_secrets_in_source():
    """Verify zero unencrypted tokens, private keys, or hardcoded credentials across code, IaC, and configs."""
    secret_patterns = [
        (r"ghp_[A-Za-z0-9_]{36,}", "GitHub PAT Classic"),
        (r"github_pat_[A-Za-z0-9_]{82,}", "GitHub Fine-Grained PAT"),
        (r"AIza[0-9A-Za-z-_]{35}", "Google API Key"),
        (r"AKIA[0-9A-Z]{16}", "AWS Access Key ID"),
        (r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----", "Private Key Header"),
        (r'name\s*=\s*"VAULT_KEY"\s*\r?\n\s*value\s*=\s*"[^"]+"', "Hardcoded Terraform VAULT_KEY"),
    ]
    
    ignore_dirs = {".git", ".pytest_cache", ".venv", "env", "node_modules"}
    text_exts = {".py", ".tf", ".tfvars", ".toml", ".yaml", ".yml", ".json", ".md", ".tex", ".txt", ".html", ".css", ".js", ".sh", ".cfg", ".ini"}
    
    leaks = []
    for r, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        for f in files:
            p = Path(r) / f
            if p.suffix.lower() in text_exts or p.name in {"Dockerfile"}:
                content = p.read_text(encoding="utf-8", errors="ignore")
                for pattern, name in secret_patterns:
                    if re.search(pattern, content):
                        leaks.append(f"{p.relative_to(repo_root)}: {name}")
                        
    assert len(leaks) == 0, f"Found secrets in source: {leaks}"

def test_no_local_machine_paths_leaked():
    """Verify zero local developer filesystem paths leak into source, notebooks, IaC, or reports."""
    path_patterns = [
        (r"C:(?:\\\\|\\|/)Users(?:\\\\|\\|/)", "Windows User Directory Path"),
        (r"gstatic\.com/antigravity", "Internal Tooling CDN URL"),
        (r"\.gemini(?:\\\\|\\|/)antigravity", "Local Agent Scratch Path"),
    ]
    ignore_dirs = {".git", ".pytest_cache", ".venv", "env", "node_modules"}
    ignore_files = {"test_security_audit.py"}
    text_exts = {".py", ".tf", ".toml", ".yaml", ".yml", ".json", ".md", ".tex", ".html", ".css", ".js", ".ipynb"}

    leaks = []
    for r, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        for f in files:
            if f in ignore_files:
                continue
            p = Path(r) / f
            if p.suffix.lower() in text_exts:
                content = p.read_text(encoding="utf-8", errors="ignore")
                for pattern, name in path_patterns:
                    if re.search(pattern, content, re.IGNORECASE):
                        leaks.append(f"{p.relative_to(repo_root)}: {name}")

    assert len(leaks) == 0, f"Found leaked local paths or internal URLs: {leaks}"

def test_crypto_vault_memory_only_isolation(tmp_path):
    """Verify AES-256 vault decrypts strictly into RAM buffer without disk side effects."""
    from src.security.crypto_vault import encrypt_parquet_file, decrypt_parquet_to_memory
    
    # Create sample DataFrame
    df_sample = pd.DataFrame({"col_a": [1.0, 2.0, 3.0], "col_b": ["x", "y", "z"]})
    plain_file = tmp_path / "test_data.parquet"
    df_sample.to_parquet(plain_file)
    
    # Encrypt
    enc_file = encrypt_parquet_file(plain_file)
    assert enc_file.exists()
    
    # Decrypt to RAM
    ram_buf = decrypt_parquet_to_memory(enc_file)
    assert isinstance(ram_buf, io.BytesIO)
    
    df_decrypted = pd.read_parquet(ram_buf)
    pd.testing.assert_frame_equal(df_sample, df_decrypted)

def test_duckdb_parameterized_injection_resistance():
    """Verify DuckDB query engine handles adversarial input safely via parameterization."""
    from src.data.duckdb_engine import DuckDBEngine
    
    engine = DuckDBEngine()
    
    # Inject adversarial SQL payload
    malicious_ticker = "RELIANCE' OR '1'='1"
    summary = engine.get_ticker_summary(malicious_ticker)
    
    # Because query is parameterized (WHERE ticker = ?), malicious ticker returns empty dict, NOT entire database
    assert summary == {}

def test_streamlit_security_config():
    """Verify Streamlit configuration enforces XSRF protection and telemetry lockdown."""
    config_path = repo_root / ".streamlit" / "config.toml"
    assert config_path.exists()
    
    content = config_path.read_text(encoding="utf-8")
    assert "enableXsrfProtection = true" in content
    assert "gatherUsageStats = false" in content
    assert "headless = true" in content
