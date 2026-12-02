"""
Semantic Anti-AI CI Validator & Lexical Hygiene Enforcement Engine.

Scans repository for forbidden conversational markers and generic transitional prose.
Fails build with non-zero exit code upon detection.
"""
import os
import sys
import re
from pathlib import Path
from typing import List, Tuple

FORBIDDEN_PATTERNS = [
    r"let'?s dive into",
    r"as we can see",
    r"here is a breakdown",
    r"in conclusion",
    r"furthermore",
    r"delve into",
    r"seamlessly",
    r"crucial aspect",
    r"tapestry of",
    r"simply put",
    r"it is worth noting",
    r"delve deeper",
    r"at the end of the day",
    r"game-changer"
]

def scan_file_for_semantics(file_path: Path) -> List[Tuple[int, str, str]]:
    violations = []
    try:
        lines = file_path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return violations
        
    for idx, line in enumerate(lines, 1):
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, line, re.IGNORECASE):
                violations.append((idx, pat, line.strip()))
    return violations

def run_semantic_audit():
    root = Path(__file__).resolve().parents[1]
    target_extensions = [".py", ".md", ".tex"]
    ignore_folder_names = {".git", ".pytest_cache", ".venv", "env", "node_modules"}
    
    total_violations = 0
    scanned_files = 0
    
    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ignore_folder_names]
        for f_name in files:
            if any(f_name.endswith(ext) for ext in target_extensions):
                if f_name in {"audit_semantics.py", "ast_purity_audit.py"}:
                    continue
                file_p = Path(r) / f_name
                scanned_files += 1
                v_list = scan_file_for_semantics(file_p)
                if v_list:
                    for line_no, pat, matched_line in v_list:
                        print(f"[SEMANTIC VIOLATION] {file_p.relative_to(root)}:{line_no} -> Match: '{pat}' in: {matched_line}")
                        total_violations += 1
                        
    print(f"\nScanned {scanned_files} files across repository. Total Semantic Violations: {total_violations}")
    if total_violations > 0:
        print("[FATAL] Semantic audit failed. Purge all conversational artifacts.")
        sys.exit(1)
    else:
        print("[SUCCESS] Zero AI semantic artifacts detected across all files. Pure institutional prose.")

if __name__ == "__main__":
    run_semantic_audit()
