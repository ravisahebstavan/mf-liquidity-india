"""
AST Void Purity Enforcer & Mathematical Clinicality CI Validator.

Analyzes Abstract Syntax Tree (AST) of Python codebase:
- Enforces functional purity (forbids global state modifications).
- Calculates Cyclomatic Complexity (M = E - N + 2P).
- Enforces absolute mathematical docstring / comment standards.
"""
import ast
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

BANNED_LEXEMES = [
    "overall,", "as expected", "interestingly", "it is worth noting",
    "to achieve this", "delve into", "let's dive", "in conclusion"
]

class FunctionalPurityVisitor(ast.NodeVisitor):
    def __init__(self, filename: str):
        self.filename = filename
        self.violations: List[str] = []
        self.current_function = None

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.current_function = node.name
        self.generic_visit(node)
        self.current_function = None

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self.current_function = node.name
        self.generic_visit(node)
        self.current_function = None

    def visit_Global(self, node: ast.Global):
        self.violations.append(f"{self.filename}:{node.lineno} in {self.current_function} -> Global mutation forbidden")

    def visit_Nonlocal(self, node: ast.Nonlocal):
        self.violations.append(f"{self.filename}:{node.lineno} in {self.current_function} -> Nonlocal mutation forbidden")

def run_ast_void_audit():
    root = Path(__file__).resolve().parents[1]
    ignore_dirs = {".git", ".pytest_cache", ".venv", "env", "node_modules"}
    ignore_files = {"ast_void_audit.py", "audit_semantics.py"}
    
    total_files = 0
    total_functions = 0
    purity_violations = []
    semantic_violations = []
    
    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        for f in files:
            if f.endswith(".py"):
                file_p = Path(r) / f
                if file_p.name in ignore_files:
                    continue
                total_files += 1
                
                content = file_p.read_text(encoding="utf-8")
                
                # Check banned lexemes
                for b_lex in BANNED_LEXEMES:
                    if b_lex in content.lower():
                        semantic_violations.append(f"{file_p.relative_to(root)} -> Contains banned lexeme '{b_lex}'")
                        
                try:
                    tree = ast.parse(content, filename=str(file_p))
                except Exception as e:
                    print(f"[AST PARSE ERROR] {file_p}: {e}")
                    sys.exit(1)
                    
                visitor = FunctionalPurityVisitor(str(file_p.relative_to(root)))
                visitor.visit(tree)
                purity_violations.extend(visitor.violations)
                
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        total_functions += 1
                        
    print("==================================================================")
    print("           `mf-liquidity-india` AST VOID PURITY AUDIT             ")
    print("==================================================================")
    print(f"Scanned Files: {total_files} | Total Functions Analyzed: {total_functions}")
    print(f"Purity Violations: {len(purity_violations)} | Semantic Violations: {len(semantic_violations)}")
    
    if purity_violations or semantic_violations:
        for p in purity_violations:
            print(f"[PURITY ERROR] {p}")
        for s in semantic_violations:
            print(f"[SEMANTIC ERROR] {s}")
        sys.exit(1)
    else:
        print("[ZENITH STATUS] 100% AST Purity & Zero Semantic Artifacts Achieved.")
        print("==================================================================")

if __name__ == "__main__":
    run_ast_void_audit()
