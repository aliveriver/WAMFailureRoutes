import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
files = ("run_analysis.py", "gate.py", "stage1a_checks.py", "repeated_continuation.py",
         "rerun_r0.py", "driver.py", "analysis.py", "prepare_inputs.py")
for name in files:
    ast.parse((HERE / name).read_text())
print("syntax ok:", len(files), "files")
