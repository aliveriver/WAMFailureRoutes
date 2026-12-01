"""Persistently advance already authorized stages; never restart an unobserved job."""
import json
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT, STORE, dump, log


def observe(name):
    """Terminal guard evidence wins; live /proc identity supports waiting."""
    guard_path = STORE / (name + ".guard.json")
    handle_path = STORE / (name + ".process.json")
    if not handle_path.exists():
        raise RuntimeError("Missing authoritative process handle: " + name)
    handle = json.loads(handle_path.read_text())
    proc = Path("/proc") / str(handle["pid"])
    guard = json.loads(guard_path.read_text()) if guard_path.exists() else {}
    if guard.get("guard_returncode") is not None:
        if guard["guard_returncode"] != 0 or guard.get("returncode") != 0:
            raise RuntimeError(f"{name} ended with error; inspect {guard_path}")
        return True
    if not proc.exists() or (proc / "stat").read_text().split()[2] == "Z":
        # A missing terminal record is a failure to prove success, not permission to restart.
        raise RuntimeError("Process missing without a successful final guard: " + name)
    cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
    if "guard.py" not in cmdline or str(guard_path) not in cmdline:
        raise RuntimeError("PID identity mismatch")
    return False


def wait(name):
    while not observe(name):
        time.sleep(10)


def stage(name, command):
    handle = STORE / (name + ".process.json")
    if not handle.exists():
        subprocess.run([sys.executable, str(ROOT / "launch.py"), "--name", name,
                        "--gpu", "auto", "--", *command], check=True, cwd=ROOT)
    wait(name)


def main():
    log("pipeline_waiting", job="generator195")
    wait("generator195")
    result = json.loads((STORE / "generator_195/result.json").read_text())
    overall = result["eval"]["overall"]
    gate = {
        "generator_steps": result["steps"],
        "change_error_below_copy": overall["change_l1"] < overall["copy_change_l1"],
        "output_valid_and_contracts_passed": json.loads((STORE / "contracts.json").read_text())["passed"],
        "generator_checkpoint": result["checkpoint_sha256"],
        "source": str(STORE / "generator_195/result.json"),
        "eval_used_for": "development quality analysis; no hyperparameter or checkpoint selection",
    }
    gate["passed"] = gate["change_error_below_copy"] and gate["output_valid_and_contracts_passed"]
    dump(STORE / "quality_gate.json", gate)
    log("generator_quality_gate", **gate)
    stage("rgb195", ["cache_rgb.py", "--seed", "195"])
    stage("scores195", ["score.py", "--generator-seed", "195", "--seeds", "195", "196", "197", "--steps", "1000"])
    e3 = json.loads((STORE / "e3.json").read_text())
    e3["generator_quality_gate"] = gate
    e3["interpretation_status"] = ("eligible_for_pathway_comparison" if gate["passed"]
                                    else "generation_insufficient_predicted_routes_diagnostic_only")
    dump(STORE / "e3.json", e3)
    dump(STORE / "pipeline.json", {
        "status": "scheduled_stages_complete", "quality_gate": gate,
        "remaining": "independent result review, RGB inspection, sufficient-training assessment, FACT conditional inference, documentation and final integrity audit"})
    log("pipeline_scheduled_stages_complete", quality_gate_passed=gate["passed"])


if __name__ == "__main__":
    main()
