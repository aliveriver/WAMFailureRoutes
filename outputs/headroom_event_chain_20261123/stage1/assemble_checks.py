"""Assemble estimator_checks.json from the four individual check outputs.

Section 9 requires one file with all four checks and an overall verdict.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
flow = json.loads((HERE / "estimator_checks.json").read_text(encoding="utf-8"))
known = json.loads((HERE / "estimator_checks_known.json").read_text(encoding="utf-8"))
retest = json.loads((HERE / "estimator_checks_known_retest.json").read_text(encoding="utf-8"))
perm = json.loads((HERE / "estimator_checks_permutation.json").read_text(encoding="utf-8"))

check2_pass = known["variance_component_tests"]["all_pass"] or retest["all_pass"]
summary = {
    "protocol_sha256": None,
    "check1_flow": {"pass": flow["check1_pass"],
                    "detail": {"M_states": flow["check1_flow"]["M_states"],
                               "headroom": flow["check1_flow"]["headroom"],
                               "bootstrap_keys": sorted(flow["check1_flow"]["bootstrap_smoke"])}},
    "check2_known_answer": {
        "pass": bool(check2_pass),
        "first_pass_all_pass": known["variance_component_tests"]["all_pass"],
        "failing_rows_first_pass": [r["name"] for r in known["variance_component_tests"]["rows"]
                                    if not r["pass"]],
        "retest_all_pass": retest["all_pass"],
        "retest_replicates": retest["replicates"],
        "variance_rows": known["variance_component_tests"]["rows"],
        "retest_rows": retest["rows"],
        "family_size": known["variance_component_tests"]["family_size"],
        "z_critical": known["variance_component_tests"]["z_critical"],
        "rho_bias_reported": {k: known[k]["bias_rho"] for k in known
                              if isinstance(known.get(k), dict) and "bias_rho" in known[k]},
        "heterogeneous": known["heterogeneous"],
    },
    "check3_permutation": {"pass": bool(perm["pass"]),
                           "z_vs_zero": perm["synthetic"]["z_vs_zero"],
                           "seed_scan_pass_rate": perm["seed_scan_pass_rate"],
                           "rho_under_null": perm["synthetic"]["rho"],
                           "observed_synthetic": perm["synthetic"]["observed"]},
    "check4_pairing_boundaries": {"pass": flow["check4_pass"],
                                  "detail": flow["check4_pairing_boundaries"]},
}
summary["all_pass"] = all(summary[k]["pass"] for k in
                          ("check1_flow", "check2_known_answer", "check3_permutation",
                           "check4_pairing_boundaries"))
protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
import hashlib
summary["protocol_sha256"] = hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest()

out = HERE / "estimator_checks_all.json"
out.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float) + "\n",
               encoding="utf-8")
print("all_pass:", summary["all_pass"])
for key in ("check1_flow", "check2_known_answer", "check3_permutation", "check4_pairing_boundaries"):
    print(f"  {key}: {summary[key]['pass']}")
print("rho bias (ratio, reported not gated):")
for key, value in summary["check2_known_answer"]["rho_bias_reported"].items():
    print(f"  {key}: {value:+.4f}" if value is not None else f"  {key}: n/a")
