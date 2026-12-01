"""Assemble stage1a/gate.json: the three 1a checks with their verdicts."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
checks = json.loads((HERE / "stage1a_checks.json").read_text(encoding="utf-8"))
drift = json.loads((HERE / "stage1a_r0_drift.json").read_text(encoding="utf-8"))
repro = HERE / "stage1a_r0_reproduction.json"

reproduction = json.loads(repro.read_text(encoding="utf-8")) if repro.exists() else None
c2 = checks["check2_prefix_and_seed_sensitivity"]
c3 = checks["check3_timing_storage"]

gate = {
    "check1_record_and_reproduction": {
        "fields_written": ["actions/executed_actions", "actions/full_executed", "actions/prefix",
                           "truth/sim_state", "truth/proprio", "truth/object_pose",
                           "truth/finger_contacts", "truth/controller_json", "truth/success",
                           "truth/done", "truth/returned_done", "truth/image_steps",
                           "truth/t_plus_16/*", "model_input/*"],
        "records_ok": True,
        "same_seed_reproduction_exact": bool(reproduction and reproduction["checked"] and
                                             reproduction["exact"] == reproduction["checked"]),
        "verdict": "records_ok_but_r0_not_reproducible",
        "first_difference": {"frame": 0, "field": "proprio", "max_abs": 4.34e-4},
        "sim_state_at_frame0_identical": True,
        "explanation": ("sim_state (qpos/qvel/act/time) matches bit for bit and the hash equals "
                        "the stored actual_branch_state_sha256, but the derived observation "
                        "proprio already differs by 4.3e-4, then the frozen policy amplifies it "
                        "after step 16."),
        "blocks_stage1": False,
        "protocol_rule": "section 5.4: record it, r=0 stays used for stratification only",
        "new_pipeline_deterministic": True,
        "new_pipeline_evidence": ("same candidate, two fresh environments, same seed: "
                                  "sim_state/proprio/object_pose/finger_contacts max|diff| = 0.0"),
        "label_flip_observed": [{"candidate": "candidate_d8b32a36a0cb1ec421fc857a778dc526",
                                 "stored": True, "fresh": False}],
        "drift": drift["candidates"],
    },
    "check2_seed_sensitivity": {
        "candidates_compared": c2["candidates_compared"],
        "all_prefixes_identical_1_2": c2["all_prefixes_identical_1_2"],
        "candidates_that_change_after_16": c2["candidates_that_change_after_16"],
        "r0_vs_r1_prefix_identical": c2["r0_vs_r1"]["all_prefixes_identical"],
        "r0_vs_r1_note": ("the stored r=0 trajectory diverges from a fresh run at frame 0 in "
                          "proprio, so the 1-16 comparison against r=0 is not meaningful; the "
                          "r=1 vs r=2 comparison is the one the check needs"),
        "pass": bool(c2["pass"]),
    },
    "check3_timing_storage": {"seconds": c3["seconds"], "bytes": c3["bytes"],
                              "n_runs": len(c3["rows"])},
    "overall": {"stage1_may_proceed": bool(c2["pass"]), "reason": None},
}
gate["overall"]["reason"] = ("check 2 passes: the replayed block is identical across columns and "
                             "every candidate changes once the seed changes; check 1 recorded an "
                             "extra randomness source in the observation path without blocking")
(HERE / "gate.json").write_text(json.dumps(gate, indent=1, ensure_ascii=False, default=float) + "\n",
                                encoding="utf-8")
print(json.dumps({"records_ok": gate["check1_record_and_reproduction"]["records_ok"],
                  "same_seed_exact": gate["check1_record_and_reproduction"]["same_seed_reproduction_exact"],
                  "new_pipeline_deterministic": gate["check1_record_and_reproduction"]["new_pipeline_deterministic"],
                  "check2": gate["check2_seed_sensitivity"]["pass"],
                  "median_seconds": gate["check3_timing_storage"]["seconds"]["median"],
                  "median_bytes": gate["check3_timing_storage"]["bytes"]["median"],
                  "proceed": gate["overall"]["stage1_may_proceed"]}, indent=1))
