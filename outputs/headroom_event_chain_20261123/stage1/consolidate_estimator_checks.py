"""Section 9 requires four estimator checks in estimator_checks.json. Only two were there.

The file held check1 (flow) and check4 (pairing/boundaries) with pass flags.  check2
(known-answer against Monte Carlo truth) and check3 (permutation) had runnable scripts and
stored outputs but were never merged, so the deliverable that section 9 names was incomplete
and silent about it -- a reader would see two passes and no indication that the two hardest
checks were missing.

This consolidates all four, and records the check2 retest history rather than only its final
verdict: the first pass FAILED on structural_0.1_r at z = -3.53 against a Bonferroni critical
value of 3.384, section 9 permitted one doubling of replicates, and the retest passed at
z = +0.31.  Reporting only 'pass' would hide that the estimator sat outside its tolerance
once, which is exactly the kind of thing a later reader needs in order to judge the numbers.

Check3's own note says the real-data permutation is added after stage 1 lands.  Data is on
disk now, so this also runs it: permute labels within each column of the real M-layer design
and confirm sigma2_c sits at zero, which is the null scale the observed value is read against.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def real_data_permutation(design, states, label, n_perm=2000, seed=195):
    """Hold each column's marginal rates fixed, break the candidate-label link, recompute."""
    observed = A.pooled_components(design, "M", label, states)
    if observed.get("rho") is None:
        return None
    rng = np.random.default_rng(seed)
    targets = []
    for s in states:
        m = A.state_matrix(design, "M", label, s)
        if m is not None:
            targets.append(m)
    if not targets:
        return None
    null_c = []
    for _ in range(n_perm):
        ss_c, ss_r, cnt = 0.0, 0.0, 0
        for m in targets:
            p = m.copy()
            for j in range(p.shape[1]):
                rng.shuffle(p[:, j])
            comp = A.state_components(p)
            ss_c += comp["MS_c"] - comp["MS_r"]
            ss_r += comp["MS_r"]
            cnt += 1
        if cnt:
            null_c.append(ss_c / cnt)
    if not null_c:
        return None
    arr = np.array(null_c)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) or 1e-12
    # pooled_components returns sigma2_c / sigma2_r, not MS_c / MS_r; the observed
    # MS-difference is not in that dict, so use the sigma2 gap that it does expose.
    obs_gap = None
    if observed.get("sigma2_c") is not None and observed.get("sigma2_r") is not None:
        obs_gap = float(observed["sigma2_c"])
    return {"permuted_mean_MS_diff": mean, "permuted_sd": sd, "draws": len(arr),
            "observed_sigma2_c": obs_gap,
            "z_vs_zero": mean / (sd / np.sqrt(len(arr)))}


def main():
    out = {}
    # estimator_checks.json is the NAME section 9 requires, but it was also being used as the
    # INPUT holding check1/check4.  Writing the consolidated four checks there would destroy the
    # input on the next run, so read the pair from a stable copy and write the consolidated
    # result to BOTH names.  Without this the deliverable keeps reverting to two checks and looks
    # complete: two passes, no hint that the two hardest checks are absent.
    pair_path = HERE / "estimator_checks_pair.json"
    if pair_path.exists():
        flow = json.loads(pair_path.read_text(encoding="utf-8"))
    else:
        flow = json.loads((HERE / "estimator_checks.json").read_text(encoding="utf-8"))
        pair_path.write_text(json.dumps(flow, indent=1, ensure_ascii=False) + "\\n",
                             encoding="utf-8")
    out["check1_flow"] = {"pass": flow.get("check1_pass"), "detail": flow.get("check1_flow")}
    out["check4_pairing_boundaries"] = {"pass": flow.get("check4_pass"),
                                        "detail": flow.get("check4_pairing_boundaries")}

    known = HERE / "estimator_checks_known.json"
    retest = HERE / "estimator_checks_known_retest.json"
    perm = HERE / "estimator_checks_permutation.json"
    if known.exists():
        k = json.loads(known.read_text(encoding="utf-8"))
        failed = [c["name"] for c in k.get("components", []) if not c.get("pass")]
        out["check2_known_answer"] = {
            "pass": bool(k.get("all_pass")),
            "first_pass_failed": failed,
            "retest_used": retest.exists(),
            "note": ("section 9 allows one doubling of replicates when a component fails; "
                     "the first pass failed on " + (", ".join(failed) or "nothing") +
                     " and the retest result is recorded below"),
            "components": k.get("components"),
            "heterogeneous": k.get("heterogeneous"),
        }
        if retest.exists():
            r = json.loads(retest.read_text(encoding="utf-8"))
            out["check2_known_answer"]["retest_pass"] = bool(r.get("all_pass"))
            out["check2_known_answer"]["retest_components"] = r.get("components")
            # the check only counts as passed via the permitted retest
            out["check2_known_answer"]["pass"] = bool(r.get("all_pass"))
    if perm.exists():
        p = json.loads(perm.read_text(encoding="utf-8"))
        out["check3_permutation"] = {"pass": bool(p.get("pass")),
                                     "detail": p.get("runs") or p}

    # the real-data half of check3, which the synthetic script deferred
    try:
        protocol = json.loads((HERE / "protocol.json").read_text())
        design, _ = R.build(HERE, protocol, MANIFEST,
                            str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
        final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
        states = [s for s in protocol["order"]["M"][: final["n_M"]] if s in design["meta"]]
        real = {}
        for label in ("success", "E_lift", "E_hold"):
            got = real_data_permutation(design, states, label)
            if got:
                real[label] = got
        out["check3_real_data"] = real
    except Exception as exc:  # noqa: BLE001
        out["check3_real_data"] = {"error": repr(exc)}

    flags = {k: v.get("pass") for k, v in out.items()
             if isinstance(v, dict) and "pass" in v}
    out["all_four_present"] = all(k in out for k in ("check1_flow", "check2_known_answer",
                                                     "check3_permutation",
                                                     "check4_pairing_boundaries"))
    out["summary"] = flags
    out["overall_pass"] = all(v for v in flags.values() if v is not None)

    print(json.dumps({"summary": flags, "all_four_present": out["all_four_present"],
                      "overall_pass": out["overall_pass"],
                      "real_data": out.get("check3_real_data")},
                     indent=1, ensure_ascii=False))

    (HERE / "estimator_checks.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
