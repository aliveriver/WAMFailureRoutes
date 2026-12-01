"""Stage-1 gate evaluation (section 5.7) and the G2 reason ladder (section 1).

Reads results.json plus the design needed for bootstrap, and writes gate.json.

  python gate.py --root ROOT --protocol P --manifest C --heights H --results results.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402
from validate_stage1_complete import check_exploration_output, require_grid

EVENTS = A.EVENTS

REASON_1 = "\u53d8\u5f02\u4e0d\u8db3\uff0c\u672a\u68c0\u9a8c"
REASON_2 = "\u6210\u8d25\u672c\u8eab\u51e0\u4e4e\u4e0d\u88ab\u91cd\u62bd\uff0c\u6ca1\u6709\u53ef\u6539\u5584\u7684\u4f59\u5730"
REASON_3 = "\u5408\u5e76\u540e\u66f4\u7a33\u4ec5\u7531\u72b6\u6001\u6784\u6210\u9020\u6210\uff0c\u72b6\u6001\u5185\u5e76\u4e0d\u66f4\u7a33"
REASON_4 = "\u5fc5\u8981\u6761\u4ef6\u578b\u4e8b\u4ef6\u5728\u672c\u7ed3\u6784\u4e0b\u6309\u6784\u9020\u4e0d\u53ef\u80fd\u6bd4\u6210\u8d25\u66f4\u7a33"
REASON_5 = "\u4e8b\u4ef6\u66f4\u7a33\uff0c\u4f46\u5e45\u5ea6\u4f4e\u4e8e\u9884\u8bbe\u7684 0.10"
REASON_6 = "\u4e0d\u786e\u5b9a\uff1a\u529f\u6548\u4e0d\u8db3\u4ee5\u533a\u5206\u65e0\u5dee\u5f02\u4e0e 0.10 \u7684\u5dee\u5f02"
REASON_7 = "\u4e8b\u4ef6\u6bd4\u6210\u8d25\u66f4\u5bb9\u6613\u88ab\u7eed\u8dd1\u91cd\u62bd"
REASON_8 = "\u4e8b\u4ef6\u7684\u5019\u9009\u5dee\u5f02\u4e0e\u6210\u8d25\u4e00\u6837\u4f1a\u88ab\u7eed\u8dd1\u91cd\u62bd\uff08\u5dee\u5f02\u5c0f\u4e8e 0.10\uff09"
THIRD_BRANCH = ("\u672c benchmark \u7684\u6df7\u5408\u5c42\u539f\u751f\u5019\u9009\u7531\u786e\u5b9a\u7684"
                "\u5019\u9009\u6548\u5e94\u4e3b\u5bfc\uff0c\u539f\u6587\u7684\u53bb\u566a\u524d\u63d0\u4e0d\u8fc1\u79fb"
                "\u5230\u6df7\u5408\u5c42")
# Section 1 gives the conclusion and its scope in the same breath: the claim is limited to
# the M layer because M is selected by 'had a failure at r=0' and cannot be generalised.
# Emitting only the first half would let a reader carry a filtered-layer result to all 562
# states, which is the misreading the section explicitly forbids.  Kept as its own constant
# so the scope travels with the claim wherever the claim is printed.
THIRD_BRANCH_SCOPE = ("\uff08\u7ed3\u8bba\u9650\u5b9a\u4e8e M \u5c42\uff1aM \u5c42\u662f\u6309 r=0 "
                      "\u6709\u5931\u8d25\u7b5b\u51fa\u7684\uff0c\u4e0d\u80fd\u63a8\u5e7f\u5230\u5168\u4f53\u72b6\u6001\uff09")


def holm_series(design, layer, states, labels):
    """Bootstrap all label deltas on the SAME resamples; return the raw series."""
    rng = np.random.default_rng(A.BOOTSTRAP_SEED)
    series = {label: [] for label in labels}
    for _ in range(A.BOOTSTRAP_N):
        drawn = A.stratified_bootstrap_indices(design, layer, rng, states)
        success = A.pooled_components(design, layer, "success", drawn)
        for label in labels:
            target = A.pooled_components(design, layer, label, drawn)
            if success["rho"] is None or target["rho"] is None:
                series[label].append(np.nan)
            else:
                series[label].append(success["rho"] - target["rho"])
    return series


def summarise(series):
    out = {}
    for label, values in series.items():
        arr = np.asarray(values, dtype=float)
        valid = arr[~np.isnan(arr)]
        if not len(valid):
            out[label] = None
            continue
        out[label] = {"point_median": float(np.median(valid)),
                      "lo95": float(np.percentile(valid, 2.5)),
                      "hi95": float(np.percentile(valid, 97.5)),
                      "p_le_zero": float((valid <= 0).mean()) or 1 / (A.BOOTSTRAP_N + 1),
                      "n_valid": int(len(valid))}
    return out


def base_rate_of(label, design, kept):
    """Mean of the label over the kept states, and the joint for L4.

    Section 5.7 names P(E_lift AND E_drop) for L4 because E_drop is only defined inside a
    lifted period.  Kept in one place so the eligibility test and the reported base rate
    cannot drift apart.
    """
    table = design["columns"][label]
    cells = [(s, c, j) for s in kept for c in range(design["meta"][s]["n_candidates"])
             for j in range(1, design["columns_N"] + 1)]
    values = [table[cell] for cell in cells]
    base = float(np.mean(np.asarray(values) > 0 if label == "E_hold" else values)) if values else None
    joint = None
    if label == "E_drop":
        lift = design["columns"]["E_lift"]
        pairs = [bool(table[cell]) and bool(lift[cell]) for cell in cells]
        joint = float(np.mean(pairs)) if pairs else None
    return base, joint


def effective_states(design, layer, label, states):
    """States where MS_c,s - MS_r,s > 0, i.e. that actually carry candidate variance.

    Section 5.3 defines 有效状态数 exactly this way, and section 5.7's precondition (a) uses
    the same term.  Counting the states that merely have a complete grid is a different and
    much looser test: on the current tree 30 states have grids but only 2 to 7 are effective
    for the events.  Comparing the grid count let three events into the Holm family that the
    protocol excludes -- an over-permissive gate, which is the direction that matters, since
    it permits a test the rule forbids rather than merely shrinking power.
    """
    n = 0
    for s in states:
        matrix = A.state_matrix(design, layer, label, s)
        if matrix is None:
            raise ValueError(f"incomplete gate matrix for {s}, {label}")
        comp = A.state_components(matrix)
        if (comp["MS_c"] - comp["MS_r"]) > 0:
            n += 1
    return n


def eligibility(label, kept, base, joint, effective=None):
    """The three preconditions of section 5.7, kept together.

    (a) is the effective-state floor (>= 10 states with MS_c - MS_r > 0), (c) the floor after
    the section 5.2 exclusion.  (b) is the base-rate window; L3 has no upper bound because it
    is continuous and near-1 non-zero share does not mean no variation -- (a) guards that.

    `effective` is the section-5.3 count.  When it is not supplied the grid count is used as
    before, but every caller that has a design should pass it: the two differ by an order of
    magnitude here, and only the effective count matches the protocol text.
    """
    count_ok = (effective if effective is not None else len(kept)) >= 10
    remaining_ok = len(kept) >= 10
    if label == "E_hold":
        base_ok = base is not None and base >= 0.02
    elif label == "E_drop":
        base_ok = joint is not None and 0.02 <= joint <= 0.98
    else:
        base_ok = base is not None and 0.02 <= base <= 0.98
    return bool(count_ok and remaining_ok and base_ok), bool(count_ok and remaining_ok), bool(base_ok)


def eligible_for(label, design, kept, layer="M"):
    base, joint = base_rate_of(label, design, kept)
    eff = effective_states(design, layer, label, kept)
    return eligibility(label, kept, base, joint, effective=eff)[0]


def _wilson_lower(successes, n, z=1.96):
    """Wilson score lower bound, so q's upper bound uses 1 - lower bound on success."""
    if not n:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float(max(0.0, (centre - margin) / denom))


def reasons(label, delta, within, rho_success, included, holm_entry, q_hi, no_event):
    """Section 1's eight-step ladder; the first true item is the primary reason."""
    hits = []
    if not included:
        hits.append((1, REASON_1))
    if rho_success is not None and rho_success < 0.10:
        hits.append((2, REASON_2))
    if delta is not None and delta >= 0.10 and within is not None and within <= 0:
        hits.append((3, REASON_3))
    if (label in ("E_contact", "E_lift", "E_drop") and q_hi is not None and q_hi < 0.02
            and no_event == 0):
        hits.append((4, REASON_4))
    lo = holm_entry.get("lo") if holm_entry else None
    hi = holm_entry.get("hi") if holm_entry else None
    if lo is not None and hi is not None and delta is not None:
        if lo > 0 and delta < 0.10:
            hits.append((5, REASON_5))
        elif lo <= 0 and hi >= 0.10:
            hits.append((6, REASON_6))
        elif hi < 0:
            hits.append((7, REASON_7))
        elif hi < 0.10:
            hits.append((8, REASON_8))
    hits.sort()
    return {"primary": hits[0][1] if hits else None,
            "primary_index": hits[0][0] if hits else None,
            "notes": [h[1] for h in hits[1:]]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--heights", required=True)
    parser.add_argument("--results", required=True)
    # default stays root/gate.json so the delivered invocation is unchanged; the
    # override exists so a dry run cannot overwrite the real gate
    parser.add_argument("--out", default=None)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--candidate-count", type=int, default=4)
    args = parser.parse_args()
    root, protocol_path = Path(args.root), Path(args.protocol)
    if args.allow_partial:
        if not args.out:
            raise SystemExit("exploration requires --out")
        check_exploration_output(root, args.out)
    coverage = require_grid(root, protocol_path, protocol_path.with_name("protocol_final.json"),
                            args.allow_partial, args.candidate_count)
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    design, info = R.build(root, protocol, args.manifest, args.heights, candidate_count=args.candidate_count)
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    if not args.allow_partial and (results.get("info", {}).get("final") is not True or info["runs"] != coverage["expected_cells"]):
        raise SystemExit("formal gate requires complete-grid analysis results")
    if not args.allow_partial:
        design["strict_grid"] = True

    gate = evaluate(design, info, results, coverage)
    out = Path(args.out) if args.out else Path(args.root) / "gate.json"
    out.write_text(json.dumps(gate, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    print(json.dumps({key: gate[key] for key in ("G1", "G2", "rho_success_M", "stage2_trigger")},
                     indent=1, default=float))


def evaluate(design, info, results, coverage, *, native=True):
    layer = "M"
    states = [s for s in A.order_states(design, layer) if s in design["meta"] and coverage["per_state"][s]["complete"]]
    head = A.pooled_headroom(design, layer, states)
    rho_success = A.pooled_components(design, layer, "success", states)["rho"]
    breakdown = A.r0_class_breakdown(design, layer, states) if native else None

    subsets = {}
    excluded = {}
    for label in EVENTS:
        kept = states
        if label == "E_contact":
            kept = [s for s in states if not R.start_of(design, s, "start_contact")]
        elif label == "E_lift":
            kept = [s for s in states if not R.start_of(design, s, "start_lifted")]
        subsets[label] = kept
        excluded[label] = len(states) - len(kept)

    # One bootstrap family over the events that are ELIGIBLE for the test.  Section 5.7:
    # an event failing (a) effective states >= 10, (b) the base-rate window, or (c)
    # surviving states >= 10 is marked 'insufficient variation, not tested' and does not
    # count toward the Holm family.  Building the family from the state count alone let
    # E_contact join at a base rate of 1.0000 -- saturated, never computable, never
    # eligible -- which enlarged m from 3 to 4 and tightened alpha_1 from 0.0167 to
    # 0.0125 for every real candidate.  The error is conservative (it can only hide a
    # pass) but it is still a threshold the protocol did not set.
    eligible = {label: eligible_for(label, design, subsets[label]) for label in EVENTS}
    family = {}
    for label in EVENTS:
        if not eligible[label]:
            continue
        series = holm_series(design, layer, subsets[label], [label])
        family[label] = series[label]
    summary = summarise(family)
    ordered = sorted([l for l in summary if summary[l]],
                     key=lambda l: summary[l]["p_le_zero"])
    holm = A.holm_interval({l: family[l] for l in ordered}, ordered) if ordered else {}

    events = {}
    for label in EVENTS:
        kept = subsets[label]
        entry = {"states_total": len(states), "states_used": len(kept),
                 "excluded": excluded[label]}
        base, joint = base_rate_of(label, design, kept)
        entry["base_rate"] = base
        if label == "E_drop":
            entry["base_rate_joint_lift"] = joint
        if len(kept) >= 10 or not native:
            delta = A.rho_delta(design, layer, label, kept)
            within = A.delta_rho_within(design, layer, label, kept)
            entry.update({"rho": delta["rho"], "rho_success_paired": delta["success_rho"],
                          "delta_rho": delta["delta_rho"],
                          "delta_rho_within": within["delta_rho_within"],
                          "within_states": within["states_used"],
                          "holm": holm.get(label),
                          "bootstrap": summary.get(label)})
        # same eligibility helper the family used, so the two cannot disagree
        eff = effective_states(design, layer, label, kept)
        included, count_ok, base_ok = eligibility(label, kept, base, joint, effective=eff)
        entry["included"] = included
        entry["precondition_count_ok"] = count_ok
        entry["precondition_base_ok"] = base_ok
        entry["effective_states"] = eff
        entry["grid_states"] = len(kept)
        if coverage["final"]:
            entry["state_ids"] = kept
        if not included:
            if not count_ok:
                entry["not_included_reason"] = (
                    f"(a)/(c) only {eff} effective states (MS_c > MS_r) and "
                    f"{len(kept)} with a complete grid; both floors are 10")
            else:
                entry["not_included_reason"] = "(b) base rate outside [0.02, 0.98]"
        events[label] = entry

    # Holm is a step-down procedure, not a set of independent tests.  Section 5.7:
    # "if any event ranked before it fails, it and every event after it count as
    # failed, though the intervals are still reported at their own alpha_i."  Testing
    # each event on its own interval would let a later event pass on the looser alpha
    # that Holm exists to prevent.
    passed = []
    blocked = False
    stepdown = []
    for label in ordered:
        entry = events.get(label)
        if entry is None:
            continue
        if not entry.get("included"):
            continue
        delta = entry.get("delta_rho")
        within = entry.get("delta_rho_within")
        interval = entry.get("holm") or {}
        own = bool(delta is not None and delta >= 0.10 and interval.get("lo") is not None
                   and interval["lo"] > 0 and within is not None and within > 0)
        if blocked:
            status = "not_tested_blocked_earlier"
        elif own:
            status = "pass"
            passed.append(label)
        else:
            status = "fail"
            blocked = True
        stepdown.append({"label": label, "own_interval_would_pass": own,
                         "status": status, "alpha": interval.get("alpha")})
        entry["holm_stepdown"] = status
    main_event = None
    if passed:
        main_event = max(passed, key=lambda l: (events[l]["delta_rho"], -EVENTS.index(l)))
    gate_stepdown = stepdown

    gate = {
        **{key: coverage[key] for key in ("final", "partial", "coverage")},
        # lo/hi are placeholders here and filled by the clustered bootstrap below, which
        # also recomputes pass to include the `lo > 0` half of section 5.7's G1.  Keeping
        # the initial `pass` on the point estimate alone reads as if the interval were
        # never consulted; it is, thirty lines down.
        "G1": {"point": head["OL"], "lo": None, "hi": None,
               "pass": bool(head["OL"] is not None and head["OL"] >= 0.05)},
        "G2": {"pass": bool(passed), "passed_events": passed, "main_event": main_event},
        "events": events,
        "rho_success_M": rho_success,
        "exclusion_counts": excluded,
        "design": info,
        "holm_order": ordered,
        "holm_stepdown": gate_stepdown,
    }

    rng = np.random.default_rng(A.BOOTSTRAP_SEED)
    g1_series = []
    for _ in range(A.BOOTSTRAP_N):
        drawn = A.stratified_bootstrap_indices(design, layer, rng, states)
        value = A.pooled_headroom(design, layer, drawn)["OL"]
        g1_series.append(np.nan if value is None else value)
    arr = np.asarray(g1_series, dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid):
        gate["G1"]["lo"] = float(np.percentile(valid, 2.5))
        gate["G1"]["hi"] = float(np.percentile(valid, 97.5))
        gate["G1"]["pass"] = bool(gate["G1"]["point"] is not None
                                  and gate["G1"]["point"] >= 0.05 and gate["G1"]["lo"] > 0)

    # Third branch (section 1): "M-layer rho_success AND every event's M-layer rho
    # are all < 0.5".  An event with no variation has rho = "no variation", not a
    # number below 0.5, so such an event is NOT evidence for this branch.  The
    # branch therefore needs rho_success to exist, at least one event rho to exist,
    # and every EXISTING rho to be below 0.5; the absent ones are reported
    # separately so a reader can see how much of the claim rests on missing data.
    event_rhos = {label: e.get("rho") for label, e in events.items()}
    present = [r for r in [rho_success] + list(event_rhos.values()) if r is not None]
    absent = [label for label, r in event_rhos.items() if r is None]
    applies = rho_success is not None and all(r < 0.5 for r in present) and (
        not absent or not coverage["final"])
    gate["third_branch"] = {"applies": applies,
                            "rho_success": rho_success,
                            "rho_values": present,
                            "events_without_variation": absent,
                            "note": ("the formal decision requires numeric M-layer rho_success "
                                     "and numeric rho for every event, all < 0.5" if coverage["final"] else
                                     "historical exploration omits undefined event rho"),
                            "statement": (THIRD_BRANCH if native else
                                          "M 层偏移候选由候选差异主导；不外推至总体或原生候选") if applies else None,
                            "scope": THIRD_BRANCH_SCOPE}

    # q_hat = 1 - (r>=1 success rate of the r=0-success class).  Rung 4 needs its
    # 95% UPPER bound, so the ladder cannot be given a constant None: that would
    # make rung 4 unreachable and leave a necessary-condition event explained by a
    # vaguer rung instead of by "impossible by construction".
    q_point = breakdown.get("q") if native else None
    q_hi = None
    if native and coverage["final"]:
        q_hi = results["M"]["r0_breakdown_intervals"]["q"]["hi"]
    elif q_point is not None:
        # n over which q was estimated: the r=0-success class's candidate-columns
        n_good = ((breakdown.get("n_columns") or {}).get("1") or {}).get("success") or 0
        if n_good:
            successes = round((1.0 - q_point) * n_good)
            lower = _wilson_lower(successes, n_good)
            q_hi = None if lower is None else 1.0 - lower
    # Rung 4 argues that a necessary-condition event cannot beat success BY CONSTRUCTION.
    # That argument presupposes e_c >= p_c per candidate (section 1).  gate.py reported the
    # absent-but-successful count and q without ever checking the premise, so rung 4 could
    # print its conclusion while resting on nothing.  Measuring it here means the ladder's
    # soundness is a checked fact, and if the premise ever fails the rung is disabled rather
    # than silently trusted.
    necessity = {}
    for label in ("E_contact", "E_lift"):
        table = design["columns"][label]
        succ = design["columns"]["success"]
        cands = violations = 0
        worst = 0.0
        for s in states:
            sm = A.state_matrix(design, layer, "success", s)
            em = A.state_matrix(design, layer, label, s)
            if sm is None or em is None:
                continue
            for c in range(sm.shape[0]):
                p_c = float(np.mean(sm[c]))
                e_c = float(np.mean(em[c]))
                cands += 1
                if p_c - e_c > 1e-12:
                    violations += 1
                    worst = max(worst, p_c - e_c)
        necessity[label] = {"candidates": cands, "violations": violations,
                            "worst_gap": worst, "holds": violations == 0}
    gate["necessity_premise"] = necessity

    for label, entry in events.items():
        paired_rho = entry.get("rho_success_paired", rho_success) if coverage["final"] else rho_success
        no_event = breakdown["success_without_event"].get(label) if native else None
        if coverage["final"]:
            eligible_states = set(subsets[label])
            if label in ("E_contact", "E_lift"):
                no_event = sum(bool(success) and not bool(design["columns"][label][cell])
                               for cell, success in design["columns"]["success"].items() if cell[0] in eligible_states)
            elif label == "E_drop":
                no_event = sum(bool(success) and bool(design["columns"][label][cell])
                               for cell, success in design["columns"]["success"].items() if cell[0] in eligible_states)
        entry["reason"] = reasons(label, entry.get("delta_rho"), entry.get("delta_rho_within"),
                                  paired_rho, entry.get("included"), entry.get("holm"), q_hi, no_event)
        if native:
            entry["q_hat"] = q_point
            entry["q_upper"] = q_hi
        elif label in ("E_contact", "E_lift", "E_drop"):
            entry["reason"]["rung4_disabled"] = (
                "偏移没有 r=0 成败类。逐 slot 率与必要条件计数见 results.json:M.per_slot；"
                "即使必要条件未被违反，也不能据此证明原生三成一败的构造前提。")
        # rung 4 is only admissible when the structural premise actually holds.
        # reasons() returns {"primary": <text>, "primary_index": <int>, ...}, so the rung
        # must be compared by primary_index -- comparing "primary" against 4 compares a
        # string to an int, which is never true and would have left this guard dead.
        prem = necessity.get(label)
        entry["necessity_holds"] = None if prem is None else prem["holds"]
        if (entry.get("reason") or {}).get("primary_index") == 4 and prem and not prem["holds"]:
            entry["reason"]["rung4_disabled"] = (
                f"e_c >= p_c fails for {prem['violations']} of {prem['candidates']} "
                f"candidates (worst gap {prem['worst_gap']:.4f}); rung 4's construction "
                f"argument does not apply and this reason cannot be used")
    gate["G2"]["tested"] = any(entry["status"] in {"pass", "fail"} for entry in stepdown)
    if not gate["G2"]["tested"]:
        gate["G2"]["pass"] = None
    gate["stage2_trigger"] = (
        bool((not gate["G1"]["pass"]) or gate["G2"]["pass"])
        if gate["final"] and (not gate["G1"]["pass"] or gate["G2"]["tested"]) else None
    ) if native else None
    return gate


def _self_check():
    """The ladder must reproduce the two-state example of section 1."""
    holm_entry = {"lo": 0.01, "hi": 0.20}
    out = reasons("E_contact", 0.117, -0.035, 0.45, True, holm_entry, None, 5)
    assert out["primary_index"] == 3, out
    out = reasons("E_contact", 0.05, 0.02, 0.45, True, {"lo": 0.01, "hi": 0.09}, None, 0)
    assert out["primary_index"] == 5, out
    out = reasons("E_lift", 0.02, 0.01, 0.05, True, {"lo": -0.05, "hi": 0.09}, None, 0)
    assert out["primary_index"] == 2, out
    out = reasons("E_drop", 0.30, 0.01, 0.45, False, None, None, 0)
    assert out["primary_index"] == 1, out
    return "reason ladder self-check ok"


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--self-check":
        print(_self_check())
    else:
        main()
