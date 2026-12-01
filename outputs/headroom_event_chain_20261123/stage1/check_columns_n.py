"""Does columns_N pick a column every state has, or just the highest one seen?

The bug this guards against produced no error at all: with r=6 partially written (13 runs
of 280), columns_N was set to 6, state_matrix found a gap in all 70 states, and every
layer reported O1 = 0.0, OL = 0.0, rho = None.  Silent total data loss looks exactly like
a legitimate empty result.

The right rule is the largest column index present for EVERY state.  This checks that
rule against the real run tree at several truncation points, so the behaviour is pinned
down at the moment it matters -- while columns are filling.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    for limit in (1, 2, 3, 4, 5, 6):
        # look at the tree as it stood when only columns 1..limit existed
        design, info = R.build(
            HERE, protocol, MANIFEST,
            str(HERE.parent / "stage0" / "events" / "initial_heights.json"),
            max_column=limit)
        states = {k[0] for k in design["columns"]["success"]}
        complete = [s for s in states
                    if A.state_matrix(design, "M", "success", s) is not None]
        print(f"limit={limit}: columns_N={info['columns_used']} "
              f"(seen {info['columns_seen']}), states={len(states)}, "
              f"complete grids={len(complete)}, "
              f"missing that column={info['states_missing_used_column']}")
    print()
    print("expected: columns_used equals the limit while that column is populated for")
    print("every state, and may fall below the limit once it is only partly written --")
    print("limit=6 here is exactly that case: 13 of 280 runs.  What must never happen is")
    print("columns_used exceeding what every state has, which zeroes the analysis.")

    # and the failure mode itself, reproduced deliberately
    print()
    print("reproducing the old rule on the current tree:")
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    forced = dict(design)
    forced["columns_N"] = info["columns_seen"]
    complete_forced = [s for s in {k[0] for k in forced["columns"]["success"]}
                       if A.state_matrix(forced, "M", "success", s) is not None]
    complete_used = [s for s in {k[0] for k in design["columns"]["success"]}
                     if A.state_matrix(design, "M", "success", s) is not None]
    print(f"  columns_N = max seen ({info['columns_seen']}): complete states "
          f"{len(complete_forced)}")
    print(f"  columns_N = all-state max ({info['columns_used']}): complete states "
          f"{len(complete_used)}")
    ok = len(complete_used) > 0
    print()
    print("the fix keeps states available for analysis:", ok)

    out = {"columns_used": info["columns_used"], "columns_seen": info["columns_seen"],
           "complete_with_seen": len(complete_forced),
           "complete_with_used": len(complete_used), "pass": ok}
    (HERE / "columns_n_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
