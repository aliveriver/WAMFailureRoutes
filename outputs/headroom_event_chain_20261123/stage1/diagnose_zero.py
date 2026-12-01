"""Why did the K=5 analysis return zeros for every layer?

run_analysis reported M/F/S headroom O1 = 0.0, OL = 0.0 and rho_succ = None, at a point
where r=5 had just finished and all 30 M states should have five columns.  Either the
columns are not reaching the design, or the design is being built against a column count
it cannot satisfy.

This prints what the design actually holds before any estimator runs, so the cause is
visible rather than inferred.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(
        HERE, protocol,
        "/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
        "/revision_20261118/delivery_20261119/final_audit/candidates.json",
        str(HERE.parent / "stage0" / "events" / "initial_heights.json"))

    print("build info:", json.dumps(info, ensure_ascii=False)[:300])
    print("columns_N:", design["columns_N"])
    print("protocol repeats:", protocol.get("details", {}).get("repetitions"))

    for label in ("success",) + A.EVENTS:
        table = design["columns"].get(label, {})
        counts = Counter(key[2] for key in table)
        print(f"\n{label}: {len(table)} cells, per-column {dict(sorted(counts.items()))}")
        states = {key[0] for key in table}
        print(f"  states present: {len(states)}")

    print()
    for layer in ("M", "F", "S"):
        order = protocol["order"][layer]
        final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
        n_h = {"M": final["n_M"], "F": final["n_F"], "S": final["n_S"]}[layer]
        subset = [s for s in order[:n_h] if s in design["meta"]]
        complete = [s for s in subset
                    if A.state_matrix(design, layer, "success", s) is not None]
        print(f"{layer}: ordered {len(subset)}, complete grid {len(complete)}")

    # what does one state actually contain?
    sample = design["meta"] and next(iter(design["meta"]))
    if sample:
        cols = sorted({k[2] for k in design["columns"]["success"] if k[0] == sample})
        print(f"\nsample state {sample[:20]}: columns {cols}, "
              f"candidates {design['meta'][sample]['n_candidates']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
