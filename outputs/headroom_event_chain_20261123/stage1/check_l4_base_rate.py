"""Section 5.7 asks for P(E_lift AND E_drop) as L4's base rate, not P(E_drop).

The gate currently tests E_drop's own mean against the [0.02, 0.98] floor.  But E_drop is
only DEFINED inside a lifted period -- a candidate that never lifts cannot slip -- so its
unconditional mean is diluted by the candidates that never got that far.  Section 5.7
names the joint probability, which is what actually says whether the event ever has a
chance to fire in this benchmark.

The difference decides a gate outcome: if P(E_drop) is below 0.02 but P(lift AND drop) is
above it, the current code excludes L4 as 'insufficient variation' when the pre-registered
criterion would have tested it.

Measured on the full r=0 table, which is where the base rate comes from.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

EVENTS_DIR = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123"
                  "/stage0/events")
HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
MANIFEST = Path("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
                "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def load_rows():
    return list(csv.DictReader((EVENTS_DIR / "events_r0.csv").open(encoding="utf-8")))


def layer_of():
    index = json.loads(MANIFEST.read_text())
    k_of, n_of = {}, {}
    for row in index:
        s = row["state_id"]
        n_of[s] = n_of.get(s, 0) + 1
        k_of[s] = k_of.get(s, 0) + int(row["success"])

    def f(s):
        if k_of[s] == n_of[s]:
            return "S"
        return "F" if k_of[s] == 0 else "M"
    return f


def main():
    rows = load_rows()
    layer_of_state = layer_of()
    protocol = json.loads((HERE / "protocol.json").read_text())
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    n_h = {"M": final["n_M"], "F": final["n_F"], "S": final["n_S"]}
    selected = {l: set(protocol["order"][l][:n_h[l]]) for l in ("M", "F", "S")}

    def num(row, key):
        raw = row.get(key)
        return None if raw in (None, "", "None") else float(raw)

    print(f"{'scope':22s} {'cells':>7s} {'P(drop)':>9s} {'P(lift&drop)':>13s} "
          f"{'P(lift)':>8s} {'floor 0.02':>11s}")
    out = {}
    for scope, keep in (("all r=0 cells", None),
                        ("M layer (selected)", selected["M"]),
                        ("F layer (selected)", selected["F"]),
                        ("S layer (selected)", selected["S"])):
        subset = [r for r in rows if keep is None or r["state_id"] in keep]
        drop = [num(r, "E_drop") for r in subset if num(r, "E_drop") is not None]
        lift = [num(r, "E_lift") for r in subset if num(r, "E_lift") is not None]
        if not drop or not lift or len(drop) != len(lift):
            continue
        d = np.asarray(drop, dtype=float)
        l = np.asarray(lift, dtype=float)
        p_drop = float(d.mean())
        p_joint = float((d * l).mean())
        p_lift = float(l.mean())
        verdict_now = "pass" if 0.02 <= p_drop <= 0.98 else "EXCLUDE"
        verdict_spec = "pass" if 0.02 <= p_joint <= 0.98 else "EXCLUDE"
        print(f"{scope:22s} {len(drop):7d} {p_drop:9.4f} {p_joint:13.4f} "
              f"{p_lift:8.4f} {verdict_now:>6s}/{verdict_spec:<6s}")
        out[scope] = {"cells": len(drop), "p_drop": p_drop, "p_joint": p_joint,
                      "p_lift": p_lift, "now": verdict_now, "spec": verdict_spec}

    print()
    print("columns are: verdict using P(E_drop) as the code does now, versus using")
    print("P(lift AND drop) as section 5.7 specifies.")
    disagree = [k for k, v in out.items() if v["now"] != v["spec"]]
    print(f"scopes where the two criteria disagree: {disagree or 'none'}")
    if disagree:
        print()
        print("Where they disagree, the current code can exclude L4 for 'insufficient")
        print("variation' when the pre-registered criterion would have tested it.")
    else:
        print()
        print("No disagreement here: P(E_drop) and P(lift AND drop) fall on the same side")
        print("of the floor. The code still differs from the written criterion and should")
        print("be aligned, but it does not change L4's fate on this data.")

    (HERE / "l4_base_rate_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
