"""Is the third branch's conclusion limited to the M layer, as section 1 requires?

Section 1: "This conclusion is limited to the M layer: M is filtered by having a failure at
r=0 and cannot be generalised to all states.  The weighted overall rho is dominated by S
(weight 501/562) and is reported separately, not used for this branch."

So the branch must (a) be computed only from M-layer rho values, and (b) carry the M-layer
limitation in its statement.  A conclusion printed without the limitation would read as a
claim about the whole benchmark, which is the misreading the section explicitly forbids.

This checks what the gate actually reports, and whether the statement text carries the
limitation.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def main():
    path = HERE / "gate_k5.json"
    if not path.exists():
        print("gate_k5.json missing")
        return 1
    gate = json.loads(path.read_text(encoding="utf-8"))
    third = gate.get("third_branch") or {}

    print("third_branch record:")
    for key, value in third.items():
        print(f"  {key}: {value}")
    print()

    rho_s = third.get("rho_success")
    values = third.get("rho_values") or []
    print(f"rho_success (M) = {rho_s}")
    print(f"all rho values used = {values}")
    print()

    # (a) computed from M layer only: the values must match the M-layer rho block
    m_rho = (gate.get("events") or {})
    m_values = [m_rho[l]["rho"] for l in ("E_lift", "E_hold", "E_drop")
                if (m_rho.get(l) or {}).get("rho") is not None]
    m_values = ([rho_s] if rho_s is not None else []) + m_values
    same = sorted(m_values) == sorted(values)
    print(f"M-layer rho only: {same}")
    print(f"  rebuilt from the M events block: {m_values}")

    # (b) the statement must carry the M-layer limitation when it applies
    statement = third.get("statement")
    if statement:
        carries = ("混合层" in statement) or ("M 层" in statement)
        print()
        print("statement:", statement)
        print(f"statement names the M layer: {carries}")
    else:
        carries = None
        print()
        print("branch does not apply on this data, so no statement is emitted;")
        print("the limitation must still be present in the report text")

    # what blocks it here
    blocking = [v for v in values if v >= 0.5]
    print()
    if blocking:
        print(f"values at or above 0.5 that keep the branch from applying: {blocking}")
        print("so the benchmark is NOT described by 'deterministic candidate effects")
        print("dominate' on this data -- at least one event is re-drawn like a coin flip")
    else:
        print("every value is below 0.5, so the branch would apply")

    out = {"applies": third.get("applies"), "rho_success": rho_s,
           "values": values, "m_layer_only": bool(same),
           "statement_carries_limitation": carries,
           "blocking_values": blocking}
    (HERE / "third_branch_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
