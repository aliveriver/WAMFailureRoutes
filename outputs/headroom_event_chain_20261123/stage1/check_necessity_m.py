"""Do E_contact and E_lift really satisfy e_c >= p_c per candidate?

Section 1's structural argument rests on necessity: success physically requires
contact and lift, so every candidate's event rate must be at least its success rate,
e_c >= p_c.  Section 5.3 asks for the class rates e_g, e_b so that argument can be
checked, and for the count of 'event absent but successful' candidate-columns -- the
direct violations.

If that count is nonzero the necessity claim is false for this event, and section 1's
"impossible by construction" reasoning no longer applies to it.  Section 4.4 step 4
already reported violations for E_lift in the S layer (cabinet-top tasks where the bowl
descends), so the check has to be per layer, not pooled.

This is the check the previous round left open.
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
    design, info = R.build(HERE, protocol,
                           str(HERE.parent / "stage0" / "candidates.json"),
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    print(f"columns on disk: K={design['columns_N']}")
    print()

    rows = []
    for layer in ("M", "F", "S"):
        states = [s for s in A.order_states(design, layer) if s in design["meta"]]
        if not states:
            continue
        bd = A.r0_class_breakdown(design, layer, states)

        # per-candidate e_c vs p_c, cell-wise over whatever columns exist
        for label in ("E_contact", "E_lift"):
            table_e = design["columns"][label]
            table_s = design["columns"]["success"]
            viol = 0
            comps = 0
            for s in states:
                n_c = design["meta"][s]["n_candidates"]
                for c in range(n_c):
                    e_cells, s_cells = [], []
                    for j in range(1, design["columns_N"] + 1):
                        ev = table_e.get((s, c, j))
                        sv = table_s.get((s, c, j))
                        if ev is None or sv is None:
                            continue
                        e_cells.append(ev)
                        s_cells.append(sv)
                    if not e_cells:
                        continue
                    comps += 1
                    if sum(s_cells) > sum(e_cells):
                        # more successes than events: necessity violated
                        viol += 1
            rows.append({"layer": layer, "event": label,
                         "candidates": comps, "e_c_lt_p_c": viol,
                         "e_g": bd.get("e_g_" + label), "e_b": bd.get("e_b_" + label),
                         "p_b": bd.get("p_b"), "q": bd.get("q")})

    print(f"{'layer':6s} {'event':10s} {'cands':>6s} {'e_c<p_c':>8s} "
          f"{'e_g':>7s} {'e_b':>7s} {'p_b':>7s} {'q':>7s}")
    for r in rows:
        fmt = lambda v: "  None" if v is None else f"{v:7.3f}"
        print(f"{r['layer']:6s} {r['event']:10s} {r['candidates']:6d} {r['e_c_lt_p_c']:8d} "
              f"{fmt(r['e_g'])} {fmt(r['e_b'])} {fmt(r['p_b'])} {fmt(r['q'])}")

    # the necessity claim is about the M layer, where G2 is decided
    m_contact = next(r for r in rows if r["layer"] == "M" and r["event"] == "E_contact")
    m_lift = next(r for r in rows if r["layer"] == "M" and r["event"] == "E_lift")
    print()
    print("necessity in the M layer, where G2 is decided:")
    print(f"  E_contact violations: {m_contact['e_c_lt_p_c']} of {m_contact['candidates']}")
    print(f"  E_lift    violations: {m_lift['e_c_lt_p_c']} of {m_lift['candidates']}")
    print()
    print("section 1 needs e_g >= 1-q and e_b >= p_b.  Check them directly:")
    for r in rows:
        if r["e_g"] is None or r["q"] is None:
            continue
        ok_g = r["e_g"] >= (1 - r["q"]) - 1e-9
        ok_b = r["e_b"] is not None and r["p_b"] is not None and r["e_b"] >= r["p_b"] - 1e-9
        print(f"  {r['layer']}/{r['event']:10s} e_g>=1-q: {ok_g}   e_b>=p_b: {ok_b}")

    (HERE / "necessity_m_layer.json").write_text(
        json.dumps({"rows": rows}, indent=1, ensure_ascii=False, default=float) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
