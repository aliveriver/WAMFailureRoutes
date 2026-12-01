"""Stage 1b pilot summary: timing, variance components, extrapolated half-widths.

Reads every run on disk, restricts to the pilot state set, and reports what the
goal's section 5.5 asks for.  The extrapolation is deliberately conservative
(the half-width is scaled from the observed bootstrap spread, never from a point
estimate alone).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "stage0/events"))
import analysis as A  # noqa: E402
import run_analysis as R  # noqa: E402

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
MANIFEST = HERE.parent / "stage0/candidates.json"
HEIGHTS = HERE.parent / "stage0/events/initial_heights.json"
INBLOCK = HERE.parent / "stage0/events/events_r0.csv"
OUT = HERE / "pilot.json"


def pilot_states():
    states = {}
    for layer, count in (("M", 8), ("F", 4), ("S", 8)):
        for state_id in PROTOCOL["order"][layer][:count]:
            states[state_id] = layer
    return states


def half_width(design, layer, label, states, n_boot=400):
    """Percentile half-width of Delta-rho for one label."""
    rng = np.random.default_rng(A.BOOTSTRAP_SEED)
    series = []
    for _ in range(n_boot):
        drawn = A.stratified_bootstrap_indices(design, layer, rng, states)
        success = A.pooled_components(design, layer, "success", drawn)
        target = A.pooled_components(design, layer, label, drawn)
        if success["rho"] is None or target["rho"] is None:
            continue
        series.append(success["rho"] - target["rho"])
    if len(series) < 20:
        return None
    arr = np.asarray(series)
    return {"lo": float(np.percentile(arr, 2.5)), "hi": float(np.percentile(arr, 97.5)),
            "half_width": float((np.percentile(arr, 97.5) - np.percentile(arr, 2.5)) / 2),
            "n": len(arr)}


def main():
    design, info = R.build(HERE, PROTOCOL, MANIFEST, HEIGHTS)
    R.attach_inblock(design, INBLOCK)
    pilot = pilot_states()
    design_pilot = dict(design)
    design_pilot["meta"] = {k: v for k, v in design["meta"].items() if k in pilot}
    design_pilot["layers"] = {k: v for k, v in design["layers"].items() if k in pilot}
    design_pilot["protocol_order"] = {layer: [s for s in PROTOCOL["order"][layer] if s in pilot]
                                      for layer in ("M", "F", "S")}

    report = {"info": info, "pilot_states": len(pilot),
              "states_by_layer": {layer: sum(1 for v in pilot.values() if v == layer)
                                  for layer in "MFS"},
              "columns": design["columns_N"],
              "timing": {}, "components": {}, "half_widths": {}}

    times = []
    for path in sorted((HERE / "runs").glob("*/r*/*.hdf5")):
        state_id = path.parents[1].name
        if state_id not in pilot:
            continue
        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("seconds") is not None:
                times.append({"seconds": meta["seconds"], "bytes": meta.get("bytes"),
                              "steps": meta.get("steps")})
    if times:
        seconds = sorted(t["seconds"] for t in times)
        report["timing"] = {"n": len(times), "median_seconds": float(np.median(seconds)),
                            "p90_seconds": float(seconds[int(0.9 * (len(seconds) - 1))]),
                            "median_bytes": float(np.median([t["bytes"] for t in times]))}

    for layer in ("M", "F", "S"):
        states = [s for s in A.order_states(design_pilot, layer) if s in design_pilot["meta"]]
        if not states:
            continue
        entry = {"states": len(states)}
        head = A.pooled_headroom(design_pilot, layer, states)
        entry["headroom"] = {k: v for k, v in head.items() if k != "per_state"}
        entry["components"] = {label: A.pooled_components(design_pilot, layer, label, states)
                               for label in ("success",) + A.EVENTS}
        report["components"][layer] = entry
        if layer == "M":
            for label in A.EVENTS:
                kept = states
                if label == "E_contact":
                    kept = [s for s in states if not design_pilot["start"][s]["start_contact"]]
                elif label == "E_lift":
                    kept = [s for s in states if not design_pilot["start"][s]["start_lifted"]]
                result = half_width(design_pilot, layer, label, kept)
                if result:
                    report["half_widths"][label] = result

    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float) + "\n",
                   encoding="utf-8")
    print(json.dumps({"timing": report["timing"], "columns": report["columns"],
                      "M_states": report["states_by_layer"]["M"]}, indent=1, default=float))
    for layer in report["components"]:
        comp = report["components"][layer]
        print(layer, "states", comp["states"],
              "O1", round(comp["headroom"]["O1"], 4), "OL", round(comp["headroom"]["OL"], 4))
        for label, value in comp["components"].items():
            print(f"   {label:10s} rho={value['rho']} sigma2_c={value['sigma2_c']:.4f} "
                  f"sigma2_r={value['sigma2_r']:.4f} used={value['states_used']}")
    print("Delta-rho half widths (M):", json.dumps(report["half_widths"], default=float))


if __name__ == "__main__":
    main()
