"""Structured offset candidates for stage 2 (section 6).

Seven candidates per state:
  slot 0            the recorded native slot-0 block, replayed verbatim
  slot 1..6         slot 0 plus a constant translation offset along +/-x, +/-y, +/-z
                    of the ROBOT BASE frame, added to action channels [0:3] and
                    clipped to [-1, 1] exactly like the recorded pipeline.

The amplitude is frozen at 5 cm. Per-axis kappa values are solved from the
recorded r=0 action-to-metres calibration and are recorded in
``action_to_metres.json``; Stage B must measure the realised displacement before
any full run.

This module only builds candidate blocks; Stage 2 replays them with
run_offsets.py. The Stage 1 continuation runner is unchanged.

  python offsets.py --manifest ../stage0/candidates.json --states states.json \
      --out offsets.json --amplitude-cm 5.0
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Frozen amplitude: 5 cm of end-effector displacement over the 16-step block.
AMPLITUDE_CM = 5.0
AXES = [("x+", (1, 0, 0)), ("x-", (-1, 0, 0)),
        ("y+", (0, 1, 0)), ("y-", (0, -1, 0)),
        ("z+", (0, 0, 1)), ("z-", (0, 0, -1))]
# measured metres per unit command per step, from r=0 trajectories
# (see stage2/action_to_metres.json)
MEASURED_M_PER_UNIT_STEP = {"x": 0.01027, "y": 0.01217, "z": 0.01149}


def kappa_for(axis, amplitude_cm=AMPLITUDE_CM):
    """kappa that produces `amplitude_cm` of displacement along `axis` in 16 steps.

    Per-axis rather than a single constant, because the measured slope differs by
    up to 18% between axes; this keeps the realised displacement at 5 cm on all
    three axes instead of 5-8 cm.
    """
    return (amplitude_cm / 100.0) / (MEASURED_M_PER_UNIT_STEP[axis] * 16)


def build_offsets(block, amplitude_cm=AMPLITUDE_CM):
    """Return {slot: (16,7) array} for slot 1..6; slot 0 is the block itself."""
    block = np.asarray(block, dtype=np.float64)
    if block.shape != (16, 7):
        raise ValueError(f"expected a 16x7 block, got {block.shape}")
    out = {0: block.copy()}
    for index, (name, axis) in enumerate(AXES, start=1):
        unit = np.asarray(axis, dtype=float)
        delta = np.zeros(7)
        for channel in range(3):
            if unit[channel]:
                component = ("x", "y", "z")[channel]
                delta[channel] = unit[channel] * kappa_for(component, amplitude_cm)
        candidate = np.clip(block + delta[None, :], -1.0, 1.0)
        out[index] = candidate
    return out


def predicted_displacement(amplitude_cm=AMPLITUDE_CM):
    return {axis: amplitude_cm / 100.0 for axis in MEASURED_M_PER_UNIT_STEP}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--states", required=True)
    parser.add_argument("--inputs", default=str(HERE / "inputs"))
    parser.add_argument("--amplitude-cm", type=float, default=AMPLITUDE_CM)
    parser.add_argument("--out", default=str(HERE / "offsets_manifest.json"))
    args = parser.parse_args()

    states = set(json.loads(Path(args.states).read_text()))
    rows = [r for r in json.loads(Path(args.manifest).read_text()) if r["state_id"] in states]
    slot0 = [r for r in rows if r["slot"] == 0]
    entries = []
    for row in slot0:
        path = Path(args.inputs) / (row["candidate_id"] + ".npz")
        if not path.exists():
            raise SystemExit(f"missing recorded block {path}")
        with np.load(path) as handle:
            block = handle["executed_actions"]
        candidates = build_offsets(block, args.amplitude_cm)
        realised = {slot: float(np.abs(c - block).max()) for slot, c in candidates.items()}
        entries.append({"state_id": row["state_id"], "source_group": row["source_group"],
                        "decision_step": row["decision_step"],
                        "native_candidate_id": row["candidate_id"],
                        "slots": [{"slot": slot, "axis": (AXES[slot - 1][0] if slot else "native"),
                                   "max_abs_delta": realised[slot]}
                                  for slot in sorted(candidates)]})

    manifest = {"kappa_per_axis": {axis: round(kappa_for(axis, args.amplitude_cm), 4)
                                   for axis in MEASURED_M_PER_UNIT_STEP},
                "amplitude_cm": args.amplitude_cm,
                "clip_rule": "np.clip(block + delta, -1, 1) on all seven channels",
                "axes": [name for name, _ in AXES],
                "predicted_displacement_m": predicted_displacement(args.amplitude_cm),
                "measured_m_per_unit_step": MEASURED_M_PER_UNIT_STEP,
                "candidate_count": 7,
                "entries": entries,
                "note": ("kappa is a per-axis constant added to channels [0:3] for all "
                         "16 steps, solved so each axis moves 5 cm in 16 steps; the "
                         "realised displacement is measured on the stage-2 check states")}
    Path(args.out).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(json.dumps({"states": len(entries), "kappa_per_axis": manifest["kappa_per_axis"],
                      "predicted_displacement_cm": {k: round(v * 100, 2)
                                                    for k, v in manifest["predicted_displacement_m"].items()}},
                     indent=1))


if __name__ == "__main__":
    main()

