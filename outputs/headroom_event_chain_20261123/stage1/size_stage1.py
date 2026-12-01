"""Section 5.6 sizing: project GPU hours and bytes for each ladder configuration.

Uses the measured per-step cost from the pilot rather than per-run cost, because
run length is 220 - decision_step and therefore varies by state.

  python size_stage1.py --pilot pilot.json --manifest ../stage0/candidates.json
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
CAP_HOURS = 60.0
CAP_GIB = 256.0


def state_steps(state_id, index):
    row = next(r for r in index if r["state_id"] == state_id)
    return 220 - row["decision_step"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", default=str(HERE / "pilot.json"))
    parser.add_argument("--manifest", default=str(HERE.parent / "stage0/candidates.json"))
    parser.add_argument("--out", default=str(HERE / "sizing.json"))
    args = parser.parse_args()

    index = json.loads(Path(args.manifest).read_text())
    pilot = json.loads(Path(args.pilot).read_text())
    timing = pilot["timing"]
    seconds_per_run = timing["median_seconds"]
    bytes_per_run = timing["median_bytes"]

    # measured median run covers a mix of decision steps; convert to per-step cost
    pilot_states = []
    for layer, count in (("M", 8), ("F", 4), ("S", 8)):
        pilot_states.extend(PROTOCOL["order"][layer][:count])
    pilot_steps = [220 - next(r["decision_step"] for r in index if r["state_id"] == s)
                   for s in pilot_states]
    mean_steps = sum(pilot_steps) / len(pilot_steps)
    per_step_s = seconds_per_run / mean_steps
    per_step_b = bytes_per_run / mean_steps

    def project(n_M, n_F, n_S, K):
        states = []
        for layer, count in (("M", n_M), ("F", n_F), ("S", n_S)):
            states.extend(PROTOCOL["order"][layer][:count])
        states = sorted(set(states))
        total_steps = sum(220 - next(r["decision_step"] for r in index if r["state_id"] == s)
                          for s in states) * 4 * K
        return {"states": len(states), "runs": len(states) * 4 * K,
                "gpu_hours": total_steps * per_step_s / 3600,
                "gib": total_steps * per_step_b / 2**30}

    ladder = [
        {"name": "default", "n_M": 30, "n_F": 8, "n_S": 32, "K": 8},
        {"name": "F8->4", "n_M": 30, "n_F": 4, "n_S": 32, "K": 8},
        {"name": "S32->16", "n_M": 30, "n_F": 4, "n_S": 16, "K": 8},
        {"name": "S16->8", "n_M": 30, "n_F": 4, "n_S": 8, "K": 8},
        {"name": "K8->6", "n_M": 30, "n_F": 4, "n_S": 8, "K": 6},
    ]
    for entry in ladder:
        entry.update(project(entry["n_M"], entry["n_F"], entry["n_S"], entry["K"]))
        entry["within_hours"] = entry["gpu_hours"] <= CAP_HOURS
        entry["within_storage"] = entry["gib"] <= CAP_GIB

    chosen = next((e for e in ladder if e["within_hours"] and e["within_storage"]), None)
    result = {"measured": {"median_seconds_per_run": seconds_per_run,
                           "median_bytes_per_run": bytes_per_run,
                           "mean_steps_in_pilot": mean_steps,
                           "seconds_per_step": per_step_s,
                           "bytes_per_step": per_step_b,
                           "pilot_run_count": timing["n"]},
              "caps": {"gpu_hours": CAP_HOURS, "storage_gib": CAP_GIB},
              "ladder": ladder,
              "chosen": chosen["name"] if chosen else None,
              "chosen_config": ({k: chosen[k] for k in ("n_M", "n_F", "n_S", "K",
                                                        "gpu_hours", "gib")}
                                if chosen else None)}
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float) + "\n",
                              encoding="utf-8")
    print(json.dumps(result["measured"], indent=1, default=float))
    for entry in ladder:
        print(f"{entry['name']:10s} states={entry['states']:3d} runs={entry['runs']:5d} "
              f"{entry['gpu_hours']:6.1f} h  {entry['gib']:5.1f} GiB  "
              f"ok={entry['within_hours'] and entry['within_storage']}")
    print("chosen:", result["chosen"], result["chosen_config"])


if __name__ == "__main__":
    main()
