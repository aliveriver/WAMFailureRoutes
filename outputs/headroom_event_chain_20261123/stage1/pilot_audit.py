import json
from collections import Counter
from pathlib import Path

root = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
requested = set(json.loads((root / "states_stage1b.json").read_text()))
print("requested states:", len(requested))

done = Counter()
for path in (root / "runs").glob("*/r*/*.hdf5"):
    done[path.parents[1].name] += 1
print("states with runs:", len(done))
print("runs per state:", Counter(done.values()))

missing = sorted(requested - set(done))
print("requested but missing:", len(missing))
for state in missing:
    print("   ", state)

extra = sorted(set(done) - requested)
print("present but not requested:", len(extra))
for state in extra:
    print("   ", state)

summary = json.loads((root / "summary_r3.json").read_text())
errors = [r for r in summary["results"] if "error" in r]
print("r3 results:", len(summary["results"]), "errors:", len(errors))
for row in errors[:5]:
    print("   ", row["state_id"][:16], row["slot"], row["error"][:160])
