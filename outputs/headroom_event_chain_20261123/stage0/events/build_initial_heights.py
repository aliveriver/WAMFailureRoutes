"""Build episode-initial resting heights (z of the object body origin) per source.

Reads only decision_step=0 trajectories' first object_pose frame.  No success
label is touched.
"""
import json
import os
import sys
from pathlib import Path

import h5py

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
CANDIDATES = Path(os.environ.get("HEADROOM_CANDIDATES", str(
    REPO / "outputs/libero_spatial_action_consequence_20261116/"
           "revision_20261118/delivery_20261119/final_audit/candidates.json")))


def main(destination):
    rows = json.loads(CANDIDATES.read_text())
    heights, sources = {}, {}
    for row in rows:
        if row["decision_step"] != 0:
            continue
        group = row["source_group"]
        if group in heights:
            continue
        with h5py.File(row["raw"]["path"], "r") as handle:
            pose = handle["truth/object_pose"][0]
        heights[group] = float(pose[2])
        sources[group] = {"task": row["task"], "partition": row["partition"],
                          "state_id": row["state_id"], "candidate_id": row["candidate_id"]}
    out = {"method": "truth/object_pose[0,2] of one decision_step=0 branch per source group",
           "n_sources": len(heights), "heights": heights, "sources": sources}
    Path(destination).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("sources", len(heights), "->", destination)
    print("z range", min(heights.values()), max(heights.values()))


if __name__ == "__main__":
    main(sys.argv[1])
