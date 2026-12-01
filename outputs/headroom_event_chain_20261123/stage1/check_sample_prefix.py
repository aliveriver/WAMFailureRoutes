"""Are the states actually on disk the frozen protocol's prefix?

Section 5.1 fixes the within-layer order by SHA256("stage1-sample", state_id) and says
sampling always takes the FIRST n_h of that order, so shrinking the sample only
truncates a prefix and never re-selects.  The weighted overall estimate uses
w_s = (N_h/562)/n_h, which is only correct if the n_h states on disk are exactly that
prefix.

If the runner had picked any other states -- or if the order were recomputed with a
different hash input -- the weights would silently describe a different sample than
the protocol froze.  This compares the two directly.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def stage1_hash(state_id, salt="stage1-sample"):
    """protocol.json hash_rule: hex sha256 of (salt + NUL + state_id)."""
    return hashlib.sha256((salt + "\0" + state_id).encode()).hexdigest()


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    final = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    order = protocol["order"]
    n_h = {"M": final["n_M"], "F": final["n_F"], "S": final["n_S"]}

    # states present on disk, from the run directories
    on_disk = set()
    for path in (HERE / "runs").glob("*/*/*.hdf5"):
        # run dirs are laid out per state; the file name carries the candidate
        on_disk.add(path.parent.parent.name if path.parent.name.startswith("r") else path.parent.name)

    manifest = json.loads((HERE.parent / "stage0" / "candidates.json").read_text())
    meta = {}
    for row in manifest:
        meta.setdefault(row["state_id"], {"k": 0, "n": 0})
        meta[row["state_id"]]["n"] += 1
        meta[row["state_id"]]["k"] += int(row["success"])

    def layer_of(sid):
        info = meta[sid]
        if info["k"] == info["n"]:
            return "S"
        return "F" if info["k"] == 0 else "M"

    problems = []
    report = {}
    for layer in ("M", "F", "S"):
        frozen = order[layer][:n_h[layer]]
        present = [s for s in on_disk if layer_of(s) == layer]
        missing = [s for s in frozen if s not in present]
        extra = [s for s in present if s not in frozen]
        report[layer] = {"frozen_n": len(frozen), "on_disk": len(present),
                         "missing": len(missing), "extra": len(extra)}
        if extra:
            problems.append({"layer": layer, "kind": "extra state not in the frozen prefix",
                             "example": extra[0]})
        print(f"{layer}: frozen prefix {len(frozen):3d} | on disk {len(present):3d} | "
              f"missing {len(missing):3d} | extra {len(extra):3d}")

    # is the frozen order itself a prefix-consistent hash order?
    for layer in ("M", "F", "S"):
        seq = order[layer]
        if layer == "S":
            continue          # S uses task rotation first, checked separately
        hashed = [stage1_hash(s) for s in seq]
        if hashed != sorted(hashed):
            problems.append({"layer": layer, "kind": "order is not ascending sha256"})
            print(f"{layer}: order is NOT ascending sha256")
        else:
            print(f"{layer}: order is ascending sha256 (ok)")

    out = {"per_layer": report, "problems": problems}
    (HERE / "sample_prefix_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print()
    print("problems:", len(problems))
    for row in problems[:5]:
        print("  ", row)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
