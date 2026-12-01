"""Independent raw-file recount. Deliberately imports no collector/audit helpers."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def recount(root, episode_limit):
    import h5py
    import numpy as np
    candidates = {}
    state_members = {}
    errors = []
    commits = []
    for path in sorted((root / "manifests/commits").glob("*.json")):
        try:
            commit = json.loads(path.read_text())
            commits.append((path.name, file_hash(path)))
            for key in ("data", "manifest"):
                target = (root / commit[key]["path"]).resolve()
                if root.resolve() not in target.parents or file_hash(target) != commit[key]["sha256"]:
                    raise ValueError("Commit target or hash mismatch")
            manifest = json.loads((root / commit["manifest"]["path"]).read_text())
            with h5py.File(root / commit["data"]["path"], "r") as handle:
                meta = json.loads(handle.attrs["metadata"])
                for key in ("candidate_id", "state_id", "source_group", "candidate_slot", "seed", "partition"):
                    if commit.get(key, manifest[key]) != manifest[key] or manifest[key] != meta[key]:
                        raise ValueError("Explicit ID mismatch")
                identifier = manifest["candidate_id"]
                if identifier in candidates:
                    raise ValueError("Duplicate candidate ID")
                executed = handle["actions/full_executed"][:]
                success = handle["truth/success"][:]
                done = handle["truth/done"][:]
                returned_done = handle["truth/returned_done"][:]
                if len(executed) < 16 or len(success) != len(executed) or len(done) != len(executed):
                    raise ValueError("Incomplete fixed-window or label trajectory")
                if len(handle["truth/sim_state"]) != len(executed) + 1:
                    raise ValueError("State/action temporal misalignment")
                if not np.array_equal(executed[:16], handle["actions/executed_actions"][:]):
                    raise ValueError("Executed proposal differs from first 16 actual controls")
                if bool(success.any()) != manifest["terminal_success"]:
                    raise ValueError("Recomputed terminal success differs")
                if not done.any() and len(executed) != episode_limit - manifest["decision_step"]:
                    raise ValueError("Continuation does not reach common official horizon")
                if not np.array_equal(returned_done, success):
                    raise ValueError("Pinned LIBERO returned-done/success semantics differ")
                image_steps = handle["truth/image_steps"][:].tolist()
                if image_steps[:17] != list(range(17)):
                    raise ValueError("Missing lossless fixed-window image")
                for camera in ("primary_image", "wrist_image"):
                    if not np.array_equal(handle["truth/" + camera][image_steps.index(16)],
                                          handle["truth/t_plus_16/" + camera][:]):
                        raise ValueError("t+16 independent target mismatch")
                    if not np.array_equal(handle["model_input/" + camera][:], handle["truth/" + camera][0]):
                        raise ValueError("Current image does not match first observation")
                start_hash = hashlib.sha256(handle["truth/sim_state"][0].tobytes()).hexdigest()
                if start_hash != manifest["actual_branch_state_sha256"]:
                    raise ValueError("Start-state hash mismatch")
                candidates[identifier] = {"state_id": manifest["state_id"], "source_group": manifest["source_group"],
                    "partition": manifest["partition"], "task": manifest["task"], "slot": manifest["candidate_slot"],
                    "success": bool(success.any()), "start_hash": start_hash,
                    "input_hash": hashlib.sha256(handle["model_input/bfloat16_bits"][:].tobytes()).hexdigest(),
                    "executed_hash": hashlib.sha256(handle["actions/executed_actions"][:].tobytes()).hexdigest()}
                state_members.setdefault(manifest["state_id"], []).append(identifier)
        except Exception as error:
            errors.append({"commit": str(path), "error": repr(error)})
    states = {}
    pairs = []
    for sid, ids in state_members.items():
        members = [candidates[cid] for cid in ids]
        complete = len(ids) == 4 and {r["slot"] for r in members} == {0, 1, 2, 3}
        if len({r["start_hash"] for r in members}) != 1:
            errors.append({"state_id": sid, "error": "Different actual branch starts"})
        if not complete:
            continue
        states[sid] = {"candidate_ids": ids, "unique_inputs": len({r["input_hash"] for r in members}),
                       "mixed": len({r["success"] for r in members}) == 2,
                       "group": members[0]["source_group"], "partition": members[0]["partition"], "task": members[0]["task"]}
        for a, b in itertools.combinations(sorted(ids), 2):
            pairs.append({"state_id": sid, "a": a, "b": b, "mixed": candidates[a]["success"] != candidates[b]["success"]})
    group_splits = {}
    actual_splits = {}
    for member in candidates.values():
        group_splits.setdefault(member["source_group"], set()).add(member["partition"])
        actual_splits.setdefault((member["task"], member["start_hash"]), set()).add(member["partition"])
    if any(len(splits) > 1 for splits in list(group_splits.values()) + list(actual_splits.values())):
        errors.append({"error": "Source or actual state cross-partition leakage"})
    serialized = json.dumps(commits, sort_keys=True, separators=(",", ":")).encode()
    return {"raw_manifest_sha256": hashlib.sha256(serialized).hexdigest(), "candidates": candidates,
            "states": states, "pairs": pairs, "errors": errors,
            "counts": {"candidates": len(candidates), "complete_states": len(states),
                       "pairs": len(pairs), "mixed_pairs": sum(p["mixed"] for p in pairs),
                       "mixed_groups": len({s["group"] for s in states.values() if s["mixed"]})},
            "status": "pass" if candidates and not errors else "not_run" if not candidates and not errors else "fail",
            "script_sha256": file_hash(__file__), "scope": "every committed branch file"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--episode-limit", type=int, required=True)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    result = recount(args.root, args.episode_limit)
    target = args.root / "qa/independent_recount.json"
    if args.verify_existing:
        if result != json.loads(target.read_text()):
            raise RuntimeError("Independent raw recount changed")
    else:
        temporary = target.with_suffix(".partial.json")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(target)
    print(json.dumps(result["counts"]))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
