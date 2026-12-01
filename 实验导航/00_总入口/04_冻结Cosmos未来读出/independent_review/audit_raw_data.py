"""Read-only independent audit of original trajectory contents; no project imports."""
import hashlib
import io
import json
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path("/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109")
OUT = ROOT / "independent_review"
started = time.monotonic()


def lines(name):
    return [json.loads(s) for s in (ROOT / name).read_text().splitlines() if s.strip()]


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


candidates = {x["candidate_id"]: x for x in lines("candidates.jsonl")}
states = {x["state_id"]: x for x in lines("states.jsonl")}
index = json.loads((ROOT / "cache_index.json").read_text())
precision = json.loads((ROOT / "model_input_precision.json").read_text())
excluded = set(precision["excluded_pair_ids"])
pairs = [p for p in lines("pairs.jsonl") if p["pair_id"] not in excluded]
used = {p[k] for p in pairs for k in ("candidate1", "candidate2")}
assert used == set(index["candidate_ids"])
used_paths = {candidates[c]["observation_path"] for c in used}
used_paths |= {o["path"] for c in used for o in candidates[c]["occurrences"]}
migration = {x["target"]: x["sha256"] for x in lines("migration_verified.jsonl")
             if "sha256" in x}
fields = ("task", "language", "environment_variant", "seed", "bddl_sha256",
          "initial_state_sha256", "source_sha256")
checked_files = {}


@lru_cache(maxsize=128)
def read_episode(path):
    assert path in used_paths, "Attempted to open an unselected trajectory"
    if path not in checked_files:
        actual = sha(path)
        assert actual == migration[path], ("Original HDF5 hash mismatch", path)
        checked_files[path] = actual
    with h5py.File(path, "r") as h:
        meta = json.loads(h.attrs["metadata"])
        assert meta.get("split") != "test", path
        arrays = {k: h[k][:] for k in ("actions", "sim_states", "proprio", "success_steps")}
        assert h.attrs["alignment"] == "observation[t] precedes actions[t]; terminal observation stored separately"
        assert len(arrays["sim_states"]) == len(arrays["actions"]) + 1
        assert bool(h.attrs["success"]) == bool(arrays["success_steps"].any())
        return meta, arrays


def query_rgb(path, t):
    with h5py.File(path, "r") as h:
        return np.stack([np.asarray(Image.open(io.BytesIO(h[k][t].tobytes())))
                         for k in ("primary_images_jpeg", "wrist_images_jpeg")])


counts = Counter()
split_groups = defaultdict(set)
split_states = defaultdict(set)
split_sources = defaultdict(set)
split_initials = defaultdict(set)
row_index = {c: i for i, c in enumerate(index["candidate_ids"])}
with h5py.File(ROOT / "shared_cache.h5", "r") as cache:
    assert cache["current_done"][:].all() and cache["future_done"][:].all()
    for sid in index["states"]:
        st = states[sid]
        t = st["t"]
        ref_meta, ref = read_episode(st["reference_path"])
        assert digest(ref["sim_states"][t]) == st["raw_state_sha256"]
        assert digest(ref["actions"][:t], ref["sim_states"][:t+1]) == st["prefix_sha256"]
        reference_rgb = query_rgb(st["reference_path"], t)
        assert np.array_equal(reference_rgb, cache["current_rgb"][index["state_to_index"][sid]])
        cids = sorted(used.intersection(st["candidate_ids"]))
        for cid in cids:
            c = candidates[cid]
            assert c["state_id"] == sid and c["t"] == t and c["future_t"] == t + 16
            assert c["success"] is not None and c["endpoint_consistent"]
            assert c["split"] in ("train", "eval")
            split_groups[c["split"]].add(c["association_group"])
            split_states[c["split"]].add(sid)
            original_action = None
            original_endpoint = None
            for occurrence in c["occurrences"]:
                path = occurrence["path"]
                meta, a = read_episode(path)
                assert all(meta.get(k) == ref_meta.get(k) for k in fields), (cid, path, "reset")
                assert t + 16 <= len(a["actions"])
                assert np.array_equal(a["sim_states"][:t+1], ref["sim_states"][:t+1]), (cid, path, "states")
                assert np.array_equal(a["actions"][:t], ref["actions"][:t]), (cid, path, "history")
                assert np.array_equal(a["proprio"][t], ref["proprio"][t]), (cid, path, "proprio")
                assert bool(a["success_steps"].any()) == c["success"] == occurrence["success"]
                assert np.array_equal(query_rgb(path, t), reference_rgb), (cid, path, "current RGB")
                action = a["actions"][t:t+16]
                assert action.shape == (16, 7)
                assert digest(action) == c["action_sha256"]
                assert hashlib.sha256((sid + digest(action)).encode()).hexdigest() == cid
                if original_action is None:
                    original_action = action
                    original_endpoint = a["sim_states"][t+16]
                assert np.array_equal(action, original_action)
                assert np.array_equal(a["sim_states"][t+16], original_endpoint)
                split_sources[c["split"]].add(occurrence["source"])
                split_initials[c["split"]].add((meta["task"], meta["bddl_sha256"], meta["initial_state_sha256"]))
                counts["occurrences"] += 1
            assert np.array_equal(cache["raw_actions"][row_index[cid]], original_action)
            counts["candidates"] += 1
        counts["states"] += 1
        if counts["states"] % 50 == 0:
            print(json.dumps(dict(counts)), flush=True)
for p in pairs:
    a, b = candidates[p["candidate1"]], candidates[p["candidate2"]]
    assert a["state_id"] == b["state_id"] == p["state_id"]
    assert a["association_group"] == b["association_group"] == p["association_group"]
    assert a["split"] == b["split"] == p["split"]
    outcome = "mixed" if a["success"] != b["success"] else ("success_success" if a["success"] else "failure_failure")
    assert outcome == p["outcome"]
    assert precision["candidate_conditions"][a["candidate_id"]] != precision["candidate_conditions"][b["candidate_id"]]
    counts["pairs"] += 1
overlap = {}
for name, groups in (("association_groups", split_groups), ("states", split_states),
                     ("sources", split_sources), ("initial_states", split_initials)):
    overlap[name] = len(groups["train"] & groups["eval"])
    assert overlap[name] == 0
report = {
    "passed": True, "project_code_imported": False, "test_trajectory_opened": False,
    "counts": dict(counts), "original_hdf5_hashes_verified": len(checked_files),
    "hash_manifest": "migration_verified.jsonl",
    "checks": ["full_sim_state_prefix_exact", "executed_action_prefix_exact",
               "query_proprio_exact", "query_RGB_pixels_exact_for_every_occurrence",
               "task_reset_and_asset_metadata_exact", "16_action_chunk_and_cache_exact",
               "executed_success_steps_labels_exact", "same_candidate_endpoint_exact",
               "pair_labels_and_conditions", "train_eval_association_disjoint"],
    "train_eval_overlap": overlap, "seconds": time.monotonic() - started,
}
(OUT / "raw_data.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
