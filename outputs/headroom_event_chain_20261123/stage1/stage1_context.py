"""Stage-1 context, bound per source group to the collection that produced its r=0 file.

Verified facts behind this design (see stage1/STATUS.md for the evidence):

  1. The committed Spatial root is a SYMLINK, so the delivered
     `controlled_common.load_context` refuses it.  The delivered snapshot is
     not modified.
  2. r=0 candidates come from TWO plan files: the 20261118 quantum revision
     (sha256 06c2182f..., 1712 candidates) and the 20261116 plan
     (1b190fca..., 536).  Each candidate HDF5 embeds the `prefix` record,
     `protocol_sha256`, `seed` and `identity` it was built with.
  3. The quantum plan is a revision of the 20261116 plan and differs in none of
     the fields the continuation depends on (proposal, denoising steps, slots,
     action shape, decision steps, episode limit, protocol seed, seed rules,
     source manifests).  Its own revision block records
     `sampling_and_physics_unchanged: true`.
  4. Recomputing candidate_key from the embedded protocol hash reproduces the
     recorded candidate_id exactly, for both plans.

Therefore: everything numeric comes from the plan; the per-group protocol hash,
prefix record and proposal seed come from that group's r=0 file.  Repeated
continuations are new files, so the r=0 tree is only ever read.
"""
import json
import sys
from pathlib import Path

REPO = Path("/home/duankaidi/expierence/WAMFailureRoutes")
PLANS = {
    "06c2182f9ade6280330c45134bfed433d261f3ddb580caf920a12ed519d72fec":
        REPO / "plans/libero_spatial_action_consequence_20261118_quantum.json",
    "1b190fcaf5893deab44fb35f46d7c8ac17da2373a8a0cdf0af06594ea9be2071":
        REPO / "plans/libero_spatial_action_consequence_20261116.json",
}
RAW_ROOT_LINK = Path("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116")
CANDIDATES = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/"
                  "stage0/candidates.json")

sys.path.insert(0, str(REPO))


def resolved_root():
    if not RAW_ROOT_LINK.is_symlink():
        raise RuntimeError(f"expected the committed root to be a symlink: {RAW_ROOT_LINK}")
    root = RAW_ROOT_LINK.resolve()
    for required in ("manifests/sources.json", "manifests/partition_manifest.json", "raw"):
        if not (root / required).exists():
            raise RuntimeError(f"resolved root missing {required}: {root}")
    return root


def embedded_records():
    """source_group -> embedded prefix record / identity / protocol hash / proposal seed."""
    import h5py
    index = json.loads(CANDIDATES.read_text())
    records = {}
    for row in index:
        group = row["source_group"]
        if group in records:
            continue
        with h5py.File(row["raw"]["path"], "r") as handle:
            meta = json.loads(handle.attrs["metadata"])
        records[group] = {"prefix": meta["prefix"], "identity": meta["identity"],
                          "protocol_sha256": meta["protocol_sha256"],
                          "seed": meta["seed"], "candidate_id": meta["candidate_id"],
                          "path": row["raw"]["path"], "source": meta["source"]}
    return records


def build_context(execution_path=None):
    from controlled_common import sha
    root = resolved_root()
    records = embedded_records()
    hashes = {record["protocol_sha256"] for record in records.values()}
    unknown = hashes - set(PLANS)
    if unknown:
        raise RuntimeError(f"r=0 files reference unknown plans: {sorted(unknown)}")
    for digest_value, path in PLANS.items():
        if any(record["protocol_sha256"] == digest_value for record in records.values()):
            if sha(path) != digest_value:
                raise RuntimeError(f"plan file for {digest_value[:8]} changed: {path}")

    # one plan drives the numbers; assert every plan file agrees on them
    reference = json.loads(PLANS[sorted(hashes)[0]].read_text(encoding="utf-8"))
    numeric = ("proposal", "proposal_denoising_steps", "candidates_per_state", "candidate_slots",
               "action_shape", "decision_steps", "episode_limit", "protocol_seed",
               "candidate_seed_rule", "continuation_seed_rule", "source_manifest_sha256",
               "source_structure_manifest_sha256", "primary_label", "terminal_padding")
    for digest_value in hashes:
        other = json.loads(PLANS[digest_value].read_text(encoding="utf-8"))
        for key in numeric:
            if other["collection"].get(key) != reference["collection"].get(key):
                raise RuntimeError(f"plans disagree on collection.{key}: {digest_value[:8]}")

    # settling is recorded only in the execution files; all three agree
    execution_path = Path(execution_path) if execution_path else (
        REPO / "plans/libero_spatial_action_consequence_20261116.execution.json")
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    if execution.get("settling_steps") != 10 or execution.get("settling_action") != [0, 0, 0, 0, 0, 0, -1]:
        raise RuntimeError(f"unexpected settling parameters in {execution_path}")
    if execution.get("data_root") != str(RAW_ROOT_LINK):
        raise RuntimeError("execution data_root is not the committed symlink path")

    return {"plan": reference, "plans": {h: str(PLANS[h]) for h in hashes},
            "root": root, "raw_root_link": str(RAW_ROOT_LINK), "repository": REPO,
            "records": records,
            "execution": execution,
            "protocol_hashes": sorted(hashes),
            "symlink_note": "root resolved for filesystem access; candidate ids keep the link path"}


def prefix_record(context, source_group):
    record = context["records"].get(source_group)
    if record is None:
        raise RuntimeError(f"no embedded prefix record for {source_group}")
    return record["prefix"]


def proposal_seed(context, source_group, decision_step, slot):
    record = context["records"][source_group]
    return record["seed"]


if __name__ == "__main__":
    context = build_context()
    print(json.dumps({"root": str(context["root"]),
                      "plans": context["plans"],
                      "source_groups": len(context["records"]),
                      "protocol_seed": context["plan"]["collection"]["protocol_seed"],
                      "episode_limit": context["plan"]["collection"]["episode_limit"]},
                     indent=1))
