import csv
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import PurePosixPath

import h5py
import numpy as np


REMOTE_ROOT = "/srv/wam/data/WAMFailureRoutes/实验导航/00_总入口/08_LIBERO-Spatial当前数据"
COUNTEREXAMPLE_STATE = "state_77e17c0bab74b37cb0b802f7af24572d"


def norm(vector):
    return float(np.linalg.norm(vector))


def cosine(a, b):
    na, nb = norm(a), norm(b)
    if na == 0.0 or nb == 0.0:
        return None
    return float(np.dot(a, b) / (na * nb))


def phase(step):
    if step is None:
        return "cannot_determine"
    if step < 16:
        return "within_first_16"
    if step == 16:
        return "at_block_boundary"
    return "continuation"


def classify_event(path):
    with h5py.File(path, "r") as handle:
        object_pose = np.asarray(handle["truth/object_pose"][()], dtype=np.float64)
        contacts = np.asarray(handle["truth/finger_contacts"][()], dtype=bool)
        proprio = np.asarray(handle["truth/proprio"][()], dtype=np.float64)
        actions = np.asarray(handle["actions/full_executed"][()], dtype=np.float64)
        t16_pose = np.asarray(handle["truth/t_plus_16/object_pose"][()], dtype=np.float64)
        t16_contacts = np.asarray(handle["truth/t_plus_16/finger_contacts"][()], dtype=bool)
        t16_proprio = np.asarray(handle["truth/t_plus_16/proprio"][()], dtype=np.float64)

    if len(object_pose) != len(contacts) or len(object_pose) != len(proprio):
        raise ValueError("trajectory arrays have inconsistent state lengths")
    if len(actions) != len(object_pose) - 1:
        raise ValueError("action/state alignment is not N actions and N+1 states")
    if not np.array_equal(contacts[16], t16_contacts) or not np.allclose(object_pose[16], t16_pose) or not np.allclose(proprio[16], t16_proprio):
        raise ValueError("t_plus_16 does not equal state after 16 actions")

    target = object_pose[:, :3]
    gripper = proprio[:, 2:5]
    contact = np.any(contacts, axis=1)
    target_delta = np.diff(target, axis=0)
    gripper_delta = np.diff(gripper, axis=0)
    target_from_start = np.linalg.norm(target - target[0], axis=1)
    relative = target - gripper
    relative_distance = np.linalg.norm(relative, axis=1)
    follows = np.array([False] * len(target))
    for index in range(1, len(target)):
        direction = cosine(target_delta[index - 1], gripper_delta[index - 1])
        follows[index] = direction is not None and direction >= 0.5

    contact_start = next((index for index in range(1, len(contact)) if not contact[index - 1] and contact[index]), 0 if contact[0] else None)
    motion_start = None
    for index in range(1, len(target)):
        if target_from_start[index] > 0.002 and follows[index]:
            motion_start = index
            break

    carry_start = None
    for index in range(2, len(target)):
        window = slice(index - 2, index + 1)
        moving_gripper = np.linalg.norm(gripper_delta[index - 2:index + 1], axis=1) >= 0.003
        if bool(np.all(contact[window])) and bool(np.all(relative_distance[window] <= 0.015)) and bool(np.all(follows[index - 1:index + 1])) and bool(np.all(moving_gripper)):
            carry_start = index
            break
    if carry_start is None and contact[0] and bool(np.all(relative_distance[:3] <= 0.015)) and bool(np.all(follows[1:3])):
        carry_start = 0

    carry_lost = None
    if carry_start is not None:
        for index in range(max(carry_start + 1, 2), len(target)):
            window = slice(index - 2, index + 1)
            moving_gripper = np.linalg.norm(gripper_delta[index - 2:index + 1], axis=1) >= 0.003
            maintained = contact[window] & (relative_distance[window] <= 0.015) & moving_gripper
            maintained[0] = maintained[0] and bool(follows[index - 2])
            maintained[1] = maintained[1] and bool(follows[index - 1])
            maintained[2] = maintained[2] and bool(follows[index]) if index < len(follows) else False
            if not bool(np.all(maintained)):
                carry_lost = index
                break

    carry_ambiguity = None
    if carry_start is None and bool(np.any(contact)):
        status = "uncertain"
        carry_ambiguity = "contact exists, but protocol relative-pose threshold cannot be applied to verified eef_pos: target-center/eef distance remains above 0.015 m; finger-tip or gripper reference pose is not stored"
    elif carry_start is None:
        status = "no_carry_established"
    elif carry_lost is None:
        status = "carry_established_and_maintained"
    else:
        status = "carry_established_then_lost"

    state_sequence = ["pre_carry"] * len(target)
    if status == "uncertain":
        state_sequence = ["uncertain"] * len(target)
    if carry_start is not None:
        for index in range(carry_start, len(target)):
            state_sequence[index] = "carried" if carry_lost is None or index < carry_lost else "lost"

    return {
        "target_contact_start": contact_start,
        "target_motion_start": motion_start,
        "carry_start": carry_start,
        "carry_lost": carry_lost,
        "t_plus_16_contact": bool(contact[16]),
        "t_plus_16_target_motion": motion_start is not None and motion_start <= 16,
        "t_plus_16_carry_confirmed": carry_start is not None and carry_start <= 16,
        "t_plus_16_carry_lost": carry_lost is not None and carry_lost <= 16,
        "event_phase": phase(carry_start),
        "carry_status": status,
        "trajectory_states": len(target),
        "observed_actions": len(actions),
        "state_sequence": state_sequence,
        "carry_ambiguity": carry_ambiguity,
        "alignment_check": "passed",
        "proprio_interpretation": "runtime convention verified from controlled_runtime.py: proprio=[gripper_qpos(2), eef_pos(3), eef_quat(4)]; eef_pos=proprio[:,2:5]",
    }


def main():
    manifest_text = sys.stdin.read()
    manifest = list(csv.DictReader(manifest_text.splitlines()))
    ids = {row["candidate_anon_id"] for row in manifest}
    if len(manifest) != 124 or len(ids) != 124:
        raise ValueError(f"expected 124 unique candidates, got {len(manifest)} rows/{len(ids)} ids")

    index_candidates = {}
    index_path = f"{REMOTE_ROOT}/revision_20261118/delivery_20261119/final_audit/candidates.json"
    with open(index_path, encoding="utf-8") as handle:
        for row in json.load(handle):
            if row["candidate_id"] in ids:
                raw = row["raw"]["path"]
                relative = raw.split("/libero_spatial_action_consequence_20261116/", 1)[-1]
                index_candidates[row["candidate_id"]] = {"relative_raw": relative}
    if set(index_candidates) != ids:
        raise ValueError("candidate index did not resolve every anonymous candidate")

    event_rows = []
    event_by_id = {}
    for row in manifest:
        path = f"{REMOTE_ROOT}/{index_candidates[row['candidate_anon_id']]['relative_raw']}"
        measured = classify_event(path)
        event = {key: row[key] for key in ("state_id", "source_group", "partition", "task", "decision_step", "candidate_anon_id")}
        event.update({key: value for key, value in measured.items() if key != "state_sequence"})
        event["notes"] = "Blind physical annotation; final outcome fields not read during this phase."
        event_rows.append(event)
        event_by_id[row["candidate_anon_id"]] = measured

    sealed = json.dumps(event_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    import hashlib
    blind_sha256 = hashlib.sha256(sealed.encode("utf-8")).hexdigest()

    by_state = defaultdict(list)
    for row in manifest:
        by_state[row["state_id"]].append(row)
    pairs = []
    for state_id, rows in sorted(by_state.items()):
        for left, right in itertools.combinations(sorted(rows, key=lambda item: item["candidate_anon_id"]), 2):
            left_id, right_id = left["candidate_anon_id"], right["candidate_anon_id"]
            left_seq = event_by_id[left_id]["state_sequence"]
            right_seq = event_by_id[right_id]["state_sequence"]
            common = min(len(left_seq), len(right_seq))
            first = next((index for index in range(common) if left_seq[index] != right_seq[index]), None)
            unresolved_event = event_by_id[left_id]["carry_status"] == "uncertain" or event_by_id[right_id]["carry_status"] == "uncertain"
            pair = {"state_id": state_id, "source_group": left["source_group"], "partition": left["partition"], "task": left["task"], "candidate_a": left_id, "candidate_b": right_id,
                    "first_physical_divergence": first, "divergence_phase": phase(first), "common_observed_states": common,
                    "divergence_within_first_16": None if unresolved_event else (first is not None and first <= 16), "divergence_observed_in_common_interval": None if unresolved_event else (first is not None),
                    "unresolved_due_to_early_end": first is None and len(left_seq) != len(right_seq),
                    "event_a": event_by_id[left_id]["carry_status"], "event_b": event_by_id[right_id]["carry_status"],
                    "carry_state_divergence": None if unresolved_event else (first is not None), "confirmed_divergence_step": first,
                    "carry_divergence_status": "cannot_determine" if unresolved_event else ("divergence_observed" if first is not None else "no_divergence_observed")}
            pairs.append(pair)

    # Only after the blind event table and pair physical table are sealed do we reveal outcomes.
    outcome_index = {}
    with open(index_path, encoding="utf-8") as handle:
        for row in json.load(handle):
            if row["candidate_id"] in ids:
                outcome_index[row["candidate_id"]] = bool(row["success"])
    for pair in pairs:
        pair["outcome_a"] = outcome_index[pair["candidate_a"]]
        pair["outcome_b"] = outcome_index[pair["candidate_b"]]
        pair["pair_type"] = "mixed_outcome" if pair["outcome_a"] != pair["outcome_b"] else "same_outcome_control"
        if pair["pair_type"] == "mixed_outcome" and pair["carry_state_divergence"]:
            if pair["event_a"] == "carry_established_and_maintained" and pair["event_b"] != pair["event_a"]:
                pair["successful_branch_relation"] = "a_success" if pair["outcome_a"] else "b_success"
            elif pair["event_b"] == "carry_established_and_maintained" and pair["event_a"] != pair["event_b"]:
                pair["successful_branch_relation"] = "b_success" if pair["outcome_b"] else "a_success"
            else:
                pair["successful_branch_relation"] = "not_applicable_or_not_unique"
        else:
            pair["successful_branch_relation"] = "not_applicable"
        pair["counterexample"] = pair["state_id"] == COUNTEREXAMPLE_STATE

    print(json.dumps({"blind_sha256": blind_sha256, "event_rows": event_rows, "pairs": pairs, "measurement": {"index_path": index_path, "remote_root": REMOTE_ROOT, "candidate_count": len(event_rows), "pair_count": len(pairs), "blind_sealed_before_outcome_read": True}}, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
