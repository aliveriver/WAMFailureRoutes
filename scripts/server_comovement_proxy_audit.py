import csv
import hashlib
import itertools
import json
import sys
from collections import defaultdict

import h5py
import numpy as np

ROOT = "/srv/wam/data/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
PERSIST = 3
TARGET_STEP_M = 0.002
EEF_STEP_M = 0.003
PAIR_TARGET_M = 0.005
PAIR_TARGET_RAD = np.deg2rad(5.0)
PAIR_EEF_M = 0.005
RELATIVE_RESIDUAL_M = 0.015
COSINE_MIN = 0.5


def first_run(values, width=PERSIST):
    for i in range(len(values) - width + 1):
        if all(values[i:i + width]):
            return i
    return None


def phase(step):
    if step is None:
        return "not_observed"
    if step < 16:
        return "block"
    if step <= 18:
        return "boundary"
    return "continuation"


def quat_angle(q1, q2):
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    q2 = q2 / max(np.linalg.norm(q2), 1e-12)
    return float(2 * np.arccos(min(1.0, abs(float(np.dot(q1, q2))))))


def run_start(values):
    i = first_run(values)
    return None if i is None else i + 1


def run_confirm(values):
    i = first_run(values)
    return None if i is None else i + PERSIST


def classify(path):
    with h5py.File(path, "r") as h:
        pose = np.asarray(h["truth/object_pose"], dtype=np.float64)
        eef = np.asarray(h["truth/proprio"], dtype=np.float64)[:, 2:5]
        raw_contacts = np.asarray(h["truth/finger_contacts"], dtype=bool)
        t16_pose = np.asarray(h["truth/t_plus_16/object_pose"], dtype=np.float64)
        t16_eef = np.asarray(h["truth/t_plus_16/proprio"], dtype=np.float64)[2:5]
        t16_contacts = np.asarray(h["truth/t_plus_16/finger_contacts"], dtype=bool)
    if not (len(pose) == len(eef) == len(raw_contacts)):
        raise ValueError("inconsistent state lengths")
    contacts = np.any(raw_contacts, axis=tuple(range(1, raw_contacts.ndim))) if raw_contacts.ndim > 1 else raw_contacts
    if not (np.allclose(pose[16], t16_pose) and np.allclose(eef[16], t16_eef) and bool(contacts[16]) == bool(np.any(t16_contacts))):
        raise ValueError("t_plus_16 alignment check failed")

    target_delta = np.diff(pose[:, :3], axis=0)
    eef_delta = np.diff(eef, axis=0)
    target_step = np.linalg.norm(target_delta, axis=1)
    eef_step = np.linalg.norm(eef_delta, axis=1)
    cos = np.zeros(len(target_delta))
    residual = np.linalg.norm(target_delta - eef_delta, axis=1)
    for i, (td, ed) in enumerate(zip(target_delta, eef_delta)):
        denom = np.linalg.norm(td) * np.linalg.norm(ed)
        cos[i] = np.dot(td, ed) / denom if denom else 0.0
    proxy_transition = ((target_step >= TARGET_STEP_M) & (eef_step >= EEF_STEP_M) &
                        (residual <= RELATIVE_RESIDUAL_M) & (cos >= COSINE_MIN))
    proxy_transition &= contacts[:-1] | contacts[1:]
    proxy_start = run_start(proxy_transition.tolist())
    proxy_confirm = run_confirm(proxy_transition.tolist())
    if proxy_confirm is None:
        proxy_status = "proxy_uncertain" if np.any(contacts) else "proxy_not_established"
        lost = None
    else:
        lost = first_run((~proxy_transition[proxy_confirm - 1:]).tolist())
        proxy_status = "proxy_established_then_lost" if lost is not None else "proxy_established_and_maintained"
    proxy_state = np.zeros(len(pose), dtype=np.int8)
    if proxy_confirm is not None:
        proxy_state[proxy_confirm:] = 1
        if lost is not None:
            proxy_state[proxy_confirm + lost:] = 2
    motion_start = next((i + 1 for i, x in enumerate(target_step) if x >= TARGET_STEP_M), None)
    eef_start = next((i + 1 for i, x in enumerate(eef_step) if x >= EEF_STEP_M), None)
    contact_start = next((i for i in range(1, len(contacts)) if not contacts[i - 1] and contacts[i]), 0 if contacts[0] else None)
    return {
        "pose": pose.tolist(), "eef": eef.tolist(), "contacts": contacts.astype(int).tolist(),
        "proxy_state": proxy_state.tolist(), "target_motion_start": motion_start,
        "eef_motion_start": eef_start, "contact_start": contact_start,
        "proxy_start": proxy_start, "proxy_confirm": proxy_confirm,
        "proxy_status": proxy_status, "trajectory_states": len(pose),
        "t16_contact": bool(contacts[16]),
        "t16_target_motion": motion_start is not None and motion_start <= 16,
        "t16_proxy_confirmed": proxy_confirm is not None and proxy_confirm <= 16,
        "contact_frames": int(np.sum(contacts)), "alignment_check": "passed",
    }


def pair_metric(a, b):
    common = min(a["trajectory_states"], b["trajectory_states"])
    target_diff = []
    eef_diff = []
    contact_diff = []
    proxy_diff = []
    for i in range(common):
        pa, pb = np.asarray(a["pose"][i]), np.asarray(b["pose"][i])
        target_diff.append(np.linalg.norm(pa[:3] - pb[:3]) >= PAIR_TARGET_M or quat_angle(pa[3:7], pb[3:7]) >= PAIR_TARGET_RAD)
        eef_diff.append(np.linalg.norm(np.asarray(a["eef"][i]) - np.asarray(b["eef"][i])) >= PAIR_EEF_M)
        contact_diff.append(bool(a["contacts"][i]) != bool(b["contacts"][i]))
        proxy_diff.append(a["proxy_state"][i] != b["proxy_state"][i])
    physical = [bool(x or y) for x, y in zip(target_diff, contact_diff)]
    target_confirm = run_confirm(target_diff)
    eef_confirm = run_confirm(eef_diff)
    contact_confirm = run_confirm(contact_diff)
    proxy_confirm = run_confirm(proxy_diff)
    physical_confirm = run_confirm(physical)
    return {
        "common_states": common, "target_start": run_start(target_diff), "target_confirm": target_confirm,
        "target_phase": phase(target_confirm), "contact_start": run_start(contact_diff), "contact_confirm": contact_confirm,
        "contact_phase": phase(contact_confirm), "eef_start": run_start(eef_diff), "eef_confirm": eef_confirm,
        "eef_phase": phase(eef_confirm), "proxy_start": run_start(proxy_diff), "proxy_confirm": proxy_confirm,
        "proxy_phase": phase(proxy_confirm), "physical_start": run_start(physical), "physical_confirm": physical_confirm,
        "physical_phase": phase(physical_confirm), "target_divergence": target_confirm is not None,
        "contact_divergence": contact_confirm is not None, "eef_divergence": eef_confirm is not None,
        "proxy_divergence": proxy_confirm is not None, "physical_divergence": physical_confirm is not None,
        "within_first_16": physical_confirm is not None and physical_confirm <= 16,
        "cannot_compare_after": common < max(a["trajectory_states"], b["trajectory_states"]),
    }


def main():
    manifest = list(csv.DictReader(sys.stdin.read().splitlines()))
    ids = {r["candidate_anon_id"] for r in manifest}
    if len(manifest) != 124 or len(ids) != 124:
        raise ValueError("expected fixed 124-candidate anonymous manifest")
    index_path = f"{ROOT}/revision_20261118/delivery_20261119/final_audit/candidates.json"
    with open(index_path, encoding="utf-8") as f:
        index = {r["candidate_id"]: r for r in json.load(f) if r["candidate_id"] in ids}
    if set(index) != ids:
        raise ValueError("not all anonymous candidates resolve")
    measured = {}
    events = []
    for row in manifest:
        raw = index[row["candidate_anon_id"]]["raw"]["path"]
        measured[row["candidate_anon_id"]] = classify(raw)
        m = measured[row["candidate_anon_id"]]
        events.append({**{k: row[k] for k in ("state_id", "source_group", "partition", "task", "decision_step", "candidate_anon_id")},
                       **{k: m[k] for k in ("target_motion_start", "eef_motion_start", "contact_start", "proxy_start", "proxy_confirm", "proxy_status", "t16_contact", "t16_target_motion", "t16_proxy_confirmed", "trajectory_states", "contact_frames", "alignment_check")},
                       "target_motion_phase": phase(m["target_motion_start"]), "proxy_confirm_phase": phase(m["proxy_confirm"]),
                       "applicability": "applicable_grasp_or_transport_task", "confidence": "screening_measurement",
                       "notes": "Blind physical annotation; no outcome, reward, termination, or outcome-named path read."})
    by_state = defaultdict(list)
    for row in manifest:
        by_state[row["state_id"]].append(row)
    pairs = []
    for state_id, rows in sorted(by_state.items()):
        for left, right in itertools.combinations(sorted(rows, key=lambda r: r["candidate_anon_id"]), 2):
            metric = pair_metric(measured[left["candidate_anon_id"]], measured[right["candidate_anon_id"]])
            pairs.append({"state_id": state_id, "source_group": left["source_group"], "partition": left["partition"], "task": left["task"],
                          "candidate_a": left["candidate_anon_id"], "candidate_b": right["candidate_anon_id"], **metric,
                          "notes": "Fixed unordered pair; physical metrics sealed before outcome reveal."})
    blind_payload = {"events": events, "pairs": pairs}
    blind_hash = hashlib.sha256(json.dumps(blind_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    print(json.dumps({"events": events, "pairs": pairs, "blind_hash": blind_hash,
                      "measurement": {"candidate_count": len(events), "pair_count": len(pairs), "outcomes_read": False, "server_write_attempted": False, "gpu_used": False}},
                     ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
