"""Audit committed data and construct a content-bound, fail-closed pilot gate."""
from collections import defaultdict
import itertools
import json
from pathlib import Path
import subprocess
import sys
import hashlib

from controlled_common import (check_artifact, digest, dump, evidence, extension_identities,
                               now, read, rows, sha, write_rows)


def frozen_identity(context):
    """Recover the collection identity from immutable commit records.

    The collector binds every commit to its code identity. The audit code may
    evolve after collection, so deriving this value from the current audit
    checkout would incorrectly reject an otherwise consistent collection.
    """
    commit_paths = sorted((context["root"] / "manifests/commits").glob("*.json"))
    if not commit_paths:
        raise ValueError("No committed artifacts available for identity recovery")
    expected = read(commit_paths[0])["identity"]
    for path in commit_paths[1:]:
        if read(path)["identity"] != expected:
            raise ValueError(f"Committed artifact identity conflict in {path}")
    if expected.get("protocol_sha256") != context["protocol_sha256"]:
        raise ValueError("Committed artifacts belong to a different protocol")
    if expected.get("execution_sha256") != context["execution_sha256"]:
        raise ValueError("Committed artifacts belong to a different execution")
    return expected


def audit_identity_scope(context, phase):
    """Return allowed identities and source-group ownership for this audit phase."""
    if phase != "full":
        expected = frozen_identity(context)
        key = json.dumps(expected, sort_keys=True, separators=(",", ":"))
        return {key: expected}, None
    identities = extension_identities(context)
    source_rows = read(context["root"] / "manifests/sources.json")["rows"]
    formal = read(context["root"] / "manifests/partition_manifest.json")["rows"]
    pilot_groups = {row["source_group"] for row in source_rows if row.get("pilot")}
    formal_groups = {row["source_group"] for row in formal}
    pilot_key = json.dumps(identities["pilot"], sort_keys=True, separators=(",", ":"))
    extension_key = json.dumps(identities["extension"], sort_keys=True, separators=(",", ":"))
    return {
        pilot_key: identities["pilot"],
        extension_key: identities["extension"],
    }, {"identity_to_owner": {pilot_key: "pilot", extension_key: "extension"},
         "groups": {"pilot": pilot_groups, "extension": formal_groups - pilot_groups},
         "formal": formal_groups}


def committed_for_audit(context, expected, scope=None):
    result = []
    for path in sorted((context["root"] / "manifests/commits").glob("*.json")):
        record = read(path)
        key = json.dumps(record.get("identity"), sort_keys=True, separators=(",", ":"))
        if key not in expected:
            raise ValueError(f"Committed artifact identity conflict in {path}")
        manifest = check_artifact(context["root"], record)
        if record.get("candidate_id") != manifest.get("candidate_id"):
            raise ValueError(f"Commit/manifest candidate ID mismatch in {path}")
        if scope is not None:
            owner = scope["identity_to_owner"].get(key)
            if owner is None or manifest.get("source_group") not in scope["groups"][owner]:
                raise ValueError(f"Committed artifact source scope conflict in {path}")
        result.append((record, manifest))
    return result


def recovery(context, expected, scope=None, identity_for_output=None):
    root = context["root"]
    anomalies = []
    accepted = []
    try:
        accepted = committed_for_audit(context, expected, scope)
    except Exception as error:
        anomalies.append({"type": "commit_integrity_or_identity", "error": repr(error)})
    referenced = {str((root / c["data"]["path"]).resolve()) for c, _ in accepted}
    for path in (root / "raw").rglob("*.hdf5"):
        if str(path.resolve()) not in referenced:
            anomalies.append({"type": "orphan_uncommitted_file", "path": str(path), "sha256": sha(path),
                              "action": "retained_pending_verified_normal_commit_reconciliation"})
    for path in (root / "tmp/attempts").glob("*/failure.json"):
        anomalies.append({"type": "failed_attempt", "evidence": evidence(path)})
    result = {"time": now(), "identity": identity_for_output or next(iter(expected.values())),
              "allowed_identities": list(expected.values()), "verified_commits": len(accepted),
              "anomalies": anomalies, "status": "pass" if not anomalies else "fail",
              "resume_basis": "verified commit records and full artifact hashes"}
    dump(root / "qa/recovery_audit.json", result)
    return result


def audit(context, phase):
    root = context["root"]
    allowed_identities, scope = audit_identity_scope(context, phase)
    collection_id = next(iter(allowed_identities.values())) if phase != "full" else allowed_identities[
        json.dumps(extension_identities(context)["extension"], sort_keys=True, separators=(",", ":"))]
    recovery_result = recovery(context, allowed_identities, scope, collection_id)
    independent_command = [sys.executable, "-B", str(context["repository"] / "controlled_independent.py"),
                           "--root", str(root), "--episode-limit",
                           str(context["plan"]["collection"]["episode_limit"])]
    process = subprocess.run(independent_command, capture_output=True, text=True)
    dump(root / "qa/independent_execution.json", {"command": independent_command,
         "exit_code": process.returncode, "stdout": process.stdout, "stderr": process.stderr, "time": now()})
    independent = read(root / "qa/independent_recount.json")
    entries = committed_for_audit(context, allowed_identities, scope)
    candidates = [m for _, m in entries]
    by_state = defaultdict(list)
    for row in candidates:
        by_state[row["state_id"]].append(row)
    states = []
    pairs = []
    for sid, members in sorted(by_state.items()):
        if len(members) != 4 or {m["candidate_slot"] for m in members} != {0, 1, 2, 3}:
            continue
        if len({m["actual_branch_state_sha256"] for m in members}) != 1:
            continue
        ids = sorted(m["candidate_id"] for m in members)
        success_count = sum(m["terminal_success"] for m in members)
        states.append({"state_id": sid, "candidate_ids": ids, "candidate_ids_sha256": digest(ids),
                       "source_group": members[0]["source_group"], "partition": members[0]["partition"],
                       "task": members[0]["task"], "mixed": 0 < success_count < 4,
                       "mixed_pair_count": success_count * (4 - success_count),
                       "unique_inputs": independent.get("states", {}).get(sid, {}).get("unique_inputs")})
        lookup = {m["candidate_id"]: m for m in members}
        for a, b in itertools.combinations(ids, 2):
            pairs.append({"pair_id": "pair_" + digest([sid, a, b])[:32], "state_id": sid,
                          "left_candidate_id": a, "right_candidate_id": b,
                          "mixed": lookup[a]["terminal_success"] != lookup[b]["terminal_success"],
                     "source_group": members[0]["source_group"], "partition": members[0]["partition"]})
    write_rows(root / "manifests/states.jsonl", states)
    write_rows(root / "manifests/candidates.jsonl", candidates)
    write_rows(root / "manifests/pairs.jsonl", pairs)
    dump(root / "manifests/index_hashes.json", {name: evidence(root / "manifests" / (name + ".jsonl"))
         for name in ("states", "candidates", "pairs")})
    mixed_pairs = sum(s["mixed_pair_count"] for s in states)
    measured = {"candidates": len(candidates),
                "candidate_successes": sum(bool(row["terminal_success"]) for row in candidates),
                "candidate_failures": sum(not bool(row["terminal_success"]) for row in candidates),
                "complete_states": len(states), "pairs": len(pairs),
                "pair_mixed": sum(bool(pair["mixed"]) for pair in pairs),
                "pair_same_outcome": sum(not bool(pair["mixed"]) for pair in pairs),
                "mixed_pairs": mixed_pairs,
                "mixed_groups": len({s["source_group"] for s in states if s["mixed"]})}
    independent_counts = independent["counts"]
    counts_equal = all(measured[key] == independent_counts[key] for key in
                       ("candidates", "complete_states", "pairs", "mixed_pairs", "mixed_groups"))
    metrics = read(root / "protocol/acceptance_metrics.json")
    results = []
    for metric in metrics["metrics"]:
        item = {"metric_id": metric["metric_id"], "stage": metric["stage"], "value": None,
                "n": 0, "status": "deferred" if metric["stage"] == "research_deferred" else "not_run", "evidence": []}
        diagnostic_available = (phase == "pilot" and metric["metric_id"] == "metadata_structure" and
                                (root / "qa/metadata_audit.json").exists())
        if metric["stage"] == phase or diagnostic_available:
            key = metric["metric_id"]
            applicable = bool(candidates)
            if key == "pilot_mixed_pairs":
                item.update(value=measured["mixed_pairs"], n=len(pairs),
                            status="pass" if measured["mixed_pairs"] >= metric["threshold"] else "fail")
            elif key == "pilot_mixed_groups":
                item.update(value=measured["mixed_groups"], n=measured["mixed_groups"],
                            status="pass" if measured["mixed_groups"] >= metric["threshold"] else "fail")
            elif key in ("ids_and_commits", "alignment", "labels") and candidates:
                passed = counts_equal and independent["status"] == "pass" and recovery_result["status"] == "pass"
                item.update(value=passed, n=len(candidates), status="pass" if passed else "fail")
            elif key == "source_isolation" and candidates:
                source_info = read(root / "manifests/sources.json")
                historical = {row["source_demo_id"] for row in rows(root / "manifests/historical_associations.jsonl")}
                groups = defaultdict(set)
                for row in candidates:
                    groups[row["source_group"]].add(row["partition"])
                value = (source_info.get("test_trajectory_files_opened") == 0 and
                         source_info.get("test_labels_deserialized") is False and
                         all(row["source_demo_id"] not in historical for row in candidates) and
                         all(len(splits) == 1 for splits in groups.values()))
                item.update(value=value, n=len(candidates), status="pass" if value else "fail")
            elif key == "restoration":
                restore_path = root / ("qa/restoration_full.json" if phase == "full" else "qa/restoration.json")
                restore = read(restore_path) if restore_path.exists() else {}
                expected_restore_identity = collection_id if phase == "full" else next(iter(allowed_identities.values()))
                value = restore.get("status") == "pass" and restore.get("identity") == expected_restore_identity
                item.update(value=value, n=restore.get("verified_source_groups", 0), status="pass" if value else "fail")
            elif key == "input_mapping" and candidates:
                by_state_hash = defaultdict(list)
                for row in candidates:
                    with __import__("h5py").File(row["data_file"], "r") as handle:
                        executed = handle["actions/executed_actions"][:]
                        model = handle["actions/model_actions"][:]
                        by_state_hash[row["state_id"]].append((hashlib.sha256(executed.tobytes()).hexdigest(),
                                                                hashlib.sha256(model.tobytes()).hexdigest(),
                                                                executed.shape == (16, 7), model.shape == (16, 7)))
                value = bool(by_state_hash) and all(len(rows_) == 4 and
                         len({r[0] for r in rows_}) == 4 and len({r[1] for r in rows_}) == 4 and
                         all(r[2] and r[3] for r in rows_) for rows_ in by_state_hash.values())
                item.update(value=value, n=len(candidates), status="pass" if value else "fail")
            elif key == "action_uniqueness" and states:
                value = sum(s["unique_inputs"] == 4 for s in independent["states"].values()) / len(states)
                item.update(value=value, n=len(states), status="pass" if value >= metric["threshold"] else "fail")
            elif key == "consequence_difference" and (root / "qa/dino_feature_audit.json").exists():
                feature_audit = read(root / "qa/dino_feature_audit.json")
                difference = feature_audit["consequence_difference"]
                value = difference["fraction"]
                item.update(value=value, n=difference["mixed_states"],
                            status="pass" if value is not None and value >= metric["threshold"] else "fail")
                item["evidence"].append(evidence(root / "qa/dino_feature_audit.json"))
            elif key == "metadata_structure" and (root / "qa/metadata_audit.json").exists():
                metadata_audit = read(root / "qa/metadata_audit.json")
                pair_result = metadata_audit["pair_level"]
                value = pair_result["mixed_pair_score"]
                item.update(value=value, n=pair_result["mixed_pairs"],
                            status="pass" if value is not None and metric["threshold"][0] <= value <= metric["threshold"][1] else "not_informative",
                            candidate_level=metadata_audit["candidate_level"],
                            pair_level=pair_result,
                            evidence_status=metadata_audit["status"])
            elif key == "development_gate" and phase == "full":
                threshold = metric["threshold"]
                development = [s for s in states if s["partition"] == "development"]
                mixed = [s for s in development if s["mixed"]]
                groups = {s["source_group"] for s in mixed}
                tasks = {s["task"] for s in mixed}
                value = {"mixed_states": len(mixed), "mixed_groups": len(groups),
                         "tasks_with_mixed_group": len(tasks),
                         "development_groups": len({s["source_group"] for s in development}),
                         "development_states": len(development)}
                passed = all(value[name] >= threshold[name] for name in threshold)
                item.update(value=value, n=len(development), status="pass" if passed else "fail")
            item["evidence"] = [evidence(root / "qa/independent_recount.json")]
            if key == "consequence_difference" and (root / "qa/dino_feature_audit.json").exists():
                item["evidence"].append(evidence(root / "qa/dino_feature_audit.json"))
            if key == "metadata_structure" and (root / "qa/metadata_audit.json").exists():
                item["evidence"].append(evidence(root / "qa/metadata_audit.json"))
        results.append(item)
    output = {"time": now(), "phase": phase, "identity": collection_id, "measured": measured,
              "independent_counts_equal": counts_equal, "results": results,
              "unresolved": metrics["unresolved_operational_definitions"]}
    results_path = root / ("qa/full_acceptance_results.json" if phase == "full" else "qa/acceptance_results.json")
    dump(results_path, output)
    required_ids = {m["metric_id"] for m in metrics["metrics"] if m["stage"] == phase and m["required_this_stage"]}
    required = [r for r in results if r["stage"] == phase and r["metric_id"] in required_ids]
    bound = [evidence(root / "protocol/acceptance_metrics.json"), evidence(results_path),
             evidence(root / "qa/independent_recount.json"), evidence(root / "manifests/index_hashes.json"),
             evidence(context["repository"] / "controlled_audit.py"),
             evidence(context["repository"] / "controlled_independent.py")]
    if (root / "qa/dino_feature_audit.json").exists():
        bound.extend([evidence(root / "qa/dino_feature_audit.json"),
                      evidence(context["repository"] / "controlled_features.py")])
    if (root / "qa/metadata_audit.json").exists():
        bound.extend([evidence(root / "qa/metadata_audit.json"),
                      evidence(context["repository"] / "controlled_metadata_audit.py")])
    gate = {"identity": collection_id, "status": "pass" if required and all(r["status"] == "pass" for r in required)
            and not metrics["unresolved_operational_definitions"] else "fail",
            "required_results": required, "bound_evidence": bound,
            "raw_manifest_sha256": independent["raw_manifest_sha256"], "time": now()}
    gate_path = root / ("qa/development_gate.json" if phase == "full" else "qa/pilot_gate.json")
    dump(gate_path, gate)
    stage = {"stage": phase, "time": now(), "identity": collection_id,
             "inputs": [evidence(root / "manifests/sources.json"), evidence(root / "qa/independent_recount.json"),
                        evidence(results_path)],
             "outputs": [evidence(root / "manifests/states.jsonl"), evidence(root / "manifests/candidates.jsonl"),
                         evidence(root / "manifests/pairs.jsonl"), evidence(gate_path)],
             "independent_checks": {"raw_recount": independent["status"], "counts_equal": counts_equal,
                                    "recovery_audit": recovery_result["status"]},
             "expected": {"candidates": "actual committed files", "complete_states": "actual four-slot states"},
             "measured": measured, "judgement": gate["status"],
             "exclusions": read(root / "manifests/sources.json").get("excluded", [])}
    dump(root / "qa/stage_evidence.json", stage)
    print(json.dumps({"counts": measured, "gate": gate["status"], "unresolved": output["unresolved"]}, ensure_ascii=False))
    return output
