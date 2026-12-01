"""CPU-only historical evidence discovery and sealed-safe source partitioning."""
from collections import Counter, defaultdict
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

from controlled_common import atomic_bytes, digest, dump, evidence, now, read, sha, write_rows


ASSOCIATION_FIELDS = ("task", "source_demo_id", "initial_state_sha256", "bddl_sha256")


def association_lines(path):
    """Extract identifiers without deserializing test outcomes or trajectory paths."""
    for number, line in enumerate(path.read_text().splitlines(), 1):
        result = {}
        for key in ("split",) + ASSOCIATION_FIELDS:
            match = re.search(r'"' + key + r'"\s*:\s*("(?:[^"\\]|\\.)*")', line)
            if match:
                result[key] = json.loads(match[1])
        if not result.get("source_demo_id"):
            raise ValueError(f"Missing source association at {path}:{number}")
        result["evidence_path"] = str(path)
        result["evidence_line"] = number
        yield result


def inspect_sources(context):
    import h5py
    import numpy as np
    plan, root = context["plan"], context["root"]
    legacy_data = Path(plan["paths"]["source_root"]).parent
    associations, index_evidence = [], []
    # Do not follow compatibility symlinks, and never open historical trajectory files.
    for directory, subdirectories, filenames in __import__("os").walk(legacy_data, followlinks=False):
        subdirectories[:] = [name for name in subdirectories if not (Path(directory) / name).is_symlink()]
        if "index.jsonl" in filenames:
            path = Path(directory) / "index.jsonl"
            associations.extend(association_lines(path))
            index_evidence.append(evidence(path))
    # Failed demonstrations may have no trajectory row. Collection summaries/configs
    # preserve that the source was attempted and therefore historically used.
    used_ids = {r["source_demo_id"] for r in associations}
    collection_config = Path("/home/duankaidi/expierence/CureWM/configs/diagnosis_collection.json")
    config = read(collection_config)
    for task in config["tasks"]:
        for demo in config["sources"]:
            used_ids.add(f"libero_goal/{task['task']}/{demo}")
    index_evidence.append(evidence(collection_config))
    used_initials = {(r.get("task"), r.get("initial_state_sha256")) for r in associations}
    candidates = []
    excluded = []
    source_files = []
    task_counts = {}
    for task in plan["tasks"]:
        name = task["name"]
        source = Path(plan["paths"]["source_root"]) / (name + "_demo.hdf5")
        source_files.append(evidence(source))
        with h5py.File(source, "r") as handle:
            for index in range(*[plan["sources"]["candidate_demo_indices_inclusive"][0],
                                 plan["sources"]["candidate_demo_indices_inclusive"][1] + 1]):
                demo = f"demo_{index}"
                source_id = f"libero_goal/{name}/{demo}"
                group = handle["data"][demo]
                initial = np.asarray(group["states"][0], dtype=np.float64)
                initial_hash = hashlib.sha256(initial.tobytes()).hexdigest()
                attr_initial = np.asarray(group.attrs["init_state"], dtype=np.float64)
                if not np.array_equal(initial, attr_initial):
                    raise ValueError(f"Source init_state attribute differs from states[0]: {source_id}")
                xml = group.attrs["model_file"]
                if isinstance(xml, bytes):
                    xml = xml.decode()
                reasons = []
                if source_id in used_ids:
                    reasons.append("historically_used_source")
                if (name, initial_hash) in used_initials:
                    reasons.append("historical_or_sealed_initial_association")
                row = {"task": name, "source_demo_id": source_id, "demo": demo,
                       "source_path": str(source), "source_sha256": source_files[-1]["sha256"],
                       "initial_state_sha256": initial_hash,
                       "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
                       "initial_shape": list(initial.shape), "bddl_sha256": task["bddl_sha256"]}
                if reasons:
                    excluded.append({**row, "reasons": reasons})
                else:
                    candidates.append(row)
        eligible = [r for r in candidates if r["task"] == name]
        by_initial = defaultdict(list)
        for row in eligible:
            by_initial[row["initial_state_sha256"]].append(row)
        groups = []
        for initial_hash, members in by_initial.items():
            group_id = "group_" + digest([name, sorted(r["source_demo_id"] for r in members), initial_hash])[:24]
            for member in members:
                member["source_group"] = group_id
            groups.append(group_id)
        seed = plan["sources"]["partition_seed"]
        groups.sort(key=lambda g: digest([seed, name, g]))
        assignment = {}
        offset = 0
        for split, count in plan["sources"]["groups_per_task"].items():
            for group_id in groups[offset:offset + count]:
                assignment[group_id] = split
            offset += count
        fit_order = [g for g in groups if assignment.get(g) == "fit"]
        for row in eligible:
            row["split"] = assignment.get(row["source_group"], "unassigned")
            row["pilot"] = row["source_group"] in fit_order[:plan["collection"]["pilot_groups_per_task"]]
        task_counts[name] = {"candidate_demos": 40, "eligible_demos": len(eligible),
                             "independent_initial_groups": len(groups),
                             "split_groups": dict(Counter(assignment.values())),
                             "actual_branch_state_union": "pending_actual_collection"}
    result = {"time": now(), "rows": candidates, "excluded": excluded, "task_counts": task_counts,
              "historical_association_indices": index_evidence, "source_files": source_files,
              "association_rows": len(associations),
              "sealed_association_rows": sum(r.get("split") == "test" for r in associations),
              "test_trajectory_files_opened": 0, "test_labels_deserialized": False,
              "scaleup_source_count_qualified": all(
                  r["independent_initial_groups"] >= plan["sources"]["target_independent_groups_per_task"]
                  for r in task_counts.values())}
    dump(root / "manifests/sources.json", result)
    write_rows(root / "manifests/source_exclusions.jsonl", excluded)
    write_rows(root / "manifests/historical_associations.jsonl", associations)
    return result


def extract_metrics(context):
    plan, root = context["plan"], context["root"]
    plan_path = Path(context["protocol_path"])
    md = plan_path.with_suffix(".md")
    metrics = []

    def add(identifier, definition, stage, partition, unit, denominator, rule, op, threshold, field, required=True):
        if field.startswith("qualification."):
            actual = plan["qualification"][field.split(".", 1)[1]]
            if actual != threshold:
                raise ValueError("Acceptance threshold differs from source plan")
        metrics.append({"metric_id": identifier, "definition_zh": definition, "stage": stage,
                        "partition": partition, "statistical_unit": unit, "denominator": denominator,
                        "calculation": rule, "operator": op, "threshold": threshold,
                        "required_this_stage": required, "source_file": str(plan_path if field else md),
                        "source_section_or_field": field or "§6–7",
                        "source_sha256": sha(plan_path if field else md),
                        "check_entrypoint": "controlled_audit.py:audit"})

    for stage in ("pilot", "full"):
        partition = "fit_pilot" if stage == "pilot" else "all_collected"
        for identifier, definition in [
            ("source_isolation", "来源与封存关联无交集，实际起点关联不跨区"),
            ("restoration", "独立进程与正序逆序固定随机序的完整轨迹恢复一致"),
            ("input_mapping", "实际执行到模型输入无碰撞且动作坐标已验证"),
            ("alignment", "双视角顺序方向与固定t+16对齐，真实终止不补帧"),
            ("ids_and_commits", "候选状态配对清单与原子提交及原始文件身份哈希一致"),
            ("labels", "从逐步成功与终止轨迹独立重算终局标签一致")]:
            add(identifier, definition, stage, partition, "Boolean contract", "all applicable records",
                "all measured contracts true, nonempty evidence", "==", True, "")
        add("action_uniqueness", "至少80%状态有四个唯一模型动作块", stage, partition, "state",
            "complete four-candidate states", "four distinct model-input hashes / complete states", ">=", .8,
            "qualification.unique_four_action_state_fraction_minimum")
        add("consequence_difference", "异结果状态至少80%超过同动作重复噪声99分位", stage, partition,
            "mixed state", "complete mixed-outcome states", "max pair DINO distance > repeat Q99",
            ">=", .8, "qualification.mixed_state_difference_above_repeat_noise_fraction_minimum")
        add("metadata_structure", "构造元数据配对规则准确率45%至55%，并报告平局与种子编号步数", stage,
            partition, "mixed pair", "all mixed pairs", "identical family/severity ties score 0.5",
            "between", [.45, .55], "qualification.metadata_pair_accuracy_range")
    add("pilot_mixed_pairs", "至少50个异结果配对", "pilot", "fit_pilot", "pair", "mixed pairs",
        "sum n_success*n_failure per state", ">=", 50, "qualification.pilot_mixed_pairs_minimum")
    add("pilot_mixed_groups", "异结果配对来自至少8个关联组", "pilot", "fit_pilot", "group",
        "distinct groups with mixed pairs", "distinct association groups", ">=", 8,
        "qualification.pilot_independent_groups_minimum")
    for identifier, field, definition in [
        ("development_groups", "development_independent_groups_minimum", "开发区至少20独立组"),
        ("development_mixed_states", "development_mixed_states_minimum", "开发区至少40异结果状态"),
        ("development_mixed_groups", "development_groups_with_mixed_states_minimum", "开发区异结果状态涉及至少16组"),
        ("development_mixed_per_task", "development_groups_with_mixed_states_per_task_minimum", "开发区每任务至少8个异结果组")]:
        add(identifier, definition, "full", "development", "group" if "states" not in identifier else "state",
            "all committed development records", "independent committed-source recount", ">=",
            plan["qualification"][field], "qualification." + field)
    for identifier, field, definition in [
        ("future_reliability", "real_future_preference_accuracy_ci_lower_gt", "真实未来读出可靠性"),
        ("future_decision_gain", "oracle_combination_selection_gain_minimum", "真实未来选择增量至少3个百分点"),
        ("future_decision_ci", "oracle_combination_selection_gain_ci_lower_gt", "真实未来选择增量区间下界大于零")]:
        add(identifier, definition, "research_deferred", "development", "source association group",
            "requires later trained readouts", "later training and group bootstrap", ">" if "ci" in identifier or "reliability" in identifier else ">=",
            plan["qualification"][field], "qualification." + field, False)
    for identifier, definition in [("adapted_generator_gain", "适配生成器收益"),
                                   ("final_task_success", "最终任务成功率")]:
        add(identifier, definition, "research_deferred", "future_protocol", "episode/group",
            "requires later authorized experiment", "deferred to source plan sections 9–11", "deferred", None, "", False)
    # The plan fixes the representation family and the historical audit fixes
    # the already-used aggregation. Keep the operational resolution beside the
    # extracted metric instead of silently baking it into a checker.
    resolved = [
        {"metric_id": "consequence_difference",
         "resolution": "Use DINOv2 ViT-S/14 x_norm_patchtokens only, excluding CLS. Average the 256 patch tokens separately for primary and wrist cameras, then concatenate primary followed by wrist into 768 float32 values. Pair distance is the mean squared difference of these 768 values.",
         "basis": "Historical offline audit pooling rule and evidence_cache.py encoder output contract",
         "source_paths": ["outputs/offline_audit_20261112/report.md", "evidence_cache.py"]},
        {"metric_id": "repeat_noise",
         "resolution": "Use every complete pilot state after collection, select candidate_slot 0 before reading outcomes, and execute its first 16 controls twice from two fresh environments. Encode both t+16 dual-camera observations with the same DINO contract. The repeat-noise threshold is the linear-interpolated Q99 of one distance per state. States are ordered by state_id and no state is selected by outcome.",
         "basis": "Controlled collection protocol fixed action/state IDs and the plan's repeat-noise Q99 rule",
         "source_paths": ["plans/controlled_action_consequence_20261115.md"]}
    ]
    result = {"schema_version": 1, "source_plan": evidence(plan_path), "source_markdown": evidence(md),
              "metrics": metrics, "conflicts": [], "resolved_operational_definitions": resolved,
              "unresolved_operational_definitions": []}
    dump(root / "protocol/acceptance_metrics.json", result)
    return result


def inspect_assets(context):
    root, paths = context["root"], context["plan"]["paths"]
    legacy = Path("/home/duankaidi/expierence/CureWM")
    cp = legacy / "third_party/cosmos-policy"
    official = cp / "cosmos_policy/experiments/robot/libero/run_libero_eval.py"
    tree = ast.parse(official.read_text())
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "TASK_MAX_STEPS" for t in n.targets))
    goal_limit = next(ast.literal_eval(v) for k, v in zip(assignment.value.keys, assignment.value.values)
                      if isinstance(k, ast.Attribute) and k.attr == "LIBERO_GOAL")
    assets = [Path(paths["model_weights"]), Path(paths["action_statistics"]),
              legacy / "models/libero/t5_embeddings.pkl", legacy / "models/tokenizer/tokenizer.pth",
              Path(paths["output_root"]).parent / "task_local_evidence_20261109/assets/dinov2_vits14_pretrain.pth"]
    config = read(legacy / "configs/diagnosis_collection.json")
    mapping = {r["task"]: r for r in config["tasks"]}
    for task in context["plan"]["tasks"]:
        bddl = Path(mapping[task["name"]]["bddl"])
        if sha(bddl) != task["bddl_sha256"]:
            raise ValueError("Pinned BDDL changed")
        assets.append(bddl)
    versions = {}
    for name, path in [("cosmos", cp), ("simulation", Path(paths["simulation_root"]))]:
        versions[name] = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if versions["cosmos"] != context["plan"]["generator"]["base_revision"]:
        raise ValueError("Pinned Cosmos revision changed")
    result = {"assets": [evidence(p) for p in assets], "versions": versions,
              "official_horizon": goal_limit, "horizon_evidence": evidence(official),
              "horizon_matches_protocol": goal_limit == context["plan"]["collection"]["episode_step_limit"],
              "official_settling_steps": 10, "task_mapping": mapping,
              "runtime_dependencies": [evidence(legacy / "scripts" / name) for name in
                                       ("model_runtime.py", "visibility.py")],
              "historical_repositories_read_only": True}
    dump(root / "protocol/assets.json", result)
    return result


def historical_inventory(context):
    root = context["root"]
    data = root.parent
    definitions = [
        ("legacy_deployment", "CureWM单任务部署与两步训练接口", "legacy_curewm/outputs", ["train_smoke_cure_pretrained/result.json", "train_smoke_control_pretrained/result.json", "03_before_after/released/results.json"], "legacy_curewm/models", "CureWM与Control各2步。失败探针修正0/4，闭环失败恢复分母0。"),
        ("legacy_diagnosis_pilot", "失败区分三环诊断试点", "legacy_curewm/outputs/diagnosis_pilot_frozen", ["acceptance_final.json", "E0/results.json", "E1/results.json", "E2/results.json", "E3/results.json"], "legacy_curewm/diagnosis", "62条试点轨迹。冻结副本与diagnosis工作目录属于同一试点。"),
        ("legacy_collection_revision", "六任务受扰动分支采集与协议修订", "legacy_curewm/outputs/diagnosis_revision", ["collection_final.json", "full_verification.json", "post_acceptance.json"], "legacy_curewm/data/multitask/full", "57/60源，1767轨迹，1710扰动，952扰动失败。"),
        ("legacy_diagnosis_full", "六任务冻结模型三环全量诊断", "legacy_curewm/outputs/diagnosis_full", ["acceptance_final.json", "completion_audit.json", "E0/results.json", "E1/results.json", "E2/acceptance.json", "E3/results.json"], "legacy_curewm/diagnosis_full", "正式test关联仍封存，E2资格与正式执行分别记账。"),
        ("legacy_readout_transfer", "跨扰动家族与跨任务读出混淆诊断", "legacy_curewm/outputs/readout_transfer", ["verification.json", "tests.json", "results.json"], "legacy_curewm/outputs/readout_transfer", "复用旧train/eval，不增加独立来源。"),
        ("legacy_natural_failure", "自然失败闭环探测与重置种子纠正", "legacy_curewm/outputs/closed_loop", ["final_report.json", "reset_seed_audit.json", "probe_summary.json", "execution_ledger.json"], "legacy_curewm/data/closed_loop", "偏差预探测单独保存在closed_loop_reset_seed_deviation，停止判断以修正版为准。"),
        ("pixel_generation", "小型像素生成与动作视觉读出", "pixel_generation_20261108", ["delivery.json", "summary.json", "e1.json", "e3_encoded_step8000.json", "training_extension_analysis.json"], "pixel_generation_20261108", "生成器seed195，2000步对照与8000步终点，300步工程过拟合单列。"),
        ("pixel_structure", "像素残差值域与位移结构对照", "pixel_structure_20261108", ["delivery.json", "analysis.json", "auxiliary_decision.json", "serial_queue.json"], "pixel_structure_20261108", "A0/A1/B1主条件及A0-fast/A1-raw辅助各三种子。"),
        ("frozen_consequence", "冻结Cosmos后果读出结构", "frozen_consequence_20261109", ["delivery.json", "training_complete.json", "pair_audit.json", "evaluation.json", "independent_review/REVIEW.md"], "frozen_consequence_20261109/runs", "24次读出训练各2000步。比较改善完整池，显式差分无可靠增量。"),
        ("task_local_evidence", "冻结DINO与任务局部证据", "task_local_evidence_20261109", ["delivery.json", "training_complete.json", "evaluation.json", "independent_review/REVIEW.md"], "task_local_evidence_20261109/runs", "15次读出训练各8000步，best/final共30组评测。任务引导收益未建立。"),
        ("generation_adaptation", "参考动作后果生成适配", "action_consequence_generation_20261110", ["delivery.json", "training_matrix.json", "training_acceptance.json", "closed_loop_status.json", "evaluation.json"], "action_consequence_generation_20261110/runs", "12次生成训练各2000步与39次配套读出。闭环0 episode。中断后端尝试独立保留。"),
        ("offline_audit", "生成收益离线增量复核", "offline_audit_20261112", ["delivery.json", "audit.json", "inventory.json", "independent_recompute.json"], "action_consequence_generation_20261110/scores", "CPU复核，适配DINO特征缺失。真实未来AUROC增量约0.0114，选择增量−0.364pp。"),
        ("identifiability", "构造元数据捷径与可识别性修订审计", "identifiability_audit_20261114", ["REVIEW.md", "identifiability_audit.json", "identifiability_audit.py"], "identifiability_audit_20261114", "修订版保留真实未来79.10%信号，动作82.71%，同状态同家族同严重度异结果0对。"),
        ("fact_interface", "FACT发布模型原生接口", "fact", ["fact.json", "inference.json", "assets.json", "scenario.json"], "fact/checkpoint", "接口推理检查，论文训练与LIBERO迁移效果未执行。"),
    ]
    experiments = []
    for identifier, title, folder, filenames, weights, note in definitions:
        base = data / folder
        artifacts, missing = [], []
        for filename in ["report.md", "README.md"] + filenames:
            path = base / filename
            if not path.is_file():
                if filename in filenames:
                    missing.append(str(path))
                continue
            entry = evidence(path)
            # Preserve immutable small evidence copies rather than copied completion claims.
            destination = root / "inventory/evidence" / identifier / filename
            atomic_bytes(destination, path.read_bytes())
            entry["snapshot"] = str(destination)
            artifacts.append(entry)
        experiments.append({"experiment_id": identifier, "theme": title, "artifact_root": str(base),
                            "data_or_weights": str(data / weights), "summary": note,
                            "completion_status": "evidence_collected_requires_interpretation",
                            "evidence": artifacts, "missing": missing,
                            "code_identity": "see original delivery/implementation manifest and historical Git history",
                            "split": "historical train/eval, test sealed; eval repeatedly used for development"})
    # Include every metadata/report location in the project-scoped legacy tree.
    # No data HDF5, model tensor or sealed test result file is opened here.
    discovered = []
    for directory, subdirs, files in __import__("os").walk(data / "legacy_curewm/outputs", followlinks=False):
        subdirs[:] = [name for name in subdirs if not (Path(directory) / name).is_symlink()]
        for name in files:
            if name.endswith((".json", ".jsonl", ".md")) and ".test" not in name:
                path = Path(directory) / name
                discovered.append({"path": str(path), "bytes": path.stat().st_size})
    result = {"time": now(), "experiments": experiments, "discovery_index": discovered,
              "design_only": [{"theme": "同状态受控动作后果采集与普通适配方案",
                               "path": context["protocol_path"], "original_execution_authorized": False}],
              "preserved_constraints": ["原集合存在强构造元数据捷径",
                  "同状态同家族同严重度异结果对为零", "修订后真实未来仍有判别信号，动作选择增量尚未确立",
                  "旧差分结构收益不足以证明后果更准确"],
              "new_training_runs": 0, "test_trajectory_files_opened": 0}
    dump(root / "inventory/experiments_inventory.json", result)
    return result


def run(context):
    root = context["root"]
    for name in ("inventory", "protocol", "manifests", "raw", "features", "qa", "previews", "logs", "tmp", "cache"):
        (root / name).mkdir(parents=True, exist_ok=True)
    metrics = extract_metrics(context)
    sources = inspect_sources(context)
    assets = inspect_assets(context)
    inventory = historical_inventory(context)
    dump(root / "protocol/code_identity.json", context["code"])
    dump(root / "qa/inventory_result.json", {"time": now(), "experiment_themes": len(inventory["experiments"]),
         "sources": sources["task_counts"], "horizon_verified": assets["horizon_matches_protocol"],
         "metrics": len(metrics["metrics"]), "unresolved": metrics["unresolved_operational_definitions"]})
    print(json.dumps(read(root / "qa/inventory_result.json"), ensure_ascii=False, indent=2))
