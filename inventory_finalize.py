"""Interpret saved historical machine evidence without rerunning any experiment."""
import argparse
import json
from pathlib import Path

from controlled_common import atomic_bytes, dump, evidence, read


def finalize(root):
    inventory_path = root / "inventory/experiments_inventory.json"
    inventory = read(inventory_path)
    base = root / "inventory/evidence"
    details = {
        "legacy_deployment": {
            "status": "completed_engineering_only", "changes": "发布策略到Control/CureWM各两步全参数短训练",
            "actual": {"sampled_episodes": 62, "success": 37, "failure": 25,
                       "training_runs": 2, "updates_per_run": 2, "policy_evaluation_episodes": 6,
                       "fixed_failed_action_probes_per_model": 4},
            "result": "三模型两初态全部成功，固定失败动作探针修正0/4。恢复分母0。",
            "limits": "单任务流水线工程验证，首次单卡Adam OOM与随机初始化无效尝试保留历史日志。",
            "reuse": "发布权重、动作统计、T5缓存、独立模型和仿真环境、原生运行接口"},
        "legacy_diagnosis_pilot": {
            "status": "completed", "changes": "冻结模型的原生价值、真实未来与条件干预诊断",
            "actual": {"trajectories": 62, "configuration_jobs": 450, "seed_calls": 1350,
                       "physical_zero_calls": 75, "reviewed_pngs": 40, "new_model_training_runs": 0},
            "result": "原基线逐位复现，物理零输入探针最大误差2.5242541390468887e-10。",
            "limits": "单任务试点。diagnosis与diagnosis_pilot_frozen为工作区和冻结副本，不能重复计轮次。",
            "reuse": "对齐合同、任务参数化与冻结接口验证"},
        "legacy_collection_revision": {
            "status": "completed_with_exclusions", "changes": "六任务六家族五严重度的真实扰动执行与四通道可见性修订",
            "actual": {"requested_sources": 60, "eligible_sources": 57, "trajectories": 1767,
                       "nominal": 57, "perturbed": 1710, "failed_perturbed": 952,
                       "train_eval_test_sources": [23, 17, 17], "prefix_max_difference": 0.0},
            "result": "三源原示范重放失败被排除，四通道1710/1710，部分家族严重度曲线不单调。",
            "limits": "构造元数据与结果强相关。952对含历史全部分区，仅为原报告归属数。",
            "reuse": "原始动作/状态/图像、历史来源和封存关联排除标识"},
        "legacy_diagnosis_full": {
            "status": "completed_historical", "changes": "六任务冻结Cosmos全量三环诊断",
            "actual": {"sources": 57, "configuration_jobs": 6608, "successful_seed_calls": 19824,
                       "E0_E1_queries": 1904, "E3_E4_stratified_pairs": 200},
            "result": "E0原生价值AUROC0.506503，E1真实未来AUROC0.560503。",
            "limits": "历史正式E2曾执行，其封存结果文件本轮未打开。旧test使用归属于当时实验，不能作为本轮新最终测试。",
            "reuse": "固定动作条件接口和机器作业账目"},
        "legacy_readout_transfer": {
            "status": "completed", "changes": "跨六家族、跨任务和同家族动作拼接的CPU读出诊断",
            "actual": {"queries": 1316, "pairs": 658, "train_queries": 756, "eval_queries": 560,
                       "sources": 40, "eval_sources": 17, "cached_seed_artifacts": 3948,
                       "new_generator_training_runs": 0},
            "result": "全eval动作AUROC0.947347，预测全局视觉0.746110。留家族动作0.785872，视觉0.666943。",
            "limits": "旧train/eval探索，条件区间未重拟合模型。",
            "reuse": "独立分组bootstrap和动作捷径诊断"},
        "legacy_natural_failure": {
            "status": "completed_insufficient_natural_failures", "changes": "冻结策略自然失败探测及重置种子偏差纠正",
            "actual": {"valid_episodes": 57, "valid_queries": 429, "independent_sources": 19,
                       "failures": 0, "invalid_episodes_retained": 57, "invalid_queries": 440,
                       "invalid_fixed_calls_retained": 59, "valid_fixed_calls": 0},
            "result": "57/57成功，按预设小于5%失败率规则停止。",
            "limits": "自然失败不足，失败恢复和失败预测机制缺少有效分母。",
            "reuse": "双解释器IPC、固定种子重置审计"},
        "pixel_generation": {
            "status": "completed", "changes": "小型像素生成器与匹配动作/视觉读出，延长2000步到8000步",
            "actual": {"main_generator_seeds": 1, "generator_terminal_updates": 8000,
                       "comparison_update": 2000, "engineering_overfit_updates": 300,
                       "certified_unique_scorers": 27, "train_eval_sources": [23, 17],
                       "train_eval_windows": [3347, 2751], "eval_queries": 406},
            "result": "2000步RGB L1 0.068343，相应复制基线0.077211。执行动作读出远强于单纯未来图像读出。",
            "limits": "窗口与评分器种子不增加独立来源，多轮开发eval复用。",
            "reuse": "像素模型、动作/视觉评分与替换控制工程实现"},
        "pixel_structure": {
            "status": "completed", "changes": "A0/A1/B1与梯度/值域辅助A0-fast/A1-raw，五条件三种子",
            "actual": {"generator_runs": 15, "updates_per_generator": 8000,
                       "certified_unique_scorers": 96, "train_eval_sources": [23, 17]},
            "result": "残差/位移结构的方向随条件与评分协议变化，后续路线转向冻结大模型和真实后果。",
            "limits": "像素结构改善不能证明真实物理后果判别提升。",
            "reuse": "完整种子矩阵、训练曲线、匹配辅助对照和CPU导出"},
        "frozen_consequence": {
            "status": "completed_negative_structure_result", "changes": "冻结Cosmos与Wan RGB特征，比较单未来/双未来/匹配差分/动作读出及wrist_tilt留出",
            "actual": {"training_runs": 24, "updates_per_run": 2000, "fit_validation_eval_groups": [16, 7, 17],
                       "train_eval_states": [220, 168], "train_eval_candidates": [1941, 1425],
                       "final_train_eval_pairs": [10398, 7108], "eval_mixed_pairs": 3299,
                       "unique_conditions": 3075, "shared_states": 388},
            "result": "主池双未来68.89%，单未来48.84%，匹配差分67.14%，动作93.16%。",
            "limits": "严格同家族同严重度异结果对0，裁剪及冲突排除记录保留，双未来收益不推广到相近动作。",
            "reuse": "实际DiT动作注入、精度碰撞审计、共享缓存和冻结根检查"},
        "task_local_evidence": {
            "status": "completed_negative_guidance_result", "changes": "VAE、DINO普通/任务引导/当前引导与真实未来普通读出",
            "actual": {"training_runs": 15, "updates_per_run": 8000, "best_final_evaluations": 30,
                       "fit_validation_eval_groups": [16, 7, 17]},
            "result": "best异结果准确率VAE59.50%、DINO58.89%、任务57.01%、当前59.13%、真实84.40%。",
            "limits": "任务引导未超过普通头，终点过拟合。真实未来增益含旧集合构造影响。",
            "reuse": "固定DINOv2-vits14、预处理及真实未来特征"},
        "generation_adaptation": {
            "status": "completed_closed_loop_gate_failed", "changes": "普通/参考差分结构×基本/干预监督，三生成器种子",
            "actual": {"generator_runs": 12, "updates_per_generator": 2000,
                       "matched_readout_runs": 39, "eval_candidates": 1425,
                       "eval_pairs": 7108, "eval_mixed_pairs": 3299, "closed_loop_episodes": 0},
            "result": "固定读出差分+干预减普通+干预+5.707pp，DINO后果差异MSE差分2.653832、普通2.174486、冻结2.032852。",
            "limits": "DINO改善门槛未过。后端不对齐中断尝试单列，旧配套DINO特征已清理。",
            "reuse": "531万参数普通适配实现、自由生成与独立指标复算"},
        "offline_audit": {
            "status": "completed_with_missing_features", "changes": "已有评分与特征的CPU增量、动作痕迹和融合审计",
            "actual": {"eval_groups": 17, "eval_candidates": 1425, "eval_pairs": 7108,
                       "eval_mixed_pairs": 3299, "missing_adapted_feature_arrays": 12,
                       "fixed_score_files": 78, "matched_score_files": 39, "new_generator_training_runs": 0},
            "result": "固定读出差分+干预减冻结+1.662pp，区间含0。真实未来组合选择增量−0.364pp。",
            "limits": "缺少适配后特征阻止C项回归，eval内交叉拟合不能成为独立最终测试。",
            "reuse": "评分身份映射、分组区间与缺失资产证据"},
        "identifiability": {
            "status": "completed_revised_audit", "changes": "修正候选级/配对级索引并审计元数据捷径与难分配对",
            "actual": {"eval_groups": 17, "eval_candidates": 1425, "eval_mixed_pairs": 3299,
                       "metadata_ambiguous_pairs": 295, "same_state_same_family_same_severity_mixed_pairs": 0,
                       "new_training_runs": 0, "new_sampled_branches": 0},
            "result": "元数据96.15%，train迁移95.03%。295难分对真实79.10%、动作82.71%、冻结59.72%。",
            "limits": "修订版撤回真实未来增益全部源自扰动类型的旧解释。动作选择增量未建立。",
            "reuse": "修订统计口径与受控采集规格"},
        "fact_interface": {
            "status": "completed_native_interface_only", "changes": "FACT RoboTwin双臂14维原生动作与指定动作未来接口",
            "actual": {"native_scenarios": 1, "native_proposal_checks": 1, "new_training_runs": 0,
                       "LIBERO_execution_episodes": 0},
            "result": "原生接口、重复生成和指定动作注入核验完成，失败AUROC缺少执行标签。",
            "limits": "原生机器人形态与本轮7维任务不同，接口检查不能充当效果基线。",
            "reuse": "只保留历史接口与资产审计参考"},
    }
    for experiment in inventory["experiments"]:
        info = details[experiment["experiment_id"]]
        experiment.update(completion_status=info["status"], changed=info["changes"],
                          actual_counts=info["actual"], main_results=info["result"],
                          conclusion_limits=info["limits"], reusable_assets=info["reuse"])
        # Copy original identities and actual counters directly from machine evidence.
        values = {}
        for entry in experiment["evidence"]:
            path = Path(entry["snapshot"])
            if path.suffix != ".json":
                continue
            data = read(path)
            if not isinstance(data, dict):
                continue
            for key in ("commit", "code_commit", "status", "source_counts", "formal_runs", "runs",
                        "steps_per_run", "expected_seed_calls", "recorded_seed_calls", "successful_seed_calls"):
                if key in data and (not isinstance(data[key], (dict, list)) or key in ("source_counts",)):
                    values[path.name + "/" + key] = data[key]
        experiment["machine_identity_and_counters"] = values
        experiment["read_only_asset_root_exists"] = Path(experiment["artifact_root"]).is_dir()
    inventory["interpretation_status"] = "completed_from_saved_historical_evidence"
    dump(inventory_path, inventory)
    lines = ["# 历史实验清单", "", "已识别14个实验与审计主题。审计主题、接口验证和协议修订分别标明，种子数量按运行数记录。",
             "", "所有历史数据量引用当时的报告和机器记录。封存E2结果本轮未打开，旧eval继续按开发集解释。", ""]
    for item in inventory["experiments"]:
        lines += ["## " + item["theme"], "", item["completion_status"], "", item["changed"], "",
                  "实际数量 " + json.dumps(item["actual_counts"], ensure_ascii=False), "", item["main_results"], "",
                  item["conclusion_limits"], "", "可复用资产 " + item["reusable_assets"], "",
                  "产物根 `" + item["artifact_root"] + "`", "", "数据或权重 `" + item["data_or_weights"] + "`", "",
                  "原始身份与计数 `" + json.dumps(item["machine_identity_and_counters"], ensure_ascii=False) + "`", "",
                  "证据", ""]
        lines += ["- `" + entry["path"] + "`，SHA-256 `" + entry["sha256"] + "`" for entry in item["evidence"]]
        lines += ["", "缺失项 " + ("、".join(item["missing"]) or "该主题列出的必需小型证据均存在"), ""]
    lines += ["## 仅设计未执行", "", "2026-11-15受控分支采集、普通适配与后续机器人执行方案原始execution_authorized为false。本轮单独授权覆盖采集与工程验收。后续读出训练、生成器适配和最终任务成功率验证留待以后。", "",
              "## 保留结论", ""]
    lines += ["- " + text for text in inventory["preserved_constraints"]]
    atomic_bytes(root / "inventory/experiments_inventory.md", ("\n".join(lines) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    finalize(parser.parse_args().root)
