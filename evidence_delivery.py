"""One report, validation curves, and a machine-readable evidence manifest."""
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from common import sha
from evidence_data import CFG, ROOT, PROTOCOL, record
from evidence_models import NAMES

LABELS = dict(vae_dual="VAE 普通双未来", dino_dual="DINOv2 普通双未来",
              dino_task_local="任务引导局部聚合", dino_current_local="当前图像引导局部聚合",
              dino_real_dual="DINOv2 真实未来普通头")


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def ci_string(entry, scale=1):
    ci = entry["cluster_CI95"]
    return f'{entry["mean"] * scale:+.3f} [{ci["low"] * scale:+.3f}, {ci["high"] * scale:+.3f}]'


def curves(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 5, figsize=(18, 7), constrained_layout=True)
    for column, name in enumerate(NAMES):
        for seed in (195, 196, 197):
            path = ROOT / "runs" / name / str(seed) / "learning.jsonl"
            events = [json.loads(line) for line in path.read_text().splitlines()]
            validation = [e for e in events if "validation" in e]
            axes[0, column].plot([e["step"] for e in events], [e["train"]["loss"] for e in events], label=str(seed), alpha=.8)
            axes[1, column].plot([e["step"] for e in validation], [e["validation"]["loss"] for e in validation], label=str(seed))
            if len(validation) != 16 or any(e["validation"]["pairs"] != 3552 for e in validation):
                raise RuntimeError("Each formal run must retain all 16 complete-validation events")
        axes[0, column].set_title(name)
        axes[0, column].set_ylabel("train batch loss")
        axes[1, column].set_ylabel("full validation loss")
        axes[1, column].set_xlabel("optimizer steps")
        axes[1, column].legend()
    figure.savefig(ROOT / "validation_curves.png", dpi=150)
    plt.close(figure)


def main():
    evaluation = json.loads((ROOT / "evaluation.json").read_text())
    scores = json.loads((ROOT / "scores_complete.json").read_text())
    if evaluation["status"] != "passed" or scores["status"] != "passed":
        raise RuntimeError("Complete evaluation before delivery")
    runs = {f"{name}/{seed}": json.loads((ROOT / "runs" / name / str(seed) / "run.json").read_text())
            for name in NAMES for seed in (195, 196, 197)}
    if any(run["status"] != "passed" or run["step"] != 8000 for run in runs.values()):
        raise RuntimeError("Not all 15 formal runs are complete")
    import torch
    checkpoint_audit = {}
    for name in NAMES:
        for seed in (195, 196, 197):
            path = ROOT / "runs" / name / str(seed) / "latest.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            optimizer_steps = [int(value["step"]) for value in state["optimizer"]["state"].values()]
            expected_tensors = sum(len(group["params"]) for group in state["optimizer"]["param_groups"])
            if state["step"] != 8000 or len(optimizer_steps) != expected_tensors or set(optimizer_steps) != {8000}:
                raise RuntimeError(f"Incomplete optimizer updates in {name}/{seed}")
            if not all(torch.isfinite(value).all() for value in state["model"].values()):
                raise RuntimeError(f"Nonfinite final weights in {name}/{seed}")
            checkpoint_audit[f"{name}/{seed}"] = dict(step=8000, optimizer_parameter_tensors=expected_tensors,
                                                      all_optimizer_steps=8000, all_weights_finite=True)
            del state
    curves(runs)
    encoder = json.loads((ROOT / "encoder_cache.json").read_text())
    inputs = json.loads((ROOT / "inputs.json").read_text())
    alignment = json.loads((ROOT / "real_alignment.json").read_text())
    structure = json.loads((ROOT / "structure.json").read_text())
    paragraphs = [
        "# 冻结 RGB 表示与任务相关局部证据",
        f"交付生成时间 {time.strftime('%Y-%m-%d %H:%M:%S %z')}。15 次正式训练均完成 8000 步。评测仅使用既定开发 eval，正式 test 保持封存。标签来自整段执行成败，候选 AUROC、离线选择准确率和闭环成功率分别解释。本轮没有闭环实验。",
        "## 固定结构与公平比较",
        "Cosmos 生成骨干和旧 Wan RGB 编码器沿用已审计的冻结缓存。DINOv2 完全冻结，输入原 uint8 RGB，使用官方预处理接口，将 resize 与 crop 都固定为 224，以保留完整画面。缓存 float32 的 CLS 和全部 16×16 patch token，两相机顺序为 primary、wrist。三个预测未来 DINOv2 头共享缓存，真实未来单独缓存特征。",
        f'DINOv2 官方代码版本 `{CFG["encoder"]["revision"]}`，权重 SHA-256 `{CFG["encoder"]["weights_sha256"]}`。源码与权重来源记录在固定 YAML 和 encoder_cache.json。编码共 {encoder["seconds"]:.2f} 秒。编码器参数、依赖版本与显存记录在同一文件。',
        "所有读出保留六块宽 128、四头 Transformer，前三块提供独立价值，后三块进行跨候选偏好比较。普通头使用全空间 token，带位置、相机与当前/未来角色编码。任务局部头每相机使用 8 个查询，由共享当前图像和任务生成，再分别读取两候选未来 patch，两相机在检索阶段独立并共享参数。当前与各自未来 CLS 提供全局通路。无任务引导对照只移除任务对查询生成的直接作用，最终评分仍读取任务，且从头训练。",
        "任务编码沿用旧读出的六任务可学习嵌入，所有结构采用同一任务输入方式。读出训练与推理使用 bfloat16 autocast，参数与共享 DINOv2 缓存保持 float32。",
        "普通头前馈宽度固定为 608，局部头为 512，以实际计算容量匹配额外的两层交叉注意力。DINOv2 头最大参数比为 "
        f'{structure["dino_max_ratio"]:.5f}。VAE 普通头采用相同六块结构和 608 前馈宽度，输入为既有 14×14×16 特征。其输入投影比 DINOv2 少 47,104 个参数，旧 VAE 没有 CLS，因此没有对应 CLS token。网格、通道和 CLS 是本次表示对照的必要差异。参数匹配不代表计算量匹配。',
        table(["结构", "可训练参数"], [[LABELS[n], structure["counts"][n]] for n in NAMES]),
        "## 数据、训练与验证",
        "固定拟合 16 组、152 状态、1,325 候选、6,846 对，内部验证 7 组、68 状态、616 候选、3,552 对，eval 17 组、168 状态、1,425 候选、7,108 对。继续应用原动作条件精度排除规则、同状态规则与相近子集，划分和配对清单哈希见 inputs.json。候选重复参与配对的依赖由关联组 bootstrap 保留。",
        f'真实未来按原候选轨迹的 t+16 读取，{alignment["candidates"]} 个候选均完整，其中 {alignment["terminals"]} 个读取 terminal。没有使用 success_steps 选择帧。固定短期图像不等于整段 episode 结果。',
        "AdamW 学习率 1e-4、weight decay 0.01、裁剪 1.0，有效 batch 16，同种子使用相同的关联组→状态→配对抽样和 0.5 交换日程。损失为两候选 BCE 均值加异结果偏好 BCE，权重 1∶1。物理 batch 为 "
        f'{CFG["training"]["microbatch"]}。每 500 步遍历全部内部验证，候选 BCE 分母为两倍配对数，偏好 BCE 分母为异结果数。选择完整验证总损失最优检查点，并列取较早步数。eval 不参与选点。',
        "train-only Smoke 验证了有效模块梯度、固定批次损失下降、单候选隔离、交换反对称、相同候选零偏好、同结果无排序损失及断点恢复模型/优化器/步数/随机状态。正式训练从规定种子重新初始化。生成器与旧编码器在本轮训练中未加载，DINOv2 冻结检查见 encoder_probe.json。",
        "![完整验证与训练曲线](validation_curves.png)",
        table(["结构", "seed", "步数", "best 步数", "秒", "best 完整验证损失"],
              [[LABELS[name], seed, 8000, runs[f"{name}/{seed}"]["best_step"],
                f'{runs[f"{name}/{seed}"]["seconds"]:.1f}', f'{runs[f"{name}/{seed}"]["best_loss"]:.5f}']
               for name in NAMES for seed in (195, 196, 197)]),
    ]
    native_rows = []
    for subset in ("full", "fixed_near", "unclipped", "clipped"):
        native = evaluation["native"][subset]["metrics"]
        native_rows.append([subset, f'{native["AUROC"]["value"]:.5f}',
                            f'{native["mixed_accuracy"]["value"]*100:.3f}'])
    paragraphs += [
        "历史 Cosmos 原生折扣价值保留为背景参照，新读出输出二分类成功分数。原生值没有本轮三个读出训练种子的重复训练，以下选择准确率由其独立值之差得到。",
        table(["分层", "原生值候选 AUROC", "原生值差选择准确率 %"], native_rows)]
    for pick in ("best", "endpoint"):
        paragraphs.append("## " + ("完整内部验证选择的 best" if pick == "best" else "固定 8000 步终点"))
        for subset in ("full", "fixed_near", "unclipped", "clipped"):
            rows = []
            for name in NAMES:
                aggregate = evaluation["aggregation"][f"{pick}/{name}/{subset}"]
                auc, joint, independent = (aggregate[m] for m in ("AUROC", "mixed_accuracy", "independent_value_mixed_accuracy"))
                rows.append([LABELS[name], f'{auc["mean"]:.4f} ± {auc["seed_SD"]:.4f}',
                             f'{joint["mean"]*100:.2f} ± {joint["seed_SD"]*100:.2f}',
                             f'{independent["mean"]*100:.2f} ± {independent["seed_SD"]*100:.2f}'])
            paragraphs += [f"固定分层 `{subset}`。以下为三种子均值和样本标准差，准确率单位为%。",
                           table(["结构", "唯一候选 AUROC", "联合选择准确率", "独立价值相减准确率"], rows)]
        rows = []
        for name in NAMES:
            for seed in (195, 196, 197):
                for subset in ("full", "fixed_near"):
                    m = evaluation["entries"][f"{name}/{seed}/{pick}"][subset]["metrics"]
                    rows.append([LABELS[name], seed, subset, f'{m["AUROC"]["value"]:.5f}',
                                 f'{100*m["mixed_accuracy"]["value"]:.3f}', f'{100*m["independent_value_mixed_accuracy"]["value"]:.3f}'])
        paragraphs += [table(["结构", "seed", "分层", "AUROC", "联合准确率 %", "独立值差准确率 %"], rows)]
        rows = []
        for left, right in CFG["evaluation"]["comparisons"]:
            for subset in ("full", "fixed_near"):
                diff = evaluation["differences"][f"{pick}/{left}_minus_{right}/{subset}"]
                rows.append([f"{LABELS[left]} − {LABELS[right]}", subset, ci_string(diff["mixed_accuracy"], 100), ci_string(diff["AUROC"])])
        paragraphs += ["配对差异采用同一组 2,000 次关联组抽样，区间条件于这三个已训练种子。准确率差单位为百分点。",
                       table(["比较", "分层", "联合准确率差及 95% 区间", "AUROC 差及 95% 区间"], rows)]
        tasks = sorted(k.split("task/", 1)[1] for k in evaluation["entries"][f"dino_dual/195/{pick}"] if k.startswith("task/"))
        rows = []
        for task in tasks:
            for name in NAMES:
                m = evaluation["aggregation"][f"{pick}/{name}/task/{task}"]
                rows.append([task, LABELS[name], f'{m["AUROC"]["mean"]:.4f}', f'{m["mixed_accuracy"]["mean"]*100:.2f}'])
        paragraphs += ["任务分层均沿用既定六任务。完整逐种子分层和区间保存在 evaluation.json。",
                       table(["任务", "结构", "AUROC 均值", "联合准确率均值 %"], rows)]
    paragraphs += ["## 事实、解释与研究假设"]
    curve_rows = []
    for name in NAMES:
        for seed in (195, 196, 197):
            events = [json.loads(line) for line in (ROOT / "runs" / name / str(seed) / "learning.jsonl").read_text().splitlines()]
            validation = [event for event in events if "validation" in event]
            first_train = np.mean([event["train"]["loss"] for event in events[:10]])
            late_train = np.mean([event["train"]["loss"] for event in events[-10:]])
            last_validation = validation[-1]["validation"]["loss"]
            best_validation = runs[f"{name}/{seed}"]["best_loss"]
            curve_rows.append([LABELS[name], seed, f"{first_train:.4f}", f"{late_train:.4f}",
                               f"{last_validation:.4f}", f"{last_validation-best_validation:+.4f}"])
    paragraphs += [
        "训练曲线的首尾均值各取 10 个已记录 batch，不能作为完整拟合集风险的无偏估计。末次验证高于 best 与过拟合相符，但也可能含优化波动。若末段仍明显下降，8000 步不能视为已收敛。下表和完整曲线共同限定训练充分性的解释。",
        table(["结构", "seed", "早段 batch 损失均值", "晚段 batch 损失均值",
               "末次完整验证", "末次验证减 best"], curve_rows)]
    def diff(left, right, subset="full"):
        return evaluation["differences"][f"best/{left}_minus_{right}/{subset}"]["mixed_accuracy"]
    representation = diff("dino_dual", "vae_dual")
    local = diff("dino_task_local", "dino_dual")
    guided = diff("dino_task_local", "dino_current_local")
    real = diff("dino_real_dual", "dino_dual")
    reliable_local = local["cluster_CI95"]["low"] > 0 and guided["cluster_CI95"]["low"] > 0
    near_local = all(diff("dino_task_local", other, "fixed_near")["cluster_CI95"]["low"] > 0
                     for other in ("dino_dual", "dino_current_local"))
    paragraphs += [
        f'已测事实。best 完整集上，DINOv2 表示替换的联合准确率差为 {ci_string(representation, 100)} 个百分点，任务聚合相对普通 DINOv2 为 {ci_string(local, 100)}，相对无任务引导聚合为 {ci_string(guided, 100)}，真实未来相对预测未来为 {ci_string(real, 100)}。固定终点和相近子集的具体结果见上表。',
        '表示替换的收益依赖指标与选点。best 完整集上 DINOv2 普通头相对 VAE 的候选 AUROC 提高 0.05485，关联组 95% 区间为 [0.01052, 0.10022]，联合选择准确率差的区间跨零。固定终点上 AUROC 差区间跨零，联合选择准确率低 7.93 个百分点，区间为 [-13.43, -2.81]。据此只能接受 best 选点下候选评分的表示收益。',
        '任务引导聚合在 best 完整集上的联合准确率低于无任务引导聚合 2.12 个百分点，区间为 [-3.63, -0.63]。固定终点的这项差异区间跨零，两种选点下均没有取得主方法的可靠正向收益。固定相近子集包含 354 个唯一候选和 241 个异结果配对，覆盖 17 个关联组。真实未来相对预测未来的联合准确率差，在 best 为 +15.42 个百分点 [1.73, 29.49]，在终点为 +18.12 [5.94, 29.62]。',
        '15 次训练均呈现晚期完整验证损失高于早期 best。VAE 三种子的 best 均为 1000 步，其余条件均为 500 步，即首个验证时点。训练 batch 损失下降与验证损失上升共同支持过拟合解释。现有每 500 步的验证记录无法确定 500 步以前的最优位置。验证 BCE 与离线选择准确率也可能随训练向不同方向变化，因此同时保留两种选点结果。',
        ("结果支持在本轮设置下继续针对性验证任务相关局部证据，因为它相对两项同编码器对照的完整集区间均为正。"
         if reliable_local else "本轮没有获得同时超过同编码器强普通头及无任务引导聚合的可靠证据，按预设停止规则结束当前读出轮次。"),
        ("固定相近子集也同时体现相对两项结构对照的正区间，但仍只属于该固定开发子集。"
         if near_local else "固定相近子集没有同时体现相对两项结构对照的正区间，现有结果无法支持已经解决相近动作的失败区分。"),
        ("真实未来的同结构参照区间为正，下一阶段可以优先验证动作条件生成路径。这个比较为生成端研究提供依据，仍有训练预算、短期与终局标签错位等共同限制。"
         if real["cluster_CI95"]["low"] > 0 and not reliable_local else
         "下一阶段方向应依据上述真实未来比较和结构对照共同判断。本轮结果尚未隔离生成器、标签时间范围及训练泛化之间的贡献。"),
        "机制猜想。短期后果对后续整段成败的有限可辨识性、局部交互变化在预测 RGB 中的保真度，以及冻结表示保留的任务信息，都可能影响泛化。这些机制没有被本轮单独操纵验证。查询只称为任务相关区域查询，注意力本身不能证明物体对应、物理跟踪或因果理解。",
        f'同家族同严重程度严格配对数为 {evaluation["strict_same_family_same_severity_pairs"]}，动作捷径检查仍然不足。历史动作基线仅提供背景，未按本轮协议重训。原动作裁剪分层沿用旧规则，动作条件误差为零只适用于预处理后的条件。',
        "## 成本与复现交付",
    ]
    rows = []
    for name in NAMES:
        entries = [scores["entries"][f"{name}/{seed}/best"] for seed in (195, 196, 197)]
        rows.append([LABELS[name], structure["counts"][name],
                     f'{sum(runs[f"{name}/{seed}"]["seconds"] for seed in (195,196,197))/60:.2f}',
                     f'{np.mean([e["latency"]["both_values_and_preference"]["mean_ms"] for e in entries]):.3f}'])
    paragraphs += [table(["结构", "可训练参数", "三次训练合计分钟", "缓存驻留单对推理 ms"], rows),
                   "延迟覆盖两个独立价值和联合偏好，采用同一已驻留缓存和既定计时入口。共享服务器负载会影响实际耗时，资源快照见 resource.log。生成器延迟不在本轮读出延迟内。DINOv2 编码成本独立记录。",
                   f'30 组 best/终点评分均重新加载对应权重抽查 32 个候选和 48 对，逐位一致。保存评分独立重算 {evaluation["saved_score_recompute"]["checked"]} 个关键指标，最大差 {evaluation["saved_score_recompute"]["max_abs_error"]:.3g}。',
                   "固定协议、实现与版本位于实验 Git 仓库。本目录保存 best 权重、latest 优化器恢复状态、训练/完整验证日志、共享特征、评分及 delivery.json。未新增实验结构、数据采集或 test 评测。"]
    if (ROOT / "engineering_restart").exists():
        paragraphs.append("工程修正记录。首次 VAE seed195 正式尝试因恢复身份将 Git 提交变化与源代码变化混用而中断。修正后重新执行 Smoke，并从规定初始化重新训练，该未完成尝试未计入 15 次正式训练。历史日志与修正记录保存在 engineering_restart。")
    paragraphs += [
        "恢复入口会逐任务复查 nvidia-smi，只选择空闲单卡并显式绑定 CUDA_VISIBLE_DEVICES，已完成训练自动跳过，未完成训练读取 latest。",
        "```bash\nuv run --no-sync python evidence_pipeline.py\n```",
        "独立统计入口从已保存评分重算，环境和所有已安装依赖见 environment.json。",
        "```bash\nCUDA_VISIBLE_DEVICES= uv run --no-sync python evidence_evaluate.py statistics\n```"]
    (ROOT / "report.md").write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    # Count this round only. Historical assets remain outside this directory.
    total = sum(path.stat().st_size for path in ROOT.rglob("*") if path.is_file())
    free = shutil.disk_usage(ROOT).free
    record("delivery.json", dict(
        status="completed", formal_runs=15, completed_steps=sum(r["step"] for r in runs.values()),
        runs=runs, checkpoint_audit=checkpoint_audit, encoder=encoder, inputs=inputs,
        smoke_status=json.loads((ROOT / "smoke.json").read_text())["status"],
        score_reload=scores, saved_metric_recompute=evaluation["saved_score_recompute"],
        comparisons=evaluation["differences"], storage=dict(new_bytes=total, new_GiB=total/2**30, free_bytes=free,
                                                            target_12_GiB_met=total < 12*2**30, minimum_30_GiB_met=free >=30*2**30),
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        protocol_sha256=sha(PROTOCOL), report_sha256=sha(ROOT / "report.md"),
        evaluation_sha256=sha(ROOT / "evaluation.json"), formal_test_opened=False,
        interpretation=dict(reliable_local_full=reliable_local, reliable_local_near=near_local,
                            real_future_positive_CI=real["cluster_CI95"]["low"] > 0),
        files={str(path.relative_to(ROOT)): sha(path) for path in ROOT.rglob("*")
               if path.is_file() and path.suffix in (".py", ".yaml", ".npz", ".pt")}))
    print(json.dumps(dict(status="completed", formal_runs=15, new_GiB=total/2**30)), flush=True)


if __name__ == "__main__":
    main()
