"""One evolving report and delivery manifest, with honest incomplete states."""
import json
from pathlib import Path
import subprocess

import numpy as np

from common import sha
from generation_runtime import CFG, ROOT, record


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def prepare_examples():
    from consequence_data import ConsequenceData
    data = ConsequenceData(load_cache=False)
    pairs = data.partition("primary", "eval")
    selected = [next(p for p in pairs if p["task"] == task and p["outcome"] == "mixed")
                for task in sorted(data.tasks)]
    record("fixed_examples.json", dict(selection="first_sorted_mixed_pair_per_task_before_new_eval",
                                       pairs=selected, chosen_using_new_model_results=False))


def curves(matrix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    has_logs = False
    for condition, axis in zip(CFG["conditions"], axes.ravel()):
        for run in matrix:
            if run["name"] != condition["name"]:
                continue
            file = ROOT/"runs"/run["name"]/str(run["seed"])/"train.jsonl"
            if not file.exists():
                continue
            events = [json.loads(line) for line in file.read_text().splitlines()]
            if not events:
                continue
            has_logs = True
            steps = np.asarray([e["step"] for e in events])
            loss = np.asarray([e["total"] for e in events])
            if len(loss) >= 20:
                axis.plot(steps[19:], np.convolve(loss, np.ones(20)/20, mode="valid"),
                          label=f'{run["seed"]} train, mean20', alpha=.6)
            values = [e for e in events if "validation" in e]
            if values:
                axis.plot([e["step"] for e in values],
                          [e["validation"]["future_latent_MSE"] for e in values],
                          marker="o", label=f'{run["seed"]} free validation')
        axis.set_title(condition["name"])
        axis.set_xlabel("optimizer update")
        axis.set_ylabel("loss")
        if axis.lines:
            axis.legend(fontsize=7)
        axis.grid(alpha=.2)
    fig.tight_layout()
    if has_logs:
        fig.savefig(ROOT/"training_curves.png", dpi=150)
    plt.close(fig)


def example_figures():
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from consequence_data import ConsequenceData
    from evidence_cache import real_rgb
    manifest = read(ROOT/"fixed_examples.json")
    if not manifest:
        return
    ordinary = ROOT/"predictions/ordinary_action_base_effect/195/best/rgb_latent.h5"
    difference = ROOT/"predictions/reference_consequence_base_effect/195/best/rgb_latent.h5"
    if not ordinary.exists() or not difference.exists():
        return
    data = ConsequenceData(load_cache=False)
    with h5py.File(Path(CFG["data"]["previous_root"])/"shared_cache.h5", "r") as old, \
            h5py.File(ordinary, "r") as ordinary_h5, h5py.File(difference, "r") as difference_h5:
        for index, pair in enumerate(manifest["pairs"]):
            ids = [pair["candidate1"], pair["candidate2"]]
            rows = [data.candidate_rows[cid] for cid in ids]
            if not all(ordinary_h5["done"][r] and difference_h5["done"][r] for r in rows):
                continue
            fig, axes = plt.subplots(4, 5, figsize=(12, 10))
            titles = ["Current", "Real t+16", "Frozen Cosmos", "Ordinary + effect", "Difference + effect"]
            for side, cid in enumerate(ids):
                current = old["current_rgb"][data.current_rows[pair["state_id"]]]
                images = [current, real_rgb(data.candidates[cid]),
                          old["future_rgb"][data.condition_rows[cid]],
                          ordinary_h5["rgb"][rows[side]], difference_h5["rgb"][rows[side]]]
                for camera in range(2):
                    row = side*2+camera
                    for column in range(5):
                        axes[row, column].imshow(images[column][camera])
                        axes[row, column].set_xticks([])
                        axes[row, column].set_yticks([])
                        if row == 0:
                            axes[row, column].set_title(titles[column], fontsize=9)
                    outcome = "success" if data.candidates[cid]["success"] else "failure"
                    axes[row, 0].set_ylabel(f"candidate {side+1}, {outcome}\n{('primary','wrist')[camera]}", fontsize=8)
            fig.suptitle(pair["task"]+"\nLabels describe the executed episode", fontsize=10)
            fig.tight_layout()
            fig.savefig(ROOT/f"fixed_example_{index}.png", dpi=140)
            plt.close(fig)


def report():
    ROOT.mkdir(parents=True, exist_ok=True)
    preflight = read(ROOT/"preflight.json", {})
    smoke = read(ROOT/"smoke.json", {})
    evaluation = read(ROOT/"evaluation.json", {})
    matrix = []
    for condition in CFG["conditions"]:
        for seed in CFG["training"]["seeds"]:
            directory = ROOT/"runs"/condition["name"]/str(seed)
            status = read(directory/"status.json", {})
            lines = (directory/"train.jsonl").read_text().splitlines() if (directory/"train.jsonl").exists() else []
            step = json.loads(lines[-1])["step"] if lines else 0
            entry = dict(name=condition["name"], seed=seed, status=status.get("status", "planned"),
                         recorded_updates=max(step, status.get("step", 0)), planned_updates=CFG["training"]["updates"])
            if entry["status"] == "planned" and entry["recorded_updates"] > 0:
                entry["status"] = "training"
            entry["checkpoints"] = {pick: dict(path=str(directory/f"{pick}.pt"), sha256=sha(directory/f"{pick}.pt"))
                                    for pick in ("best", "final") if (directory/f"{pick}.pt").exists()}
            matrix.append(entry)
    record("training_matrix.json", dict(runs=matrix))
    readout_runs = list((ROOT/"readouts").glob("*/*/*/run.json"))
    completed = sum(r["status"] == "completed" and r["recorded_updates"] == r["planned_updates"] for r in matrix)
    baseline = read(ROOT/"baseline_equivalence.json", {})
    recompute = read(ROOT/"independent_main_recompute.json", {})
    evaluation_probe = read(ROOT/"evaluation_fit_probe.json", {})
    gradient_probe = read(ROOT/"loss_gradient_scale.json", {})
    training_acceptance = read(ROOT/"training_acceptance.json", {})
    environment = read(ROOT/"environment.json", {})
    loop = read(ROOT/"closed_loop_status.json", dict(status="not_executed_offline_incomplete", episodes=0))
    complete = (completed == 12 and len(readout_runs) == 39 and evaluation.get("status") == "passed"
                and recompute.get("status") == "passed" and baseline.get("status") == "passed"
                and evaluation_probe.get("status") == "passed" and gradient_probe.get("status") == "passed"
                and training_acceptance.get("status") == "passed" and bool(environment.get("packages"))
                and loop["status"] in ("not_executed_gate_not_triggered", "completed"))
    actual_bytes = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    from datetime import datetime
    from zoneinfo import ZoneInfo
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    delivery = dict(
        status="completed" if complete else "in_progress", updated_at=timestamp,
        protocol_sha256=sha(Path(__file__).with_name("generation_protocol.yaml")),
        implementation_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        formal_generator_runs_completed=completed, formal_generator_runs_required=12,
        generator_training=matrix, matched_readout_runs_completed=len(readout_runs), matched_readout_runs_required=39,
        smoke=smoke.get("status", "pending"), baseline_equivalence=baseline.get("status", "pending"),
        evaluation_fit_probe=evaluation_probe.get("status", "pending"),
        intervention_gradient_probe=gradient_probe.get("status", "pending"),
        training_acceptance=training_acceptance.get("status", "pending"),
        offline_evaluation=evaluation.get("status", "pending"),
        independent_main_recompute=recompute.get("status", "pending"), closed_loop=loop,
        actual_storage_bytes=actual_bytes, environment_packages=len(environment.get("packages", [])),
        formal_test_opened=False, splits_changed=False, extra_data_collected=False,
        missing=[] if complete else [
            label for label, exists in (
                ("all_12_generator_runs", completed == 12), ("all_39_matched_readouts", len(readout_runs) == 39),
                ("offline_evaluation", evaluation.get("status") == "passed"),
                ("independent_main_recompute", recompute.get("status") == "passed"),
                ("baseline_equivalence", baseline.get("status") == "passed"),
                ("evaluation_fit_probe", evaluation_probe.get("status") == "passed"),
                ("intervention_gradient_probe", gradient_probe.get("status") == "passed"),
                ("training_acceptance", training_acceptance.get("status") == "passed"),
                ("nonempty_dependency_versions", bool(environment.get("packages"))),
                ("conditional_closed_loop_decision", loop["status"] in ("not_executed_gate_not_triggered", "completed")))
            if not exists])
    record("delivery.json", delivery)
    text = [
        "# 参考动作后果差分生成研究",
        "",
        f"更新于 {timestamp}。交付状态为 `{delivery['status']}`。正式生成训练完成 {completed}/12，配套读出完成 {len(readout_runs)}/39。",
        "",
        "本轮检验固定数据下，参考动作后果差分结构是否在相同监督下超过普通动作适配。主比较固定为含干预效果监督的差分结构减普通适配。正式 test 保持封存，eval 是重复使用的开发集。整段 episode 成败和 t+16 观测的时间范围不同。",
        "",
        "## 协议与实际实现",
        "",
        "协议见仓库 generation_protocol.yaml 和 GENERATION_PROTOCOL.md，数据预检见 preflight.json。fit／内部验证／eval 的关联组为16／7／17，候选为1325／616／1425，eval为7108对、其中3299对异结果，固定相近634对、其中241对异结果。既有精度排除、裁剪及同条件冲突均保留记录。",
        "",
        "两个适配器在28块DiT的最后两块之后，只向未来图像token写入残差，使用真实14×14网格、相机编码与cross-attention。当前及参考信息来自冻结模型的视频潜变量，两种结构获得同一输入。普通结构直接修正，差分结构共享后果模块并显式相减。原策略动作路径按实际条件mask禁用新增模块。RGB通过原VAE真实解码后进入冻结DINOv2。",
        "",
        "运行时实际scaling为rectified_flow。基本监督使用官方denoise还原的x0和对应sigma权重。官方inference配置重建SDE后改变训练采样默认值，本轮基本损失恢复源码LIBERO的70%对数正态＋30%uniform训练分布和实际视频噪声倍率3。推理及干预端保留sigma_max=80、sigma_min=4。真实目标用官方33帧序列整段VAE编码，替换未来两相机的四次复制帧，并按视频位置归一化。",
        "",
        "参考生成固定policy seed195和五步，未来seed195和一步。同状态共享参考。候选／参考／动作差使用同一归一化坐标。基本损失使用带噪真实目标，干预损失使用共同纯噪声端点及两份可微x0差异。二者路径分开，干预输入没有真实未来。lambda固定0.1。",
        "",
        "## 工程验证",
        "",
        f"Smoke状态为 `{smoke.get('status','pending')}`，详见smoke.json。所有失败尝试保留原日志。",
    ]
    if smoke.get("status") == "passed":
        text += ["", "|结构|参数|四对真实更新秒|峰值allocated GiB|RGB平均绝对变化，0–255|",
                 "|---|---|---|---|---|"]
        for name, result in smoke["results"].items():
            effective = result["effective_four_pair_update"]
            text.append(f"|{name}|{result['parameter_count']}|{effective['seconds']:.3f}|"
                        f"{effective['peak_allocated_bytes']/2**30:.3f}|{result['RGB_mean_abs_change']:.4f}|")
        text += ["", "首次四对计时包含不同程度的缓存构建，不能直接据此比较结构速度。正式日志按条件记录真实更新耗时。参数匹配没有消除差分结构共享模块重复调用的计算差异。",
                 "",
                 "Smoke确认初始化恢复原输出、动作生成不变、内部动作参数获得梯度和实际更新、冻结参数无梯度且版本未变、真实RGB可重复改变、对手交替调用不影响本候选、相等动作的显式差分为零，以及恢复后的下一optimizer update逐张量一致。干预两预测梯度均非零且符号相反。这些是工程检查，不能解释为泛化收益。"]
    text += ["", f"新推理入口与原官方／历史RGB缓存的对照状态为 `{baseline.get('status','pending')}`。含评测生成和DINO缓存数值复验的fit抽查状态为 `{evaluation_probe.get('status','pending')}`。干预与基本损失的fit参数梯度量级记录状态为 `{gradient_probe.get('status','pending')}`，数值见loss_gradient_scale.json。实际依赖清单包含 {len(environment.get('packages',[]))} 个distribution，见environment.json。新增存储约 {actual_bytes/2**30:.3f} GiB。",
             "", "## 正式生成训练",
             "", "|条件|seed|状态|已记录更新|预算|", "|---|---|---|---|---|"]
    text += [f"|{r['name']}|{r['seed']}|{r['status']}|{r['recorded_updates']}|{r['planned_updates']}|" for r in matrix]
    if (ROOT/"training_curves.png").exists():
        text += ["", "![训练和完整自由生成验证](training_curves.png)"]
    text += ["", "## 离线研究结果", ""]
    if evaluation.get("status") != "passed":
        text += ["完整离线比较尚未完成。原始生成器到普通适配的增益、相同监督下的结构增益、干预监督贡献、后果正确性、固定子集稳定性，以及固定／配套读出的一致方向均待完整评测。当前没有支持继续投入或结束结构路线的效果结论。"]
    else:
        text += ["固定读出为主，配套读出检查生成域差异。完整3×3种子网格和任务／裁剪／相近分层见evaluation.json。以下区间按association_group配对bootstrap2000次，条件于本轮训练种子。",
                 "", "|工具与比较|准确率差，百分点|关联组95%区间，百分点|", "|---|---|---|"]
        for key, value in evaluation["differences"].items():
            if key.endswith("/best/full/mixed_accuracy"):
                ci = value["cluster_CI95"]
                text.append(f"|{key}|{100*value['mean']:.3f}|[{100*ci['low']:.3f}, {100*ci['high']:.3f}]|")
        text += ["", "主机制指标的条件均值及区间见evaluation.json的mechanism_main。DINO成对差异误差衡量变化与真实变化的接近程度，视觉变化幅度或RGB L1本身不足以回答失败区分是否改善。成败候选误差及方向有效数量见mechanism目录。",
                 "", f"独立主比较区间复算状态为 `{recompute.get('status','pending')}`。"]
        text += ["", "### 各条件的统一读出结果", "",
                 "|读出|条件|选点|完整异结果选择准确率 %|候选 AUROC|固定相近选择准确率 %|",
                 "|---|---|---|---|---|---|"]
        names = ["frozen_Cosmos"] + [c["name"] for c in CFG["conditions"]]
        for tool in ("fixed", "matched"):
            for pick in (("best", "final") if tool == "fixed" else ("best",)):
                for name in names:
                    prefix = f"{tool}/{name}/{pick}"
                    full = evaluation["means"][prefix+"/full/mixed_accuracy"]["mean"]
                    auc = evaluation["means"][prefix+"/full/AUROC"]["mean"]
                    near = evaluation["means"][prefix+"/fixed_near/mixed_accuracy"]["mean"]
                    text.append(f"|{tool}|{name}|{pick}|{100*full:.3f}|{auc:.5f}|{100*near:.3f}|")
        left, right = CFG["evaluation"]["main_comparison"]
        text += ["", "### 主比较的种子波动", "",
                 "|读出|生成器 seed|差分结构减普通适配，百分点|", "|---|---|---|"]
        for tool in ("fixed", "matched"):
            a = evaluation["means"][f"{tool}/{left}/best/full/mixed_accuracy"]["generator_seed_means"]
            b = evaluation["means"][f"{tool}/{right}/best/full/mixed_accuracy"]["generator_seed_means"]
            for seed in CFG["training"]["seeds"]:
                text.append(f"|{tool}|{seed}|{100*(a[str(seed)]-b[str(seed)]):.3f}|")
        text += ["", "### 主机制指标", "",
                 "|条件与选点|DINO 空间成对差异 MSE|关联组95%区间|", "|---|---|---|"]
        for key, value in evaluation["mechanism_main"].items():
            ci = value["cluster_CI95"]
            text.append(f"|{key}|{value['mean']:.6f}|[{ci['low']:.6f}, {ci['high']:.6f}]|")
        text += ["", "完整3×3组合、评分器种子均值、各任务及裁剪分层保存在evaluation.json。各种子组合共用同一eval集合，区间按关联组重采样，九个组合没有作为九份独立数据处理。",
                 "", "### 闭环启动检查", "", "|冻结条件|是否满足|", "|---|---|"]
        for key, value in evaluation["closed_loop_gate"]["checks"].items():
            text.append(f"|{key}|{value}|")
    for image in sorted(ROOT.glob("fixed_example_*.png")):
        text += ["", f"![预先固定实例 {image.stem}]({image.name})"]
    text += ["", "## 闭环", "",
             f"当前状态为 `{loop['status']}`，实际episode数为{loop.get('episodes',0)}。预先固定的六任务60个seed见closed_loop_manifest.json。离线选择准确率没有被写作闭环成功率。",
             "", "## 定位与限制", "",
             "WorldSync v2第3.4.3节已经研究共同噪声端点的干预效果监督。本轮只移植监督思想，使用当前Cosmos的实际x0还原，不声称完整复现。Delta-JEPA只提供变化关系启发，本轮没有加入动作重建损失。CureWM公开版本记录于literature/sources.json，本地历史两步Smoke不充当论文规模基线。",
             "",
             "固定真实未来读出器可能受生成域差异影响，配套普通读出使用相同结构和统一超参数。严格同家族同严重程度配对仍为零，动作捷径未被排除。已有强动作基线使用原始执行动作的fit归一化，生成模型动作经历官方min–max裁剪，输入处理差异必须保留解释。无独立最终test结论、实机结果或FACT迁移结论。",
             "", "## 复现入口", "",
             "在服务器仓库内以uv管理的已有model环境运行，GPU入口先检查nvidia-smi，再显式设置CUDA_VISIBLE_DEVICES。对应命令依次为generation_train.py preflight、generation_train.py smoke、generation_pipeline.py train、generation_pipeline.py evaluate和generation_verify.py recompute。generation_infer.py接收既有candidate ID及可选adapter checkpoint，输出真实两相机PNG和未来潜变量。训练断点仅保存新增模块与必要optimizer状态。",
             "",
             "训练日志、权重重载验证和实际重跑范围分别记录。尚未完成的条目见delivery.json，不将中断或计划任务计入完成次数。"]
    (ROOT/"report.md").write_text("\n".join(text)+"\n")
    print(json.dumps(dict(completed=completed, matched_readouts=len(readout_runs),
                          status=delivery["status"], storage_GiB=actual_bytes/2**30)), flush=True)


if __name__ == "__main__":
    if not (ROOT/"fixed_examples.json").exists():
        prepare_examples()
    curves([dict(name=c["name"], seed=s) for c in CFG["conditions"] for s in CFG["training"]["seeds"]])
    example_figures()
    report()
