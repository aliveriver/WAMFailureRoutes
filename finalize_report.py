"""Render the measured final research record only after all scheduled jobs pass."""
import json
import shutil
import subprocess
from pathlib import Path

from common import ROOT, STORE, LEGACY, dump, sha


def load(name):
    return json.loads((STORE / name).read_text())


def number(value):
    return f"{value:.4f}"


def interval(value, bounds):
    return f"{value:.4f} [{bounds[0]:.4f}, {bounds[1]:.4f}]"


def main():
    jobs = ["e1", "overfit195", "generator195", "rgb195", "scores_resume", "scores_encoded",
            "generator8000", "rgb8000", "scores8000", "extended_comparison", "fact_native"]
    for name in jobs:
        record = load(name + ".guard.json")
        if record.get("guard_returncode") != 0 or record.get("returncode") != 0:
            raise RuntimeError("Required job not successfully terminal: " + name)
    protocols = [("2k / patch", "e3.json"), ("2k / full encoder", "e3_encoded.json"),
                 ("8k / full encoder", "e3_encoded_step8000.json")]
    results = {}
    for title, name in protocols:
        report = load(name)
        if report["status"] != "complete" or set(report["scorer_seeds"]) != {"195", "196", "197"}:
            raise RuntimeError("Incomplete matched seed set: " + name)
        for seed, row in report["scorer_seeds"].items():
            if set(row["groups"]) != {"D", "H", "V", "R"} or row["sources"] != 17:
                raise RuntimeError("Unexpected groups or independent-source count")
            for group in ("V", "R"):
                if row["details"][group]["mechanism"]["V_external_action_max_logit_change"] != 0:
                    raise RuntimeError("Action bypass in visual scorer")
        results[title] = report
    integrity = load("integrity.json")
    if not integrity["passed"] or len(integrity["artifacts"]) != 27:
        raise RuntimeError("Need final integrity certification of all 27 trained scorers")
    old, new = load("generator_195/result_2000.json"), load("generator_195/result.json")
    if old["steps"] != 2000 or new["steps"] != 8000 or sha(STORE / "generator_195/latest.pt") != new["checkpoint_sha256"]:
        raise RuntimeError("Generator endpoint mismatch")
    contracts = load("contracts.json")
    if not contracts["passed"] or not load("contracts_encoded.json")["passed"]:
        raise RuntimeError("Interface contracts failed")
    fact = load("fact/inference.json")
    if fact["specified_action_max_error"] != 0 or not fact["specified_action_hook_calls"]:
        raise RuntimeError("Native specified-action interface not verified")
    manifest = load("manifest.json")
    e1 = load("e1.json")
    lines = ["# WAM 失败区分：固定数据像素架构实验", "", "日期：2026-11-08（Asia/Shanghai）。",
             "代码：`/home/duankaidi/expierence/WAMFailureRoutes`；产物：`/home/Data2/duankaidi/WAMFailureRoutes`。本地镜像：`F:\\实验\\WAMFailureRoutes`。", "",
             "## 核心判断", "",
             "本轮已实现从当前观测/任务生成动作，以及在外部固定候选动作下预测实际双视角 RGB 的受控像素 WAM。结论仅适用于本记录的固定数据、模型规模和开发评价。",
             "原始 patch 读出与完整 RGB 编码器的比较支持：读出能力是一个可分离的瓶颈。真实未来 RGB 的匹配训练对照具有信号；预测未来能否带来动作之外的可靠增益，须按下表逐种子、区间和机制结果判断，不能仅凭一个有利种子。", "",
             "## 数据与接口", "",
             "旧资产提交：62995f8ee388b1f6f3a62053ef5946bb4fe4dc7e。train=23源/551唯一查询/378配对/3347生成窗口；eval=17源/406唯一查询/280配对/2751窗口。3377个相同源、时刻、当前图像/proprio、动作、真实未来的重复窗口被去重。重复成功查询保留全部配对映射，只训练一次。",
             "先过滤 train/eval 元数据再打开内容；原始数据只读。当前 observation[t] 在 actions[t] 前；未来为完整16步后的 observation[t+16]，末端读取独立terminal RGB，缺失则排除，不截断索引。配对当前 sim_state/proprio/双相机 JPEG 已逐项核对。",
             "主输入白名单：当前主/腕 RGB、当前 proprio、固定 T5 语言均值、指定动作；source/family/severity/pair/episode标签/未来proprio均不作为主模型输入。failure=1 沿用原episode标签：采集器任一执行动作后check_success成功即标success，否则为failure；不等于只检查最后一帧，也不表示16步内不可逆失败。",
             "正式 test 数据未访问，锁 SHA=95da0013e3342a6523eb4a08de81a8261ffb875ffce0cefea2e44386bbc2fbe0。所有 eval 都是开发分析。", "",
             "## E1：旧缓存模态拆分", "",
             "以下是 VAE 潜变量全局池化线性读出，非解码 RGB；排除未来 proprio 后的视觉槽为 wrist/primary。三个预测种子195/196/197先平均。正则通过 train 内三折源分组选取，标准化仅拟合 train。各组使用同一查询交集。", "",
             "|组|eval AUROC [源95% CI]|源等权配对正确率|", "|---|---|---:|"]
    for group, row in e1["groups"].items():
        lines.append(f"|{group}|{interval(row['auroc'],row['auroc_bootstrap']['ci95'])}|{number(row['source_pair_accuracy'])}|")
    lines += ["", "O=当前视觉/当前本体/任务；D=O+动作；H=D+预测视觉。H−D的潜变量读出增量约+0.01743，源95% CI=[0.01018,0.02703]；配对差CI触及0。不得将其解释为RGB物理理解或与旧正式test直接相减。", "",
              "## E2：PixelWAM 与训练充分性", "",
              "10,135,047参数；224×224双视角，16×16patch，宽256/4heads，共享观测编码3层、动作与像素decoder各3层；SDPA/RMSNorm/SwiGLU。直接RGB L1目标，输出当前图像加有界像素残差；无特征预测骨干。成功样本同时BC与RGB监督，失败样本只监督实际RGB。AdamW lr=1e-4/wd=.01，warmup100，clip1，microbatch4/有效16，按源/轨迹均衡采样。", "",
              "API：`propose_action(current, proprio, language)`；`predict_future(current, proprio, language, specified_action)`。外部动作按checkpoint中的train统计归一化；动作分支不读取指定动作或未来目标。",
              "CPU关键验收覆盖动作隔离、动作到RGB梯度、失败不模仿、完整反传/更新、checkpoint和优化器恢复一致、terminal时域、V/R无动作直达。32样本300步学习检查已通过。2k后根据仍下降的train曲线预定续训到8k，两个终点均报告；不按eval挑选最佳点。生成器仅一个训练种子195，这是限制。", "",
              "|节点|eval窗口|RGB L1|复制 L1|变化区域 L1|复制变化区域 L1|PSNR|成功动作 MSE|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in [("2k", old), ("8k", new)]:
        o = result["eval"]["overall"]
        lines.append(f"|{name}|{o['windows']}|{o['rgb_l1']:.5f}|{o['copy_l1']:.5f}|{o['change_l1']:.5f}|{o['copy_change_l1']:.5f}|{o['psnr']:.3f}|{o['success_action_mse']:.5f}|")
    lines += ["", "变化区域阈值预设为当前/真实未来RGB平均绝对差>0.05，仅用于评价。成功train均值动作MSE=0.91325、物理全零动作=0.95720（1196成功eval窗口）；保持前一动作=0.79349（1179个t>0窗口，分母不同）。不能把归一化零向量称为物理零动作。",
              f"夹爪物理符号准确率从2k的{old['eval']['overall']['gripper_physical_sign_accuracy']:.5f}降至8k的{new['eval']['overall']['gripper_physical_sign_accuracy']:.5f}。训练延长并未使所有动作指标改善；train与eval仍有泛化差距。", "",
              "|任务|2k RGB L1|8k RGB L1|8k变化区域 L1|复制变化区域 L1|", "|---|---:|---:|---:|---:|"]
    for task, row in new["eval"]["tasks"].items():
        lines.append(f"|{task}|{old['eval']['tasks'][task]['rgb_l1']:.5f}|{row['rgb_l1']:.5f}|{row['change_l1']:.5f}|{row['copy_change_l1']:.5f}|")
    lines += ["", "## E3：冻结生成器评分对照", "",
              "D=当前/任务/动作；H=D+预测RGB；V=当前/任务/预测RGB，禁止动作直达；R与V同结构但在真实RGB上训练及评价。各组width192、相同预算1000步/batch16、相同源采样顺序、共同参数共享初始化。完整编码组对未来RGB调用共享视觉编码器，参数量不增加、计算量增加。D/R只有在输入逐数组相同、配置/种子/步数一致时才跨生成节点复用。隐藏生成token不进入评分。", "",
              "各CI是2000次源聚类bootstrap，条件于已拟合模型；不是训练种子不确定性。真实未来不视为严格上界。"]
    for title, report in results.items():
        lines += ["", "### " + title, "", "|seed|D AUROC|H AUROC|V AUROC|R AUROC|V源等权配对正确率|", "|---|---:|---:|---:|---:|---:|"]
        for seed, row in report["scorer_seeds"].items():
            a = row["groups"]
            lines.append(f"|{seed}|{a['D']['auroc']:.5f}|{a['H']['auroc']:.5f}|{a['V']['auroc']:.5f}|{a['R']['auroc']:.5f}|{a['V']['source_pair_accuracy']:.5f}|")
        lines += ["", "|seed|差值|AUROC差 [源95% CI]|源等权配对差 [源95% CI]|", "|---|---|---|---|"]
        for seed, row in report["scorer_seeds"].items():
            for contrast in ["H-D", "V-H", "V-D"]:
                v = row["contrasts"][contrast]
                lines.append(f"|{seed}|{contrast}|{interval(v['auroc_difference'],v['auroc_bootstrap']['ci95'])}|{interval(v['source_pair_difference'],v['pair_bootstrap']['ci95'])}|")
    lines += ["", "### 实测评分资源（seed195）", "",
              "推理为batch16端到端平均每查询耗时，包含CPU读取与搬运；其余种子详见机器记录。", "",
              "|协议|组|参数量|训练秒数|推理ms/查询|peak reserved bytes|", "|---|---|---:|---:|---:|---:|"]
    for title, report in results.items():
        for group, detail in report["scorer_seeds"]["195"]["details"].items():
            lines.append(f"|{title}|{group}|{detail['parameters']}|{detail['training_seconds']:.2f}|{detail['inference_ms_per_query']:.3f}|{detail['peak_reserved']}|")
    extension = load("training_extension_analysis.json")
    lines += ["", "### 固定训练终点的成对比较", "",
              "|seed|组|8k−2k AUROC差 [源95% CI]|源等权配对差 [源95% CI]|", "|---|---|---|---|"]
    for seed in (195, 196, 197):
        for group in ("H", "V"):
            d = extension["contrasts"][f"{group}_{seed}_8k-2k"]
            lines.append(f"|{seed}|{group}|{interval(d['auroc_difference'],d['auroc_bootstrap']['ci95'])}|{interval(d['source_pair_difference'],d['pair_bootstrap']['ci95'])}|")
    lines += ["", "## E4：信息通路检查", "",
              "未来替换为当前、同状态配对交换、同任务相近时刻分组打乱、固定图像改变外部动作均已执行。V/R动作变化最大logit差均为0。下表完整编码协议的真实未来R给出未来替换与打乱结果；完整交换配对指标和CI在各组result.json。干预可能制造分布外组合，仅检验输入依赖。", "",
              "|seed|R原始AUROC|换当前|分组打乱|配对交换前正确率|交换后正确率|", "|---|---:|---:|---:|---:|---:|"]
    for seed, row in results["2k / full encoder"]["scorer_seeds"].items():
        m = row["details"]["R"]["mechanism"]
        a = m["metrics"]["groups"]
        pair = m["pair_swap"]["paired_metrics"]["groups"]
        lines.append(f"|{seed}|{a['original']['auroc']:.5f}|{a['copy_current']['auroc']:.5f}|{a['shuffled_future']['auroc']:.5f}|{pair['original']['source_pair_accuracy']:.5f}|{pair['swapped']['source_pair_accuracy']:.5f}|")
    lines += ["", "2k预测后果的配对图像差L1源均值0.01123，真实差0.05505，差异方向余弦0.12144；280对的真实RGB均有可测差异，但这不保证每对终局标签都由短期视觉可判。", "",
              "## FACT 发布接口验证", "",
              "固定官方源码5b299a2059f00c043fedc5c9dd17bf43fa14cbec；模型、VAE、示例revision与SHA在fact.json/fact/assets.json。原掩码7项CPU检查通过：SV不能直接或间接读取future image，future image可读取SV及干净动作。只下载failure-cotrained一套权重；临时文本权重在嵌入缓存完成后校验释放。原生RoboTwin示例14维状态、48×14动作、三相机384×192、5帧、20步。", "",
              f"单卡无offload：加载{fact['load_seconds']:.3f}s，动作生成{fact['proposal_seconds']:.3f}s；两次固定动作后果{fact['fixed_future_seconds']}s。指定动作40次hook最大差0；重复动作和RGB最大差均0；进度0.3125。峰值allocated={fact['peak_allocated']} bytes，reserved={fact['peak_reserved']} bytes，RSS={fact['peak_process_rss_bytes']} bytes。无匹配执行标签，失败AUROC=null。未把LIBERO七维动作填入该接口。", "",
              "## 资源、故障与复现", "",
              f"本轮新增{integrity['new_allocation_bytes']} bytes；主线（扣FACT资产）{integrity['mainline_bytes_excluding_fact_assets']} bytes。预算分别12/20GiB；沿用旧40GiB累计账本及每文件系统30GiB余量，不重设baseline。环境、缓存、模型、两个可恢复生成节点和评分模型均计入。",
              "所有GPU任务启动前执行nvidia-smi，由guard选明确空闲单卡并显式CUDA_VISIBLE_DEVICES。未干扰既有其他进程。服务器重启中断首轮seed195/R约900步，旧guard历史保留；只恢复未完成组。tokenizer TLS故障经本机下载并按固定LFS/Git blob校验恢复。FACT独立环境通过任务本地库路径复用CUDA库；未修改旧环境。未运行自然闭环、未新增轨迹或正式test。",
              "固定配置experiment.json、依赖environment.lock.json；数据manifest.json和所有结果中的实际code commit/源SHA共同确定执行身份，最终文档提交不冒充执行时版本。完整机器记录runs.jsonl、summary.json、integrity.json。旧阶段历史在Git可追溯。", "",
              "## 结论与下一步", "",
              "支持：指定动作可通过可检验接口进入RGB生成；视觉评分的编码能力影响真实未来读出。动作基线很强，预测RGB是否提供可靠增量必须依据上述跨种子配对区间；不能把替换敏感性当作物理理解。",
              "限制：六任务、17个eval源、合成动作扰动、一个生成器训练种子；当前观测/短期后果不能覆盖所有终局失败因果。未验证自然失败、闭环收益或更大模型训练充分性。真实视觉读出强而预测视觉弱时，优先改善指定动作的局部视觉变化生成。",
              "下一项最值得做的架构实验：保持数据与损失协议，比较当前直接像素残差decoder与动作条件空间位移/遮挡残差decoder，并单独检验机器人运动与物体响应的分解。预期是配对真实变化的方向/幅度和源隔离变化区域误差改善，再验证H/V的增量；不以交叉注意力或动作token本身宣称创新。", ""]
    extended = results["8k / full encoder"]["scorer_seeds"]
    h_gain = all(row["contrasts"]["H-D"]["auroc_bootstrap"]["ci95"][0] > 0 for row in extended.values())
    v_gain = all(row["contrasts"]["V-D"]["auroc_bootstrap"]["ci95"][0] > 0 for row in extended.values())
    lines += ["### 对核心假设的明确判定", "",
              "支持：模型具备经过检验的动作生成、指定动作RGB前向预测和独立RGB评分通路。真实未来读出的编码容量瓶颈得到三种子支持。",
              ("支持：8k协议H−D的AUROC增量在三种子源95% CI均大于0；证据限于本开发数据。" if h_gain else
               "未得到稳定支持：8k协议H−D未在三个种子都获得排除0的正向源95% CI，不能据单个有利种子宣布稳定视觉增益。"),
              ("支持：8k协议V−D的三个种子源95% CI均为正。" if v_gain else
               "未得到稳定支持：当前8k协议V未稳定超过完整动作基线D。"),
              "证据不足：物理理解、自然失败泛化、闭环收益、联合训练或更大模型充分训练后的架构优劣。", ""]
    pairs8 = load("rgb_pairs_step8000.json")["summary"]
    lines += ["", f"8k配对RGB检查：预测差L1源均值={pairs8['predicted_pair_l1']['source_equal_mean']:.5f}；真实差={pairs8['real_pair_l1']['source_equal_mean']:.5f}；差异方向余弦={pairs8['contrast_cosine']['source_equal_mean']:.5f}。仍存在重影和块状伪影，不能用整体误差改善代替失败判别验证。", "",
              "## 可运行交付", "",
              "服务器保留完整可恢复的2k/8k检查点；本地outputs/model_inference.pt为8k轻量推理权重，example_input.npz为固定eval示例。predict.py只读取当前RGB、本体、语言和外部指定动作；动作/本体输入使用train统计归一化。已在本机CPU实跑，输出16×7动作与2×3×224×224 RGB，指定动作未改变。", "",
              "```powershell", "cd 'F:\\实验\\WAMFailureRoutes'",
              ".\\.venv\\Scripts\\python.exe predict.py --checkpoint outputs/model_inference.pt --inputs outputs/example_input.npz --output outputs/prediction.npz", "```", "",
              "精确数据清单和文件SHA见manifest.json，全部指标分母、组参数量、推理/训练耗时、置信区间和机制结果见对应JSON。最终完整性检查见delivery.json。", ""]
    bound = load("decoder_range_step8000.json")
    lines += ["## 定位到的解码容量限制", "",
              f"当前残差头为current+0.5*tanh(delta)，每通道变化幅度有0.5上限。在406个唯一eval查询上，{100*bound['unreachable_channel_fraction']:.2f}%目标通道超出可达区间；由此计算的连续解码不可达L1下界={bound['unavoidable_global_l1_floor']:.5f}，对应查询预测实际L1={bound['actual_query_prediction_l1']:.5f}。变化区域下界={bound['unavoidable_change_region_l1_floor']:.5f}。这是本decoder的值域约束，非物理/统计上界；它不能解释全部误差。",
              "该下界低于实际误差；约束对训练过程的全部影响仍待单因素验证。本轮保持结构固定。下一轮先以单因素对照解除该人工幅度约束，再评估动作条件位移/遮挡decoder；解除上限本身属于容量修正，不作为创新。缓存元数据3948行已复查，真实未来时刻与t+16一致，无clamp时域混入E1。", ""]
    (ROOT / "RESEARCH.md").write_text("\n".join(lines))
    summary = load("summary.json")
    summary.update(status="measured_stages_complete_pending_delivery_audit", generator_8000=new,
                   extended_scoring=results["8k / full encoder"], integrity=integrity,
                   report_sha256=sha(ROOT / "RESEARCH.md"))
    dump(STORE / "summary.json", summary)
    print("Measured research record generated; delivery audit still required")


if __name__ == "__main__":
    main()
