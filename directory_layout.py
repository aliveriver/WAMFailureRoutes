"""Create human-readable Data3 navigation using relative links and short guides."""
from datetime import datetime
from pathlib import Path
import os


ROOT = Path('/home/Data3/duankaidi/WAMFailureRoutes')


def guide(directory, title, text):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'README.md').write_text(f'# {title}\n\n{text.strip()}\n', encoding='utf-8')


def link(directory, name, target):
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / name
    relative = os.path.relpath(target, directory)
    if destination.is_symlink():
        if os.readlink(destination) != relative:
            raise RuntimeError(f'Existing navigation link differs: {destination}')
    elif destination.exists():
        raise RuntimeError(f'Navigation destination already exists: {destination}')
    else:
        destination.symlink_to(relative, target_is_directory=target.is_dir())


def main():
    if not ROOT.is_dir():
        raise RuntimeError(f'Expected existing project root: {ROOT}')
    nav = ROOT / '实验导航'
    rounds = [
        ('01_早期CureWM探索与原始数据', 'legacy_curewm', '早期 CureWM 探索与共享原始资产',
         '历史归档；其中含后续实验继续引用的数据和权重。各子实验是否完成以各自产物为准。'),
        ('02_20261108_小型像素生成与动作视觉读出', None, '小型像素生成器和动作／视觉读出',
         '历史已交付轮次；seed195 生成器由2000步延长至8000步，评分器有三种子。'),
        ('03_20261108_像素残差值域与位移结构对照', 'pixel_structure_20261108', '像素残差值域与位移结构对照',
         '历史交付见 delivery.json；主条件和梯度尺度辅助条件使用195／196／197。'),
        ('04_20261109_冻结Cosmos未来读出对照', 'frozen_consequence_20261109', '冻结 Cosmos 未来读出对照',
         '已交付；生成器冻结，比较单未来、双未来、参照差分和动作基线读出。'),
        ('05_20261109_DINO与任务局部证据读出', 'task_local_evidence_20261109', 'DINOv2 与任务局部证据读出',
         '已交付；15次正式读出训练各8000步，生成器和编码器冻结。'),
        ('06_20261110_参考动作后果生成适配', 'action_consequence_generation_20261110', '参考动作后果生成适配',
         '已交付，2026-11-12完成；12次生成器训练各2000步，39次配套读出。闭环门槛未触发。'),
        ('90_FACT发布模型接口检查', 'fact', 'FACT 发布模型与接口检查',
         '共享发布资产及原生接口验证；历史 LIBERO 训练对照未使用它作为已训练基线。'),
    ]
    guide(ROOT, 'Data3 实验目录总览', '''
更新于2026-11-12。此目录属于 WAMFailureRoutes 项目。

**按研究轮次浏览请进入 [实验导航](实验导航/README.md)。** 每个主题目录包含中文说明和指向实际产物的相对符号链接。推荐从每轮的 README.md 和报告开始。

|轮次与主题|实际产物目录|阅读入口|
|---|---|---|
|早期 CureWM 探索、原始执行数据、发布权重|legacy_curewm/|该目录 README.md|
|2026-11-08 小型像素生成器和动作／视觉读出|根目录散列的 generator_195、rgb_195*、scores* 等|实验导航/02_20261108_小型像素生成与动作视觉读出/|
|2026-11-08 残差值域和位移结构对照|pixel_structure_20261108/|README.md、analysis.json、delivery.json|
|2026-11-09 冻结 Cosmos 未来读出|frozen_consequence_20261109/|report.md、independent_review/REVIEW.md|
|2026-11-09 DINOv2 和局部证据|task_local_evidence_20261109/|report.md、independent_review/REVIEW.md|
|2026-11-10 参考动作后果生成适配|action_consequence_generation_20261110/|report.md、delivery.json|
|FACT 发布模型与原生接口验证|fact/|README.md、根目录 fact.json|
|项目依赖缓存|.cache/|运行时缓存|

根目录的 delivery.json、summary.json、manifest.json、integrity.json、e1*、e3*、generator*／rgb*／scores*日志主要属于2026-11-08小型模型历史轮次。各新轮次的报告和交付清单位于对应日期目录内部。structure_*、serial*日志属于像素结构轮次，fact*属于发布模型接口检查。

实验模型权重、真实执行数据和公共缓存之间存在跨轮引用。目录说明用于识别归属，清理前应检查引用。旧 manifest 中可能保留迁移前的 Data2 字符串，实际资产已在 Data3，迁移记录见历史 RESEARCH.md。

代码仓库为 /home/duankaidi/expierence/WAMFailureRoutes，本地为 F:\\实验\\WAMFailureRoutes。协议和数据划分以各轮仓库配置及产物为准。test 封存约束继续适用。
''')
    guide(nav, '按日期与研究主题浏览实验', '''
从下面的主题进入，再查看各目录 README.md。所有编号仅表示浏览顺序。

|主题目录|内容|
|---|---|
|01_早期CureWM探索与原始数据/|早期探索、真实执行数据、已有发布权重|
|02_20261108_小型像素生成与动作视觉读出/|历史小模型2000／8000步及动作／视觉读出|
|03_20261108_像素残差值域与位移结构对照/|残差值域、梯度尺度、位移与补全对照|
|04_20261109_冻结Cosmos未来读出对照/|冻结生成器后比较读出结构|
|05_20261109_DINO与任务局部证据读出/|更换冻结RGB表示和局部聚合|
|06_20261110_参考动作后果生成适配/|真实Cosmos生成路径四条件三种子|
|90_FACT发布模型接口检查/|发布资产与原生接口验证|

链接名称写明阶段和输入差异。seed是训练随机种子；生成器seed与评分器seed的层级分别展示。原始训练日志和机器状态可通过“全部产物”访问。
''')
    for name, source, title, state in rounds:
        directory = nav / name
        guide(directory, title, state + '\n\n先读本目录列出的报告／配置，再按中文链接查找权重、缓存和评分。')
        if source:
            target = ROOT / source
            link(directory, '全部产物', target)
            for filename in ('report.md', 'delivery.json', 'analysis.json'):
                if (target / filename).is_file():
                    link(directory, filename, target / filename)
    old = nav / rounds[1][0]
    items = {
        '生成器_seed195_2000与8000步': 'generator_195',
        '工程过拟合_seed195_300步': 'overfit_195',
        'RGB缓存_生成器2000步': 'rgb_195',
        'RGB缓存_生成器8000步': 'rgb_195_step8000',
        '读出_初始patch表示_生成器2000步': 'scores',
        '读出_完整未来编码_生成器2000步': 'scores_encoded',
        '读出_完整未来编码_生成器8000步': 'scores_encoded_step8000',
    }
    for label, folder in items.items():
        link(old, label, ROOT / folder)
        guide(ROOT / folder, label, f'''属于2026-11-08小型像素生成与动作／视觉读出轮次。

本目录实际名称为 `{folder}`。导航见 {os.path.relpath(old, (ROOT / folder).resolve())}/。

generator_195中 comparison_2000.pt 是2000步对照，latest.pt 是8000步终点。overfit_195是300步工程过拟合检查。
scores系列中 D 为当前状态＋动作，H 为其加预测RGB，V 为当前状态＋预测RGB，R为使用真实RGB的同结构读出。下划线数字是评分器种子。
''')
    for filename in ('delivery.json', 'summary.json', 'manifest.json', 'integrity.json',
                     'training_extension_analysis.json', 'action_baselines.json', 'runs.jsonl'):
        link(old, filename, ROOT / filename)
    for label, folder in items.items():
        if folder.startswith('scores'):
            for child in (ROOT / folder).iterdir():
                if child.is_dir():
                    group, seed = child.name.rsplit('_', 1)
                    labels = {'D': '当前状态与动作', 'H': '当前状态动作与预测RGB',
                              'V': '当前状态与预测RGB', 'R': '当前状态与真实RGB'}
                    if group in labels:
                        link(old / (label + '_条件导航'), f'{labels[group]}_评分器seed{seed}', child)
    pixel = ROOT / 'pixel_structure_20261108'
    guide(pixel, '2026-11-08 像素残差值域与位移结构对照', '''
报告结果以 analysis.json 和 delivery.json 为准。每个条件的seed为生成器训练种子，训练终点8000步。历史代号对应如下。

|旧代号|结构|
|---|---|
|A0|current + 0.5*tanh(z)，变化幅度上限0.5|
|A1|current + tanh(0.5*z)，扩大变化范围并匹配初始斜率|
|B1|二维反向位移＋A1补全＋学习融合|
|A0_fast|current + 0.5*tanh(2*z)，梯度尺度辅助对照|
|A1_raw|current + tanh(z)，梯度尺度辅助对照|

输出均按原实现clamp到[0,1]，B1使用融合。中文条件链接见 ../实验导航/03_20261108_像素残差值域与位移结构对照/。
各run包含rgb生成缓存、scores读出训练以及权重与检查记录。training_inputs为共享输入，engineering_historical_reference为工程历史参照。
''')
    modes = {'A0': '残差幅度0.5', 'A1': '扩展残差范围_匹配初始斜率',
             'B1': '二维位移补全融合', 'A0_fast': '辅助_幅度0.5快速梯度', 'A1_raw': '辅助_完整幅度原始梯度'}
    for mode, label in modes.items():
        for seed in (195, 196, 197):
            link(nav / rounds[2][0] / '生成器条件', f'{label}_生成器seed{seed}', pixel / f'{mode}_{seed}')
    frozen = ROOT / 'frozen_consequence_20261109'
    guide(frozen, '2026-11-09 冻结 Cosmos 未来读出对照', '''
入口为 report.md、delivery.json、independent_review/REVIEW.md。

Cosmos生成器和RGB编码器冻结，仅训练读出。runs按数据池／结构／评分器seed组织。
primary为主要数据池，wrist_tilt_holdout为预设家族留出池。

|结构名|含义|
|---|---|
|current_single_future_transformer|当前图像＋单候选未来|
|current_dual_future_transformer|当前图像＋普通双候选未来|
|current_matched_dual_future_difference|当前参照匹配＋双未来差分|
|current_dual_action_transformer|当前图像＋两候选动作强基线|

candidates.jsonl、pairs.jsonl与cache_index.json定义既有集合；shared_cache.h5及关联特征供后续轮次复用。
smoke为工程检查；evaluation_predictions为评测输出；independent_review为独立审查。
''')
    evidence = ROOT / 'task_local_evidence_20261109'
    guide(evidence, '2026-11-09 DINOv2 与任务局部证据读出', '''
入口为 report.md、delivery.json、independent_review/REVIEW.md。15次读出训练，每次8000步；按完整内部验证选best。

|runs中的结构|含义|
|---|---|
|vae_dual|冻结VAE表示的普通双未来读出|
|dino_dual|冻结DINOv2预测未来的普通双未来读出|
|dino_task_local|任务引导局部聚合|
|dino_current_local|当前图像引导局部聚合|
|dino_real_dual|真实t+16未来的普通头，后续生成轮次固定读出工具|

结构下195／196／197是评分器训练seed。assets为DINOv2资产，current.npy／predicted.npy／real.npy为共享冻结特征，scores为分数，engineering_restart为工程修订的历史记录。
''')
    generation = ROOT / 'action_consequence_generation_20261110'
    guide(generation, '2026-11-10 参考动作后果生成适配，11月12日交付', '''
入口为 report.md、delivery.json、evaluation.json、training_acceptance.json和independent_main_recompute.json。
四条件各生成器seed195／196／197，每次2000步。39次配套读出已完成。test封存；闭环门槛未触发，实际episode为0。

|条件目录名|结构与监督|
|---|---|
|ordinary_action_base|普通动作适配＋基本生成损失|
|ordinary_action_base_effect|普通动作适配＋基本生成损失＋干预监督|
|reference_consequence_base|参考动作后果差分结构＋基本生成损失|
|reference_consequence_base_effect|参考动作后果差分结构＋基本生成损失＋干预监督|

主比较为上表最后一项减第二项。所有条件共用参考信息。

|子目录|用途|
|---|---|
|runs/条件/生成器seed/|新增适配器best.pt、final.pt、恢复状态和训练日志|
|predictions/条件/生成器seed/best或final/|生成RGB和latent的压缩HDF5、生成完成记录|
|readouts/条件/生成器seed/评分器seed/|各best生成器的配套读出，frozen_Cosmos为发布权重参照|
|scores/fixed/|上一轮真实未来普通头冻结评分|
|scores/matched/|按输出条件训练的配套普通头评分|
|mechanism/|成对变化、RGB和DINO机制指标|
|references/|每个状态共享的冻结参考动作与参考信息|
|targets/|真实t+16的VAE目标|
|interrupted_backend_unaligned/|后端对齐修复前中断尝试，未计入正式12次|
|literature/|所用论文版本与来源|

fixed_example_*.png为事前固定实例，training_curves.png为训练和验证曲线。跨种子网格、任务和裁剪分层见evaluation.json。
''')
    structures = {
        'ordinary_action_base': '普通适配_基本生成损失',
        'ordinary_action_base_effect': '普通适配_基本生成与干预监督',
        'reference_consequence_base': '参考后果差分_基本生成损失',
        'reference_consequence_base_effect': '参考后果差分_基本生成与干预监督',
    }
    for condition, label in structures.items():
        for seed in (195, 196, 197):
            base = nav / rounds[5][0] / '条件与生成器种子' / f'{label}_seed{seed}'
            for name, source in [('权重与训练日志', generation / 'runs' / condition / str(seed)),
                                 ('RGB预测_best与final', generation / 'predictions' / condition / str(seed)),
                                 ('配套读出_下层为评分器seed', generation / 'readouts' / condition / str(seed))]:
                link(base, name, source)
    for round_index, root, descriptions in [
        (3, frozen, {'current_single_future_transformer': '当前与单未来',
                     'current_dual_future_transformer': '普通双未来',
                     'current_matched_dual_future_difference': '参照匹配双未来差分',
                     'current_dual_action_transformer': '当前与两动作强基线'}),
        (4, evidence, {'vae_dual': 'VAE普通双未来', 'dino_dual': 'DINO预测普通双未来',
                       'dino_task_local': '任务引导局部聚合', 'dino_current_local': '当前引导局部聚合',
                       'dino_real_dual': 'DINO真实未来普通头'})]:
        checkpoint_name = 'checkpoint.pt' if root == frozen else 'best.pt'
        for run in (root / 'runs').rglob(checkpoint_name):
            relative = run.parent.relative_to(root / 'runs')
            parts = relative.parts
            label = '_'.join(descriptions.get(part, part) for part in parts[:-1])
            link(nav / rounds[round_index][0] / '读出条件', f'{label}_评分器seed{parts[-1]}', run.parent)
    guide(ROOT / 'legacy_curewm', '早期 CureWM 探索和共享原始资产', '''
这是迁移后保留的历史实验与数据根。日期不从迁移时间推断，各子目录状态以其日志和交付记录为准。

|目录|用途|
|---|---|
|models/|已有LIBERO等模型与tokenizer权重，后续轮次继续引用|
|data/|真实演示和执行轨迹，包括multitask、training_rollouts、closed_loop等历史采集|
|outputs/|历史生成预览、训练Smoke、诊断、读出迁移、闭环和重放产物|
|diagnosis_full/|历史完整诊断latent缓存|

outputs中的01_success、02_counterfactual、03_before_after为早期预览；train_smoke_*与model_smoke为工程Smoke；diagnosis*为历史诊断；readout_transfer为读出迁移；replay_failures为失败重放；closed_loop*为历史闭环尝试及reset seed偏差相关产物。目录名只描述主题，完成状态需读取各自记录。后续冻结Cosmos和参考动作生成实验位于同级日期目录。

真实数据和模型跨轮复用。正式test相关数据继续保持原访问限制。
''')
    guide(ROOT / 'fact', 'FACT 发布模型资产及原生接口检查', '''
base/为基础模型组件，checkpoint/为发布Transformer权重，examples/为原生示例。
接口验证结论位于 fact.json，启动日志和资源记录位于 launch_logs/。
本资产属于历史发布接口可行性验证，与2026-11-10的Cosmos适配训练分开归档。
''')
    link(nav / rounds[6][0], '接口验证记录.json', ROOT / 'fact.json')
    historical = ROOT / 'pixel_generation_20261108'
    if historical.is_dir():
        guide(historical, '2026-11-08 小型像素生成与动作视觉读出',
              '本目录收纳原根目录的生成器、RGB缓存、读出、结果、清单和启动日志，保留原文件名。\n\n'
              '按条件浏览见 ../实验导航/02_20261108_小型像素生成与动作视觉读出/。')
        guide(ROOT, 'Data3 实验目录总览', """
更新于2026-11-13。按研究轮次浏览请进入 [实验导航](实验导航/README.md)。

|目录|用途|
|---|---|
|legacy_curewm/|早期 CureWM 探索、原始数据与共享权重|
|pixel_generation_20261108/|早期小型像素生成器、RGB缓存、读出、结果与启动日志|
|pixel_structure_20261108/|像素残差值域与位移结构对照，启动日志在 launch_logs/|
|frozen_consequence_20261109/|冻结 Cosmos 未来读出对照|
|task_local_evidence_20261109/|DINOv2 与任务局部证据|
|action_consequence_generation_20261110/|参考动作后果生成适配|
|offline_audit_20261112/|离线增量复核|
|fact/|FACT 发布资产，接口结果在 fact.json，启动日志在 launch_logs/|

旧根路径通过相对符号链接兼容，项目 .vscode/settings.json 隐藏兼容入口及缓存。
整理清单、文件校验和与原目录 inode 保存在 .cache/directory_reorganization_20261113.json，可按清单逆序恢复。
代码仓库位于 /home/duankaidi/expierence/WAMFailureRoutes。共享原始数据与权重的归属见各轮文档。
""")
    offline = nav / '07_20261112_离线增量复核'
    guide(offline, '2026-11-12 离线增量复核', '读取报告、审计和独立复算，检查已有生成分数相对冻结模型及动作基线的增量。')
    for filename in ('report.md', 'audit.json', 'independent_recompute.json'):
        link(offline, filename, ROOT / 'offline_audit_20261112' / filename)
    link(offline, '全部产物', ROOT / 'offline_audit_20261112')
    with (nav / 'README.md').open('a', encoding='utf-8') as stream:
        stream.write('\n离线复核见 [07_20261112_离线增量复核](07_20261112_离线增量复核/README.md)。\n')
    broken = [str(p) for p in nav.rglob('*') if p.is_symlink() and not p.exists()]
    if broken:
        raise RuntimeError(f'Broken navigation links: {broken}')
    print(f'Navigation created at {nav}; all links resolved at {datetime.now().isoformat()}')


if __name__ == '__main__':
    main()
