"""Short report; machine-readable estimates and denominators live in the sibling JSON."""
from .core import EVENTS, output_path_guard


def display(value):
    if value is None: return '—'
    if isinstance(value,(list,tuple)): return '['+', '.join(display(item) for item in value)+']'
    return f'{value:.4f}' if isinstance(value,float) else str(value)


def render_report(analysis):
    lines=['# 四项动作假设：分别评分','',f"状态：**{analysis.get('status')}**；读出器：`{analysis.get('adapter','fixture / external')}`。",
           '旧来源的新续跑仍不是新来源独立确认。区间按来源聚类；未检验不等于没有效果。','',
           '## H1　动作执行前，能否预报事件？','',
           '|事件|评价标签数|Brier / 保持帧 MAE|来源 95% 区间|A/B 方向准确率|','|---|---:|---:|---|---:|']
    forecasts=analysis['event_prediction']; selection=analysis['selection']
    for event in EVENTS:
        values=forecasts[event]; metric='mae' if event=='E_hold' else 'brier'
        lines.append(f"|{event}|{values['n_repeat_labels']}|{display(values.get(metric))}|{display(values.get(metric+'_source_cluster_ci95'))}|{display(analysis['ab_event_difference'][event]['accuracy'])}|")
    lines+=['','详见 `event_prediction`、`ab_event_difference`（含成败方向及三类混淆矩阵）。AUROC 和校准分箱是按标签汇总的描述值。','',
            '## H2　按事件挑选，是否比直接挑成功概率更好？','',
            '|信号|对直接成功预测的配对成功率差|来源 95% 区间（未校正）|Holm 判定|','|---|---:|---|---|']
    for event in EVENTS:
        pair=selection['matched_start_comparisons'][event]['success_prediction']; gate=forecasts['holm']['tests'].get(event,{})
        lines.append(f"|{event}|{display(pair['difference'])}|{display(pair['ci95'])}|{gate.get('status','not_tested')}|")
    lines+=['','`matched_start_comparisons` 同时给出相对均匀随机和原生 slot 0 的结果；其余全状态收益仅描述。`oracle` 用评价结果选择，只是上界。','',
            '## H3　挑更稳的动作，会不会只是稳定地失败？','']
    for method in ('reliability_prediction','bernoulli_from_success','success_prediction','random'):
        values=analysis['reliability_selection'][method]
        lines.append(f"- {method}：" + ('未检验' if values.get('status','').startswith('not_tested') else
            f"相对随机的成功方差下降 {display(values['mean_variance_reduction'])}，95% {display(values['source_cluster_ci95'])}；所选动作成功率 {display(values['chosen_success_rate'])}。"))
    lines+=['','方差估计误差见 `reliability_prediction`。只有两次评价重复，不应据此断言单个动作可靠。','',
            '## H4　根据预测改动作，有没有实际收益？','']
    active=analysis['active_generation']
    if active.get('status')=='not_tested': lines.append('未检验：'+active['reason'])
    else:
        for comparator in ('unchanged','blind_offset','random_edit','native'):
            values=active['paired_comparisons'][comparator]['event_repair']
            lines.append(f"- 相对 {comparator}：" + ('未检验' if values.get('status','').startswith('not_tested') else
                f"配对成功率差 {display(values['mean_success_difference'])}，来源 95% {display(values['source_cluster_ci95'])}。"))
        if 'action_changes' in active: lines.append(f"- 真正发生动作改动的状态：{active['action_changes']['event_repair']['nonidentical_states']} / {active['action_changes']['event_repair']['eligible_states']}。")
    lines+=['','成功率差为绝对比例；0.01 表示 1 个百分点。不同假设不互设门槛。详见同名分析 JSON。']
    return '\n'.join(lines)+'\n'


def write_report(analysis,path):
    target=output_path_guard(path)
    with target.open('x',encoding='utf-8',newline='\n') as stream: stream.write(render_report(analysis))
    return target
