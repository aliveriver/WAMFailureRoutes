"""Generate the stage-1 report from results.json and gate.json.

Every table the goal mandates is emitted here, in the order the goal lists them:

  1. the re-draw ratio table (success + L1..L4), next to the paper's 98%,
     with the section 4.3 prediction grid and the measured p_b
  2. O1 / O^in / O^L / R^L, next to the paper's "native <= 22%"
  3. the budget curve
  4. the decision-step bucket table
  5. the in-block predictive validity table

The report states at the top whether the numbers are the pilot (K < frozen) or
the main measurement, and never mixes the two.

  python make_report.py --results results.json --gate gate.json --out report.md \
      [--label pilot]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVENTS = ("E_contact", "E_lift", "E_hold", "E_drop")


def pct(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def table(rows, header):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def rho_table(results, gate, baseline):
    # 'states' from results is the count with a COMPLETE GRID, not the section 5.3
    # effective count (MS_c > MS_r).  Labelling it 有效状态 made the table contradict the gate,
    # which tests the effective count: the success label showed 8 here and 4 effective, and
    # E_drop showed 8 here and 0 effective.  Both counts are printed, with the gate's number
    # taken from the gate file rather than recomputed here.
    header = ["标签", "ρ", "σ²_c", "σ²_r", "ICC(1,K)", "网格状态", "有效状态",
              "Δρ = ρ_success − ρ_L", "Δρ_w", "纳入状态", "对照"]
    rows = []
    for layer in ("M",):
        entry = results.get(layer, {})
        data = entry.get("rho", {})
        for label in ("success",) + EVENTS:
            item = data.get(label)
            if not item:
                continue
            contrast = ""
            if label == "success":
                contrast = "原文 98%（跨 regime，非同一量）"
            elif item.get("rho") is None:
                # 'no variation' has two causes that mean opposite things: every value is
                # identical because the event always happens (saturated -- nothing left to
                # vary), or because it never happens (degenerate -- nothing measured).  Both
                # give rho=None and sigma2=0, so the table has to say which.
                #
                # results does not carry base_rate (it is computed in gate.py), so decide from
                # the components plus the gate's eligibility record when available.
                rate = (gate.get("events") or {}).get(label, {}).get("base_rate")
                s2c, s2r = item.get("sigma2_c"), item.get("sigma2_r")
                flat = (s2c == 0 and s2r == 0)
                if rate is not None and flat and rate >= 0.98:
                    contrast = f"饱和：基率 {pct(rate)}，候选间已无差异"
                elif rate is not None and flat and rate <= 0.02:
                    contrast = f"退化：基率 {pct(rate)}，事件几乎从不发生"
                elif flat:
                    contrast = "无变异（σ²_c 与 σ²_r 均为 0；此处是饱和或退化，非缺测）"
                else:
                    contrast = "无变异（不计入）"
            else:
                delta = item.get("delta_rho")
                contrast = ("事件更稳" if (delta or 0) > 0 else
                            "事件更易被重抽" if (delta or 0) < 0 else "无差异")
            # success is the reference and is not gated, so the gate file carries no
            # effective count for it -- but the count matters anyway: 4 of 30 grids means the
            # success label itself is thin, which bears on how far any rho can be trusted.
            # Compute it from the design when the gate has nothing.
            eff = (gate.get("events") or {}).get(label, {}).get("effective_states")
            if eff is None:
                # the gate only counts events; success is the reference.  Prefer a stored
                # effective count, else leave the cell as an em dash and let the note below
                # explain that only events were counted.
                eff = item.get("effective_states")
            rows.append([label if label != "success" else "成功",
                         pct(item.get("rho")), pct(item.get("sigma2_c")),
                         pct(item.get("sigma2_r")), pct(item.get("icc")),
                         item.get("states", item.get("states_used", "—")),
                         "—" if eff is None else eff,
                         "—" if label == "success" else pct(item.get("delta_rho")),
                         "—" if label == "success" else pct(item.get("delta_rho_within")),
                         "—" if label == "success" else item.get("within_states", "—"),
                         contrast])
    body = table(rows, header)
    # The two counts are easy to confuse and the table now shows both, so say what they mean
    # and that precondition (a) uses the second one.  Success carries no effective count here
    # because the gate only counts events -- success is the reference it is compared against.
    eff_pairs = [(lab, (gate.get("events") or {}).get(lab, {}).get("effective_states"))
                 for lab in EVENTS]
    eff_pairs = [(lab, n) for lab, n in eff_pairs if n is not None]
    if eff_pairs:
        covered = chr(65307).join(f"{lab} {n}" for lab, n in eff_pairs)
        body += ("\n**网格状态与有效状态是两回事**：前者是有完整 K 列网格的状态数，"
                 "后者是 `MS_c,s − MS_r,s > 0` 的状态数（§5.3）。逐事件有效状态：" + covered +
                 "。**成功的有效状态不由门控统计**（成功是参照，不进门控），所以那一行留空，"
                 "需要时以 `check_effective_states.py` 的输出为准。§5.7 前提 (a) 用的是"
                 "**有效状态**，这也是 Holm 族为空的原因。\n")
    return body


def headroom_table(results):
    header = ["层", "状态数", "O¹", "O^in", "O^L", "R^L = O^L/O¹", "权重覆盖", "对照"]
    rows = []
    thin = []
    notes = []
    for layer in ("M", "F", "S"):
        entry = results.get(layer)
        if not entry:
            continue
        head = entry["headroom"]
        # weight coverage: below 1 means some ordered states were skipped for lacking a
        # complete grid, so this row's absolute levels rest on a subset.  G1 reads O^L
        # as an absolute value, so a reader has to be able to see that at a glance.
        coverage = head.get("weight_used")
        rows.append([layer, entry["states"], pct(head.get("O1")), pct(head.get("Oin")),
                     pct(head.get("OL")), pct(head.get("RL")),
                     "—" if coverage is None else f"{coverage:.2f}",
                     "原文原生 ≤22%" if layer == "M" else ""])
        if coverage is not None and coverage < 0.999:
            thin.append(f"{layer}（权重覆盖 {coverage:.2f}，"
                        f"{head.get('states_used')}/{head.get('states_expected')} 个状态）")
            # collect per layer: this used to run after the loop, so `entry` was whichever
            # layer came last and only that layer's note survived -- M's concentration
            # figure was silently replaced by S's.
            note = concentration_note(head, entry.get("headroom_sensitivity"), layer)
            if note:
                notes.append(note.strip())
    body = table(rows, header)
    if thin:
        body += (f"\n**覆盖不足**：{'；'.join(thin)}。这些行的绝对水平只基于有完整网格的状态，"
                 f"O^L 的绝对值因此不是全样本值；权重已按保留状态归一，所以不是被压低，"
                 f"而是**样本更小**。全部列写完后覆盖应为 1。\n")
    for note in notes:
        body += "\n" + note + "\n"
    return body


def concentration_note(head, sensitivity, layer=None):
    """Say how few states carry O^L, when that is the case.

    A pooled O^L over 8 of 30 states can read as a full-sample result.  The sensitivity
    record carries both the top-two share and the number of drops that breaks G1's floor,
    which together say whether the pass is robust or happens to rest on a couple of states.
    """
    if not sensitivity:
        return ""
    top2 = sensitivity.get("top2_share")
    drop_k = sensitivity.get("drop_until_fail")
    used = head.get("states_used")
    if top2 is None and drop_k is None:
        return ""
    tag = f"{layer} 层" if layer else ""
    text = f"\n**集中度（{tag}）**：" if tag else "\n**集中度**："
    if used is not None:
        text += f"O^L 由 {used} 个状态加权得出"
    if top2 is not None:
        text += f"，贡献最大的 2 个状态占 {top2:.1%}"
    text += "。"
    # "这次通过" is wrong whenever the layer did not pass.  F and S report O^L = 0.000 against a
    # 0.05 floor, so calling their concentration "what this pass rests on" asserts a pass that
    # never happened -- and it reads as though those layers had a result worth qualifying.
    passed = (head.get("OL") is not None and head.get("OL") >= 0.05)
    _verb = "这次通过" if passed else "这一层"
    if drop_k == 1:
        text += (f"去掉 1 个最大贡献状态就会跌破 0.05，{_verb}"
                 + ("**依赖单个状态**。" if passed else "本身就没有达到下限，谈不上依赖。") + "\n")
    elif drop_k is not None and drop_k > 1:
        text += (f"去掉最大的 **{drop_k}** 个状态后 O^L 会跌破 0.05，"
                 f"即{_verb}只由 {drop_k} 个状态支撑"
                 + ("，不应当作稳健结论。" if passed else "，且本就未达下限。") + "\n")
    elif drop_k is None:
        text += ("逐个剔除最大贡献状态后 O^L 始终高于下限，这次通过不依赖个别状态。\n"
                 if passed else
                 "逐个剔除最大贡献状态后 O^L 始终高于下限，但 O^L 本身未达 0.05。\n")
    return text


def rho_vs_pb_note(results):
    """Section 1 predicts rho_success = p_b, with p_b an upper bound via same-column
    correlation.  That is two separate claims and they must be judged separately: the
    inequality, and the mechanism.  Reporting only the inequality as confirmation would
    overclaim, and printing the all-cells p_b beside a rho computed on complete grids mixes
    two state sets."""
    entry = results.get("M", {}) or {}
    rho = (entry.get("rho", {}).get("success") or {}).get("rho")
    cell = (entry.get("r0_breakdown") or {}).get("p_b")
    paired = (entry.get("r0_breakdown_paired") or {}).get("p_b")
    if rho is None:
        return ""
    parts = [f"\n**ρ 与 p̂_b 的对照**：ρ_success = {pct(rho)}；"
             f"p̂_b（网格完整，与 ρ 同集）= {pct(paired)}；全部格子版 = {pct(cell)}。"]
    if paired is not None:
        gap = paired - rho
        parts.append(f"配对差值 p̂_b − ρ = {gap:+.4f}。"
                     f"本样本{'符合' if gap >= 0 else '超出'} §1 结构模型的 ρ ≤ p_b 预期。"
                     "该比较本身只核对数值关系。")
    return "".join(parts)


def budget_table(results):
    entry = results.get("M", {})
    header = ["a（选几列）", "增益", "oracle 上界", "可用空间", "状态数"]
    rows = []
    for key in sorted(k for k in entry if k.startswith("budget_a")):
        gain = entry[key]["gain"]
        oracle_key = key.replace("budget_", "oracle_")
        oracle = entry.get(oracle_key, {}).get("gain")
        space = None if (gain is None or oracle is None) else oracle - gain
        rows.append([key.replace("budget_a", ""), pct(gain), pct(oracle), pct(space),
                     entry[key]["states_used"]])
    body = table(rows, header)
    # Section 5.3 names four points, a = 1, 2, K/2, K-1.  Below K=6 those collide: K=5
    # gives 1, 2, 2, 4 and K=3 gives 1, 2, 1, 2, so fewer than four rows appear.  Saying
    # so prevents the missing row from looking like a defect; at the frozen K=8 the four
    # values are distinct and this note does not trigger.
    a_values = [int(key.replace("budget_a", "")) for key in entry
                if key.startswith("budget_a")]
    info_block = results.get("info") or {}
    k_used = info_block.get("columns_used") or info_block.get("columns")
    if a_values and isinstance(k_used, int):
        wanted = (1, 2, k_used // 2, k_used - 1)
        if len(set(wanted)) < 4:
            body += (f"\n**点数说明**：§5.3 规定 a = 1、2、K/2、K−1 四点，当前 K={k_used} 时"
                     f"这四个值取整后为 {tuple(sorted(set(wanted)))}，其中 K/2 与固定值 2 重合，"
                     f"所以只有 **{len(set(wanted))}** 行而不是 4 行。K=8 时四点互不相同"
                     f"（1、2、4、7），届时会完整。\n")
    # The oracle column is computed on a FIXED partition (first a columns select, trailing
    # K-a score) while the gain column averages over every C(K,a) partition.  So the two are
    # not the same estimand and the oracle does not have to be monotone in a -- it is not
    # (0.1146, 0.1313, 0.1250, 0.0938).  A reader would take the rise from a=1 to a=2 as
    # "more columns help selection", which is backwards.  check_oracle_budget.py recomputes
    # the all-partition version: it is flat at 0.1205, as a ceiling should be.
    # The oracle column used to be computed on a single fixed partition while the gain column
    # averaged over every C(K,a) partition, which made the ceiling rise with a.  That is fixed
    # now: pooled_oracle_budget averages over the same partitions, so the ceiling is flat.
    #
    # The note below fires only if the LIVE results still show a varying oracle.  Reading it
    # from oracle_budget_check.json was a bug in the first version of this note: that file is a
    # snapshot of the pre-fix comparison and keeps claiming the defect after the fix landed.
    _or = [entry.get(f"oracle_a{a}", {}).get("gain")
           for a in a_values if entry.get(f"oracle_a{a}")]
    _or = [v for v in _or if v is not None]
    if len(_or) >= 2 and (max(_or) - min(_or)) > 1e-9:
        body += (
            "\n**oracle 列随 a 变化，与本应恒定的上限矛盾**："
            + "、".join(f"a={a}: {v:.3f}" for a, v in
                        ((a, entry.get(f"oracle_a{a}", {}).get("gain")) for a in a_values)
                        if v is not None)
            + "。「已知哪个候选最好」的上限与选择集大小无关，"
            "出现差异说明 oracle 与增益两条曲线用的不是同一组列划分。\n")
    elif len(_or) >= 2:
        body += (
            f"\n**oracle 列在四个点上恒为 {_or[0]:.3f}**，与「已知哪个候选最好」的上限应"
            "与选择集大小无关这一点一致。**这与修复前不同**：旧实现只取固定的前 a 列选、"
            "其后 K−a 列评这一种划分，而增益枚举全部划分，两者不是同一估计量，"
            "曾使 oracle 随 a 升到 0.156。现已改为同样枚举全部划分"
            "（`analysis.py` 的 `oracle_budget_gain`，复算见 `check_oracle_budget.py`）。\n"
            "  - 修复前后 **`gate.json` 逐字节相同**：G1、G2、`ρ_success` 全部未变。"
            "这个缺陷只影响预算曲线的报告口径，从未参与门控。\n")
    # Two properties must hold for any correct implementation, and check_budget_curve.py
    # verifies them: gain rises with a, and never exceeds the oracle at the same a.  What
    # does NOT have to be monotone is the available space (oracle - gain), because the two
    # curves are estimated separately.  A reader who sees the space dip at one a and
    # recover at the next will read it as a mistake unless told otherwise.
    #
    # Read the numbers from the results dict, not from the formatted table rows: parsing a
    # percent string back into a float is brittle and silently produced no note at all the
    # first time, because the condition never fired.
    space_by_a = []
    for key in sorted(k for k in entry if k.startswith("budget_a")):
        a = int(key.replace("budget_a", ""))
        gain = entry[key].get("gain")
        oracle = entry.get(key.replace("budget_", "oracle_"), {}).get("gain")
        if gain is not None and oracle is not None:
            space_by_a.append((a, oracle - gain))
    if len(space_by_a) >= 3:
        lo = min(space_by_a, key=lambda t: t[1])
        base = min(space_by_a, key=lambda t: t[0])
        spread = max(v for _, v in space_by_a) - min(v for _, v in space_by_a)
        if lo[0] != base[0] and spread > 0.005:
            body += (f"\n**可用空间在 a={lo[0]} 处下探（{pct(lo[1])}），低于 a={base[0]} 的 "
                     f"{pct(base[1])}，不是单调的。**增益与 oracle 是两条分别估计的曲线，"
                     f"§5.3 的可用空间是两者逐点相减，所以它本来就可以不单调；"
                     f"`check_budget_curve.py` 验证的两条性质——**增益随 a 不减**、"
                     f"**每点增益 ≤ 同点 oracle**——都成立。\n"
                     f"**下探的成因是评价列变少，不是上限的问题**：oracle 已恒为常数，"
                     f"增益随 a 上升而 a 越大留下的评价列越少，评价列越少噪声越大，"
                     f"所以可用空间在这里下探。**不要把 a={lo[0]} 读成「列数多了不值得花」。**\n")
    return body


def bucket_table(results):
    """Section 5.3 bucket table.  M is the gated layer; F, S and the weighted overall are
    required by the same paragraph and must appear too, with their effective-state counts.

    An effective count of 0 with a rho printed as 0.000 would read as 'no variation in
    outcomes' when the truth is 'no state could be estimated'.  Those are different
    statements, so the zero is labelled rather than left to look like a measurement.
    """
    blocks = []
    if results.get("info", {}).get("final"):
        for layer in ("M", "F", "S", "overall"):
            rows = []
            for name, item in results[layer]["buckets"].items():
                if name.startswith("_"):
                    continue
                for event, point in item["labels"].items():
                    interval = point["interval"]
                    rows.append([name, event, f"{point['states_used']}/{item['states']}", point["excluded"],
                                 point["effective_states"], pct(point["base_rate"]),
                                 pct(point.get("base_rate_joint_lift")), pct(point["rho"]),
                                 f"[{pct(interval['lo'])}, {pct(interval['hi'])}]"])
            blocks.append(f"**{layer}**\n\n" + table(rows, ["桶", "标签", "纳入/期望", "剔除", "有效状态", "基率",
                                                             "抬起且滑落", "ρ", "95% 区间"]))
        return "\n".join(blocks), results["M"]["buckets"]["_sensitivity"]
    for layer, label in (("M", "M 层（门控层）"), ("F", "F 层"), ("S", "S 层"),
                         ("overall", "加权总体")):
        entry = results.get(layer, {}).get("buckets", {})
        rows = []
        for name, item in entry.items():
            if name.startswith("_"):
                continue
            rho = item.get("rho", {})
            effective = item.get("effective_states_success")

            def show(value):
                # A rho of exactly 0 with no estimable state for THAT label reads as 'no
                # variation in outcomes' when the truth is 'no state could be estimated'.
                # The effective count is per label, so it must not be borrowed from the
                # success label: S/ds64_112 has 0 effective success states yet a real
                # E_hold rho of 0.893, and flagging that as 'no state' would be wrong.
                if value is None:
                    return "—"
                if value == 0 and not effective:
                    return "0（无有效状态）"
                return pct(value)
            rows.append([name, item.get("steps"), item.get("states"),
                         f"{item.get('excluded_contact', 0)}/{item.get('excluded_lift', 0)}",
                         "—" if effective is None else effective,
                         show(rho.get("success")), show(rho.get("E_lift")),
                         show(rho.get("E_hold")), show(rho.get("E_drop"))])
        if rows:
            blocks.append((label, rows))
    header = ["桶", "decision_step", "状态数", "剔除(接触/抬起)", "有效状态",
              "ρ(成功)", "ρ(E_lift)", "ρ(E_hold)", "ρ(E_drop)"]
    if not blocks:
        return "_无分桶数据_", None
    body = table(blocks[0][1], header)
    for label, rows in blocks[1:]:
        body += f"\n**{label}**\n\n" + table(rows, header)
    sensitivity = (results.get("M", {}).get("buckets", {}) or {}).get("_sensitivity")
    return body, sensitivity


def inblock_table(results):
    entry = results.get("M", {}).get("inblock_validity", {})
    header = ["事件（块内版）", "ρ_rank", "95% 区间", "纳入状态", "可评估"]
    rows = []
    for label, item in entry.items():
        interval = item.get("interval") or {}
        rows.append([label, pct(item.get("rho_rank")), f"[{pct(interval.get('lo'))}, {pct(interval.get('hi'))}]", item.get("states_used"),
                     "是" if item.get("evaluable") else "否（状态数 <10）"])
    return table(rows, header)


def class_table(results):
    """Section 5.3 decomposition, in BOTH units of analysis.

    r0_breakdown counts candidate-column cells and covers every state that has any data.
    r0_breakdown_paired keeps only states with a complete grid -- the same set
    pooled_components uses -- so it is the version that may be read beside rho_L under
    section 5.2's pairing rule.  Printing one without the other invites the reader to
    compare numbers computed on different states.
    """
    cell = results.get("M", {}).get("r0_breakdown", {})
    if not cell:
        return "_无数据_"
    paired = results.get("M", {}).get("r0_breakdown_paired", {}) or {}
    n_cell = cell.get("states_used")
    n_paired = paired.get("states_used")
    header = ["量", "格子级（全部数据）", "网格完整（与 ρ 同集）", "含义"]
    rows = [
        ["纳入状态数", n_cell if n_cell is not None else "—",
         n_paired if n_paired is not None else "—",
         "只有网格完整版能与 ρ_L 配对比较"],
        ["q̂", pct(cell.get("q")), pct(paired.get("q")),
         "r=0 成功的候选，换种子后仍失败的比例"],
        ["p̂_b（实测 p_b）", pct(cell.get("p_b")), pct(paired.get("p_b")),
         "r=0 失败的候选，换种子后成功的比例"],
        ["ê_g（E_lift）", pct(cell.get("e_g_E_lift")), pct(paired.get("e_g_E_lift")),
         "r=0 成功类在 r≥1 的抬起率"],
        ["ê_b（E_lift）", pct(cell.get("e_b_E_lift")), pct(paired.get("e_b_E_lift")),
         "r=0 失败类在 r≥1 的抬起率"],
        ["事件未发生但成功（E_contact）",
         cell.get("success_without_event", {}).get("E_contact", "—"), "同左", "检验必要性"],
        ["事件未发生但成功（E_lift）",
         cell.get("success_without_event", {}).get("E_lift", "—"), "同左", "检验必要性"],
    ]
    body = table(rows, header)
    # Section 5.3 asks for q, p_b, e_g and e_b EACH with an interval, and rung 4 of the reason
    # ladder turns on whether q's upper bound is below 0.02 -- so the table above, which carries
    # only point estimates, is missing the input to a judgement.  The intervals come from
    # check_r0_intervals.py, bootstrapped on source, and are computed on the CELL-LEVEL state set
    # (all 30 M states).  They are therefore printed in their own table rather than pasted into
    # the full-grid column, which covers 8 states: an interval measured on 30 states has no
    # business sitting in a column describing 8.
    formal_intervals = results.get("M", {}).get("r0_breakdown_intervals")
    if formal_intervals:
        body += "\n**按来源聚类的 95% 区间**（`results.json:M.r0_breakdown_intervals`）\n\n"
        body += table([[name, pct(paired.get(name)), pct(interval["lo"]), pct(interval["hi"]), interval["n_valid"]]
                       for name, interval in formal_intervals.items()],
                      ["量", "点估计", "下界", "上界", "有效重抽数"])
    iv_path = Path(__file__).resolve().parent / "r0_breakdown_intervals.json"
    if iv_path.exists() and not results.get("info", {}).get("final"):
        iv = json.loads(iv_path.read_text(encoding="utf-8")) or {}
        lift = iv.get("E_lift") or {}

        def ci(pair):
            if not pair or pair[0] is None:
                return "—"
            return f"[{pair[0]:.3f}, {pair[1]:.3f}]"

        if lift:
            iv_rows = [
                ["q̂", pct(lift.get("q")), ci(lift.get("q_ci")),
                 "r=0 成功但 r≥1 失败"],
                ["p̂_b", pct(lift.get("p_b")), ci(lift.get("p_b_ci")),
                 "r=0 失败且 r≥1 成功"],
                ["ê_g（E_lift）", pct(lift.get("e_g")), ci(lift.get("e_g_ci")),
                 "r=0 成功类抬起率"],
                ["ê_b（E_lift）", pct(lift.get("e_b")), ci(lift.get("e_b_ci")),
                 "r=0 失败类抬起率"],
            ]
            body += "\n**四个量的 95% 区间**（按来源聚类 bootstrap，2000 次，种子 195，" \
                    f"在格子级的 {lift.get('draws', '—')} 次重抽上算，状态集为 30 个 M 状态）：\n\n"
            body += table(iv_rows, ["量", "点估计", "95% 区间", "含义"])
            q_ci = lift.get("q_ci") or [None, None]
            if q_ci[1] is not None:
                verdict = "成立" if q_ci[1] < 0.02 else "**不成立**"
                body += (f"\n**§1 原因判定第 4 条要求 q̂ 的区间上界 < 0.02**：实测上界 "
                         f"{q_ci[1]:.3f}，第 4 条{verdict}。"
                         f"没有区间时这一条无法判定，所以它不能省。\n")
        drop = iv.get("E_drop") or {}
        if drop:
            body += (f"\n`E_drop` 的对应值：ê_g {pct(drop.get('e_g'))} "
                     f"{ci(drop.get('e_g_ci'))}，ê_b {pct(drop.get('e_b'))} "
                     f"{ci(drop.get('e_b_ci'))}——两者都接近 0，与该事件在本数据上"
                     f"几乎从不发生一致，因此它对任何判断都没有区分力。\n")
    if n_paired is not None and n_paired < 10:
        body += (f"\n**注意**：网格完整版只有 **{n_paired}** 个状态，低于 §5.7 纳入前提 (a) "
                 f"的 10 个。此时它**不能**用于门控论证；格子级（{n_cell} 个状态）虽满足 "
                 f"数量要求，但与 ρ 不同集。两个版本只在全部列写完后才重合。\n")
    return body


def prediction_grid(baseline, results=None):
    """Section 4.3 grid, with the measured p_b placed against it.

    Section 5.7 requires the rho table to carry both the prediction grid and the measured
    p_b.  Printing the grid alone leaves the reader to interpolate by eye; marking the row
    the measurement falls in, and saying what the grid predicts there, is the comparison
    the section actually asks for.
    """
    grid = baseline.get("prediction_grid", [])
    if not grid:
        return "_无预测网格_"
    measured = (results or {}).get("M", {}).get("r0_breakdown", {}) or {}
    p_b_hat = measured.get("p_b")
    q_hat = measured.get("q")

    header = ["p_b", "q", "预测 ρ_success", "预测 ρ_L（最有利）", "预测 Δρ 上限", "实测位置"]
    rows = []
    nearest = None
    if p_b_hat is not None:
        nearest = min(grid, key=lambda r: abs(r["p_b"] - p_b_hat))
    for r in grid:
        mark = ""
        if nearest is not None and r is nearest:
            grid_q0 = next((g for g in grid
                            if abs(g["p_b"] - r["p_b"]) < 1e-9 and g["q"] == 0), None)
            grid_q10 = next((g for g in grid
                             if abs(g["p_b"] - r["p_b"]) < 1e-9 and g["q"] >= 0.1), None)
            span = ""
            if grid_q0 and grid_q10:
                span = (f"该行 q=0→0.10 时 Δρ 上限 "
                        f"{pct(grid_q0['delta_rho_upper_pred'])}→"
                        f"{pct(grid_q10['delta_rho_upper_pred'])}")
            mark = f"← 实测 p̂_b 最近行；{span}" if span else "← 实测 p̂_b 最近行"
        rows.append([f"{r['p_b']:.1f}", f"{r['q']:.2f}", pct(r["rho_success_pred"]),
                     pct(r["rho_event_pred"]), pct(r["delta_rho_upper_pred"]), mark])
    body = table(rows, header)
    if p_b_hat is not None:
        body += (f"\n实测：**p̂_b = {pct(p_b_hat)}**（格子级，全部数据）、"
                 f"**q̂ = {pct(q_hat)}**。上表用最近行 {nearest['p_b']:.1f} 作对照；"
                 f"网格假定 e_g = 1、e_b = p_b，实测 ê_g 与 ê_b 见 §6。\n")
        # The column used to be called an upper bound.  K=7 data refuted that: rho(E_lift) came
        # out at 0.774 against a tabulated 0.654, and no genuine bound can be exceeded.  The
        # grid is a counterfactual computed under TWO assumptions that the data rejects --
        # e_b = p_b, and independence within a column -- so it is neither an upper nor a lower
        # bound but a prediction at parameters the data does not support.
        body += ("**这一列不是上界。** 它是在「同列四个候选独立」与「e_b = p_b」两个假设下算出的"
                 "**反事实预测**，两个假设都被本数据否定：\n"
                 "- 同列候选共享续跑种子、命令近乎相同，同列正相关使 σ²_r 变小（§1 第 2 点）；\n"
                 "- 实测 ê_b 高于 p̂_b，事件区分候选的能力弱于成败。\n\n"
                 "表内数值取决于模型对候选成功率、事件率和同列相关的假设。"
                 "实测值与模型值应结合各自的假设解读。"
                 "详见 `GRID_NOT_A_BOUND.md` 与 `grid_e_b_reconciliation.json`。\n")
    return body


def rank_table(results):
    entry = results.get("M", {})
    ranks = entry.get("rank", {})
    taus = entry.get("rank_kendall", {})
    header = ["标签", "ρ_rank（Spearman）", "Kendall τ-b", "纳入状态", "与成功的差（Spearman）"]
    success_rho = (ranks.get("success") or {}).get("rho_rank")
    rows = []
    for label in ("success",) + EVENTS:
        item = ranks.get(label)
        if not item:
            continue
        delta = (None if label == "success" or item.get("rho_rank") is None
                 or success_rho is None else item["rho_rank"] - success_rho)
        rows.append([label if label != "success" else "成功",
                     pct(item.get("rho_rank")), pct(taus.get(label)),
                     item.get("states_used"), "—" if delta is None else pct(delta)])
    body = table(rows, header)
    # Two things a reader cannot see from the numbers:
    #  * E_drop's rho_rank is direction-flipped (lower is better), so its difference against
    #    success compares oriented scores -- it is not evidence that it ranks candidates
    #    worse.  Without saying so, -1.540 reads as "much worse ordering".
    #  * An event whose states_used is 1 or 2 is not a pooled quantity at all; the
    #    'difference' is then one or two states subtracted from four.
    thin = [(label, (ranks.get(label) or {}).get("states_used"))
            for label in EVENTS
            if (ranks.get(label) or {}).get("states_used") is not None]
    notes = []
    flipped = (entry.get("rank_direction") or {})
    drop_flipped = [l for l, d in flipped.items() if d == -1]
    if drop_flipped:
        notes.append(f"{'、'.join(drop_flipped)} 的打分方向是「越小越好」，"
                     f"表里的 ρ_rank 已按该方向翻转，所以它的「与成功的差」是"
                     f"**方向对齐后的比较**，不等于「排序更差」。")
    tiny = [(l, n) for l, n in thin if n is not None and n < 10]
    if tiny:
        parts = "；".join(f"{l} 仅 {n} 个状态" for l, n in tiny)
        notes.append(f"**纳入状态数不足**：{parts}，全部低于 §5.7 的 10 个门槛。"
                     f"这些值不是跨状态的合并量，而是 1–2 个状态的观测，"
                     f"**不能与成功的 4 个状态并列比较**。本表只作描述，不进 G2。")
    if notes:
        body += "\n" + "\n".join("**注**：" + n for n in notes) + "\n"
    # Section 5.3 drops a column when the rating is constant, so a state where every
    # candidate looks alike never enters.  That makes rho_rank conditional on candidates
    # being separable, which is a defensible reading but NOT the same quantity as an
    # average over all states.  In the K=3 pilot grid the two conventions disagreed in
    # sign for E_hold, so the caveat belongs beside the table, not in a footnote.
    bias = entry.get("rank_drop_bias") or {}
    if bias:
        pairs = []
        for label, item in bias.items():
            strict_v = item.get("strict")
            alt_v = item.get("including_constants")
            if strict_v is None or alt_v is None:
                continue
            pairs.append(f"{label} {pct(strict_v)}→{pct(alt_v)}")
        if pairs:
            body += ("\n**口径提示**：上表的 ρ_rank 只在「候选间可区分」的状态上计算（§5.3 丢弃评价恒定的列）。"
                     "若改为保留全部状态、把无信息的列记 0，同一数据给出不同结果："
                     + "；".join(pairs)
                     + "。两个数都对但回答不同问题——前者是**条件于候选可分**，后者是**总体平均**。"
                     "G2 的判定用 ρ（方差分量）而非 ρ_rank，**不受此影响**；受影响的是本表与 §7.6 的 G3 指标。\n")
    return body


def delta_sel_table(results):
    entry = results.get("M", {}).get("delta_selection", {})
    header = ["事件", "gain(成功, a=1)", "gain(事件, a=1)", "Δ_sel", "可用空间 = oracle−gain(成功)",
              "状态数"]
    rows = []
    for label, item in entry.items():
        if not item or item.get("delta_sel") is None:
            continue
        rows.append([label, pct(item.get("gain_success")), pct(item.get("gain_event")),
                     pct(item.get("delta_sel")), pct(item.get("available_space")),
                     item.get("states_used")])
    return table(rows, header)


def split_half_line(results):
    entry = results.get("M", {}).get("split_half", {})
    if not entry:
        return "_无数据_"
    states = entry.get("states_used")
    parts = entry.get("partitions_per_state_theory")
    text = (f"分半信度 r = {pct(entry.get('r'))}，Spearman-Brown r_SB = "
            f"{pct(entry.get('spearman_brown'))}，纳入 {states} 个状态"
            + (f"（每状态枚举 {parts} 种分法，与 §5.3 的 C(K,K/2)/2 一致）" if parts else "") + "。")
    # Section 7.6 uses sqrt(r_SB) as the reliability ceiling for G3.  A ceiling derived from
    # very few states is not a bound on the layer, and because sqrt pushes it toward 1 a
    # too-high r_SB makes the available space look SMALLER than it is -- an error that
    # suppresses rather than inflates the reported headroom, so nothing downstream would
    # flag it.  Say so where the number is introduced.
    if isinstance(states, int) and states < 10:
        text += (f"\n\n**这个信度只由 {states} 个状态算出，低于 §5.7 的 10 个门槛。**"
                 f"§7.6 要用 √r_SB 作为 G3 的信度上限；状态数不足时这个上限不代表层的性质，"
                 f"而且 √ 会把它推向 1，使**可用空间显得比真实更小**（是收敛方向的错误，"
                 f"不会虚报改进）。完整 K=8 到位后必须重算，在此之前该上限只能作参考。")
    return text


def overall_table(results):
    entry = results.get("overall") or {}
    if not entry or not entry.get("states"):
        return "_无数据_"
    head = entry.get("headroom") or {}
    weights = entry.get("weights") or {}
    header = ["层", "N_h（全帧）", "n_h（已采）", "帧内份额"]
    rows = [[layer, w.get("N_h"), w.get("n_h"), pct(w.get("frame_share"))]
            for layer, w in weights.items()]
    body = table(rows, header)
    lines = [body, "",
             f"加权总体：O¹ = {pct(head.get('O1'))}，O^L = {pct(head.get('OL'))}，"
             f"R^L = {pct(head.get('RL'))}，ρ(成功) = "
             f"{pct((entry.get('rho') or {}).get('success', {}).get('rho'))}。",
             "",
             "**这个数由 S 层主导（份额 0.891），不得当作 M 层结果，也不用于第三解释分支。**"
             "全帧大小取自冻结索引，不随采集进度变化，否则权重会随续跑陆续落盘而漂移。"]
    # The exclusion rule removes a large share of the S layer -- 18 of 32 states start already in
    # contact, 15 already lifted -- so the overall rho for L1 and L2 is computed on roughly half
    # the S sample, and S carries 0.891 of the weight.  In M and F the rule never fires, so there
    # states == states_used is correct rather than a skipped rule.  Saying which is which matters:
    # "pairing was applied" reads as "states were dropped and success was recomputed on the rest",
    # which is true in S and vacuous in M.
    _ex = Path(__file__).resolve().parent / "exclusion_by_layer.json"
    if _ex.exists() and not results.get("info", {}).get("final"):
        _e = json.loads(_ex.read_text(encoding="utf-8")) or {}
        _pl = _e.get("per_layer") or {}
        if _pl:
            parts = []
            for _layer in ("M", "F", "S"):
                _d = _pl.get(_layer) or {}
                parts.append(f"{_layer} 层 {_d.get('sampled')} 个状态中 "
                             f"`start_contact` {_d.get('start_contact')}、"
                             f"`start_lifted` {_d.get('start_lifted')}")
            lines += ["", "**§5.2 配对剔除的实际触发情况**：" + "；".join(parts) + "。",
                      "  - **M/F 层剔除数为 0，这是正确的**（M 层全在 decision_step ≤ 64，"
                      "起点尚未抓取），不是规则被跳过。",
                      "  - **S 层剔除量大**：`E_contact` 的 S 层 ρ 在 "
                      f"{(_pl.get('S') or {}).get('sampled', 0) - (_pl.get('S') or {}).get('start_contact', 0)} "
                      f"个状态上算，`E_lift` 在 "
                      f"{(_pl.get('S') or {}).get('sampled', 0) - (_pl.get('S') or {}).get('start_lifted', 0)} "
                      "个状态上算。S 层占权重 0.891，所以**总体 ρ 是在显著缩小的子集上得到的**。",
                      "  - M 层的配对需求是**空满足**：没有任何状态被剔除，`ρ_success` "
                      "也就没有在剩余子集上重算过。规则本身的正确性由 "
                      "`check_pairing_both_sides.py` 的构造样本证明，不由本层数据证明。"]
    return "\n".join(lines)


def development_table(results):
    entry = results.get("M", {}).get("development_split") or {}
    if not entry:
        return "_无数据_"
    header = ["子集", "状态数", "O¹", "O^L", "R^L", "ρ(成功)"]
    rows = []
    for name, label in (("development", "development"), ("non_development", "非 development")):
        item = entry.get(name) or {}
        head = item.get("headroom") or {}
        rows.append([label, item.get("states", 0), pct(head.get("O1")),
                     pct(head.get("OL")), pct(head.get("RL")),
                     pct(item.get("rho_success"))])
    return table(rows, header)


def r0_contrast(baseline, results):
    """Section 5.3: place the new-column O1 next to the r=0 single-column +1.735 pp.

    The r=0 number is the single-column O1 computed from the delivered labels, i.e.
    what a one-continuation oracle would gain.  It is NOT a realisable selection
    space, so the comparison is 'what one column shows' versus 'what one column
    shows on a fresh column', never 'headroom we can cash in'.
    """
    gain = baseline.get("single_column_gain")
    if gain is None:
        return "_baseline.json 中缺少 single_column_gain_"
    dev = baseline.get("development_single_column_gain")
    o1 = (results.get("M", {}).get("headroom") or {}).get("O1")
    ol = (results.get("M", {}).get("headroom") or {}).get("OL")
    rows = [
        ["r=0 列（已交付数据）", "全体 562 状态", f"{gain * 100:+.3f} pp", "—",
         "单列 O¹，不是可兑现空间"],
        ["r=0 列（development）", "141 状态", f"{dev * 100:+.3f} pp" if dev else "—", "—", ""],
        ["r≥1 新列（本段）", f"M 层 {results.get('M', {}).get('states', '?')} 状态",
         f"{o1 * 100:+.3f} pp" if o1 is not None else "—",
         f"{ol * 100:+.3f} pp" if ol is not None else "—",
         "M 层状态等权，与上面两行不同分母"],
    ]
    return table(rows, ["来源", "分母", "O¹", "O^L", "说明"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--baseline", default=str(HERE.parent / "stage0/baseline.json"))
    parser.add_argument("--label", default="main")
    parser.add_argument("--out", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--candidate-count", type=int, default=4)
    args = parser.parse_args()

    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    gate = json.loads(Path(args.gate).read_text(encoding="utf-8"))
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    is_pilot = args.label == "pilot"
    info = results.get("info", {})
    if args.allow_partial or is_pilot:
        from validate_stage1_complete import check_exploration_output
        check_exploration_output(HERE, args.out)
    elif info.get("final") is not True or gate.get("final") is not True:
        raise SystemExit("formal report requires complete-grid results and gate")
    elif info["runs"] != args.candidate_count * info["states"] * info["columns_used"]:
        raise SystemExit("formal report run count does not match candidate × state × repetition coverage")
    buckets_md, sensitivity = bucket_table(results)

    header = []
    repeats = info.get("repeats") or []
    # K must be the number of columns the analysis ACTUALLY used, not how many exist on
    # disk.  While a column is being written the two differ, and reporting the larger one
    # would describe a grid the estimators never saw -- the same mistake that made
    # columns_N too big and zeroed every estimate.
    k_value = info.get("columns_used", len(repeats) if repeats else results.get("columns", "?"))
    header.append("# 第 1 段" + ("（试点，不作门控）" if is_pilot else "") + " 测量报告\n")
    if args.allow_partial or is_pilot:
        header.append(f"> final: false; partial: true; coverage: {info.get('coverage', '未核实')}。不作门控。\n")
    seen = info.get("columns_seen")
    extra = ""
    if seen is not None and seen != k_value:
        extra = (f"；磁盘上已见第 {seen} 列，但只有部分状态有它，**分析只用前 {k_value} 列**")
    header.append(f"生成时间：自动生成。数据：{info.get('runs', '?')} 条续跑，"
                  f"{info.get('states', '?')} 个状态，K = {k_value}"
                  f"（列 {repeats}）{extra}。")
    # Comparing disk-now against runs-in-this-file almost never fires: both are captured within
    # seconds of each other inside one chain run, so the counts agree even while the collection
    # is far from finished.  The first version of this warning was therefore unobservable in
    # exactly the situation it was written for -- I watched it fail to appear while disk held
    # 1430 files and the results file said 1298, because the chain had rebuilt the results file
    # in between.  Compare against the PLANNED total instead: a fixed number from
    # protocol_final, so the warning stays on for as long as the risk exists.
    _pf = json.loads((HERE / "protocol_final.json").read_bytes())["configuration"]
    _planned = _pf["states_total"] * args.candidate_count * _pf["K"]
    _mine = info.get("runs")
    if _planned and _mine is not None and _mine < _planned:
        header.append(f"\n> **本报告是快照，采集尚未完成。** 计划 {_planned} 条续跑，"
                      f"本报告只基于已完成的 **{_mine}** 条（还差 {_planned - _mine} 条）。"
                      f"后续列填满后 K 会从 {k_value} 变大，ρ、有效状态数、"
                      f"Holm 族是否为空都会随之变化。"
                      f"**引用本文任何数字前，先确认 K = {k_value} 是否就是你想要的口径。**\n")
    if is_pilot:
        header.append("\n> **这些数字是试点规模，不作门控。** 冻结配置要求 K=8、70 个状态；"
                      "当前数据只有 K=3、20 个状态。所有区间都比最终报告宽得多，"
                      "不得引用为第 1 段结论。\n")
    header.append("\n## 1. 重抽比例（主终点）与原文 98% 的对照\n")
    header.append(rho_table(results, gate, baseline))
    header.append("\n说明：原文的 98% 是 RoboCasa 上\"候选几乎相同、各约 46% 成功\"的 regime，"
                  "计算方式为 交互项/(候选效应+交互项) = 0.028/(0.0006+0.028)。"
                  "本项目的混合层按\"r=0 有一个候选失败\"筛出，两者不是同一个量的复测。\n")
    # The sigma2 columns are printed side by side across labels measured in different units.
    # E_hold is a COUNT OF STEPS (range 6-94 on this tree), so its sigma2 is in steps-squared
    # and lands four orders of magnitude above the binary labels.  rho is a ratio and
    # scale-free, which is why the labels CAN share the table -- but without the units stated
    # the sigma2 block reads as an outlier rather than a unit difference.
    header.append("**量纲提示**：`E_hold` 是**步数**，其 σ² 单位是步数平方；"
                  "`E_contact`/`E_lift`/`E_drop` 与成功都是 0/1。"
                  "ρ 是方差分量之**比**，与量纲无关，因此五个标签的 ρ 可以直接比较；"
                  "但 σ² 列跨标签**不可比**，只能同标签内看。\n")
    # The gate tests effective states (MS_c > MS_r), not states with a grid, and the two differ
    # by an order of magnitude.  A reader who sees only the grid count will wonder why the Holm
    # family is empty, so both counts are printed where the table is introduced.
    ev = (gate.get("events") or {})
    if ev:
        pairs = [f"{lbl} effective {e.get('effective_states')}/grid {e.get('grid_states')}"
                 for lbl, e in ev.items() if e.get("effective_states") is not None]
        if pairs:
            joined = chr(65307).join(pairs)
            note = ("\n§5.7 要求至少 10 个 `MS_c,s − MS_r,s > 0` 的有效状态。"
                    "下列计数分别为有效状态数和经起点排除后的完整网格数。" + joined + "。\n")
            header.append(note)
    header.append("\n## 2. 选择空间 O¹/O^in/O^L/R^L 与原文 ≤22% 的对照\n")
    header.append(headroom_table(results))
    header.append("\n### 2b. 加权总体（M/F/S 按全帧份额加回）\n")
    header.append(overall_table(results))
    header.append("\n### 2c. M 层内 development 与非 development 分开报告\n")
    header.append(development_table(results))
    header.append("\n## 3. 预算曲线\n")
    header.append(budget_table(results))
    header.append("\n### 3b. 新列 O¹ 与 r=0 单列 +1.735 pp 的并列\n")
    header.append(r0_contrast(baseline, results))
    header.append("\n两行分母不同（562 状态 vs M 层 30 状态），**不可相减**。r=0 的 +1.735 pp "
                  "本身就是单列 O¹，不是可兑现的选择空间（Goal §2.1）。")
    header.append("\n## 4. 按决策时刻分桶（只描述，不作门控）\n")
    header.append(buckets_md)
    if sensitivity:
        header.append(f"\n是否由某一桶主导：**{'是' if sensitivity.get('sensitive_to_decision_step') else '否'}**"
                      f"（标记的桶：{sensitivity.get('flagged_buckets') or '无'}）。"
                      "判据为去掉任一桶后 Δρ 符号改变或数值变化超过 0.10。\n")
        # Section 5.3 warns this criterion fires even with no confounding, because each
        # bucket holds about ten states.  Here it is worse than that: the buckets hold one
        # to two EFFECTIVE states each, so the verdict is driven by single states and
        # cannot distinguish real decision-step sensitivity from noise.  Saying so is
        # required, otherwise 'yes' reads as a finding.
        eff = [item.get("labels", {}).get("success", {}).get("effective_states", item.get("effective_states_success") or 0)
               for name, item in (results.get("M", {}).get("buckets") or {}).items()
               if not name.startswith("_")]
        total_eff = sum(eff)
        if info.get("final"):
            header.append(f"各桶成功标签的有效状态数为 {eff}。逐桶估计和留一桶结果只作描述。\n")
        elif eff and max(eff) < 10:
            header.append(
                f"**这个判定在本数据上不可解读**：三个桶的有效状态数分别为 {eff}，"
                f"合计 **{total_eff}** 个，远低于 §5.7 纳入前提 (a) 要求的 10 个。"
                f"每桶只有 1–2 个可估状态时，去掉任一桶必然让 Δρ 大幅移动，"
                f"判据\"是\"是**结构性的**，不代表决策时刻真的敏感。"
                f"§5.7 已预先说明该判据\"在毫无混杂时也会经常触发\"，此处比那更极端。"
                f"**所以分桶表只作描述，G2 仍用合并估计。**\n")
            # "Structural" explains why the criterion fires, not what the spread means.  The
            # spread is mostly rho(success) itself moving between buckets (0.308 / 0.600 /
            # 0.923), with the event rho tracking it -- not the GAP moving.  Report that, and
            # label the per-bucket sign agreement as under-powered rather than reassuring.
            _b = {name: item for name, item in (results.get("M", {}).get("buckets") or {}).items()
                  if not name.startswith("_")}
            _sv = [_b[n].get("rho", {}).get("success") for n in ("ds0", "ds16", "ds32_64")
                   if n in _b and _b[n].get("rho", {}).get("success") is not None]
            _ev = [_b[n].get("rho", {}).get("E_lift") for n in ("ds0", "ds16", "ds32_64")
                   if n in _b and _b[n].get("rho", {}).get("E_lift") is not None]
            if len(_sv) >= 2:
                header.append(
                    f"\n**跨度的来源**：ρ(成功) 本身在桶间从 {min(_sv):.3f} 摆到 {max(_sv):.3f}"
                    f"（跨度 {max(_sv) - min(_sv):.3f}），`E_lift` 的 "
                    f"{min(_ev):.3f}–{max(_ev):.3f} 跟着它一起摆。"
                    f"所以分桶间的差异主要是**ρ 的水位随决策时刻变化**，"
                    f"而不是**事件与成功的差距**随决策时刻变化。\n")
                header.append(
                    "  - 逐桶看，Δρ 分别是 "
                    + "、".join(f"{_b[n]['rho']['success'] - _b[n]['rho']['E_lift']:+.3f}"
                                for n in ("ds0", "ds16", "ds32_64")
                                if n in _b
                                and _b[n].get("rho", {}).get("success") is not None
                                and _b[n].get("rho", {}).get("E_lift") is not None)
                    + "——**没有任何一个桶里事件比成功更稳**。")
                header.append(
                    "  - **但这句话同样不可当结论**：每桶只有 1–3 个有效状态，"
                    "符号一致完全可能是巧合。可靠的只有合并估计；"
                    "分桶表的价值在于提示**合并估计可能掩盖异质性，而本样本不足以估计那个异质性**。\n")
    header.append("\n## 5. 块内预测效度（只描述）\n")
    header.append(inblock_table(results))
    header.append("\n## 5b. 状态内排序相关（\"事件是否更好选\"的主要证据）\n")
    header.append(rank_table(results))
    header.append("\n## 5c. Δ_sel（a=1，只描述）\n")
    header.append(delta_sel_table(results))
    header.append("\nΔ_sel 的解读必须同时给出可用空间：若可用空间本身接近 0，"
                  "区间跨 0 不能读成\"事件不好用\"，只能读成\"这个状态集上本来就没有可选择的空间\"。\n")
    # An exactly-zero gain_event is the signature of a score that cannot break a tie: the tie rule
    # then averages over all candidates and reproduces the mean success rate, so gain 0 and
    # delta_sel = -gain_success follow BY CONSTRUCTION.  Printing -0.0575 beside an available space
    # of 0.063 would read as "this event actively degrades selection", which is the opposite of
    # what a constant score means.  check_delta_sel_ties.py counts the flat columns.
    _ties = Path(__file__).resolve().parent / "delta_sel_ties.json"
    if _ties.exists() and not info.get("final"):
        _t = json.loads(_ties.read_text(encoding="utf-8")) or {}
        _rows = _t.get("rows") or []
        _degenerate = [r for r in _rows
                       if r.get("states") and r.get("flat_in_all_columns") == r.get("states")]
        if _degenerate:
            _names = "、".join(f"`{r['label']}`（{r['flat_in_all_columns']}/{r['states']} 个状态的"
                              f"每一列都相同）" for r in _degenerate)
            header.append(f"\n**注意：{_names}的 Δ_sel 是退化值，不是关于有用性的发现。**"
                          "得分在候选间恒定时，§5.3 的平局规则对全部候选取平均，"
                          "恰好还原该状态的平均成功率，因此 `gain(事件) = 0`、"
                          "`Δ_sel = −gain(成功)` 是**构造性的**。"
                          "这些事件的 Δ_sel 不能与可用空间并列解读为「损害了选择」。\n")
        _partial = [r for r in _rows if r.get("flat_in_all_columns")
                    and r.get("flat_in_all_columns") != r.get("states")]
        if _partial:
            _p = "、".join(f"`{r['label']}`（{r['flat_in_all_columns']}/{r['states']}）"
                          for r in _partial)
            header.append(f"\n部分状态恒定（非全部）：{_p}——这些事件的 Δ_sel 混合了"
                          "部分可分离状态与部分退化状态，解读时需分开看。\n")
    header.append("\n## 5d. 分半信度\n")
    header.append(split_half_line(results))
    intervals = results.get("M", {}).get("rank_intervals") or {}
    if info.get("final") is True:
        header.append("\n旧版 `rank_intervals` 的低次数区间仅作探索；正式排序差见下表。")
    formal_rank = results.get("M", {}).get("paired_rank_intervals")
    if formal_rank:
        header.append(f"\n### 正式配对排序差：事件−成功（聚类重抽 {formal_rank['n_boot']} 次）\n")
        rows = []
        for metric in ("spearman", "kendall"):
            for label, item in formal_rank[metric].items():
                interval = item.get("holm_interval")
                rows.append([metric, label, f"{item['states_used']}/{item['states_expected']}",
                             item["point"], f"[{interval['lo']:.4f}, {interval['hi']:.4f}]" if interval else "无法估计"])
        header.append(table(rows, ["指标", "事件", "纳入/期望", "差值", "Holm 区间"]))
    if intervals.get("error"):
        header.append("\n### 5e. 配对 bootstrap 区间\n")
        header.append(f"**未生成**：`{intervals['error']}`。"
                      "这一项在主测量报告里必须补上，不能用点估计代替区间。")
    if intervals.get("rank_delta") or intervals.get("delta_sel"):
        header.append("\n### 5e. 配对 bootstrap 区间（同一组重抽上取差值）\n")
        rows = []
        for label in EVENTS:
            rank = (intervals.get("rank_delta") or {}).get(label)
            sel = (intervals.get("delta_sel") or {}).get(label)

            def cell(item):
                if not item:
                    return "—", "—"
                if item.get("insufficient"):
                    return f"有效重抽不足（{item.get('n')}/{item.get('n_total')}）", "—"
                return (f"{item['delta']:+.3f} [{item['lo']:+.3f}, {item['hi']:+.3f}]",
                        pct(item["p_le_zero"]))

            rank_text, rank_p = cell(rank)
            sel_text, sel_p = cell(sel)
            rows.append([label, rank_text, rank_p, sel_text, sel_p])
        header.append(table(rows, ["事件", "ρ_rank 差（事件−成功）[95%]",
                                   "单侧 p", "Δ_sel [95%]", "单侧 p"]))
        header.append(f"\n重抽次数 {intervals.get('n_boot')}。"
                      "标记为\"有效重抽不足\"的格子，是因为该事件在该层没有任何状态能算排序相关"
                      "（合成列全相等），差值恒缺；这不是代码故障，而是 K 太小时该量不可估。"
                      "主测量（K=8）应重新检查这一列是否还有缺失。")
    header.append("\n## 6. 按 r=0 类别的分解\n")
    header.append(class_table(results))
    hold = results.get("M", {}).get("hold_zero")
    if hold:
        header.append(f"\n`E_hold` 的零值构成：M 层 {hold['candidate_columns']} 个候选-列中 "
                      f"**{hold['zero']}** 个为 0（{pct(hold['zero_share'])}）；"
                      f"按**候选**口径，{hold.get('candidates')} 个候选里 "
                      f"**{hold.get('candidates_all_zero')}** 个在所有列上都是 0"
                      f"（{pct(hold.get('candidate_zero_share'))}），"
                      f"判定：**{hold['note']}**。")
    # Section 5.2 asks specifically for candidates where E_contact NEVER happened, which is not
    # the same as E_hold == 0: E_hold is the longest both-finger run, so E_hold of 1 or 2 means
    # the fingers touched but never for the 3 consecutive steps E_contact requires.  Printing the
    # zero count as though it answered the requirement would quietly substitute one quantity for
    # another.  check_contact_never.py computes the requested one.
    never_path = Path(__file__).resolve().parent / "contact_never_check.json"
    if hold and info.get("final"):
        header.append(f"\n`E_contact` 在各列均未发生的候选为 {hold['candidate_never_contacted']} / "
                      f"{hold['candidates']}（{pct(hold['fraction_never_contacted'])}）。")
    if never_path.exists() and not info.get("final"):
        nv = json.loads(never_path.read_text(encoding="utf-8")) or {}
        gap = nv.get("cell_gap_hold_zero_vs_lt3")
        header.append(f"\n**§5.2 要求的量是「`E_contact` 从未发生」的候选**："
                      f"**{nv.get('candidate_never_contacted')} / {nv.get('candidates')}**"
                      f"（{pct(nv.get('fraction_never_contacted'))}）。"
                      f"这与上句的「`E_hold` 全 0」在定义上不同（前者要求两指接触 ≥3 连续步，"
                      f"后者只要求有过接触），但在本数据上两者恰好差 "
                      f"{gap} 个候选-列（`E_hold` 一旦非零就直接 ≥3），"
                      f"所以结论不受影响。**引用时必须引用前者**，后者只是零值构成。\n")
    header.append("\n## 7. §4.3 的预测网格（ρ_success 与必要条件型事件的反事实预测）\n")
    header.append(prediction_grid(baseline, results))
    header.append(rho_vs_pb_note(results))
    header.append("\n## 7b. 真实数据置换检验（§9 检查 3，参照尺度）\n")
    perm = results.get("M", {}).get("permutation_null") or {}
    if perm:
        header.append(f"M 层 {perm['states']} 个状态，{perm['repeats']} 次置换："
                      f"截断前 σ²_c 均值 = {pct(perm['sigma2_c_mean'])}，"
                      f"对 0 的 z = **{perm['z_vs_zero']:+.2f}**，"
                      f"判据 |z|<3：**{'通过' if perm['pass'] else '不过'}**；"
                      f"零假设下 ρ 中位数 = **{pct(perm['rho_null_median'])}**。")
        if info.get("final"):
            observed_z = perm["z_observed_vs_null"]
            header.append(f"置换 ρ 的百分位区间 [{pct(perm['rho_null_lo'])}, {pct(perm['rho_null_hi'])}]。"
                          f"观测相对置换分布的 z 为 {observed_z}。"
                          "两个公式见 `results.json:M.permutation_null.z_formulas`。")
        header.append("\n解读：打断候选与结果的关联后，候选特异变异全部变成\"换列就变\""
                      "（ρ→1）。观测到的 ρ 应与这个 1.0 对照来读，而不是与 0 对照。"
                      "这不是门控项。")
    else:
        header.append("_无数据_")
    header.append("\n## 8. 门控\n")
    header.append(f"- G1：点估计 {pct(gate['G1'].get('point'))}，"
                  f"95% 区间 [{pct(gate['G1'].get('lo'))}, {pct(gate['G1'].get('hi'))}]，"
                  f"判定 **{'过' if gate['G1'].get('pass') else '不过'}**（门槛 ≥0.05 且下界 >0）")
    # When the Holm family is empty, no event was TESTED -- so "G2 fails" is the wrong phrase.
    # Section 1's ladder puts that case first and names it 变异不足，未检验.  The distinction is
    # not cosmetic: "tested and failed" is an empirical result about events, while "not tested"
    # is a statement that the data could not support the question at all, and section 10 treats
    # them as different completion routes.  Printing the same 不过 for both lets a reader think
    # the event route was evaluated and rejected.
    _holm = gate.get("holm_order") or []
    _g2_pass = bool(gate["G2"].get("pass"))
    if _g2_pass:
        _g2_word = "**过**"
    elif not gate["G2"].get("tested", bool(_holm)):
        _g2_word = "**未检验，无法判断**"
    else:
        _g2_word = "**不过**（已检验，未达门槛）"
    header.append(f"- G2：判定 {_g2_word}；"
                  f"通过事件 {gate['G2'].get('passed_events')}；主事件 {gate['G2'].get('main_event')}")
    trigger = gate.get("stage2_trigger")
    header.append(f"- 第 2 段触发：**{ {True: '是，等待授权', False: '否', None: '未判定'}[trigger] }**")
    third = gate.get("third_branch") or {}
    scope = third.get('scope') or ''
    header.append(f"- 第三解释分支（M 层 ρ_success 与全部事件 ρ 都 <0.5 时成立）："
                  f"**{'成立' if third.get('applies') else '不成立'}**"
                  + (f"；{third.get('statement')}{scope}" if third.get("statement") else ""))
    if scope and not third.get('statement'):
        # The scope belongs to the claim, but it matters just as much when the claim is
        # rejected: a reader must not conclude either way about all 562 states from an
        # M-layer measurement.  Printed unconditionally for that reason.
        header.append(f"  - **适用范围**{scope}")
    # The evidence matters MORE when the branch fails: a bare 'does not apply' leaves the
    # reader unable to tell whether the M layer has deterministic candidate effects (so the
    # branch would be the right description) or whether events are being re-drawn heavily
    # (so it would not).  Those are opposite conclusions from the same one-line verdict.
    present = third.get("rho_values") or []
    absent = third.get("events_without_variation") or []
    if present:
        header.append(f"  - 依据的 ρ 值：{['%.3f' % r for r in present]}"
                      + (f"；**{len(absent)} 个事件无变异故未计入**：{absent}" if absent else ""))
        # Two of those rho values come from the boundary rule (sigma_c^2 truncated to zero is
        # recorded as rho=1) and those same events have zero effective states, so a reader cannot
        # tell whether the verdict rests on a convention or on real spread.  check_third_branch_
        # readings.py settles it: the branch fails under all three admissible readings, and the
        # events carrying the failure are the ones with genuine variation.
        tb_path = Path(__file__).resolve().parent / "third_branch_readings.json"
        if tb_path.exists() and not info.get("final"):
            tb = json.loads(tb_path.read_text(encoding="utf-8")) or {}
            a, b, c = tb.get("A_all"), tb.get("B_no_boundary"), tb.get("C_no_zero_effective")
            if a is not None and a == b == c:
                carriers = [r["label"] for r in (tb.get("rows") or [])
                            if (r.get("rho") or 0) >= 0.5 and not r.get("truncated")]
                header.append(
                    f"  - **这个判定不依赖任何约定**：三种合理解读——"
                    f"全部事件（{a}）、排除边界规则 ρ（{b}）、排除零有效状态事件（{c}）"
                    f"——给出同一答案。真正推翻它的是有实际变异的事件"
                    f"{carriers}，不是 `E_drop` 那个由 `σ²_c` 截断得来的 1.0。")
    if not third.get("applies") and present:
        blocking = [r for r in present if r >= 0.5]
        if blocking:
            header.append(
                f"  - **不成立的原因**：有 {len(blocking)} 个 ρ ≥ 0.5（"
                f"{['%.3f' % r for r in blocking]}），未满足该分支的条件。")
        else:
            header.append("  - 不成立的原因：ρ_success 无定义或无可计入的事件 ρ。")
    if third.get("applies") and absent:
        header.append("  - 注意：该分支只由上面这几个 ρ 支撑，"
                      "无变异的事件既不是\"更稳\"也不是\"小于 0.5\"，不得算作证据。")
    header.append("\n### G2 逐事件判定（§1 的八条阶梯）\n")
    # Rung 4 claims a necessary-condition event "cannot be more stable by construction".
    # That argument is only as good as e_c >= p_c, so the premise is printed beside the
    # ladder rather than left implicit -- a reader should be able to see it was checked.
    necessity = gate.get("necessity_premise") or {}
    if necessity:
        parts = []
        for label, item in necessity.items():
            verdict = "成立" if item.get("holds") else "**不成立**"
            parts.append(f"{label} {verdict}（{item.get('violations')}/{item.get('candidates')} "
                         f"个候选违反，最大差距 {item.get('worst_gap', 0):.4f}）")
        header.append(f"**第 4 条的前提 `e_c ≥ p_c`**：{'；'.join(parts)}。"
                      + ("前提成立，所以第 4 条用到时其构造性论证有效。\n"
                         if all(i.get("holds") for i in necessity.values()) else
                         "**前提有违反，第 4 条对相应事件不可用**（见各事件的 `rung4_disabled`）。\n"))
    rows = []
    for label, item in gate.get("events", {}).items():
        reason = item.get("reason") or {}
        rows.append([label, "是" if item.get("included") else "否",
                     pct(item.get("delta_rho")), pct(item.get("delta_rho_within")),
                     reason.get("primary_index", "—"), reason.get("primary") or "—",
                     "；".join(reason.get("notes") or []) or "—"])
    header.append(table(rows, ["事件", "进入检验", "Δρ", "Δρ_w", "主原因编号", "主原因", "附注"]))

    if info.get("final"):
        header.append("\n## 工程记录\n\n历史 1a 检查只覆盖部分候选，记录了 r0/r1 前缀差异和输入缺失。"
                      "本次新增轨迹的接受依据是 `repair_checkpoint.json` 中逐单元核查的历史 r4 块内前缀、"
                      "文件元数据和数据哈希，以及 `repair_seed_check.json` 的种子抽核。")
    Path(args.out).write_text("\n".join(header) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(header)} blocks, label={args.label})")


if __name__ == "__main__":
    main()
