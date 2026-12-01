"""Section 6 reports point estimates only; section 5.3 asks for intervals on each.

The report's r=0 breakdown table carries q, p_b, e_g and e_b as bare numbers.  Section 5.3 says
'each with an interval', and rung 4 of the reason ladder is decided by whether q's upper bound
falls below 0.02 -- so the table is currently missing the input to a judgement.

The intervals were computed separately (check_r0_intervals.py, clustered on source) and stored in
r0_breakdown_intervals.json, but the report never read them.  This patches make_report to attach
them, and to say which state set each interval was computed on, because the two columns of the
existing table (cell level, 30 states; full grid, 8 states) are not the same set and an interval
computed on one must not be pasted onto the other.
"""
import json
from pathlib import Path

HERE = Path("F:/实验/WAMFailureRoutes/outputs/headroom_event_chain_20261123/stage1")
REPORT = HERE / "make_report.py"


def main():
    text = REPORT.read_text(encoding="utf-8")

    anchor = 'def breakdown_section('
    if anchor not in text:
        print("FAIL: breakdown_section not found; the report layout changed")
        return 1

    # find the table construction inside the breakdown section
    start = text.index(anchor)
    end = text.index("\ndef ", start + 1) if "\ndef " in text[start + 1:] else len(text)
    body = text[start:end]

    if "r0_breakdown_intervals" in body:
        print("already patched; nothing to do")
        return 0

    addition = '''
    # Section 5.3: q, p_b, e_g and e_b each need an interval.  The intervals live in
    # r0_breakdown_intervals.json, computed by check_r0_intervals.py with a bootstrap clustered
    # on source.  They are computed on the CELL-LEVEL state set (all 30 M states), so they must
    # only be attached to that column -- pasting them onto the full-grid column, which has 8
    # states, would put an interval on a quantity measured on a different sample.
    _iv = Path(__file__).resolve().parent / "r0_breakdown_intervals.json"
    _intervals = json.loads(_iv.read_text(encoding="utf-8")) if _iv.exists() else {}
    if _intervals:
        _lift = _intervals.get("E_lift") or {}
        def _ci(pair):
            if not pair or pair[0] is None:
                return "—"
            return f"[{pair[0]:.3f}, {pair[1]:.3f}]"
        rows.append(["q̂ 的 95% 区间（按来源聚类）", _ci(_lift.get("q_ci")), "—",
                     "30 个状态上算的，不能贴到 8 状态列"])
        rows.append(["p̂_b 的 95% 区间", _ci(_lift.get("p_b_ci")), "—", "同上"])
        rows.append(["ê_g 的 95% 区间（E_lift）", _ci(_lift.get("e_g_ci")), "—", "同上"])
        rows.append(["ê_b 的 95% 区间（E_lift）", _ci(_lift.get("e_b_ci")), "—", "同上"])
        _qc = _lift.get("q_ci") or [None, None]
        if _qc[1] is not None:
            verdict = "成立" if _qc[1] < 0.02 else "不成立"
            note = (f"**§1 原因判定第 4 条要求 q̂ 的区间上界 < 0.02**：实测上界 "
                    f"{_qc[1]:.3f}，第 4 条**{verdict}**。")
            rows.append(["第 4 条判定", note, "", ""])
'''
    # insert just before the return/table call of the breakdown section
    insert_at = None
    for marker in ("    return table(rows, header)", "    return table("):
        if marker in body:
            insert_at = start + body.index(marker)
            break
    if insert_at is None:
        print("FAIL: could not find where the breakdown table is returned")
        return 1

    text = text[:insert_at] + addition + text[insert_at:]
    REPORT.write_text(text, encoding="utf-8")
    print("patched breakdown section with intervals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
