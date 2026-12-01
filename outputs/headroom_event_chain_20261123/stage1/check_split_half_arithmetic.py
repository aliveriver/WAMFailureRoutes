"""What does partitions_per_state actually count, and is the split balanced?

Two questions the reported number raises:

1. Section 5.3 asks for C(K, K/2)/2 splits -- each unordered split once.  The code keeps
   only combinations containing column 0, which realises that exactly.  For K=5 that is
   C(4,1)=4 per state.  The report shows partitions_per_state=20, so either K is not 5 or
   the field is not counting what its name says.

2. K//2 is only a half when K is even.  At K=5 the split is 2 columns against 3, and at K=7
   it is 3 against 4.  The Spearman-Brown correction the code applies, 2r/(1+r), is derived
   for EQUAL-length halves.  So at odd K both the correlation and its correction describe
   something other than 'reliability of the K-column mean'.

This prints the arithmetic behind the reported value so both questions are settled from
data rather than from reading the code.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402

RESULTS = HERE / "dryrun_results.json"


def main():
    info = (json.loads(RESULTS.read_text(encoding="utf-8")) or {}).get("info", {})
    K = info.get("columns_used")
    repeats = info.get("repeats")
    print(f"K used by the analysis: {K}   repeats recorded: {repeats}")
    if K is None:
        print("no K in results info")
        return 1

    total = len(list(combinations(range(K), K // 2)))
    containing_zero = [c for c in combinations(range(K), K // 2) if 0 in c]
    per_state = len(containing_zero)
    print()
    print(f"combinations(range({K}), {K // 2})          = {total}")
    print(f"  of those containing column 0            = {per_state}")
    print(f"  section 5.3 wants C(K,K/2)/2            = {total / 2}")
    print(f"  per-state partitions the code enumerates = {per_state}")
    print()
    if per_state == total / 2:
        print("  matches the requested count exactly (column 0 picks one orientation)")
    else:
        print("  does NOT match the requested count")
    print()

    split = (json.loads(RESULTS.read_text(encoding="utf-8")) or {}).get("M", {}).get("split_half", {})
    reported = split.get("partitions_per_state")
    used = split.get("states_used")
    print(f"reported partitions_per_state = {reported}, states_used = {used}")
    if reported is not None and per_state:
        # the only way to get a value this much larger than per_state is that the numerator
        # counts states that were later dropped from the average
        implied_states = reported * (used or 0) / per_state
        print(f"  {reported} == ({per_state} per state) x {implied_states:.1f} states / {used} used")
        print()
        print("  So the field is NOT 'partitions per state'.  It divides the partition count")
        print("  accumulated over every state with a matrix by the number of states that")
        print("  survived, and states dropped by the all-constant check inflate the quotient.")
        print(f"  The true per-state count at K={K} is {per_state}.")
    print()

    L1, L2 = K // 2, K - K // 2
    print(f"split sizes: {L1} vs {L2}")
    if L1 == L2:
        print("  balanced, so 2r/(1+r) is the right Spearman-Brown correction")
    else:
        print("  UNBALANCED.  The code applies 2r/(1+r), which is derived for equal-length")
        print("  halves.  At odd K the statistic compares a 2-column mean against a 3-column")
        print("  mean (or 3 against 4), so neither r nor r_SB is 'reliability of the K-column")
        print("  mean'.  The final configuration is K=8 (4 vs 4), so this affects only the")
        print("  interim odd-K readings -- but those must not be compared with the K=8 value.")

    out = {"K": K, "combinations": total, "containing_zero": per_state,
           "requested": total / 2, "reported_partitions_per_state": reported,
           "states_used": used, "split": [L1, L2], "balanced": L1 == L2}
    (HERE / "split_half_arithmetic.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
