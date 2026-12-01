"""K=7 is odd, so the two halves are 3 and 4 columns -- and Spearman-Brown assumes equal halves.

split_half reports r = 0.819 and spearman_brown = 0.901 from `2r/(1+r)`.  That correction is
derived for splitting a test into two EQUAL halves.  With K odd the natural split is K//2 = 3
against K - K//2 = 4, which is not equal, and the correction is biased: the 3-column half is less
reliable than the 4-column half, so their correlation estimates something other than "half-test
reliability" and 2r/(1+r) mis-scales it.

The direction matters.  A smaller half is noisier, so r is pulled DOWN, and 2r/(1+r) therefore
UNDERSTATES the reliability of the K-column mean.  Understating it shrinks the reliability ceiling
used in section 7.6's available-space calculation, which makes the headroom look smaller than it
is -- an error that never looks like overclaiming, which is exactly why it needs checking rather
than assuming.

Two things this script establishes:
  1. what the code actually splits into (K//2 vs K-K//2), read from the design rather than assumed;
  2. the unequal-split correction for a Spearman-Brown analogue, so the report can print a number
     that matches the split it actually used.

For halves of size a and b with total K, the reliability of the a-half is rho_a = a*rho_1/(1+(a-1)*rho_1)
under a compound-symmetric model, and similarly for b.  Inverting the observed r gives rho_1, and
the reliability of the full K-column mean follows.  That is reported beside the naive 2r/(1+r) so
the size of the discrepancy is visible.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import run_analysis as R  # noqa: E402

MANIFEST = ("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116"
            "/revision_20261118/delivery_20261119/final_audit/candidates.json")


def sb_equal(r):
    """The correction valid only for equal halves."""
    return 2 * r / (1 + r) if r is not None and r > -1 else None


def sb_unequal(r, a, b):
    """Full-test reliability from the correlation of an a-column and a b-column half.

    Under compound symmetry with single-column reliability rho_1:
        rho_a = a rho_1 / (1 + (a-1) rho_1),   rho_b likewise
        r      = sqrt(rho_a rho_b)   (correlation of two parallel half-scores)
    Solve for rho_1 numerically, then report rho_K for K = a + b.
    """
    if r is None or r <= 0:
        return None
    target = r * r
    lo, hi = 0.0, 1.0 - 1e-12
    for _ in range(200):
        mid = (lo + hi) / 2
        ra = a * mid / (1 + (a - 1) * mid)
        rb = b * mid / (1 + (b - 1) * mid)
        if ra * rb < target:
            lo = mid
        else:
            hi = mid
    rho1 = (lo + hi) / 2
    K = a + b
    return K * rho1 / (1 + (K - 1) * rho1)


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    design, info = R.build(HERE, protocol, MANIFEST,
                           str(HERE.parent / "stage0" / "events" / "initial_heights.json"))
    K = design["columns_N"]
    a, b = K // 2, K - K // 2
    results = json.loads((HERE / "dryrun_results.json").read_text())["M"]
    sp = results.get("split_half") or {}

    print(f"K = {K}   split into {a} vs {b} columns  (equal: {a == b})")
    print(f"split_half r = {sp.get('r')}")
    print(f"reported spearman_brown (2r/(1+r)) = {sp.get('spearman_brown')}")
    print(f"states_used = {sp.get('states_used')}  "
          f"partitions_enumerated = {sp.get('partitions_enumerated')}  "
          f"theory per state = {sp.get('partitions_per_state_theory')}")
    print()
    if a != b:
        alt = sb_unequal(sp.get("r"), a, b)
        print(f"K is ODD, so 2r/(1+r) does not apply.  Unequal-split correction: {alt}")
        if alt is not None and sp.get("spearman_brown") is not None:
            print(f"difference: {alt - sp['spearman_brown']:+.4f}")
            if alt > sp["spearman_brown"]:
                print("The naive correction UNDERSTATES reliability, which shrinks the section")
                print("7.6 reliability ceiling and makes available space look smaller than it is.")
            else:
                print("The naive correction OVERSTATES reliability, which would inflate the")
                print("ceiling and make available space look larger than it is.")
    else:
        print("K is even, so the halves are equal and 2r/(1+r) applies as written.")
    print()
    print(f"partitions check: {sp.get('partitions_enumerated')} enumerated across "
          f"{sp.get('partitions_enumerated') // sp.get('partitions_per_state_theory')} "
          f"states with a usable matrix, x {sp.get('partitions_per_state_theory')} per state")

    out = {"K": K, "half_a": a, "half_b": b, "r": sp.get("r"),
           "sb_naive": sp.get("spearman_brown"),
           "sb_unequal": sb_unequal(sp.get("r"), a, b) if a != b else sp.get("spearman_brown"),
           "states_used": sp.get("states_used")}
    (HERE / "split_half_parity.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
