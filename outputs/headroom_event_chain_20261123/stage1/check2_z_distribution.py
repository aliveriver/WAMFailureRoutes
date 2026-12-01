"""Is structural_0.1_r's first-pass z = -3.53 a systematic bias or sampling noise?

The retest passed at z = +0.31, but that only shows one doubling of replicates landed inside
tolerance.  A z that swings from -3.53 to +0.31 across two runs could be:

  bias    -- the estimator is slightly off for this parameter combination, so repeated runs
             scatter around a non-zero mean and will cross the boundary now and then.  Then
             the retest pass is luck, and the estimator needs a correction.
  noise   -- the true effect is tiny (sigma2_r = 0.029), so a few thousand replicates give a
             z with standard deviation near 1 by construction; -3.53 is then a 3-sigma draw
             and the retest is unremarkable.

These predict different things: bias means the MEAN of z over independent runs is not zero.

This runs the same comparison several times with different seeds and reports the distribution
of z, which is what separates the two.  It does not change any threshold -- the Bonferroni
critical value stays at 3.384 and the verdict stays whatever section 9's rule produces.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import analysis as A  # noqa: E402
import checks_known_answer as CK  # noqa: E402

REPEATS = 8
REPLICATES = 2000          # the first-pass size, so the comparison is like-for-like
P_B = 0.1


def run_once(seed):
    """One independent estimate of sigma2_r for structural p_b=0.1, K=6, M composition."""
    var_r = []
    index = 0
    for k, count in CK.M_COMPOSITION:
        probs = [1 - P_B] * k + [P_B] * (4 - k)
        for _ in range(count):
            entry = CK.truth_by_table_monte_carlo(
                lambda rng, probs=probs: (rng.random((4, CK.K)) < np.asarray(probs)[:, None]).astype(float),
                n_tables=20_000, seed=9000 + index)
            var_r.append(entry["sigma2_r"])
            index += 1
    truth = float(np.mean(var_r))

    rng = np.random.default_rng(seed)
    est = []
    for _ in range(REPLICATES):
        # average the M composition into one table per replicate, as the estimator does
        acc = []
        for k, count in CK.M_COMPOSITION:
            probs = np.asarray([1 - P_B] * k + [P_B] * (4 - k))
            for _ in range(count):
                draw = (rng.random((4, CK.K)) < probs[:, None]).astype(float)
                comp = A.state_components(draw)
                acc.append(comp["MS_r"])
        est.append(float(np.mean(acc)))
    est = np.array(est)
    mean = float(est.mean())
    sd = float(est.std(ddof=1))
    return {"truth": truth, "est_mean": mean, "est_sd": sd,
            "z": (mean - truth) / (sd / np.sqrt(len(est))), "replicates": REPLICATES}


def main():
    print(f"structural p_b={P_B}, {REPEATS} independent runs of {REPLICATES} replicates each")
    print(f"{'run':>4s} {'truth':>9s} {'est mean':>9s} {'est sd':>9s} {'z':>8s}")
    zs = []
    for i in range(REPEATS):
        got = run_once(seed=550_000 + i * 7919)
        zs.append(got["z"])
        print(f"{i:4d} {got['truth']:9.5f} {got['est_mean']:9.5f} {got['est_sd']:9.5f} "
              f"{got['z']:+8.2f}")

    arr = np.array(zs)
    print()
    print(f"z over {REPEATS} runs: mean {arr.mean():+.2f}  sd {arr.std(ddof=1):.2f}  "
          f"min {arr.min():+.2f}  max {arr.max():+.2f}")
    print(f"runs with |z| > 3.384 (the Bonferroni value): {int((np.abs(arr) > 3.384).sum())}")

    print()
    if abs(arr.mean()) > 1.0:
        print("The MEAN z is far from zero, which points at a systematic offset for this")
        print("parameter combination rather than sampling noise.  A retest passing would then")
        print("be luck, and the estimator needs a correction before its numbers are trusted.")
    else:
        print("The mean z is near zero, so the estimator is unbiased here and -3.53 was a")
        print("tail draw: sigma2_r is about 0.029 and the run-to-run scatter of z is of order")
        print("1, so |z| > 3.4 happens occasionally without anything being wrong.  That does")
        print("not excuse the first failure -- section 9's remedy was followed -- but it does")
        print("mean the estimator does not need correcting.")
    print()
    print("Either way the Bonferroni threshold is unchanged; this only characterises the")
    print("estimator's behaviour at one parameter combination.")

    out = {"p_b": P_B, "repeats": REPEATS, "replicates": REPLICATES,
           "z_values": [float(z) for z in zs],
           "z_mean": float(arr.mean()), "z_sd": float(arr.std(ddof=1)),
           "n_exceeding_3_384": int((np.abs(arr) > 3.384).sum()),
           "systematic_offset": bool(abs(arr.mean()) > 1.0)}
    (HERE / "check2_z_distribution.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
