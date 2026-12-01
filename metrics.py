"""Failure-positive metrics and shared source-cluster resampling."""
import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None


def pair_table(rows):
    pairs = {}
    for i, r in enumerate(rows):
        for key in set(r["pair_keys"]):
            pair = pairs.setdefault((r["task"], r["source_demo_id"], key), {})
            if r["failure"] in pair and pair[r["failure"]] != i:
                raise RuntimeError("Ambiguous pair mapping")
            pair[r["failure"]] = i
    return [(key[:2], p[0], p[1]) for key, p in sorted(pairs.items()) if set(p) == {0, 1}]


def pairing(rows, scores):
    pairs = pair_table(rows)
    grouped = {}
    for key, success, failure in pairs:
        d = scores[failure] - scores[success]
        grouped.setdefault(key, []).append(float(d > 0) + .5 * float(d == 0))
    source_values = [np.mean(v) for v in grouped.values()]
    return {
        "pair_accuracy": float(np.mean([x for v in grouped.values() for x in v])) if pairs else None,
        "source_pair_accuracy": float(np.mean(source_values)) if source_values else None,
        "pairs": len(pairs), "pair_sources": len(grouped),
    }


def report(rows, scores, contrasts=None, repeats=2000):
    contrasts = contrasts or {}
    y = np.asarray([r["failure"] for r in rows])
    sources = sorted({(r["task"], r["source_demo_id"]) for r in rows})
    blocks = [np.asarray([i for i, r in enumerate(rows)
                          if (r["task"], r["source_demo_id"]) == key]) for key in sources]
    pairs = pair_table(rows)
    pair_source = {}
    for key, success, failure in pairs:
        pair_source.setdefault(key, []).append((success, failure))
    pair_scores = {}
    for name, s in scores.items():
        pair_scores[name] = {}
        for key, indices in pair_source.items():
            diffs = np.asarray([s[f] - s[t] for t, f in indices])
            pair_scores[name][key] = float(np.mean((diffs > 0) + .5 * (diffs == 0)))
    ids = np.random.default_rng(195).integers(0, len(blocks), size=(repeats, len(blocks)))
    counts = np.eye(len(blocks), dtype=np.int64)[ids].sum(1)
    source_index = np.empty(len(rows), dtype=np.int64)
    for i, block in enumerate(blocks):
        source_index[block] = i
    membership = np.eye(len(blocks), dtype=np.int64)[source_index]
    positive, negative = membership[y == 1], membership[y == 0]
    denominator = (counts @ positive.sum(0)) * (counts @ negative.sum(0))
    draws, pair_draws = {}, {}
    for name, s in scores.items():
        # A resampled source's multiplicity weights every positive-negative
        # comparison; this is the same AUROC as concatenating repeated rows.
        delta = np.asarray(s)[y == 1, None] - np.asarray(s)[None, y == 0]
        wins = positive.T @ ((delta > 0) + .5 * (delta == 0)) @ negative
        numerator = np.einsum("bi,ij,bj->b", counts, wins, counts)
        draws[name] = np.divide(numerator, denominator, out=np.full(repeats, np.nan),
                               where=denominator != 0)
        available = np.asarray([key in pair_scores[name] for key in sources])
        means = np.asarray([pair_scores[name].get(key, 0.) for key in sources])
        pair_denominator = counts @ available
        pair_draws[name] = np.divide(counts @ means, pair_denominator,
                                    out=np.full(repeats, np.nan), where=pair_denominator != 0)

    def ci(values):
        values = np.asarray(values)
        valid = values[np.isfinite(values)]
        return {"ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
                "valid": len(valid), "attempted": repeats, "independent_sources": len(sources)}

    result = {name: {"auroc": auc(y, s), "auroc_bootstrap": ci(draws[name]),
                     **pairing(rows, s), "pair_bootstrap": ci(pair_draws[name])}
              for name, s in scores.items()}
    deltas = {}
    for name, (left, right) in contrasts.items():
        deltas[name] = {
            "auroc_difference": result[left]["auroc"] - result[right]["auroc"],
            "auroc_bootstrap": ci(np.asarray(draws[left]) - draws[right]),
            "source_pair_difference": result[left]["source_pair_accuracy"] - result[right]["source_pair_accuracy"],
            "pair_bootstrap": ci(np.asarray(pair_draws[left]) - pair_draws[right]),
        }
    return {"queries": len(rows), "failures": int(y.sum()), "sources": len(sources),
            "groups": result, "contrasts": deltas,
            "CI_scope": "fixed models; resampled independent sources, not training seed uncertainty"}
