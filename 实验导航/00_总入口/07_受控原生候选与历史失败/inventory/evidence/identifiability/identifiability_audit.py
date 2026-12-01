"""Identifiability audit of the action-consequence eval set.

Read-only. Needs only saved artifacts (labels, pairs, score arrays, cached
action blocks). No model, no GPU, no new encoding, no network.

Sections (each prints its own denominators):

  A  Is the success label explained by construction metadata?
     A1  per-(family, severity) success rates
     A2  metadata one-hot baseline vs the model readouts, same 3299 pairs
     A3  train->eval transfer (nothing fitted inside eval)
  B  Structure of the pairing
     B1  cross-cell / within-cell / ambiguous composition
     B2  search for unpaired same-state same-cell mixed pairs
  C  Does any readout discriminate inside a cell?
     C1  within-cell candidate AUROC (independent-value heads only; there are
         no same-cell mixed pairs, so a pair-level head cannot be scored here)
  D  Robustness
     D1  action block alone vs label
     D2  cluster bootstrap, and the metadata-ambiguous stratum
  E  Strata cited in REVIEW.md that need their own entry point
     E1  793 same-singleton-family mixed pairs and the severity-ordinal rule
     E2  preference-head comparison on the 295 metadata-ambiguous pairs,
         including the real-future readout on the same pairing interface
     E3  public branch data: per-task monotonicity of rung success rates

Usage (CPU, ~3 min, server data):
  cd /srv/wam/data/WAMFailureRoutes
  /srv/wam/code/WAMFailureRoutes/.venv/bin/python \
      identifiability_audit_20261114/identifiability_audit.py
Writes identifiability_audit.json next to this script.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

W = Path("/srv/wam/data/WAMFailureRoutes")
PREV = W / "frozen_consequence_20261109"
GEN = W / "action_consequence_generation_20261110"
EVID = W / "task_local_evidence_20261109"
SURVEY = Path("/tmp/branch_probe/rung_survey.json")
SEEDS = (195, 196, 197)
OUT = Path(__file__).with_suffix(".json")
RNG = np.random.default_rng(20261114)


# ---------------------------------------------------------------- loading
def load() -> dict:
    cand = {}
    for line in open(PREV / "candidates.jsonl"):
        c = json.loads(line)
        cand[c["candidate_id"]] = c
    pairs = {}
    for line in open(PREV / "pairs.jsonl"):
        p = json.loads(line)
        pairs[p["pair_id"]] = p
    with np.load(GEN / "scores" / "fixed" / "frozen_Cosmos_195_best_195.npz") as z:
        ids = z["candidate_ids"].tolist()
        pair_ids = z["pair_ids"].tolist()
    index = {c: i for i, c in enumerate(ids)}
    y = np.array([bool(cand[c]["success"]) for c in ids])
    left = np.array([index[pairs[p]["candidate1"]] for p in pair_ids])
    right = np.array([index[pairs[p]["candidate2"]] for p in pair_ids])
    return dict(cand=cand, pairs=pairs, ids=ids, pair_ids=pair_ids, index=index,
                y=y, left=left, right=right,
                labels=np.where(y[left], 1, -1),
                mixed=y[left] != y[right],
                near=np.array([pairs[p]["near"] for p in pair_ids]),
                groups=np.array([pairs[p]["association_group"] for p in pair_ids]))


def cell_of(row: dict):
    """(task, family, severity) when the candidate has exactly one of each."""
    fams = {o["family"] for o in row["occurrences"]}
    sevs = {str(o["severity"]) for o in row["occurrences"]}
    if len(fams) != 1 or len(sevs) != 1:
        return None
    return (row["task"], fams.pop(), sevs.pop())


D = load()
ids = D["ids"]
cells = [cell_of(D["cand"][c]) for c in ids]
mixed, near = D["mixed"], D["near"]
result: dict = {}


def accuracy(gap: np.ndarray, mask: np.ndarray) -> float:
    """Pairwise selection accuracy; ties count 0.5, matching the published metric."""
    ok = np.where(gap == 0, 0.5, (np.sign(gap) == np.sign(D["labels"])).astype(float))
    return float(ok[mask].mean()) if mask.any() else float("nan")


def auroc(score: np.ndarray, truth: np.ndarray) -> float:
    order = np.argsort(score, kind="mergesort")
    ordered = score[order]
    ranks = np.empty(len(score))
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and ordered[j + 1] == ordered[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    positioned = np.empty(len(score))
    positioned[order] = ranks
    pos, neg = int(truth.sum()), int((~truth).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    return float((positioned[truth].sum() - pos * (pos + 1) / 2) / (pos * neg))


def readout(name: str, gen_seed: int, scorer_seed: int):
    with np.load(GEN / "scores" / "fixed" / f"{name}_{gen_seed}_best_{scorer_seed}.npz") as z:
        return z["logits"].astype(float), z["preference"].astype(float)


def readout_seeds(name: str):
    return (195,) if name == "frozen_Cosmos" else SEEDS


def grid_accuracy(name: str, mode: str, mask: np.ndarray) -> float:
    """Published rule: metric inside each (generator seed x scorer seed) cell,
    then arithmetic mean of the cells."""
    vals = []
    for gs in readout_seeds(name):
        for ss in SEEDS:
            logit, pref = readout(name, gs, ss)
            gap = pref if mode == "pref" else logit[D["left"]] - logit[D["right"]]
            vals.append(accuracy(gap, mask))
    return float(np.mean(vals))


def grid_gaps(name: str, mode: str) -> np.ndarray:
    """Seed-grid mean of the per-cell gap vector (linear score, for bootstrap)."""
    out = []
    for gs in readout_seeds(name):
        for ss in SEEDS:
            logit, pref = readout(name, gs, ss)
            out.append(pref if mode == "pref" else logit[D["left"]] - logit[D["right"]])
    return np.mean(out, axis=0)


def grid_auroc(name: str) -> float:
    """Published rule: candidate AUROC inside each (generator x scorer) cell, then mean.
    Only valid for candidate-level scores, i.e. the independent-value head."""
    vals = [auroc(readout(name, gs, ss)[0], D["y"])
            for gs in readout_seeds(name) for ss in SEEDS]
    return float(np.mean(vals))


def cell_rates() -> tuple[dict, float]:
    """Train-split success rate per cell: the only thing a metadata rule may use."""
    tally = defaultdict(lambda: [0, 0])
    for c, row in D["cand"].items():
        if row["split"] != "train" or row["success"] is None:
            continue
        k = cell_of(row)
        if k is not None:
            tally[k][int(bool(row["success"]))] += 1
    rate = {k: v[1] / sum(v) for k, v in tally.items() if sum(v)}
    train_y = [bool(D["cand"][c]["success"]) for c in D["cand"]
               if D["cand"][c]["split"] == "train" and D["cand"][c]["success"] is not None]
    return rate, float(np.mean(train_y))


RATE, PRIOR = cell_rates()
meta = np.array([RATE.get(k, PRIOR) if k is not None else PRIOR for k in cells])
meta_gap = meta[D["left"]] - meta[D["right"]]
ambiguous = mixed & (np.abs(meta_gap) <= 0.10)

# ------------------------------------------------- A1 metadata -> label
tally = defaultdict(lambda: [0, 0])
for c in ids:
    for o in D["cand"][c]["occurrences"]:
        tally[(o["family"], str(o["severity"]))][int(bool(o["success"]))] += 1
rows = []
for key in sorted(tally, key=lambda k: (k[0], float(k[1]))):
    fail, succ = tally[key]
    rows.append(dict(family=key[0], severity=key[1], n=fail + succ, fail=fail, success=succ,
                     rate=succ / (fail + succ)))
result["A1_family_severity_rates"] = rows
print("A1  (family, severity) success rates over scored eval candidates")
for r in rows:
    print(f"    {r['family']:22s}{r['severity']:>6s} n={r['n']:4d} rate={r['rate']:.3f}")

# ------------------------------------------------- A2 metadata baseline
FAM = sorted({f for c in D["cand"] for f in {o["family"] for o in D["cand"][c]["occurrences"]}})
SEV = sorted({s for c in D["cand"] for s in {str(o["severity"]) for o in D["cand"][c]["occurrences"]}})
TASK = sorted({D["cand"][c]["task"] for c in ids})


def design(rows_of_ids):
    out = []
    for c in rows_of_ids:
        fams = {o["family"] for o in D["cand"][c]["occurrences"]}
        sevs = {str(o["severity"]) for o in D["cand"][c]["occurrences"]}
        row = [1.0 if f in fams else 0.0 for f in FAM]
        row += [1.0 if s in sevs else 0.0 for s in SEV]
        row += [1.0 if D["cand"][c]["task"] == t else 0.0 for t in TASK]
        out.append(row)
    return np.asarray(out)


from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

groups_c = np.array([D["cand"][c]["association_group"] for c in ids])
X = design(ids)


def crossfit(x, target, groups):
    pred = np.empty(len(target))
    for held in sorted(set(groups)):
        train = groups != held
        scaler = StandardScaler().fit(x[train])
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=5000, tol=1e-10)
        model.fit(scaler.transform(x[train]), target[train])
        pred[~train] = model.decision_function(scaler.transform(x[~train]))
    return pred


meta_logit = crossfit(X, D["y"], groups_c)

action = []
for seed in SEEDS:
    with np.load(PREV / "evaluation_predictions" / f"primary_current_dual_action_transformer_{seed}.npz") as z:
        assert z["candidate_ids"].tolist() == ids
        action.append(z["logits"].astype(float))
action = np.mean(action, axis=0)

combo = crossfit(np.column_stack([X, action]), D["y"], groups_c)
comparisons = [
    ("metadata one-hot (LOGO logistic)", auroc(meta_logit, D["y"]),
     accuracy(meta_logit[D["left"]] - meta_logit[D["right"]], mixed),
     accuracy(meta_logit[D["left"]] - meta_logit[D["right"]], mixed & near)),
    ("metadata + action readout", auroc(combo, D["y"]),
     accuracy(combo[D["left"]] - combo[D["right"]], mixed),
     accuracy(combo[D["left"]] - combo[D["right"]], mixed & near)),
    ("action-only readout (3 seeds)", auroc(action, D["y"]),
     accuracy(action[D["left"]] - action[D["right"]], mixed),
     accuracy(action[D["left"]] - action[D["right"]], mixed & near)),
]
for name in ("frozen_Cosmos", "ordinary_action_base", "ordinary_action_base_effect",
             "reference_consequence_base", "reference_consequence_base_effect"):
    for mode in ("pref", "logit"):
        comparisons.append((f"{name} [{mode}]", grid_auroc(name),
                            grid_accuracy(name, mode, mixed),
                            grid_accuracy(name, mode, mixed & near)))

result["A2_baselines"] = []
print("\nA2  same 3299 mixed pairs; AUROC over the 1425 scored candidates")
print(f"    {'predictor':44s}{'full':>8s}{'near':>8s}{'AUROC':>8s}")
for label, auc, full, nearv in comparisons:
    result["A2_baselines"].append(dict(predictor=label, full=full, near=nearv, auroc=auc))
    print(f"    {label:44s}{full*100:7.2f} {nearv*100:7.2f} {auc:7.4f}")

result["A2_increment_over_metadata"] = {}
print("\nA2b increment over metadata alone (pp, full mixed)")
for name in ("frozen_Cosmos", "reference_consequence_base_effect"):
    gains = []
    for gs in readout_seeds(name):
        for ss in SEEDS:
            logit, _ = readout(name, gs, ss)
            c2 = crossfit(np.column_stack([X, logit]), D["y"], groups_c)
            gains.append(accuracy(c2[D["left"]] - c2[D["right"]], mixed)
                         - accuracy(meta_logit[D["left"]] - meta_logit[D["right"]], mixed))
    result["A2_increment_over_metadata"][name] = float(np.mean(gains))
    print(f"    metadata + {name:38s}{np.mean(gains)*100:+7.2f}")

# ------------------------------------------------- A3 transfer
train_ids = [c for c in D["cand"] if D["cand"][c]["split"] == "train" and D["cand"][c]["success"] is not None]
y_train = np.array([bool(D["cand"][c]["success"]) for c in train_ids])


def transfer(use_fam=True, use_sev=True, use_task=True):
    keep = ([i for i in range(len(FAM))] if use_fam else []) + \
           ([len(FAM) + i for i in range(len(SEV))] if use_sev else []) + \
           ([len(FAM) + len(SEV) + i for i in range(len(TASK))] if use_task else [])
    xr, xe = design(train_ids)[:, keep], X[:, keep]
    scaler = StandardScaler().fit(xr)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=5000, tol=1e-10)
    model.fit(scaler.transform(xr), y_train)
    s = model.decision_function(scaler.transform(xe))
    gap = s[D["left"]] - s[D["right"]]
    return (accuracy(gap, mixed), accuracy(gap, mixed & near), float((gap[mixed] == 0).mean()))


result["A3_transfer"] = {}
print("\nA3  fit on train split only, applied to eval")
print(f"    {'design':40s}{'full':>8s}{'near':>8s}{'ties':>7s}")
for label, kw in (("task+family+severity", {}), ("family+severity", dict(use_task=False)),
                  ("severity+task", dict(use_fam=False)), ("family+task", dict(use_sev=False)),
                  ("severity only", dict(use_fam=False, use_task=False)),
                  ("family only", dict(use_sev=False, use_task=False))):
    full, nearv, ties = transfer(**kw)
    result["A3_transfer"][label] = dict(full=full, near=nearv, tie_fraction=ties)
    print(f"    {label:40s}{full*100:7.2f} {nearv*100:7.2f} {ties*100:6.1f}%")

# ------------------------------------------------- B1 pair structure
cross = within = amb = 0
for i in np.flatnonzero(mixed):
    ka, kb = cells[D["left"][i]], cells[D["right"][i]]
    if ka is None or kb is None:
        amb += 1
    elif ka == kb:
        within += 1
    else:
        cross += 1
result["B1_pair_structure"] = dict(mixed=int(mixed.sum()), cross_cell=cross, within_cell=within,
                                   ambiguous=amb, near=int((mixed & near).sum()))
print(f"\nB1  mixed pairs {int(mixed.sum())}: cross-cell {cross}, within-cell {within}, "
      f"ambiguous {amb}; near {int((mixed & near).sum())}")

# ------------------------------------------------- B2 unpaired recovery
existing = {frozenset((p["candidate1"], p["candidate2"])) for p in D["pairs"].values()}
buckets = defaultdict(list)
for c in ids:
    row = D["cand"][c]
    k = cell_of(row)
    if k is not None and row["split"] == "eval" and row["success"] is not None:
        buckets[(row["state_id"], k)].append(c)
recoverable = 0
for members in buckets.values():
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            a, b = members[i], members[j]
            if bool(D["cand"][a]["success"]) != bool(D["cand"][b]["success"]) \
                    and frozenset((a, b)) not in existing:
                recoverable += 1
result["B2_recoverable_pairs"] = recoverable
print(f"B2  same-state same-cell mixed pairs anywhere in eval: {recoverable}")

# ------------------------------------------------- C1 within-cell AUROC
by_cell = defaultdict(list)
for i, k in enumerate(cells):
    if k is not None:
        by_cell[k].append(i)
usable = {k: v for k, v in by_cell.items() if len(v) >= 4 and len(set(D["y"][v])) == 2}


def within_cell_auroc(score: np.ndarray):
    """Candidate-level AUROC pooled over cells, weighted by comparable pairs.

    Only candidate-indexed scores are valid here: the preference head lives at
    pair level (7108 entries) and cannot be indexed by candidate, and there are
    no same-cell mixed pairs to score it on. See B1.
    """
    assert len(score) == len(ids), "within-cell AUROC needs a candidate-level score"
    num = den = 0.0
    per_cell = {}
    for k, members in usable.items():
        a = auroc(score[members], D["y"][members])
        pos = int(D["y"][members].sum())
        neg = len(members) - pos
        if np.isnan(a):
            continue
        per_cell[k] = a
        num += a * pos * neg
        den += pos * neg
    return (num / den if den else float("nan")), int(den), per_cell


real = []
for seed in SEEDS:
    with np.load(EVID / "scores" / f"dino_real_dual_{seed}_best.npz") as z:
        assert z["candidate_ids"].tolist() == ids
        real.append(z["logits"].astype(float))
real = np.mean(real, axis=0)

result["C1_within_cell"] = dict(cells=len(usable),
                               candidates=int(sum(len(v) for v in usable.values())))
result["C1_scores"] = {}
print(f"\nC1  within-cell candidate AUROC: {len(usable)} cells, "
      f"{sum(len(v) for v in usable.values())} candidates (independent-value heads only)")
print(f"    {'score':46s}{'AUROC':>8s}{'weight':>9s}")
for label, score in (("action-only readout (3 seeds)", action),
                     ("REAL future DINO (3 seeds)", real)):
    a, n, per = within_cell_auroc(score)
    result["C1_scores"][label] = a
    print(f"    {label:46s}{a:8.4f}{n:9d}")
for name in ("frozen_Cosmos", "ordinary_action_base_effect", "reference_consequence_base_effect"):
    vals, ns = [], []
    for gs in readout_seeds(name):
        for ss in SEEDS:
            logit, _ = readout(name, gs, ss)
            a, n, _ = within_cell_auroc(logit)
            vals.append(a)
            ns.append(n)
    result["C1_scores"][f"{name} [logit]"] = float(np.mean(vals))
    print(f"    {name + ' [logit]':46s}{np.mean(vals):8.4f}{max(ns):9d}")

# ------------------------------------------------- D1 action block only
import h5py  # noqa: E402

cache_index = json.load(open(PREV / "cache_index.json"))
c2c = {k: int(v) for k, v in cache_index["candidate_to_condition"].items()}
with h5py.File(PREV / "shared_cache.h5", "r") as h:
    raw = h["raw_actions"][:]
A = raw[np.array([c2c[c] for c in ids])].reshape(len(ids), -1).astype(float)
s_block = crossfit(A, D["y"], groups_c)
gap_block = s_block[D["left"]] - s_block[D["right"]]
result["D1_action_block_only"] = dict(full=accuracy(gap_block, mixed),
                                     near=accuracy(gap_block, mixed & near),
                                     auroc=auroc(s_block, D["y"]))
print(f"\nD1  action block alone, LOGO logistic: full "
      f"{result['D1_action_block_only']['full']*100:.2f} "
      f"near {result['D1_action_block_only']['near']*100:.2f} "
      f"AUROC {result['D1_action_block_only']['auroc']:.4f}")

# ------------------------------------------------- D2 bootstrap
uniq = sorted(set(D["groups"]))
gidx = {g: i for i, g in enumerate(uniq)}
gi = np.array([gidx[g] for g in D["groups"]])
members_by_group = [np.flatnonzero(gi == i) for i in range(len(uniq))]


def boot(mask, first, second=None, draws=2000):
    out = []
    for _ in range(draws):
        pick = RNG.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([members_by_group[p] for p in pick])
        rows = rows[mask[rows]]
        if len(rows) < 50:
            continue
        out.append(first[rows].mean() - (second[rows].mean() if second is not None else 0.0))
    out = np.asarray(out)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def okv(gap):
    return np.where(gap == 0, 0.5, (np.sign(gap) == np.sign(D["labels"])).astype(float))


result["D2_meta_ambiguous"] = dict(pairs=int(ambiguous.sum()), near=int((ambiguous & near).sum()))
print(f"\nD2  metadata-ambiguous pairs: {int(ambiguous.sum())}, near {int((ambiguous & near).sum())}")
result["D2_differences"] = {}
print(f"    {'comparison':44s}{'stratum':16s}{'pp':>7s}{'CI':>20s}")
for label, a_name, b_name in (
    ("difference+effect - ordinary+effect", "reference_consequence_base_effect", "ordinary_action_base_effect"),
    ("difference+effect - frozen Cosmos", "reference_consequence_base_effect", "frozen_Cosmos"),
):
    for sname, mask in (("full", mixed), ("near", mixed & near), ("meta_ambiguous", ambiguous)):
        point = (grid_accuracy(a_name, "logit", mask) - grid_accuracy(b_name, "logit", mask)) * 100
        lo, hi = boot(mask, okv(grid_gaps(a_name, "logit")), okv(grid_gaps(b_name, "logit")))
        result["D2_differences"][f"{label} / {sname}"] = dict(
            pp=point, n=int(mask.sum()), ci_approx_low=lo * 100, ci_approx_high=hi * 100)
        print(f"    {label:44s}{sname:16s}{point:+7.2f} [{lo*100:+6.2f},{hi*100:+6.2f}]*")

# ------------------------------------------------- E1 same-family stratum
fam = {c: frozenset(o["family"] for o in D["cand"][c]["occurrences"]) for c in ids}
sev = {c: frozenset(str(o["severity"]) for o in D["cand"][c]["occurrences"]) for c in ids}
same_fam = np.array([len(fam[D["pairs"][p]["candidate1"]]) == 1 and len(fam[D["pairs"][p]["candidate2"]]) == 1
                     and fam[D["pairs"][p]["candidate1"]] == fam[D["pairs"][p]["candidate2"]]
                     for p in D["pair_ids"]])
result["E1_same_family"] = dict(mixed_pairs=int((mixed & same_fam).sum()),
                               share=float((mixed & same_fam).sum() / mixed.sum()),
                               near=int((mixed & same_fam & near).sum()))
print(f"\nE1  same-singleton-family mixed pairs: {int((mixed & same_fam).sum())} "
      f"({(mixed & same_fam).sum()/mixed.sum()*100:.1f}%), of which near "
      f"{int((mixed & same_fam & near).sum())}")

# ordinal severity rule: higher severity => more likely failure, no fitted rates
sev_rank = np.array([-float(next(iter(sev[c]))) if len(sev[c]) == 1 else 0.0 for c in ids])
gap_rank = sev_rank[D["left"]] - sev_rank[D["right"]]
result["E1_ordinal_rule"] = dict(
    full=accuracy(gap_rank, mixed), near=accuracy(gap_rank, mixed & near),
    same_family=accuracy(gap_rank, mixed & same_fam),
    ties_full=int((gap_rank[mixed] == 0).sum()))
print(f"    severity-ordinal rule: full {result['E1_ordinal_rule']['full']*100:.2f}  "
      f"near {result['E1_ordinal_rule']['near']*100:.2f}  "
      f"same-family {result['E1_ordinal_rule']['same_family']*100:.2f}")

# ------------------------------------------------- E2 preference head on 295
real_pref = []
for seed in SEEDS:
    with np.load(EVID / "scores" / f"dino_real_dual_{seed}_best.npz") as z:
        real_pref.append(z["preference"].astype(float))
real_pref = np.mean(real_pref, axis=0)

E2_STRATA = {"full": mixed, "meta_ambiguous": ambiguous, "amb_near": ambiguous & near}
result["E2_preference_heads"] = {}
print(f"\nE2  preference-head accuracy by stratum (pairs; meta_ambiguous = "
      f"{int(ambiguous.sum())})")
print(f"    {'readout':40s}" + "".join(f"{k:>18s}" for k in E2_STRATA))
e2_rows = [("metadata rule (pair gap)", meta_gap)]
e2_rows.append(("action-only readout", action[D["left"]] - action[D["right"]]))
for name in ("frozen_Cosmos", "ordinary_action_base_effect", "reference_consequence_base_effect"):
    e2_rows.append((f"{name} [pref]", None))
    vals = {k: [] for k in E2_STRATA}
    for gs in readout_seeds(name):
        for ss in SEEDS:
            _, pref = readout(name, gs, ss)
            for k, m in E2_STRATA.items():
                vals[k].append(accuracy(pref, m))
    result["E2_preference_heads"][name] = {k: float(np.mean(v)) for k, v in vals.items()}
    print(f"    {name + ' [pref]':40s}" + "".join(f"{np.mean(v)*100:17.2f} " for v in vals.values()))
e2_rows.append(("REAL future DINO [pref]", None))
vals = {k: [] for k in E2_STRATA}
for seed in SEEDS:
    with np.load(EVID / "scores" / f"dino_real_dual_{seed}_best.npz") as z:
        pref = z["preference"].astype(float)
    for k, m in E2_STRATA.items():
        vals[k].append(accuracy(pref, m))
result["E2_preference_heads"]["real_future"] = {k: float(np.mean(v)) for k, v in vals.items()}
print(f"    {'REAL future DINO [pref]':40s}" + "".join(f"{np.mean(v)*100:17.2f} " for v in vals.values()))
for label, gap in e2_rows:
    if gap is None:
        continue
    print(f"    {label:40s}" + "".join(f"{accuracy(gap, m)*100:17.2f} " for m in E2_STRATA.values()))

# ------------------------------------------------- E3 public rung monotonicity
result["E3_rung_survey"] = {}
if SURVEY.exists():
    survey = json.load(open(SURVEY))
    rungs = ["anchor", "noise_sigma_0.05", "noise_sigma_0.15", "noise_sigma_0.35"]
    mono = 0
    per_task = {}
    for task, rows_t in survey["per_task"].items():
        rates = [rows_t[r]["succ"] / rows_t[r]["n"] for r in rungs]
        decreasing = all(rates[i] > rates[i + 1] for i in range(len(rates) - 1))
        per_task[task] = dict(rates=rates, strictly_decreasing=decreasing)
        mono += int(decreasing)
    result["E3_rung_survey"] = dict(tasks=len(per_task), strictly_decreasing=mono,
                                    marginal={r: survey["summary"][r]["succ"] / survey["summary"][r]["n"]
                                              for r in survey["summary"]},
                                    per_task=per_task)
    print(f"\nE3  public rung survey: {mono}/{len(per_task)} tasks have strictly decreasing "
          f"success across anchor -> sigma 0.05 -> 0.15 -> 0.35")
    print("    marginal rates:", {k: round(v, 3) for k, v in result["E3_rung_survey"]["marginal"].items()})
else:
    print(f"\nE3  skipped: {SURVEY} not present (public metadata not fetched)")

OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False))
print(f"\nwrote {OUT}")
