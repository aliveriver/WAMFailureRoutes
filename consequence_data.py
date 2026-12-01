"""Fixed association-group partitions, candidate indexing, and common pair streams."""
import hashlib
import json
from collections import defaultdict

import h5py
import numpy as np
import torch
import yaml

from consequence_prepare import lines
from consequence_storage import ROOT, dump
from common import sha


def is_validation(group):
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % 5 == 0


class ConsequenceData:
    def __init__(self, load_cache=True):
        self.protocol = yaml.safe_load(open("consequence_protocol.yaml").read())
        self.precision = json.loads((ROOT / "model_input_precision.json").read_text())
        self.index = json.loads((ROOT / "cache_index.json").read_text())
        if self.index["protocol_sha256"] != sha("consequence_protocol.yaml") or self.precision["status"] != "qualified":
            raise RuntimeError("Training inputs differ from qualified frozen protocol")
        for key, name in (("precision_sha256", "model_input_precision.json"),
                          ("interface_sha256", "interface_validation.json"),
                          ("encoder_sha256", "encoder_validation.json")):
            if self.index[key] != sha(ROOT / name):
                raise RuntimeError(f"Shared cache provenance changed: {name}")
        for name in ("pairs.jsonl", "candidates.jsonl"):
            if sha(ROOT / name) != self.precision["inputs"][name]:
                raise RuntimeError(f"Qualified manifest changed: {name}")
        excluded = set(self.precision["excluded_pair_ids"])
        self.pairs = [p for p in lines("pairs.jsonl") if p["pair_id"] not in excluded]
        self.candidates = {c["candidate_id"]: c for c in lines("candidates.jsonl")}
        self.candidate_rows = {cid: i for i, cid in enumerate(self.index["candidate_ids"])}
        self.current_rows = self.index["state_to_index"]
        self.condition_rows = self.index["candidate_to_condition"]
        self.tasks = self.index["tasks"]
        self.device = "cpu"
        if load_cache:
            if json.loads((ROOT / "cache_status.json").read_text())["status"] != "passed":
                raise RuntimeError("Shared cache and final freezing checks have not passed")
            with h5py.File(ROOT / "shared_cache.h5", "r") as h:
                if not h["future_done"][:].all() or not h["current_done"][:].all():
                    raise RuntimeError("Cache completion bits missing")
                self.current = torch.from_numpy(h["current_features"][:])
                self.future = torch.from_numpy(h["future_features"][:])
                self.raw_actions = h["raw_actions"][:]
                self.native_value = h["native_value"][:]
            if not torch.isfinite(self.current).all() or not torch.isfinite(self.future).all():
                raise RuntimeError("Nonfinite shared features")

    def partition(self, pool, split):
        if split == "fit":
            pairs = [p for p in self.pairs if p["split"] == "train" and not is_validation(p["association_group"])]
        elif split == "validation":
            pairs = [p for p in self.pairs if p["split"] == "train" and is_validation(p["association_group"])]
        elif split == "eval":
            pairs = [p for p in self.pairs if p["split"] == "eval"]
        else:
            raise ValueError(split)
        if pool == "wrist_tilt_holdout":
            family = self.protocol["shortcut_checks"]["cross_family"]["family"]
            if split in ("fit", "validation"):
                pairs = [p for p in pairs if family not in p["families1"] and family not in p["families2"]]
            else:
                pairs = [p for p in pairs if len(p["families1"]) == len(p["families2"]) == 1
                         and (p["families1"] == [family] or p["families2"] == [family])]
        elif pool != "primary":
            raise ValueError(pool)
        return sorted(pairs, key=lambda p: p["pair_id"])

    def prepare_actions(self, fit_pairs):
        ids = sorted({p[key] for p in fit_pairs for key in ("candidate1", "candidate2")})
        fit = self.raw_actions[[self.candidate_rows[cid] for cid in ids]].reshape(-1, 7)
        self.action_mean, self.action_std = fit.mean(0), np.maximum(fit.std(0), 1e-8)
        self.actions = torch.from_numpy(((self.raw_actions - self.action_mean) / self.action_std).astype(np.float32)).to(self.device)

    def to(self, device):
        self.device = device
        self.current, self.future = self.current.to(device), self.future.to(device)
        return self

    def batch(self, pairs, swap=None, action=False):
        left = [p["candidate1"] for p in pairs]
        right = [p["candidate2"] for p in pairs]
        if swap is not None:
            for i, exchange in enumerate(swap):
                if exchange:
                    left[i], right[i] = right[i], left[i]
        current = self.current[[self.current_rows[p["state_id"]] for p in pairs]]
        task = torch.tensor([self.tasks[p["task"]] for p in pairs], device=self.device)
        if action:
            first = self.actions[[self.candidate_rows[cid] for cid in left]]
            second = self.actions[[self.candidate_rows[cid] for cid in right]]
        else:
            first = self.future[[self.condition_rows[cid] for cid in left]]
            second = self.future[[self.condition_rows[cid] for cid in right]]
        labels1 = torch.tensor([self.candidates[cid]["success"] for cid in left], dtype=torch.float32, device=self.device)
        labels2 = torch.tensor([self.candidates[cid]["success"] for cid in right], dtype=torch.float32, device=self.device)
        return (current, task, first, second), (labels1, labels2)

    def candidate_batch(self, ids, action=False):
        current = self.current[[self.current_rows[self.candidates[cid]["state_id"]] for cid in ids]]
        task = torch.tensor([self.tasks[self.candidates[cid]["task"]] for cid in ids], device=self.device)
        future = (self.actions[[self.candidate_rows[cid] for cid in ids]] if action else
                  self.future[[self.condition_rows[cid] for cid in ids]])
        return current, task, future


class PairStream:
    def __init__(self, pairs):
        nested = defaultdict(lambda: defaultdict(list))
        for p in pairs:
            nested[p["association_group"]][p["state_id"]].append(p)
        self.groups = sorted(nested)
        self.states = {group: sorted(nested[group]) for group in self.groups}
        self.pairs = nested

    def sample(self, batch_size):
        batch = []
        for _ in range(batch_size):
            group = self.groups[np.random.randint(len(self.groups))]
            state = self.states[group][np.random.randint(len(self.states[group]))]
            choices = self.pairs[group][state]
            batch.append(choices[np.random.randint(len(choices))])
        return batch, np.random.rand(batch_size) < 0.5


def partition_report(data):
    report = {}
    for pool in ("primary", "wrist_tilt_holdout"):
        report[pool] = {}
        for split in ("fit", "validation", "eval"):
            pairs = data.partition(pool, split)
            ids = {p[key] for p in pairs for key in ("candidate1", "candidate2")}
            report[pool][split] = {
                "pairs": len(pairs), "groups": len({p["association_group"] for p in pairs}),
                "states": len({p["state_id"] for p in pairs}), "candidates": len(ids),
                "mixed_pairs": sum(p["outcome"] == "mixed" for p in pairs),
                "tasks": len({p["task"] for p in pairs}),
                "group_ids": sorted({p["association_group"] for p in pairs}),
            }
        fit, evaluation = report[pool]["fit"], report[pool]["eval"]
        required = data.protocol["shortcut_checks"]["cross_family"]["minimum"]
        gates = {
            key: (fit if key.startswith("train_") else evaluation)[key.split("_", 1)[1]] >= value
            for key, value in required.items()
        }
        report[pool]["qualification"] = gates
        report[pool]["status"] = "qualified" if all(gates.values()) else "stopped_insufficient_pairs"
        if set(fit["group_ids"]) & set(evaluation["group_ids"]):
            raise RuntimeError("Fitting/eval group leakage")
        if set(fit["group_ids"]) & set(report[pool]["validation"]["group_ids"]):
            raise RuntimeError("Fitting/internal-validation group leakage")
    dump("readout_partitions.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(partition_report(ConsequenceData(load_cache=False)), indent=2))
