"""Reuse the audited candidate pool and partitions without touching formal test."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from common import dump, sha
from consequence_data import ConsequenceData
from consequence_storage import ROOT as PREVIOUS

PROTOCOL = Path(__file__).with_name("evidence_protocol.yaml")
CFG = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
ROOT = Path(CFG["output_root"])


def record(name, value):
    dump(ROOT / name, value)


class EvidenceData(ConsequenceData):
    def __init__(self, name, device="cpu"):
        super().__init__(load_cache=False)
        self.method = name
        self.device = device
        if name == "vae_dual":
            with h5py.File(PREVIOUS / "shared_cache.h5", "r") as h:
                self.current = torch.from_numpy(h["current_features"][:])
                self.future = torch.from_numpy(h["future_features"][:])
                self.native_value = h["native_value"][:]
        else:
            status = json.loads((ROOT / "encoder_cache.json").read_text())
            if status["status"] != "passed":
                raise RuntimeError("DINO cache incomplete")
            self.current = torch.from_numpy(np.load(ROOT / "current.npy", mmap_mode="c"))
            kind = "real" if name == "dino_real_dual" else "predicted"
            self.future = torch.from_numpy(np.load(ROOT / f"{kind}.npy", mmap_mode="c"))
            if kind == "real":
                self.condition_rows = self.candidate_rows

    def batch(self, pairs, swap=None, action=False):
        inputs, labels = super().batch(pairs, swap, action)
        return tuple(t.to(self.device) for t in inputs), tuple(t.to(self.device) for t in labels)

    def candidate_batch(self, ids, action=False):
        return tuple(t.to(self.device) for t in super().candidate_batch(ids, action))

    def to(self, device):
        # Keep the shared 5 GiB cache in host RAM and transfer only each microbatch.
        self.device = device
        return self


def audit_inputs():
    data = ConsequenceData(load_cache=False)
    cache = json.loads((PREVIOUS / "cache_status.json").read_text())
    if sha(PREVIOUS / "shared_cache.h5") != cache["shared_cache_sha256"]:
        raise RuntimeError("Audited Cosmos/VAE cache changed")
    splits = {}
    for split in ("fit", "validation", "eval"):
        pairs = data.partition("primary", split)
        splits[split] = dict(groups=sorted({p["association_group"] for p in pairs}),
                             pairs=len(pairs), states=len({p["state_id"] for p in pairs}),
                             candidates=len({p[k] for p in pairs for k in ("candidate1", "candidate2")}))
    if [len(splits[s]["groups"]) for s in splits] != [16, 7, 17]:
        raise RuntimeError("Established partition changed")
    sets = [set(v["groups"]) for v in splits.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise RuntimeError("Association group leakage")
    with h5py.File(PREVIOUS / "shared_cache.h5", "r") as h:
        shapes = {key: list(h[key].shape) for key in h}
        if not h["future_done"][:].all() or not h["current_done"][:].all():
            raise RuntimeError("Previous cache incomplete")
    record("inputs.json", dict(status="passed", partitions=splits, old_cache_shapes=shapes,
                               previous_cache_sha256=cache["shared_cache_sha256"],
                               manifests={name: sha(PREVIOUS / name) for name in
                                          ("candidates.jsonl", "pairs.jsonl", "cache_index.json", "model_input_precision.json")},
                               formal_test_opened=False))
    return data
