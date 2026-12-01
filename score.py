"""E3 and E4: matched frozen-generator RGB routes and trained real-RGB controls."""
import argparse
from dataclasses import asdict
import json
import re
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from common import STORE, dump, log, sha, version
from metrics import pair_table, report
from model import Config, Scorer
from train import atomic_save, sampler_weights, seed_all, state_to_device


class RGBQueries(Dataset):
    def __init__(self, path, rows, indices, future):
        self.rows, self.indices = rows, indices
        self.current = np.load(path / "current.npy", mmap_mode="r")
        self.future = np.load(path / (future + ".npy"), mmap_mode="r")
        with np.load(path / "conditions.npz") as z:
            self.conditions = {key: z[key] for key in z.files}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        return {
            "current": torch.from_numpy(self.current[idx].copy()).float() / 255,
            "future": torch.from_numpy(self.future[idx].copy()).float() / 255,
            "actions": torch.from_numpy(self.conditions["actions"][idx]),
            "proprio": torch.from_numpy(self.conditions["proprio"][idx]),
            "language": torch.from_numpy(self.conditions["language"][idx]),
            "failure": torch.tensor(self.rows[idx]["failure"], dtype=torch.float32),
            "index": torch.tensor(idx),
        }


@torch.inference_mode()
def predict(model, dataset, overrides=None):
    model.eval()
    values, times = [], []
    loader = DataLoader(dataset, batch_size=16, num_workers=0)
    torch.cuda.synchronize()
    started = time.monotonic()
    for raw in loader:
        if overrides is not None:
            raw["future"] = overrides(raw)
        b = state_to_device(raw, torch.device("cuda:0"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(b["current"], b["proprio"], b["language"], b["actions"], b["future"])
        values.extend(output.float().sigmoid().cpu().numpy().tolist())
    torch.cuda.synchronize()
    return np.asarray(values), (time.monotonic() - started) * 1000 / len(dataset)


def interventions(model, dataset, rows):
    values = {}
    baseline, _ = predict(model, dataset)
    values["original"] = baseline
    values["copy_current"], _ = predict(model, dataset, lambda b: b["current"])
    evaluation = dataset.indices
    reverse = {idx: i for i, idx in enumerate(evaluation)}
    all_future = np.stack([dataset.future[idx] for idx in evaluation])
    # Pair interventions repeat a success for each pair only at evaluation;
    # source averaging prevents accidental training reweighting.
    paired_rows, fixed, swapped = [], [], []
    for pair_number, (_, success, failure) in enumerate(pair_table(rows)):
        if success in reverse and failure in reverse:
            for a, b in ((success, failure), (failure, success)):
                paired_rows.append({**rows[a], "pair_keys": [f"intervention_pair_{pair_number}"]})
                fixed.append(a)
                swapped.append(b)
    pair_dataset = RGBQueries(dataset_path(dataset), rows, fixed,
                              "real" if model.group == "R" else "predicted")
    swap_iterator = iter(swapped)

    def swap(raw):
        ids = [next(swap_iterator) for _ in raw["index"]]
        return torch.from_numpy(np.stack([dataset.future[i] for i in ids]).copy()).float() / 255

    pair_original, _ = predict(model, pair_dataset)
    pair_swapped, _ = predict(model, pair_dataset, swap)
    # Grouped shuffle: same task, nearest query-time bin, cyclic derangement.
    mapping = {}
    groups = {}
    for i, idx in enumerate(evaluation):
        r = rows[idx]
        groups.setdefault((r["task"], r["t"] // 16), []).append(i)
    for ids in groups.values():
        ordered = sorted(ids)
        for a, b in zip(ordered, ordered[1:] + ordered[:1]):
            mapping[evaluation[a]] = evaluation[b]

    def shuffle(raw):
        ids = [mapping[int(i)] for i in raw["index"]]
        return torch.from_numpy(np.stack([dataset.future[i] for i in ids]).copy()).float() / 255

    values["shuffled_future"], _ = predict(model, dataset, shuffle)
    external_action_invariance = None
    if model.group in ("V", "R"):
        raw = next(iter(DataLoader(dataset, batch_size=8)))
        b = state_to_device(raw, torch.device("cuda:0"))
        a = model(b["current"], b["proprio"], b["language"], b["actions"], b["future"])
        z = model(b["current"], b["proprio"], b["language"], b["actions"] * -100 + 7, b["future"])
        external_action_invariance = float((a - z).abs().max())
        if external_action_invariance != 0:
            raise RuntimeError("V/R has hidden action path")
    eval_rows = [rows[i] for i in evaluation]
    return {
        "metrics": report(eval_rows, values, {
            "copy-original": ("copy_current", "original"),
            "shuffle-original": ("shuffled_future", "original")}),
        "pair_swap": {
            "row_count": len(fixed), "pairs": len(fixed) // 2,
            "mean_abs_score_change": float(np.mean(np.abs(pair_swapped - pair_original))),
            "failure_score_mean_change": float(np.mean((pair_swapped - pair_original)[
                np.asarray([r["failure"] for r in paired_rows]) == 1])),
            "success_score_mean_change": float(np.mean((pair_swapped - pair_original)[
                np.asarray([r["failure"] for r in paired_rows]) == 0])),
            "paired_metrics": report(paired_rows, {"original": pair_original, "swapped": pair_swapped},
                                     {"swapped-original": ("swapped", "original")}),
            "note": "pair-weighted score intervention; not evidence of physical understanding",
        },
        "V_external_action_max_logit_change": external_action_invariance,
        "shuffle_singleton_count": sum(len(v) == 1 for v in groups.values()),
        "interpretation": "input dependence only; interventions may be outside training distribution",
    }


def dataset_path(dataset):
    return __import__("pathlib").Path(dataset.current.filename).parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generator-seed", type=int, default=195)
    p.add_argument("--seeds", nargs="+", type=int, default=[195, 196, 197])
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--encode-future", action="store_true")
    p.add_argument("--cache-tag", default="")
    p.add_argument("--cache-path", type=Path)
    p.add_argument("--output-root", type=Path)
    args = p.parse_args()
    if args.cache_tag and not re.fullmatch(r"[A-Za-z0-9_]+", args.cache_tag):
        raise ValueError("Invalid experiment tag")
    torch.set_num_threads(4)
    manifest = json.loads((STORE / "manifest.json").read_text())
    rows = manifest["queries"]
    suffix = "_" + args.cache_tag if args.cache_tag else ""
    path = args.cache_path or STORE / (f"rgb_{args.generator_seed}" + suffix)
    cache = json.loads((path / "cache.json").read_text())
    if cache["manifest_sha256"] != sha(STORE / "manifest.json"):
        raise RuntimeError("RGB cache and manifest mismatch")
    for file, digest in cache["files"].items():
        if sha(file) != digest:
            raise RuntimeError("RGB cache corrupted")
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    evaluate = [i for i, r in enumerate(rows) if r["split"] == "eval"]
    cfg = Config(width=192, encoder_layers=2, decoder_layers=2)
    train_rows = [rows[i] for i in train]
    # Each independent source has equal total sampling mass; unique query rows
    # avoid duplicated nominal successes obtaining artificial training weight.
    counts = {}
    for r in train_rows:
        k = (r["task"], r["source_demo_id"])
        counts[k] = counts.get(k, 0) + 1
    weights = torch.tensor([1 / counts[(r["task"], r["source_demo_id"])] for r in train_rows], dtype=torch.double)
    output_folder = "scores_encoded" if args.encode_future else "scores"
    output_report = "e3_encoded.json" if args.encode_future else "e3.json"
    if suffix:
        output_folder += suffix
        output_report = output_report.removesuffix(".json") + suffix + ".json"
    all_results, score_arrays = {}, {}
    for seed in args.seeds:
        seed_all(seed)
        template = Scorer("H", cfg).state_dict()
        generator = torch.Generator().manual_seed(seed)
        index_stream = torch.multinomial(weights, args.steps * args.batch, True, generator=generator).tolist()
        scores, details = {}, {}
        for group in ("D", "H", "V", "R"):
            subprocess.run(["nvidia-smi"], check=True)
            free, _ = torch.cuda.mem_get_info()
            if free < 4 * 2**30:
                raise RuntimeError("Insufficient free memory for scoring; existing processes left untouched")
            name = f"{group}_{seed}"
            out = (args.output_root or STORE / output_folder) / name
            if args.encode_future and group == "D":
                out = STORE / "scores" / name
            if (args.cache_tag or args.output_root) and group == "R":
                out = STORE / ("scores_encoded" if args.encode_future else "scores") / name
            out.mkdir(parents=True, exist_ok=True)
            existing = out / "result.json"
            existing_scores = out / "eval_scores.npy"
            if existing.exists() and existing_scores.exists():
                state = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
                if (asdict(Config(**state["config"])) != asdict(cfg) or state["group"] != group
                        or state["seed"] != seed or state["step"] != args.steps
                        or state.get("encode_future", False) != (args.encode_future and group != "D")
                        or (group not in ("D", "R") and state["cache"]["checkpoint_sha256"] != cache["checkpoint_sha256"])
                        or state["cache"]["manifest_sha256"] != cache["manifest_sha256"]):
                    raise RuntimeError("Existing scorer protocol mismatch")
                old_files = {Path(k).name: v for k, v in state["cache"]["files"].items()}
                new_files = {Path(k).name: v for k, v in cache["files"].items()}
                required_files = ["current.npy"]
                if group != "D":
                    required_files.append("real.npy" if group == "R" else "predicted.npy")
                for key in required_files:
                    if old_files[key] != new_files[key]:
                        raise RuntimeError("Reused scorer RGB inputs differ")
                old_path = Path(next(iter(state["cache"]["files"]))).parent / "conditions.npz"
                with np.load(old_path) as old_conditions, np.load(path / "conditions.npz") as new_conditions:
                    if set(old_conditions.files) != set(new_conditions.files) or any(
                            not np.array_equal(old_conditions[k], new_conditions[k]) for k in old_conditions.files):
                        raise RuntimeError("Reused scorer conditions differ")
                details[group] = json.loads(existing.read_text())
                scores[group] = np.load(existing_scores)
                if scores[group].shape != (len(evaluate),) or not np.isfinite(scores[group]).all():
                    raise RuntimeError("Existing scorer predictions invalid")
                log("scorer_reuse_verified", group=group, seed=seed,
                    result_sha256=sha(existing), scores_sha256=sha(existing_scores))
                continue
            seed_all(seed)
            model = Scorer(group, cfg, encode_future=args.encode_future).cuda()
            initial = model.state_dict()
            model.load_state_dict({k: template[k] if k in template and template[k].shape == v.shape else v
                                   for k, v in initial.items()})
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
            ds = RGBQueries(path, rows, train, "real" if group == "R" else "predicted")
            loader = DataLoader(ds, batch_size=args.batch, sampler=index_stream, num_workers=0)
            torch.cuda.reset_peak_memory_stats()
            started, curve = time.monotonic(), []
            model.train()
            for step, raw in enumerate(loader, 1):
                b = state_to_device(raw, torch.device("cuda:0"))
                optimizer.zero_grad(set_to_none=True)
                for g in optimizer.param_groups:
                    g["lr"] = 1e-4 * min(step / 50, 1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(b["current"], b["proprio"], b["language"], b["actions"], b["future"])
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, b["failure"])
                loss.backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1)
                if not torch.isfinite(norm):
                    raise RuntimeError("Nonfinite scorer gradient")
                optimizer.step()
                if step % 100 == 0:
                    record = {"step": step, "loss": float(loss.detach()), "seconds": time.monotonic() - started}
                    curve.append(record)
                    log("scorer_update", group=group, seed=seed, **record)
            torch.cuda.synchronize()
            seconds = time.monotonic() - started
            ev_ds = RGBQueries(path, rows, evaluate, "real" if group == "R" else "predicted")
            scores[group], latency = predict(model, ev_ds)
            detail = {
                "parameters": sum(p.numel() for p in model.parameters()), "steps": args.steps,
                "training_seconds": seconds, "inference_ms_per_query": latency,
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
                "input_context_tokens": 394 + (16 if group in ("D", "H") else 0) + (392 if group != "D" else 0),
                "curve": curve,
            }
            atomic_save(out / "model.pt", {"model": model.state_dict(), "config": asdict(cfg),
                                         "group": group, "step": args.steps, "seed": seed,
                                         "encode_future": args.encode_future,
                                         "cache": cache, "code": version()})
            if group != "D":
                detail["mechanism"] = interventions(model, ev_ds, rows)
            details[group] = detail
            dump(out / "result.json", detail)
            np.save(out / "eval_scores.npy", scores[group])
            log("scorer_complete", group=group, seed=seed, seconds=seconds)
            del model, optimizer
            torch.cuda.empty_cache()
        result = report([rows[i] for i in evaluate], scores, {
            "H-D": ("H", "D"), "V-H": ("V", "H"), "V-D": ("V", "D"), "R-V": ("R", "V")})
        result["details"] = details
        all_results[str(seed)] = result
        dump((args.output_root or STORE / output_folder) / f"seed_{seed}.json", result)
        score_arrays[str(seed)] = scores
        dump((args.output_root / "scores.json" if args.output_root else STORE / output_report), {
            "encode_future": args.encode_future,
            "status": "partial" if seed != args.seeds[-1] else "complete",
            "generator_seed": args.generator_seed, "generator_checkpoint": cache["checkpoint_sha256"],
            "scorer_seeds": all_results, "protocol": "same frozen generator; independent RGB re-encoding; R trained on real RGB",
            "CI_scope": "source sampling conditional on each fitted model; seed results listed separately",
            "train_sources": len(counts), "test_consumed": False})


if __name__ == "__main__":
    main()
