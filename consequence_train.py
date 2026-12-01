"""Train-only invariants, exact restoration smoke, and fixed-budget formal runs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
import h5py
from PIL import Image

from consequence_data import ConsequenceData, PairStream, partition_report
from consequence_readouts import ConsequenceReadout, MAIN_NAMES, ACTION, SINGLE, MATCHED, supervision
from consequence_storage import ROOT, dump
from common import sha

NAMES = (*MAIN_NAMES, ACTION)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


def gpu_entry():
    subprocess.run(["nvidia-smi"], check=True)
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    if not device.isdigit():
        raise RuntimeError("Exactly one physical GPU must be explicitly bound")
    pids = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    memory = int(subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
    if pids or memory > 100:
        raise SystemExit(75)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return device


def structural_checks():
    torch.set_num_threads(4)
    seed_everything(195)
    current = torch.randn(1, 2, 196, 16)
    first = torch.randn_like(current)
    second = torch.randn_like(current)
    task = torch.tensor([0])
    baseline_common, counts, checks = None, {}, {}
    for name in NAMES:
        seed_everything(195)
        model = ConsequenceReadout(name).eval()
        common = {key: value.detach().clone() for key, value in model.state_dict().items()
                  if key.startswith(("image_projection.", "task_embedding.", "camera_embedding.",
                                     "role_embedding.", "blocks.", "value_output.")) or key == "value_query"}
        if baseline_common is None:
            baseline_common = common
        elif not equal_tree(common, baseline_common):
            raise RuntimeError("Common modules do not have corresponding same-seed initialization")
        own1, own2 = (torch.randn(1, 16, 7), torch.randn(1, 16, 7)) if name == ACTION else (first, second)
        with torch.no_grad():
            v1, v2, preference = model(current, task, own1, own2)
            changed_v1 = model(current, task, own1, own2 + 0.7)[0]
            changed_v2 = model(current, task, own1 - 0.7, own2)[1]
            reversed_preference = model.joint_preference(current, task, own2, own1)
            identical_preference = model.joint_preference(current, task, own1, own1)
            independent = model.independent_value(current, task, own1)
            residuals = {
                "v1_other_candidate_change": float((changed_v1 - v1).abs().max()),
                "v2_other_candidate_change": float((changed_v2 - v2).abs().max()),
                "independent_api_difference": float((independent - v1).abs().max()),
                "swap_residual": float((preference + reversed_preference).abs().max()),
                "identical_residual": float(identical_preference.abs().max()),
            }
        if any(value != 0 for value in residuals.values()):
            raise RuntimeError(f"Branch isolation or antisymmetry failed: {name}: {residuals}")
        model.train()
        loss, _ = supervision(model(current, task, own1, own2), torch.ones(1), torch.zeros(1))
        loss.backward()
        ineffective = [key for key, p in model.named_parameters()
                       if p.grad is None or not torch.isfinite(p.grad).all() or not torch.any(p.grad != 0)]
        if ineffective:
            raise RuntimeError(f"Nonfinite/ineffective trainable parameter tensors: {name}: {ineffective}")
        with torch.no_grad():
            same_outcome_loss, same_outcome = supervision(
                model(current, task, own1, own2), torch.ones(1), torch.ones(1))
            if not torch.isfinite(same_outcome_loss) or float(same_outcome["rank_loss"]) != 0:
                raise RuntimeError("Same-outcome batch incorrectly receives ranking supervision")
            if name == MATCHED:
                _, relation1 = model.relation(current, first)
                altered = first.clone()
                altered[:, 1] += 1
                _, relation2 = model.relation(current, altered)
                if not torch.equal(relation1[:, 0], relation2[:, 0]):
                    raise RuntimeError("Matching leaked information across cameras")
                model.match_query.weight.fill_(1 / 16)
                model.null_key.fill_(1e6)
                _, null_relation = model.relation(torch.ones_like(current), first)
                if torch.any(null_relation[..., 48:50] != 0) or torch.any(null_relation[..., -1] != 1):
                    raise RuntimeError("Null-only matching must have zero expected displacement")
        counts[name] = sum(p.numel() for p in model.parameters())
        checks[name] = {**residuals, "all_parameter_tensors_have_finite_nonzero_gradients": True,
                        "common_initialization": "exact", "same_outcome_rank_loss": 0,
                        "matching_camera_isolation": "exact" if name == MATCHED else "not_applicable"}
        del model
    ratio = max(counts.values()) / min(counts.values())
    if ratio > 1.05:
        raise RuntimeError(f"Trainable parameter ratio exceeds preregistered target: {ratio}")
    dump("readout_implementation.json", {
        "status": "passed", "CPU_structural_check_only_not_real_data_smoke": True,
        "parameter_counts": counts, "max_parameter_ratio": ratio, "checks": checks,
        "code_sha256": sha(Path("consequence_readouts.py")), "seed": 195,
    })
    print(json.dumps({"parameter_counts": counts, "ratio": ratio, "checks": checks}, indent=2), flush=True)


def make_optimizer(model, protocol):
    cfg = protocol["training"]["optimizer"]
    return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                             betas=cfg["betas"], eps=cfg["eps"], foreach=False)


def step(model, optimizer, data, pairs, swaps, action):
    model.train()
    inputs, labels = data.batch(pairs, swaps, action)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, components = supervision(model(*inputs), *labels)
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite training loss")
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("Nonfinite readout gradients")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss), {key: float(value) for key, value in components.items()}, float(norm)


def save_checkpoint(path, model, optimizer, completed, metadata):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": completed,
                "rng": rng_state(), "metadata": metadata}, tmp)
    tmp.replace(path)


def load_checkpoint(path, model, optimizer, metadata):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["metadata"] != metadata:
        raise RuntimeError("Resume checkpoint uses a different fixed protocol or run")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"])
    return state["step"]


def metadata(data, name, pool, seed, stage):
    return {
        "name": name, "pool": pool, "seed": seed, "stage": stage,
        "protocol_sha256": sha("consequence_protocol.yaml"),
        "readout_code_sha256": sha("consequence_readouts.py"),
        "data_code_sha256": sha("consequence_data.py"),
        "training_code_sha256": sha(Path(__file__)),
        "cache_index_sha256": sha(ROOT / "cache_index.json"),
        "torch_version": torch.__version__,
    }


def fixed_loss(model, data, pairs, action):
    inputs, labels = data.batch(pairs, action=action)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = supervision(model(*inputs), *labels)
    return float(loss)


def smoke():
    device = gpu_entry()
    implementation = json.loads((ROOT / "readout_implementation.json").read_text())
    if implementation["status"] != "passed" or implementation["code_sha256"] != sha("consequence_readouts.py"):
        raise RuntimeError("Structural implementation checks have not passed for current code")
    data = ConsequenceData().to("cuda")
    if sha(ROOT / "shared_cache.h5") != json.loads((ROOT / "cache_status.json").read_text())["shared_cache_sha256"]:
        raise RuntimeError("Shared cache content hash changed")
    probe = json.loads((ROOT / "encoder_validation.json").read_text())
    probe_state = data.candidates[probe["candidate_id"]]["state_id"]
    expected_features = torch.from_numpy(np.load(ROOT / "encoder_probe_train.npy"))
    expected_features = expected_features.permute(0, 2, 3, 1).reshape(2, 196, 16)
    if not torch.equal(data.current[data.current_rows[probe_state]].cpu(), expected_features):
        raise RuntimeError("Cached current features differ from independent pure-RGB probe")
    actual_interface = json.loads((ROOT / "interface_validation.json").read_text())
    with h5py.File(ROOT / "shared_cache.h5", "r") as h:
        for number, pair in enumerate(actual_interface["pairs"]):
            for side, key in (("candidate1", "first"), ("candidate2", "second")):
                image = np.asarray(Image.open(ROOT / f"interface_pair{number}_{side}.png").convert("RGB"))
                expected = np.stack((image[:, :224], image[:, 224:]))
                cid = pair[key]["candidate_id"]
                if not np.array_equal(h["future_rgb"][data.condition_rows[cid]], expected):
                    raise RuntimeError("Cached candidate RGB differs from independent verified interface")
    partitions = partition_report(data)
    if partitions["primary"]["status"] != "qualified":
        raise RuntimeError("Effective fitting partition does not meet fixed support thresholds")
    fit = data.partition("primary", "fit")
    fixed = [p for p in fit if p["outcome"] == "mixed"][:16]
    data.prepare_actions(fit)
    if data.current.requires_grad or data.future.requires_grad:
        raise RuntimeError("Cached frozen feature tensors must be detached")
    results = {}
    for name in NAMES:
        seed_everything(195)
        model = ConsequenceReadout(name).cuda()
        optimizer = make_optimizer(model, data.protocol)
        info = metadata(data, name, "primary", 195, "smoke")
        run_dir = ROOT / "smoke" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = run_dir / "checkpoint.pt"
        action = name == ACTION
        initial = fixed_loss(model, data, fixed, action)
        started = time.monotonic()
        for completed in range(20):
            loss, _, norm = step(model, optimizer, data, fixed, np.random.rand(16) < 0.5, action)
            if completed == 0:
                ineffective = [key for key, p in model.named_parameters()
                               if p.grad is None or not torch.isfinite(p.grad).all() or not torch.any(p.grad != 0)]
                if ineffective:
                    raise RuntimeError(f"Smoke ineffective readout tensors: {name}: {ineffective}")
        save_checkpoint(checkpoint, model, optimizer, 20, info)
        reference_swaps = np.random.rand(16) < 0.5
        reference_loss, _, _ = step(model, optimizer, data, fixed, reference_swaps, action)
        reference_parameters = copy.deepcopy(model.state_dict())
        reference_optimizer = copy.deepcopy(optimizer.state_dict())
        reference_draws = (random.random(), np.random.rand(4), torch.rand(4), torch.rand(4, device="cuda"))
        restored_step = load_checkpoint(checkpoint, model, optimizer, info)
        restored_swaps = np.random.rand(16) < 0.5
        restored_loss, _, _ = step(model, optimizer, data, fixed, restored_swaps, action)
        restored_draws = (random.random(), np.random.rand(4), torch.rand(4), torch.rand(4, device="cuda"))
        if (restored_step != 20 or not np.array_equal(reference_swaps, restored_swaps)
                or reference_loss != restored_loss or not equal_tree(reference_parameters, model.state_dict())
                or not equal_tree(reference_optimizer, optimizer.state_dict())
                or not equal_tree(reference_draws, restored_draws)):
            raise RuntimeError(f"Exact next-step model/optimizer/all-RNG restoration failed: {name}")
        del reference_parameters, reference_optimizer
        for completed in range(21, 40):
            loss, _, norm = step(model, optimizer, data, fixed, np.random.rand(16) < 0.5, action)
        final = fixed_loss(model, data, fixed, action)
        if not np.isfinite(final) or final >= initial:
            raise RuntimeError(f"Fixed train-only smoke batch did not learn: {name}: {initial} -> {final}")
        inputs, _ = data.batch(fixed[:2], action=action)
        current, task, first, second = inputs
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            v1, v2, d = model(*inputs)
            changed1 = model(current, task, first, second + 0.5)[0]
            changed2 = model(current, task, first + 0.5, second)[1]
            inverse = model.joint_preference(current, task, second, first)
            equal = model.joint_preference(current, task, first, first)
        residuals = {"v1_other_change": float((v1 - changed1).abs().max()),
                     "v2_other_change": float((v2 - changed2).abs().max()),
                     "swap": float((d + inverse).abs().max()), "equal": float(equal.abs().max())}
        if any(v != 0 for v in residuals.values()):
            raise RuntimeError(f"Real-cache branch checks failed: {name}: {residuals}")
        save_checkpoint(checkpoint, model, optimizer, 40, info)
        results[name] = {
            "initial_fixed_train_loss": initial, "final_fixed_train_loss": final,
            "steps": 40, "all_parameter_tensors_effective": True,
            "exact_model_optimizer_step_and_all_four_RNG_restore": True,
            "residuals": residuals, "seconds": time.monotonic() - started,
            "checkpoint_sha256": sha(checkpoint),
        }
        print(json.dumps({"smoke": name, **results[name]}), flush=True)
        del model, optimizer
        torch.cuda.empty_cache()
    dump("smoke.json", {
        "status": "passed", "seed": 195, "train_only": True, "models": results,
        "data_cache_sha256": sha(ROOT / "cache_index.json"), "implementation_sha256": sha("consequence_readouts.py"),
        "training_code_sha256": sha(Path(__file__)), "protocol_sha256": sha("consequence_protocol.yaml"),
        "double_freeze": json.loads((ROOT / "cache_status.json").read_text())["freeze"],
        "cache_checks": "full_content_hash_current_features_equal_independent_probe_four_future_RGB_equal_interface",
        "formal_initialization": "fresh_not_smoke_checkpoint",
        "CUDA_VISIBLE_DEVICES": device, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    })


def schedule(data, pool, seed, fit):
    path = ROOT / f"schedule_{pool}_{seed}.npz"
    previous = np.random.get_state()
    np.random.seed(seed)
    stream = PairStream(fit)
    rows = {p["pair_id"]: i for i, p in enumerate(fit)}
    selection, swaps = [], []
    for _ in range(data.protocol["training"]["steps"]):
        batch, exchange = stream.sample(data.protocol["training"]["batch_pairs"])
        selection.append([rows[p["pair_id"]] for p in batch])
        swaps.append(exchange)
    np.random.set_state(previous)
    selected = np.asarray(selection, dtype=np.int32)
    exchanged = np.asarray(swaps, dtype=np.bool_)
    if path.exists():
        with np.load(path) as old:
            if not np.array_equal(old["pairs"], selected) or not np.array_equal(old["swaps"], exchanged):
                raise RuntimeError("Existing common pair stream differs from frozen schedule")
    else:
        np.savez_compressed(path, pairs=selected, swaps=exchanged)
    return selected, exchanged, sha(path)


def train():
    device = gpu_entry()
    record = json.loads((ROOT / "smoke.json").read_text())
    if (record["status"] != "passed" or record["implementation_sha256"] != sha("consequence_readouts.py")
            or record["training_code_sha256"] != sha(Path(__file__))
            or record["protocol_sha256"] != sha("consequence_protocol.yaml")):
        raise RuntimeError("Full smoke must pass for this exact training implementation")
    data = ConsequenceData().to("cuda")
    partitions = partition_report(data)
    results = json.loads((ROOT / "training.json").read_text()) if (ROOT / "training.json").exists() else {}
    total_steps = data.protocol["training"]["steps"]
    for pool in ("primary", "wrist_tilt_holdout"):
        if partitions[pool]["status"] != "qualified":
            results[pool] = {"status": "stopped_insufficient_pairs", "support": partitions[pool]}
            dump("training.json", results)
            continue
        fit = data.partition(pool, "fit")
        validation = data.partition(pool, "validation")
        data.prepare_actions(fit)
        for seed in data.protocol["training"]["seeds"]:
            selected, swaps, schedule_hash = schedule(data, pool, seed, fit)
            for name in NAMES:
                subprocess.run(["nvidia-smi"], check=True)
                seed_everything(seed)
                model = ConsequenceReadout(name).cuda()
                optimizer = make_optimizer(model, data.protocol)
                info = {**metadata(data, name, pool, seed, "formal"), "schedule_sha256": schedule_hash}
                run_key = f"{pool}/{name}/{seed}"
                run_dir = ROOT / "runs" / pool / name / str(seed)
                run_dir.mkdir(parents=True, exist_ok=True)
                checkpoint = run_dir / "checkpoint.pt"
                completed = load_checkpoint(checkpoint, model, optimizer, info) if checkpoint.exists() else 0
                if completed == total_steps and (run_dir / "run.json").exists():
                    results[run_key] = json.loads((run_dir / "run.json").read_text())
                    del model, optimizer
                    torch.cuda.empty_cache()
                    continue
                torch.cuda.reset_peak_memory_stats()
                started = time.monotonic()
                resumed_from = completed
                action = name == ACTION
                log_path = run_dir / "train.jsonl"
                for step_index in range(completed, total_steps):
                    batch = [fit[i] for i in selected[step_index]]
                    loss, components, norm = step(model, optimizer, data, batch, swaps[step_index], action)
                    if (step_index + 1) % 100 == 0:
                        event = {"step": step_index + 1, "loss": loss, **components, "gradient_norm": norm,
                                 "seconds_this_session": time.monotonic() - started}
                        with log_path.open("a") as log:
                            log.write(json.dumps(event) + "\n")
                        print(json.dumps({"run": run_key, **event}), flush=True)
                    if (step_index + 1) % 500 == 0:
                        save_checkpoint(checkpoint, model, optimizer, step_index + 1, info)
                        validation_loss = fixed_loss(model, data, validation[:16], action) if validation else None
                        results[run_key] = {"status": "running" if step_index + 1 < total_steps else "weights_finished",
                                            "step": step_index + 1, "internal_validation_loss": validation_loss,
                                            "metadata": info}
                        dump("training.json", results)
                elapsed = time.monotonic() - started
                report = {
                    "status": "passed", "step": total_steps, "resumed_from": resumed_from,
                    "seconds_this_session": elapsed,
                    "pair_exposures_per_second_this_session": (total_steps - resumed_from) * 16 / elapsed,
                    "metadata": info, "parameters": sum(p.numel() for p in model.parameters()),
                    "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "checkpoint_sha256": sha(checkpoint), "CUDA_VISIBLE_DEVICES": device,
                    "action_normalization": {"mean": data.action_mean.tolist(), "std": data.action_std.tolist()},
                    "fit_groups": partitions[pool]["fit"]["group_ids"],
                    "internal_validation_groups": partitions[pool]["validation"]["group_ids"],
                    "eval_checkpoint_selection": False, "fixed_endpoint": True,
                }
                (run_dir / "run.json").write_text(json.dumps(report, indent=2) + "\n")
                results[run_key] = report
                dump("training.json", results)
                del model, optimizer
                torch.cuda.empty_cache()
    dump("training_complete.json", {"status": "passed", "runs": len([r for r in results.values() if r.get("status") == "passed"]),
                                   "training_sha256": sha(ROOT / "training.json"),
                                   "protocol_sha256": sha("consequence_protocol.yaml"), "test_opened": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("structure", "smoke", "train"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"structure": structural_checks, "smoke": smoke, "train": train}[args.stage]()
