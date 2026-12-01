"""Fixed schedules, complete validation, resumable training and real-cache smoke."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import sha
from consequence_data import PairStream
from consequence_train import seed_everything, rng_state, restore_rng, equal_tree, gpu_entry
from evidence_data import CFG, ROOT, PROTOCOL, EvidenceData, record
from evidence_models import EvidenceReadout, NAMES


def identity(name, seed):
    files = ("evidence_protocol.yaml", "evidence_models.py", "evidence_data.py",
             "evidence_train.py", "consequence_readouts.py", "consequence_data.py")
    return dict(name=name, seed=seed, hashes={f: sha(f) for f in files},
                cache_sha256=sha(ROOT / "encoder_cache.json"), torch=torch.__version__)


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), **CFG["training"]["optimizer"], foreach=False)


def atomic_save(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def schedule(data, seed):
    fit = data.partition("primary", "fit")
    path = ROOT / f"schedule_{seed}.npz"
    if not path.exists():
        old = np.random.get_state()
        np.random.seed(seed)
        stream = PairStream(fit)
        lookup = {p["pair_id"]: i for i, p in enumerate(fit)}
        pairs, swaps = [], []
        for _ in range(CFG["training"]["steps"]):
            batch, exchange = stream.sample(CFG["training"]["effective_batch"])
            pairs.append([lookup[p["pair_id"]] for p in batch])
            swaps.append(exchange)
        np.random.set_state(old)
        np.savez_compressed(path, pairs=np.asarray(pairs, dtype=np.int32), swaps=np.asarray(swaps))
    saved = np.load(path)
    if saved["pairs"].shape != (8000, 16) or saved["swaps"].shape != (8000, 16):
        raise RuntimeError("Fixed training schedule shape changed")
    return fit, saved["pairs"], saved["swaps"]


def update(model, optimizer, data, pairs, swaps):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    mixed_count = sum(data.candidates[p["candidate1"]]["success"] != data.candidates[p["candidate2"]]["success"] for p in pairs)
    value_total, rank_total = 0., 0.
    micro = CFG["training"]["microbatch"]
    for start in range(0, len(pairs), micro):
        inputs, (y1, y2) = data.batch(pairs[start:start + micro], swaps[start:start + micro])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v1, v2, preference = model(*inputs)
            value = (F.binary_cross_entropy_with_logits(v1.float(), y1, reduction="sum")
                     + F.binary_cross_entropy_with_logits(v2.float(), y2, reduction="sum")) / (2 * len(pairs))
            mixed = y1 != y2
            rank = (F.binary_cross_entropy_with_logits(preference[mixed].float(), y1[mixed], reduction="sum")
                    / mixed_count if mixed_count else preference.sum() * 0)
            loss = value + rank
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite train loss")
        loss.backward()
        value_total += float(value.detach())
        rank_total += float(rank.detach())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["training"]["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=value_total + rank_total, value_loss=value_total, rank_loss=rank_total, gradient_norm=float(norm))


@torch.inference_mode()
def validate(model, data, pairs):
    model.eval()
    values, ranks, mixed_n, correct = 0., 0., 0, 0.
    for start in range(0, len(pairs), CFG["training"]["microbatch"]):
        inputs, (y1, y2) = data.batch(pairs[start:start + CFG["training"]["microbatch"]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v1, v2, d = model(*inputs)
        values += float(F.binary_cross_entropy_with_logits(v1.float(), y1, reduction="sum")
                        + F.binary_cross_entropy_with_logits(v2.float(), y2, reduction="sum"))
        mixed = y1 != y2
        mixed_n += int(mixed.sum())
        ranks += float(F.binary_cross_entropy_with_logits(d[mixed].float(), y1[mixed], reduction="sum"))
        correct += float(torch.where(d[mixed] == 0, .5, (torch.sign(d[mixed]) == torch.sign(y1[mixed] - y2[mixed])).float()).sum())
    value, rank = values / (2 * len(pairs)), ranks / mixed_n if mixed_n else 0.
    return dict(loss=value + rank, value_loss=value, rank_loss=rank, pairs=len(pairs),
                mixed_pairs=mixed_n, mixed_accuracy=correct / mixed_n if mixed_n else None)


@torch.inference_mode()
def constraints(model, data, pairs):
    inputs, _ = data.batch(pairs[:2])
    current, task, first, second = inputs
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v1, v2, d = model(*inputs)
        checks = dict(
            v1_isolation=float((v1 - model(current, task, first, second + .5)[0]).abs().max()),
            v2_isolation=float((v2 - model(current, task, first + .5, second)[1]).abs().max()),
            independent=float((v1 - model.independent_value(current, task, first)).abs().max()),
            swap=float((d + model(current, task, second, first)[2]).abs().max()),
            identical=float(model(current, task, first, first)[2].abs().max()))
        if model.local:
            original = model.shared_queries(current, task)
            changed_task = model.shared_queries(current, (task + 1) % len(data.tasks))
            checks["task_query_change"] = float((original - changed_task).abs().max())
            if model.method == "dino_current_local" and checks["task_query_change"] != 0:
                raise RuntimeError("Unguided queries read task")
    if any(checks[key] != 0 for key in ("v1_isolation", "v2_isolation", "independent", "swap", "identical")):
        raise RuntimeError(f"Output constraints failed: {checks}")
    # The update's ranking mask is based only on unequal executed labels.
    same = first.new_ones(len(first))
    from consequence_readouts import supervision
    _, components = supervision((v1, v2, d), same, same)
    if float(components["rank_loss"]) != 0:
        raise RuntimeError("Same-outcome pairs receive ranking loss")
    return checks


def structure():
    counts = {}
    for name in NAMES:
        seed_everything(195)
        model = EvidenceReadout(name)
        counts[name] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dino = [v for k, v in counts.items() if k != "vae_dual"]
    if max(dino) / min(dino) > 1.05:
        raise RuntimeError("DINO active parameter counts differ by more than five percent")
    record("structure.json", dict(status="passed", counts=counts, dino_max_ratio=max(dino) / min(dino),
                                  config=CFG["structure"], code_sha256=sha("evidence_models.py")))
    print(json.dumps(counts), flush=True)


def smoke():
    device = gpu_entry()
    counts = json.loads((ROOT / "structure.json").read_text())["counts"]
    results = {}
    for name in NAMES:
        subprocess.run(["nvidia-smi"], check=True)
        data = EvidenceData(name, "cuda")
        fixed = [p for p in data.partition("primary", "fit") if p["outcome"] == "mixed"][:16]
        seed_everything(195)
        model = EvidenceReadout(name).cuda()
        optimizer = optimizer_for(model)
        initial = validate(model, data, fixed)
        started = time.monotonic()
        for step in range(20):
            update(model, optimizer, data, fixed, np.random.rand(16) < .5)
            if step == 0:
                bad = [k for k, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.any()]
                if bad:
                    raise RuntimeError(f"Ineffective parameters: {name}: {bad}")
        checkpoint = ROOT / "smoke_resume.pt"
        atomic_save(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=20, rng=rng_state()))
        swaps = np.random.rand(16) < .5
        expected_loss = update(model, optimizer, data, fixed, swaps)
        expected_model, expected_optimizer = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
        expected_rng = rng_state()
        state = torch.load(checkpoint, weights_only=False, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        actual_swaps = np.random.rand(16) < .5
        actual_loss = update(model, optimizer, data, fixed, actual_swaps)
        if (state["step"] != 20 or not np.array_equal(swaps, actual_swaps) or expected_loss != actual_loss
                or not equal_tree(expected_model, model.state_dict()) or not equal_tree(expected_optimizer, optimizer.state_dict())
                or not equal_tree(expected_rng, rng_state())):
            raise RuntimeError("Exact resume model/optimizer/step/RNG failed")
        del state, expected_model, expected_optimizer
        for _ in range(21, CFG["smoke"]["steps"]):
            update(model, optimizer, data, fixed, np.random.rand(16) < .5)
        final = validate(model, data, fixed)
        if final["loss"] >= initial["loss"]:
            raise RuntimeError(f"Smoke batch failed to learn: {name}")
        check = constraints(model, data, fixed)
        # Vary validation batch size to check global BCE and mixed-pair denominators.
        all_fit = data.partition("primary", "fit")
        check_pairs = all_fit[:19]
        denominator_check = validate(model, data, check_pairs)
        if denominator_check["pairs"] != 19:
            raise RuntimeError("Incomplete validation traversal")
        results[name] = dict(initial=initial, final=final, constraints=check, all_parameters_finite_nonzero_gradient=True,
                             resume_exact=True, seconds=time.monotonic() - started,
                             parameters=counts[name], denominator_probe=denominator_check,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(), identity=identity(name, 195))
        print(json.dumps(dict(smoke=name, **results[name])), flush=True)
        del model, optimizer, data
        torch.cuda.empty_cache()
    checkpoint.unlink()
    record("smoke.json", dict(status="passed", seed=195, train_only=True, models=results, device=device,
                              formal_initialization="fresh_seed_initialization",
                              encoder_frozen=json.loads((ROOT / "encoder_probe.json").read_text()),
                              real_alignment_sha256=sha(ROOT / "real_alignment.json")))


def train(name, seed):
    device = gpu_entry()
    info = identity(name, seed)
    smoke_record = json.loads((ROOT / "smoke.json").read_text())
    expected = smoke_record["models"][name]["identity"]
    if smoke_record["status"] != "passed" or expected["hashes"] != info["hashes"] or expected["cache_sha256"] != info["cache_sha256"]:
        raise RuntimeError("Smoke must cover the exact formal code/protocol/cache")
    data = EvidenceData(name, "cuda")
    fit, selected, swaps = schedule(data, seed)
    validation = data.partition("primary", "validation")
    info["schedule_sha256"] = sha(ROOT / f"schedule_{seed}.npz")
    seed_everything(seed)
    model = EvidenceReadout(name).cuda()
    optimizer = optimizer_for(model)
    directory = ROOT / "runs" / name / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    latest, best = directory / "latest.pt", directory / "best.pt"
    completed, best_loss, best_step, elapsed_before = 0, float("inf"), 0, 0.
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["identity"] != info:
            raise RuntimeError("Resume identity differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        completed, best_loss, best_step = state["step"], state["best_loss"], state["best_step"]
        elapsed_before = state["seconds"]
        del state
    log_path = directory / "learning.jsonl"
    if log_path.exists():
        lines = [json.loads(line) for line in log_path.read_text().splitlines()]
        log_path.write_text("".join(json.dumps(line) + "\n" for line in lines if line["step"] <= completed))
    started = time.monotonic()
    for step in range(completed, CFG["training"]["steps"]):
        result = update(model, optimizer, data, [fit[i] for i in selected[step]], swaps[step])
        event = dict(step=step + 1, train=result, seconds=elapsed_before + time.monotonic() - started)
        if (step + 1) % 500 == 0:
            event["validation"] = validate(model, data, validation)
            if event["validation"]["loss"] < best_loss:
                best_loss, best_step = event["validation"]["loss"], step + 1
                atomic_save(best, dict(model=model.state_dict(), step=best_step, validation=event["validation"], identity=info))
            event.update(best_loss=best_loss, best_step=best_step)
            elapsed = elapsed_before + time.monotonic() - started
            atomic_save(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step + 1,
                                    rng=rng_state(), best_loss=best_loss, best_step=best_step, identity=info, seconds=elapsed))
        if (step + 1) % 100 == 0:
            with log_path.open("a") as log:
                log.write(json.dumps(event) + "\n")
            print(json.dumps(dict(name=name, seed=seed, **event)), flush=True)
    record_path = directory / "run.json"
    from common import dump
    dump(record_path, dict(status="passed", name=name, seed=seed, step=8000, best_step=best_step,
                           best_loss=best_loss, identity=info, parameters=sum(p.numel() for p in model.parameters()),
                           code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                           seconds=elapsed_before + time.monotonic() - started, CUDA_VISIBLE_DEVICES=device,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(), best_sha256=sha(best),
                           latest_sha256=sha(latest), full_validation_pairs=len(validation),
                           fit_groups=sorted({p["association_group"] for p in fit}),
                           validation_groups=sorted({p["association_group"] for p in validation}),
                           eval_used_for_selection=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("structure", "smoke", "train"))
    parser.add_argument("--name", choices=NAMES)
    parser.add_argument("--seed", type=int, choices=(195, 196, 197))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "train":
        train(args.name, args.seed)
    else:
        {"structure": structure, "smoke": smoke}[args.stage]()
