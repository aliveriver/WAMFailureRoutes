"""Read-only checkpoint, full-validation and fresh encoder verification."""
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch

REPO = Path("/srv/wam/code/WAMFailureRoutes")
ROOT = Path("/srv/wam/data/WAMFailureRoutes/task_local_evidence_20261109")
OLD = ROOT.parent / "frozen_consequence_20261109"
OUT = ROOT / "independent_review"
sys.path.insert(0, str(REPO))
os.chdir(REPO)
from evidence_models import EvidenceReadout


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


gpu = os.environ["CUDA_VISIBLE_DEVICES"]
snapshot = subprocess.check_output(["nvidia-smi"], text=True)
pids = subprocess.check_output(
    ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
used = int(subprocess.check_output(
    ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
if not gpu.isdigit() or pids or used > 100:
    raise SystemExit("No audit started: selected GPU is occupied")
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True)
started = time.monotonic()
OUT.mkdir(exist_ok=True)
report = {"gpu": gpu, "gpu_snapshot": snapshot, "new_training": False, "test_opened": False,
          "encoder": {}, "checkpoints": {}, "failures": []}
candidates = {c["candidate_id"]: c for c in lines(OLD / "candidates.jsonl")}
index = read(OLD / "cache_index.json")
precision = read(OLD / "model_input_precision.json")
excluded = set(precision["excluded_pair_ids"])
pairs = sorted([p for p in lines(OLD / "pairs.jsonl") if p["pair_id"] not in excluded],
               key=lambda p: p["pair_id"])
eval_pairs = [p for p in pairs if p["split"] == "eval"]
validation = [p for p in pairs if p["split"] == "train"
              and int(hashlib.sha256(p["association_group"].encode()).hexdigest(), 16) % 5 == 0]
assert len(validation) == 3552
validation_groups = sorted({p["association_group"] for p in validation})
assert len(validation_groups) == 7
assert not set(validation_groups) & {p["association_group"] for p in eval_pairs}
candidate_rows = {cid: i for i, cid in enumerate(index["candidate_ids"])}
cache_record = read(ROOT / "encoder_cache.json")
cache = {}
for kind in ("current", "predicted", "real"):
    assert sha(ROOT / f"{kind}.npy") == cache_record["features"][kind]["sha256"]
    cache[kind] = np.load(ROOT / f"{kind}.npy", mmap_mode="r")
    done = np.load(ROOT / f"{kind}_done.npy")
    assert done.all() and len(done) == len(cache[kind])
    assert cache[kind].dtype == np.float32 and cache[kind].shape[1:] == (2, 257, 384)
assert sha(OLD / "shared_cache.h5") == cache_record["previous_cache_sha256"]

# Re-encode a deterministic sample with the installed, pinned official model.
# Preprocessing and RGB reading here do not call the study cache functions.
source = ROOT / "assets/dinov2"
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == cache_record["encoder"]["revision"]
assert sha(ROOT / "assets/dinov2_vits14_pretrain.pth") == cache_record["encoder"]["weights_sha256"]
sys.path.insert(0, str(source))
from dinov2.hub.backbones import dinov2_vits14
encoder = dinov2_vits14(pretrained=False)
encoder.load_state_dict(torch.load(ROOT / "assets/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True))
encoder.requires_grad_(False).eval().cuda()
mean = torch.tensor([.485, .456, .406])[:, None, None]
std = torch.tensor([.229, .224, .225])[:, None, None]


def rgb_true(cid):
    c = candidates[cid]
    assert c["split"] in ("train", "eval")
    with h5py.File(c["path"], "r") as h:
        t = c["t"] + 16
        assert t == c["future_t"] and t <= len(h["actions"])
        images = []
        for key in ("primary_images_jpeg", "wrist_images_jpeg"):
            raw = h["terminal_" + key][:] if t == len(h["actions"]) else h[key][t]
            images.append(np.array(Image.open(io.BytesIO(np.asarray(raw, np.uint8).tobytes())).convert("RGB")))
        return np.stack(images)


rng = np.random.default_rng(7301)
with torch.inference_mode(), h5py.File(OLD / "shared_cache.h5", "r") as h:
    for kind in ("current", "predicted", "real"):
        selected = sorted(rng.choice(len(cache[kind]), 8, replace=False).tolist())
        errors = []
        for row in selected:
            rgb = rgb_true(index["candidate_ids"][row]) if kind == "real" else h["current_rgb" if kind == "current" else "future_rgb"][row]
            output = []
            for camera in rgb:
                assert camera.shape == (224, 224, 3)
                x = torch.from_numpy(camera.copy()).permute(2, 0, 1).float() / 255.
                x = ((x - mean) / std)[None].cuda()
                encoded = encoder.forward_features(x)
                output.append(torch.cat((encoded["x_norm_clstoken"][:, None],
                                         encoded["x_norm_patchtokens"]), 1)[0].cpu().numpy())
            errors.append(float(np.max(np.abs(np.stack(output) - cache[kind][row]))))
        report["encoder"][kind] = {"rows": selected, "camera_encodings": 2 * len(selected),
                                    "max_error": max(errors), "errors": errors}
        if max(errors) > 1e-6:
            report["failures"].append(f"fresh_encoder/{kind}")
del encoder
torch.cuda.empty_cache()
print(json.dumps({"encoder": report["encoder"]}), flush=True)

with h5py.File(OLD / "shared_cache.h5", "r") as h:
    vae_current, vae_future = h["current_features"][:], h["future_features"][:]


def candidate_input(ids, name):
    current = vae_current if name == "vae_dual" else cache["current"]
    future = vae_future if name == "vae_dual" else cache["real" if name == "dino_real_dual" else "predicted"]
    cr = [index["state_to_index"][candidates[c]["state_id"]] for c in ids]
    fr = [candidate_rows[c] if name == "dino_real_dual" else index["candidate_to_condition"][c] for c in ids]
    tasks = [index["tasks"][candidates[c]["task"]] for c in ids]
    return (torch.from_numpy(current[cr]).cuda(), torch.tensor(tasks, device="cuda"),
            torch.from_numpy(future[fr]).cuda())


def pair_input(ps, name):
    left = [p["candidate1"] for p in ps]
    right = [p["candidate2"] for p in ps]
    current, task, a = candidate_input(left, name)
    _, _, b = candidate_input(right, name)
    y1 = np.array([candidates[c]["success"] for c in left], dtype=np.float64)
    y2 = np.array([candidates[c]["success"] for c in right], dtype=np.float64)
    return (current, task, a, b), (y1, y2)


@torch.inference_mode()
def validation_loss(model, name):
    value_sum, rank_sum, n, mixed_count, correct = 0., 0., 0, 0, 0.
    for offset in range(0, len(validation), 16):
        ps = validation[offset:offset+16]
        inputs, (y1, y2) = pair_input(ps, name)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v1, v2, d = model(*inputs)
        v1, v2, d = [x.float().cpu().numpy().astype(np.float64) for x in (v1, v2, d)]
        value_sum += np.sum(np.logaddexp(0, v1) - y1*v1) + np.sum(np.logaddexp(0, v2) - y2*v2)
        mixed = y1 != y2
        rank_sum += np.sum(np.logaddexp(0, d[mixed]) - y1[mixed]*d[mixed])
        correct += np.where(d[mixed] == 0, .5, (d[mixed] * (y1[mixed]-y2[mixed]) > 0).astype(float)).sum()
        n += len(ps)
        mixed_count += int(mixed.sum())
    value, rank = value_sum / (2*n), rank_sum / mixed_count
    return dict(loss=value+rank, value_loss=value, rank_loss=rank, pairs=n,
                mixed_pairs=mixed_count, mixed_accuracy=correct/mixed_count)


names = ("vae_dual", "dino_dual", "dino_task_local", "dino_current_local", "dino_real_dual")
score_record = read(ROOT / "scores_complete.json")["entries"]
for name in names:
    for seed in (195, 196, 197):
        folder = ROOT / "runs" / name / str(seed)
        run = read(folder / "run.json")
        events = lines(folder / "learning.jsonl")
        assert [e["step"] for e in events] == list(range(100, 8001, 100))
        val_events = {e["step"]: e["validation"] for e in events if "validation" in e}
        assert list(val_events) == list(range(500, 8001, 500))
        assert all(v["pairs"] == 3552 and v["mixed_pairs"] == 1588 for v in val_events.values())
        selected_step = min(val_events, key=lambda step: (val_events[step]["loss"], step))
        assert selected_step == run["best_step"] and val_events[selected_step]["loss"] == run["best_loss"]
        assert sha(ROOT / f"schedule_{seed}.npz") == run["identity"]["schedule_sha256"]
        for file, digest in run["identity"]["hashes"].items():
            assert sha(REPO / file) == digest
        assert sha(ROOT / "encoder_cache.json") == run["identity"]["cache_sha256"]
        torch.manual_seed(seed)
        initial_model = EvidenceReadout(name)
        initial = {k: p.detach().clone() for k, p in initial_model.named_parameters()}
        del initial_model
        for pick, file in (("best", "best"), ("endpoint", "latest")):
            path = folder / f"{file}.pt"
            assert sha(path) == run[f"{file}_sha256"]
            state = torch.load(path, map_location="cpu", weights_only=False)
            assert state["identity"] == run["identity"]
            assert state["step"] == (selected_step if pick == "best" else 8000)
            if pick == "endpoint":
                optimizer_steps = {int(v["step"]) for v in state["optimizer"]["state"].values()}
                assert optimizer_steps == {8000}
                assert len(state["optimizer"]["state"]) == len(initial)
            model = EvidenceReadout(name)
            model.load_state_dict(state["model"], strict=True)
            assert all(torch.isfinite(v).all() for v in state["model"].values())
            changed = sum(not torch.equal(initial[k], p) for k, p in model.named_parameters())
            assert changed == len(initial)
            model = model.cuda().eval()
            score_path = ROOT / "scores" / f"{name}_{seed}_{pick}.npz"
            assert sha(score_path) == score_record[f"{name}/{seed}/{pick}"]["scores_sha256"]
            with np.load(score_path) as z:
                stored = {k: z[k].copy() for k in z.files}
            ids = stored["candidate_ids"].tolist()
            assert stored["pair_ids"].tolist() == [p["pair_id"] for p in eval_pairs]
            starts_c = sorted({0, (len(ids)//32)*16, (len(ids)//16-1)*16})
            starts_p = sorted({0, (len(eval_pairs)//32)*16, (len(eval_pairs)//16-1)*16})
            c_error, p_error = 0., 0.
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for offset in starts_c:
                    output = model.independent_value(*candidate_input(ids[offset:offset+16], name)).float().cpu().numpy()
                    c_error = max(c_error, float(np.max(np.abs(output-stored["logits"][offset:offset+16]))))
                for offset in starts_p:
                    inputs, _ = pair_input(eval_pairs[offset:offset+16], name)
                    output = model(*inputs)[2].float().cpu().numpy()
                    p_error = max(p_error, float(np.max(np.abs(output-stored["preference"][offset:offset+16]))))
                cur, task, a, b = [x[:1] for x in inputs]
                v1, v2, d = model(cur, task, a, b)
                isolation = max(float((v1-model(cur, task, a, b+.5)[0]).abs().max()),
                                float((v2-model(cur, task, a+.5, b)[1]).abs().max()))
                swap = float((d+model(cur, task, b, a)[2]).abs().max())
                same = float(model(cur, task, a, a)[2].abs().max())
                query_change = None
                if model.local:
                    query_change = float((model.shared_queries(cur, task) -
                                          model.shared_queries(cur, (task+1)%6)).abs().max())
                    if name == "dino_current_local":
                        assert query_change == 0
                    else:
                        assert query_change > 0
            actual_val = validation_loss(model, name)
            expected_val = val_events[state["step"]]
            v_error = max(abs(actual_val[k]-expected_val[k]) for k in actual_val)
            key = f"{name}/{seed}/{pick}"
            report["checkpoints"][key] = dict(
                step=state["step"], best_selected_from_all_16_validation_events=True,
                changed_parameter_tensors=changed, parameter_tensors=len(initial),
                candidate_checks=48, pair_checks=48, candidate_error=c_error, preference_error=p_error,
                branch_isolation=isolation, antisymmetry=swap, identical=same, task_query_change=query_change,
                validation=actual_val, validation_max_error=v_error)
            if max(c_error, p_error, isolation, swap, same) != 0 or v_error > 2e-6:
                report["failures"].append(key)
            report["seconds"] = time.monotonic()-started
            (OUT / "runtime_progress.json").write_text(json.dumps(report, indent=2))
            print(json.dumps({"checkpoint": key, "candidate_error": c_error, "pair_error": p_error,
                              "validation_error": v_error, "seconds": report["seconds"]}), flush=True)
            del model, state
            torch.cuda.empty_cache()
        del initial
report["passed"] = not report["failures"]
report["seconds"] = time.monotonic()-started
(OUT / "runtime.json").write_text(json.dumps(report, indent=2))
print(json.dumps({"passed": report["passed"], "failures": report["failures"],
                  "checkpoints": len(report["checkpoints"]), "seconds": report["seconds"]}), flush=True)
