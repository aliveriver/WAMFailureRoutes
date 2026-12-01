"""Measure fixed DINO consequence distances and prespecified repeat noise."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from controlled_common import (append, dump, evidence, gpu_snapshot, identity, load_context,
                               now, read, reserve_job, rows, sha, storage)


def representation(tokens):
    import numpy as np
    tokens = np.asarray(tokens, dtype=np.float32)
    if tokens.shape != (2, 257, 384):
        raise ValueError(f"Unexpected DINO token shape {tokens.shape}")
    return np.concatenate([tokens[c, 1:].mean(axis=0) for c in (0, 1)]).astype(np.float32)


def load_encoder(context):
    import sys
    import torch
    assets = read(context["root"] / "protocol/assets.json")
    weight = next(item["path"] for item in assets["assets"] if "dinov2_vits14_pretrain.pth" in item["path"])
    source = Path(weight).parent / "dinov2"
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    expected_revision = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
    if revision != expected_revision:
        raise ValueError(f"DINO source revision differs: {revision}")
    sys.path.insert(0, str(source))
    from dinov2.hub.backbones import dinov2_vits14
    model = dinov2_vits14(pretrained=False)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    model.requires_grad_(False).eval().cuda()
    # The audited DINO evaluation transform is Resize(224), CenterCrop(224),
    # tensor conversion and ImageNet normalization. The project simulator
    # environment does not ship torchvision, so keep the equivalent transform
    # local and offline instead of installing a dependency.
    from PIL import Image
    import numpy as np

    def transform(image):
        if image.size != (224, 224):
            image = image.resize((224, 224), Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = np.ascontiguousarray(array.transpose(2, 0, 1))
        tensor = torch.from_numpy(array)
        mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
        std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]
        return (tensor - mean) / std

    return model, transform, {"weights": evidence(weight), "source": str(source), "source_revision": revision}


def encode(model, transform, images):
    import numpy as np
    import torch
    from PIL import Image
    result = []
    with torch.inference_mode():
        for image in images:
            output = model.forward_features(transform(Image.fromarray(image))[None].cuda())
            tokens = torch.cat((output["x_norm_clstoken"][:, None], output["x_norm_patchtokens"]), 1)
            if tokens.shape != (1, 257, 384) or not torch.isfinite(tokens).all():
                raise ValueError("DINO output is not finite or has the wrong shape")
            result.append(tokens[0].cpu().numpy().astype(np.float32))
    return np.stack(result)


def dino_worker(context, input_path, output_path):
    import numpy as np
    model, transform, encoder = load_encoder(context)
    with np.load(input_path) as saved:
        images = saved["images"]
        repeat_images = saved["repeat_images"]
    tokens = []
    for pair in images:
        tokens.append(encode(model, transform, pair))
    repeat_tokens = []
    for pair in repeat_images:
        repeat_tokens.append(encode(model, transform, pair))
    temporary = Path(output_path).with_name(Path(output_path).name + ".partial.npz")
    np.savez_compressed(temporary, tokens=np.stack(tokens), repeat_tokens=np.stack(repeat_tokens),
                        encoder=json.dumps(encoder, sort_keys=True))
    temporary.replace(output_path)


def t16_repeat(context, row, repeat_index):
    import h5py
    import numpy as np
    from controlled_runtime import observation, replay_start
    source = row["source"]
    env, obs, _, _ = replay_start(context, source, row["prefix"], row["decision_step"])
    try:
        with h5py.File(row["data_file"], "r") as handle:
            controls = handle["actions/full_executed"][:16]
        for action in controls:
            obs, _, returned_done, _ = env.step(action.tolist())
            if bool(env.env.done):
                raise RuntimeError("Same-action repeat terminated before t+16")
        item = observation(obs)
        return {"primary_image": item["primary_image"], "wrist_image": item["wrist_image"],
                "repeat_index": repeat_index,
                "action_sha256": hashlib.sha256(controls.tobytes()).hexdigest(),
                "primary_sha256": hashlib.sha256(item["primary_image"].tobytes()).hexdigest(),
                "wrist_sha256": hashlib.sha256(item["wrist_image"].tobytes()).hexdigest()}
    finally:
        env.close()


def run(context, phase):
    import h5py
    import numpy as np
    root = context["root"]
    available, snapshot = gpu_snapshot(root, "feature-audit")
    if not available:
        append(root / "logs/resource_ledger.jsonl", {"job_id": snapshot["id"], "stage": "feature-audit",
               "budget": "restore_and_pilot", "status": "waiting_gpu", "gpu_uuid": None,
               "queued_at": now(), "gpu_snapshot": str(root / "logs" / ("gpu_" + snapshot["id"] + ".json"))})
        raise RuntimeError("No idle RTX 4090 is available for feature audit")
    job = reserve_job(context, "feature-audit", available[0], 3600)
    from controlled_consequence import child_environment
    os.environ.update(child_environment(context, available[0]))
    os.environ.update(CONTROLLED_JOB_ID=job["job_id"], PYTHONDONTWRITEBYTECODE="1")
    platform = Path(context["plan"]["paths"]["simulation_root"])
    deployment = platform / ".deployment"
    os.environ["MAGICK_HOME"] = str(deployment / "sysroot/usr")
    os.environ["MAGICK_CONFIGURE_PATH"] = ":".join((
        str(deployment / "sysroot/etc/ImageMagick-6"),
        str(deployment / "sysroot/usr/lib/x86_64-linux-gnu/ImageMagick-6.9.11/config-Q16")))
    os.environ["MAGICK_CODER_MODULE_PATH"] = str(
        deployment / "sysroot/usr/lib/x86_64-linux-gnu/ImageMagick-6.9.11/modules-Q16/coders")
    os.environ["MAGICK_FILTER_MODULE_PATH"] = str(
        deployment / "sysroot/usr/lib/x86_64-linux-gnu/ImageMagick-6.9.11/modules-Q16/filters")
    os.environ["LD_LIBRARY_PATH"] = ":".join((
        str(deployment / "sysroot/usr/lib/x86_64-linux-gnu"),
        str(deployment / "sysroot/usr/lib"), os.environ.get("LD_LIBRARY_PATH", "")))
    before = storage(root)["retained_bytes"]
    status = "failed"
    try:
        candidates = [row for row in rows(root / "manifests/candidates.jsonl")
                      if phase == "full" or row["pilot"]]
        by_state = {}
        for row in candidates:
            by_state.setdefault(row["state_id"], []).append(row)
        complete = [sorted(members, key=lambda row: row["candidate_slot"])
                    for _, members in sorted(by_state.items())
                    if len(members) == 4 and {row["candidate_slot"] for row in members} == {0, 1, 2, 3}]
        if not complete:
            raise RuntimeError("No complete states are available for feature audit")

        repeat_dir = root / "qa/repeat_noise"
        repeat_dir.mkdir(parents=True, exist_ok=True)
        repeat_rows = []
        for members in complete:
            row = members[0]
            output = repeat_dir / (row["state_id"] + ".npz")
            if output.exists():
                with np.load(output) as saved:
                    images = [saved["primary"], saved["wrist"]]
                    metadata = json.loads(str(saved["metadata"]))
            else:
                first = t16_repeat(context, row, 0)
                second = t16_repeat(context, row, 1)
                if first["action_sha256"] != second["action_sha256"]:
                    raise RuntimeError("Repeat action identity changed")
                metadata = {"state_id": row["state_id"], "source_group": row["source_group"],
                            "candidate_id": row["candidate_id"], "repeats": 2,
                            "primary_equal": bool(np.array_equal(first["primary_image"], second["primary_image"])),
                            "wrist_equal": bool(np.array_equal(first["wrist_image"], second["wrist_image"])),
                            "action_sha256": first["action_sha256"]}
                np.savez_compressed(output, primary=np.stack([first["primary_image"], second["primary_image"]]),
                                    wrist=np.stack([first["wrist_image"], second["wrist_image"]]),
                                    metadata=json.dumps(metadata, ensure_ascii=False))
            repeat_rows.append({"state_id": row["state_id"], "source_group": row["source_group"],
                                "candidate_id": row["candidate_id"], "path": str(output), "metadata": metadata})

        feature_dir = root / "features"
        feature_dir.mkdir(parents=True, exist_ok=True)
        feature_path = feature_dir / "dino_t_plus_16.h5"
        candidate_ids = [row["candidate_id"] for members in complete for row in members]
        if feature_path.exists():
            with h5py.File(feature_path, "r") as handle:
                if json.loads(handle.attrs["identity"]) != identity(context) or handle["candidate_ids"][:].astype(str).tolist() != candidate_ids:
                    raise RuntimeError("Existing DINO feature identity conflict")
                encoder = json.loads(handle.attrs["encoder"])
        else:
            temp = feature_path.with_name(feature_path.name + "." + uuid.uuid4().hex + ".partial")
            strings = h5py.string_dtype("utf-8")
            image_input = root / "tmp" / ("dino_input_" + job["job_id"] + ".npz")
            image_output = root / "tmp" / ("dino_output_" + job["job_id"] + ".npz")
            image_input.parent.mkdir(parents=True, exist_ok=True)
            image_pairs = []
            for members in complete:
                for row in members:
                    with h5py.File(row["data_file"], "r") as source:
                        image_steps = source["truth/image_steps"][:].tolist()
                        if image_steps[:17] != list(range(17)):
                            raise RuntimeError("Candidate has no complete lossless t+16 image window")
                        image_pairs.append([source["truth/primary_image"][16], source["truth/wrist_image"][16]])
            repeat_pairs = []
            for item in repeat_rows:
                with np.load(item["path"]) as saved:
                    repeat_pairs.extend([
                        [saved["primary"][0], saved["wrist"][0]],
                        [saved["primary"][1], saved["wrist"][1]]])
            np.savez_compressed(image_input, images=np.asarray(image_pairs, dtype=np.uint8),
                                repeat_images=np.asarray(repeat_pairs, dtype=np.uint8))
            subprocess.run(["nvidia-smi"], check=True)
            model_environment = dict(os.environ)
            model_environment.update(CUDA_VISIBLE_DEVICES=available[0]["index"],
                                     PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                                     TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1",
                                     PYTHONPATH=str(context["repository"]))
            command = [context["plan"]["paths"]["uv"], "run", "--offline", "--no-project", "--python",
                       context["plan"]["paths"]["model_python"], "python", "-B", str(Path(__file__).resolve()),
                       "--protocol", context["protocol_path"], "--execution", context["execution_path"],
                       "--data-root", str(root), "--dino-worker", "--dino-input", str(image_input),
                       "--dino-output", str(image_output)]
            worker_log = root / "logs" / ("dino_worker_" + job["job_id"] + ".log")
            with worker_log.open("x") as stream:
                subprocess.run(command, check=True, env=model_environment, stdout=stream, stderr=subprocess.STDOUT)
            with np.load(image_output) as saved:
                tokens = saved["tokens"]
                repeat_tokens = saved["repeat_tokens"]
                encoder = json.loads(str(saved["encoder"]))
            with h5py.File(temp, "w") as handle:
                handle.attrs["identity"] = json.dumps(identity(context), sort_keys=True)
                handle.attrs["encoder"] = json.dumps(encoder, sort_keys=True)
                handle.attrs["aggregation"] = "exclude CLS, mean 256 patch tokens per camera, concatenate primary then wrist"
                handle.create_dataset("candidate_ids", data=candidate_ids, dtype=strings)
                output = handle.create_dataset("tokens", shape=(len(candidate_ids), 2, 257, 384), dtype="float32",
                                               compression="gzip", compression_opts=4)
                output[:] = tokens
                handle.flush()
            temp.replace(feature_path)

        with h5py.File(feature_path, "r") as handle:
            features = handle["tokens"][:]
        lookup = {cid: features[index] for index, cid in enumerate(candidate_ids)}
        repeat_feature_path = feature_dir / "dino_repeat_tokens.npy"
        if repeat_feature_path.exists():
            repeat_tokens = np.load(repeat_feature_path, mmap_mode="r")
        else:
            output_candidates = sorted((root / "tmp").glob("dino_output_*.npz"),
                                       key=lambda path: path.stat().st_mtime, reverse=True)
            if not output_candidates:
                raise RuntimeError("DINO repeat-token output is missing")
            with np.load(output_candidates[0]) as saved:
                repeat_tokens = saved["repeat_tokens"].copy()
            temporary_repeat = repeat_feature_path.with_name(repeat_feature_path.name + ".partial")
            np.save(temporary_repeat, repeat_tokens)
            temporary_repeat.replace(repeat_feature_path)
        repeat_distances = [float(np.mean((representation(repeat_tokens[index * 2]) -
                                            representation(repeat_tokens[index * 2 + 1])) ** 2))
                            for index in range(len(repeat_rows))]
        q99 = float(np.quantile(np.asarray(repeat_distances, dtype=np.float64), .99, method="linear"))
        dino_states = []
        for members in complete:
            pair_distances = []
            for left in range(4):
                for right in range(left + 1, 4):
                    pair_distances.append(float(np.mean((representation(lookup[members[left]["candidate_id"]]) -
                                                         representation(lookup[members[right]["candidate_id"]])) ** 2)))
            success = [bool(row["terminal_success"]) for row in members]
            dino_states.append({"state_id": members[0]["state_id"], "source_group": members[0]["source_group"],
                                "mixed": len(set(success)) == 2, "max_pair_distance": max(pair_distances),
                                "pair_distances": pair_distances, "above_q99": max(pair_distances) > q99})
        mixed = [row for row in dino_states if row["mixed"]]
        result = {"time": now(), "identity": identity(context), "phase": phase,
                  "audit_code": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__))},
                  "encoder": encoder, "candidate_count": len(candidate_ids), "complete_states": len(complete),
                  "aggregation": "DINOv2 ViT-S/14 normalized patch tokens excluding CLS; mean patches per camera; concatenate primary,wrist; pair MSE",
                  "repeat_noise": {"state_selection": "all complete states sorted by state_id, candidate_slot 0, selected before outcomes",
                                   "repeats_per_state": 2, "states": len(repeat_rows), "distances": repeat_distances, "q99": q99},
                  "consequence_difference": {"mixed_states": len(mixed), "above_q99": sum(row["above_q99"] for row in mixed),
                                              "fraction": (sum(row["above_q99"] for row in mixed) / len(mixed)) if mixed else None,
                                              "states": dino_states}}
        dump(root / "qa/dino_feature_audit.json", result)
        dump(root / "qa/repeat_noise.json", {"identity": identity(context), "rows": repeat_rows,
             "q99": q99, "repeats_per_state": 2, "selection": "all complete states, slot 0, sorted state_id"})
        status = "completed"
        return result
    finally:
        current = storage(root)["retained_bytes"]
        append(root / "logs/resource_ledger.jsonl", {"job_id": job["job_id"], "status": status,
               "ended_at": now(), "heartbeat": now(), "gpu_seconds": time.time() - job["start_epoch"],
               "new_bytes": max(0, current - before), "output_root": str(root)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--execution", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--dino-worker", action="store_true")
    parser.add_argument("--dino-input")
    parser.add_argument("--dino-output")
    args = parser.parse_args()
    context = load_context(args)
    if args.dino_worker:
        if not args.dino_input or not args.dino_output:
            parser.error("--dino-worker requires --dino-input and --dino-output")
        dino_worker(context, args.dino_input, args.dino_output)
        return
    print(json.dumps(run(context, args.phase), ensure_ascii=False))


if __name__ == "__main__":
    main()
