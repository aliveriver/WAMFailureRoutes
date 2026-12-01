"""Read-only source views with exact H=16 endpoints and explicit input whitelist."""
import io
import hashlib
import json
from pathlib import Path
import pickle

import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from common import LEGACY, STORE, allowed_queries, dump, read_jsonl, sha, source, split

CAMERAS = ("primary_images_jpeg", "wrist_images_jpeg")
HORIZON = 16


def rgb_at(h, t, size=224):
    length = len(h["actions"])
    if t < 0 or t > length:
        raise IndexError("Observation index outside [0,T]")
    images = []
    for key in CAMERAS:
        if t == length:
            terminal = "terminal_" + key
            if terminal not in h:
                raise ValueError("Exact terminal observation missing")
            raw = h[terminal][:]
        else:
            raw = h[key][t]
        image = Image.open(io.BytesIO(np.asarray(raw, np.uint8).tobytes())).convert("RGB")
        # Recorded JPEGs have already been vertically flipped by the collector.
        image = image.resize((size, size), Image.Resampling.BICUBIC)
        images.append(np.asarray(image).transpose(2, 0, 1))
    return np.stack(images)


def exact_window(h, t):
    length = len(h["actions"])
    if t < 0 or t + HORIZON > length:
        raise ValueError("Incomplete action horizon")
    if t + HORIZON == length and any("terminal_" + k not in h for k in CAMERAS):
        raise ValueError("Missing terminal RGB; refusing temporal clamp")
    return t + HORIZON


def language_vectors():
    # This is a previously installed, trusted local artifact; never an online encoder.
    path = LEGACY / "models/libero/t5_embeddings.pkl"
    with path.open("rb") as f:
        values = pickle.load(f)
    result = {}
    for key, value in values.items():
        if torch.is_tensor(value):
            value = value.detach().float().cpu().numpy()
        value = np.asarray(value, dtype=np.float32).reshape(-1, np.asarray(value).shape[-1])
        result[key] = value.mean(0)
    return result, sha(path)


def build_manifest():
    jobs = allowed_queries()
    permitted = {source(r): split(r) for r in jobs}
    episodes, excluded, files, query_rows, windows = [], [], {}, [], []
    # Index metadata can contain test rows; filter before opening any trajectory.
    for index in sorted((LEGACY / "data/multitask/full").glob("*/index.jsonl")):
        files[str(index)] = sha(index)
        for r in read_jsonl(index):
            if r.get("status") not in (None, "success") or source(r) not in permitted:
                continue
            if split(r) != permitted[source(r)]:
                raise RuntimeError("Index and job source split mismatch")
            p = Path(r["trajectory"])
            if not p.is_absolute():
                # Collector index paths are relative to the task root.
                p = index.parent / p
            if not p.exists():
                raise FileNotFoundError(p)
            episodes.append({**r, "path": str(p.resolve())})
    if not episodes:
        raise RuntimeError("No permitted episodes found")
    by_path = {r["path"]: r for r in episodes}
    query_dedup = {}
    for j in jobs:
        p = str(Path(j["real_trajectory"]).resolve())
        obs = str(Path(j.get("observation_trajectory", j["trajectory"])).resolve())
        act = str(Path(j["action_trajectory"]).resolve())
        if p not in by_path or act != p:
            raise RuntimeError("Query outcome/action episode is not in allowed index")
        t = int(j["t0"])
        with h5py.File(p, "r") as h, h5py.File(obs, "r") as o:
            try:
                end = exact_window(h, t)
                if not np.array_equal(o["sim_states"][t], h["sim_states"][t]):
                    raise RuntimeError("Paired query initial state differs")
                if not np.array_equal(o["proprio"][t], h["proprio"][t]):
                    raise RuntimeError("Paired query current proprio differs")
                if any(not np.array_equal(o[k][t], h[k][t]) for k in CAMERAS):
                    raise RuntimeError("Paired query images differ")
                if bool(h.attrs["success"]) != bool(j["label"]):
                    raise RuntimeError("Query label differs from episode outcome")
                action_sha = __import__("hashlib").sha256(h["actions"][t:end].tobytes()).hexdigest()
            except (ValueError, IndexError) as exc:
                excluded.append({"job_id": j["job_id"], "reason": str(exc)})
                continue
        key = (source(j), t, action_sha, p)
        if key not in query_dedup:
            query_dedup[key] = len(query_rows)
            query_rows.append({
                "path": p, "observation_path": obs, "t": t, "future_t": end,
                "task": j["task"], "source_demo_id": j["source_demo_id"],
                "split": split(j), "language": j["language"],
                "failure": int(not j["label"]), "pair_keys": [], "job_ids": [],
                "action_sha256": action_sha,
            })
        q = query_rows[query_dedup[key]]
        q["pair_keys"].append(j["pair_key"])
        q["job_ids"].append(j["job_id"])
    forced = {}
    for q in query_rows:
        forced.setdefault(q["path"], set()).add(q["t"])
    seen, window_keys, duplicate_windows = set(), {}, 0
    for r in episodes:
        p = r["path"]
        if p in seen:
            continue
        seen.add(p)
        with h5py.File(p, "r") as h:
            length = len(h["actions"])
            if len(h["sim_states"]) != length + 1:
                raise RuntimeError("sim_states must have T+1 entries")
            times = list(range(0, length - HORIZON + 1, HORIZON))
            if len(times) > 16:
                times = [times[i] for i in np.linspace(0, len(times) - 1, 16).round().astype(int)]
            times = sorted(set(times) | forced.get(p, set()))
            for t in times:
                try:
                    end = exact_window(h, t)
                except ValueError as exc:
                    excluded.append({"path": p, "t": t, "reason": str(exc)})
                    continue
                fingerprint = hashlib.sha256()
                for key in CAMERAS:
                    fingerprint.update(np.asarray(h[key][t], np.uint8).tobytes())
                    raw = h["terminal_" + key][:] if end == length else h[key][end]
                    fingerprint.update(np.asarray(raw, np.uint8).tobytes())
                fingerprint.update(h["actions"][t:end].tobytes())
                fingerprint.update(h["proprio"][t].tobytes())
                identity = (source(r), t, fingerprint.hexdigest())
                if identity in window_keys:
                    # Identical prefixes across branches count once; success permits BC.
                    old = windows[window_keys[identity]]
                    old["failure"] = min(old["failure"], int(not bool(h.attrs["success"])))
                    duplicate_windows += 1
                    continue
                window_keys[identity] = len(windows)
                windows.append({
                    "path": p, "observation_path": p, "t": t, "future_t": end,
                    "task": r["task"], "source_demo_id": r["source_demo_id"],
                    "split": split(r), "language": r["language"],
                    "failure": int(not bool(h.attrs["success"])),
                })
            files[p] = sha(p)
    languages, language_sha = language_vectors()
    if any(r["language"] not in languages for r in windows):
        raise RuntimeError("Missing fixed language embedding")
    manifest = {
        "schema": 1, "horizon": 16, "size": 224, "camera_order": list(CAMERAS),
        "input_whitelist": ["current_rgb", "current_proprio", "task_language", "specified_action"],
        "label": "failure=1; final failure under the recorded continuation",
        "future": "observation[t+16], including separately stored terminal observation",
        "queries": query_rows, "windows": windows, "excluded": excluded, "files": files,
        "duplicate_windows_removed": duplicate_windows,
        "language_sha256": language_sha,
        "legacy_commit": __import__("subprocess").check_output(
            ["git", "-C", str(LEGACY), "rev-parse", "HEAD"], text=True).strip(),
    }
    dump(STORE / "manifest.json", manifest)
    return manifest


class Windows(Dataset):
    def __init__(self, rows, size=224, stats=None):
        if any(r["split"] not in ("train", "eval") for r in rows):
            raise RuntimeError("Test rows forbidden")
        self.rows, self.size = rows, size
        self.languages, _ = language_vectors()
        self.stats = stats

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        t = r["t"]
        with h5py.File(r["path"], "r") as h:
            end = exact_window(h, t)
            if end != r["future_t"]:
                raise RuntimeError("Manifest horizon mismatch")
            future = rgb_at(h, end, self.size)
            actions = h["actions"][t:end].astype(np.float32)
        with h5py.File(r["observation_path"], "r") as h:
            current = rgb_at(h, t, self.size)
            proprio = h["proprio"][t].astype(np.float32)
        if self.stats:
            actions = (actions - self.stats["action_mean"]) / self.stats["action_std"]
            proprio = (proprio - self.stats["proprio_mean"]) / self.stats["proprio_std"]
        # No metadata, outcome, or future proprio enters a model input.
        return {
            "current": torch.from_numpy(current.copy()).float() / 255,
            "proprio": torch.from_numpy(proprio),
            "language": torch.from_numpy(self.languages[r["language"]]),
            "actions": torch.from_numpy(actions),
            "future": torch.from_numpy(future.copy()).float() / 255,
            "success": torch.tensor(1 - r["failure"], dtype=torch.float32),
            "index": torch.tensor(i),
        }


def train_statistics(rows):
    actions, proprio = [], []
    for r in rows:
        if r["split"] != "train":
            raise RuntimeError("Normalization must fit train only")
        with h5py.File(r["path"], "r") as h:
            actions.append(h["actions"][r["t"]:r["future_t"]])
            proprio.append(h["proprio"][r["t"]])
    a, p = np.concatenate(actions), np.stack(proprio)
    return {
        "action_mean": a.mean(0).astype(np.float32),
        "action_std": np.maximum(a.std(0), 0.05).astype(np.float32),
        "proprio_mean": p.mean(0).astype(np.float32),
        "proprio_std": np.maximum(p.std(0), 0.01).astype(np.float32),
    }
