"""Check saved actual-DiT inputs and decoded RGB against raw actions and shared cache."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path("/srv/wam/data/WAMFailureRoutes/frozen_consequence_20261109")
LEGACY = Path("/srv/wam/code/CureWM")
candidates = {r["candidate_id"]: r for r in
              (json.loads(s) for s in (ROOT / "candidates.jsonl").read_text().splitlines())}
record = json.loads((ROOT / "interface_validation.json").read_text())
index = json.loads((ROOT / "cache_index.json").read_text())
stats = json.loads((LEGACY / "models/libero/statistics.json").read_text())
low, high = np.array(stats["actions_min"]), np.array(stats["actions_max"])
checks = []
with h5py.File(ROOT / "shared_cache.h5", "r") as h:
    for number, pair in enumerate(record["pairs"]):
        with np.load(ROOT / f"interface_pair{number}_conditions.npz") as z:
            for side, key in (("candidate1", "first"), ("candidate2", "second")):
                r = pair[key]
                c = candidates[r["candidate_id"]]
                assert c["split"] == "train"
                with h5py.File(c["path"], "r") as episode:
                    raw = episode["actions"][c["t"]:c["future_t"]]
                normalized = np.clip(2 * (raw - low) / np.maximum(high - low, 1e-8) - 1, -1, 1)
                assert np.array_equal(raw, z[f"{side}_raw"])
                assert np.array_equal(normalized, z[f"{side}_normalized"])
                # Emulate float32 -> round-to-nearest-even bfloat16 without torch/project code.
                f32 = normalized.astype(np.float32)
                bits = f32.view(np.uint32)
                bf16bits = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
                bf16 = bf16bits.view(np.float32).reshape(-1)
                actual = z[f"{side}_actual_net_condition"].reshape(-1)
                assert np.array_equal(np.resize(bf16, actual.shape), actual)
                assert r["net_condition_divisor_sigma_data"] == 1.0
                assert all(x["condition_slot_max_error"] == 0 and x["mask_min"] == 1
                           and x["future_condition_mask_max"] == 0 and x["use_video_condition"]
                           for x in r["denoise"])
                assert all(x["actual_net_slot_max_error"] == 0 for x in r["net"])
                image = np.asarray(Image.open(ROOT / f"interface_pair{number}_{side}.png").convert("RGB"))
                rgb = np.stack((image[:, :224], image[:, 224:]))
                ci = index["candidate_to_condition"][c["candidate_id"]]
                assert np.array_equal(rgb, h["future_rgb"][ci])
                checks.append({"candidate_id": c["candidate_id"], "raw_actions_exact": True,
                               "normalized_actions_exact": True, "actual_DiT_bfloat16_exact": True,
                               "decoded_RGB_matches_shared_cache": True})
report = {"passed": True, "fresh_generation_performed": False,
          "scope": "Independent verification of stored interface traces, input arithmetic and RGB artifacts",
          "checks": checks, "test_opened": False}
(ROOT / "independent_review/interface_artifacts.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
