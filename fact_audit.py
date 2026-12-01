"""Run the pinned FACT mask itself in isolation; enumerate assets without weights."""
import ast
import argparse
import json
from pathlib import Path
import subprocess

import torch

from common import STORE, dump, log, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--base-metadata", required=True)
    p.add_argument("--space-metadata", required=True)
    p.add_argument("--source-archive", required=True)
    args = p.parse_args()
    root = Path(args.source)
    transformer = root / "world_action_model/models/transformer_wa_casual.py"
    tree = ast.parse(transformer.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_teacher_forcing_mask")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(transformer), "exec"), namespace)
    mask = namespace[node.name](12, 1, 2, 2, 2, 2, torch.device("cpu"), torch.float32)
    # P=0:3, A=3:5, G=5:7, SV=7:9, I=9:12
    allow = torch.isfinite(mask)
    reach = allow.clone()
    for _ in range(12):
        reach |= (reach.float() @ allow.float()) > 0
    checks = {
        "P_no_future": not bool(reach[:3, 3:].any()),
        "A_no_clean_target_or_future": not bool(reach[3:5, 5:].any()),
        "G_no_A_leak": not bool(reach[5:7, 3:5].any()),
        "SV_cannot_read_future_image_directly": not bool(allow[7:9, 9:].any()),
        "SV_cannot_read_future_image_indirectly": not bool(reach[7:9, 9:].any()),
        "future_image_reads_SV": bool(allow[9:, 7:9].all()),
        "future_image_reads_clean_specified_action": bool(allow[9:, 5:7].all()),
    }
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8-sig"))
    base = json.loads(Path(args.base_metadata).read_text(encoding="utf-8-sig"))
    space = json.loads(Path(args.space_metadata).read_text(encoding="utf-8-sig"))
    def files(m):
        return [{"path": s["rfilename"], "bytes": s.get("size"), "lfs": s.get("lfs")} for s in m["siblings"]]
    weights = next(s for s in metadata["siblings"] if s["rfilename"] == "transformer/diffusion_pytorch_model.bin")["size"]
    base_files = [s for s in base["siblings"] if s["rfilename"].startswith(("text_encoder/", "vae/", "tokenizer/"))]
    standard_bytes = weights + sum(s["size"] for s in base_files)
    result = {
        "status": "CPU_source_and_asset_audit_complete", "mask_checks": checks,
        "code_commit": subprocess.run(["git", "get-tar-commit-id"],
                                      input=Path(args.source_archive).read_bytes(),
                                      stdout=subprocess.PIPE, check=True).stdout.decode().strip(),
        "source_archive_sha256": sha(args.source_archive),
        "source_sha256": {str(p.relative_to(root)): sha(p) for p in (
            transformer, root / "world_action_model/pipeline/wa_pipeline.py",
            root / "world_action_model/configs/robotwin.py", root / "requirements.txt", root / "LICENSE")},
        "model_revision": metadata["sha"], "model_files": files(metadata),
        "base_revision": base["sha"], "base_files": files(base),
        "example_revision": space["sha"],
        "official_examples": [s for s in files(space) if s["path"].startswith("examples/")],
        "specified_action_interface": "WanActionPipeline.__call__(..., gt_action_condition=normalized_[B,48,14])",
        "native_action_dim": 14, "native_action_chunk": 48, "native_frames": 5,
        "native_layout": "three RoboTwin cameras in 384x192 reference canvas",
        "license": "Apache-2.0", "one_weight_plus_base_bytes": standard_bytes,
        "full_standard_assets_over_20GiB": standard_bytes > 20 * 2**30,
        "inference_status": "pending: standard assets exceed new-allocation budget; investigate sequential text-only download/cache/removal before transformer+VAE",
        "matching_examples_available": True, "failure_AUROC": None,
        "failure_AUROC_reason": "published example images/joint states have no matching executed outcome labels",
    }
    dump(STORE / "fact.json", result)
    log("FACT_CPU_audit", code_commit=result["code_commit"], mask_checks=checks,
        standard_assets_bytes=standard_bytes)
    if not all(checks.values()):
        raise RuntimeError("FACT mask contract failed")


if __name__ == "__main__":
    main()
