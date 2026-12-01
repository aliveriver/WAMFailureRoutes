"""Whitelist-only staged FACT assets; never retain text weights with the policy."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

from common import ROOT, STORE, dump, log, sha

FACT = STORE / "fact"
BASE = FACT / "base"
PROXY = "http://127.0.0.1:18980"


def new_bytes():
    return sum(int(subprocess.check_output(["du", "-sb", str(p)], text=True).split()[0])
               for p in (ROOT, STORE))


def download(repo, revision, sibling, target, kind="models"):
    target = Path(target)
    expected = sibling["size"]
    checksum = (sibling.get("lfs") or {}).get("sha256")
    if target.exists() and target.stat().st_size == expected:
        if checksum and sha(target) != checksum:
            raise RuntimeError("Existing asset checksum mismatch")
        return
    if new_bytes() + expected > 20 * 2**30:
        raise RuntimeError("Staged asset would exceed 20 GiB; baseline unchanged")
    if shutil.disk_usage(STORE).free - expected < 30 * 2**30:
        raise RuntimeError("Download would violate disk reserve")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": PROXY}))
    prefix = "" if kind == "models" else "spaces/"
    url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{sibling['rfilename']}?download=true"
    begun, last_report = time.monotonic(), 0
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected:
            raise RuntimeError("Partial asset larger than expected")
        if offset == expected:
            break
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        try:
            with opener.open(request, timeout=30) as response:
                if offset and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                    raise RuntimeError("Server refused exact Range resume")
                with partial.open("ab") as stream:
                    while True:
                        chunk = response.read(2**20)
                        if not chunk:
                            break
                        stream.write(chunk)
                        offset += len(chunk)
                        if offset > expected:
                            raise RuntimeError("Asset larger than pinned size")
                        now = time.monotonic()
                        if now - last_report > 20:
                            log("FACT_download_progress", path=sibling["rfilename"], bytes=offset,
                                expected=expected, seconds=now - begun, attempt=attempt)
                            last_report = now
                        if now - begun > 3600:
                            raise RuntimeError("Download time limit reached; partial retained")
            if offset == expected:
                break
        except (OSError, TimeoutError) as exc:
            log("FACT_download_retry", path=sibling["rfilename"], attempt=attempt, error=str(exc))
            if attempt == 3:
                raise
    if not partial.exists() or partial.stat().st_size != expected:
        raise RuntimeError("Incomplete asset; not published")
    digest = sha(partial)
    if checksum and digest != checksum:
        raise RuntimeError("Pinned LFS checksum mismatch")
    partial.replace(target)
    log("FACT_asset_complete", path=sibling["rfilename"], bytes=expected, sha256=digest,
        seconds=time.monotonic() - begun)


def encode():
    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel
    torch.set_num_threads(2)
    scenarios = json.loads((FACT / "examples/scenarios.json").read_text())
    scenario = next(s for s in scenarios if s["slug"] == "beat_block_hammer")
    tokenizer = AutoTokenizer.from_pretrained(BASE / "tokenizer", local_files_only=True)
    encoder = UMT5EncoderModel.from_pretrained(
        BASE / "text_encoder", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True).eval()
    batch = tokenizer([scenario["instruction"]], padding="max_length", max_length=512,
                      truncation=True, add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
    begun = time.monotonic()
    with torch.inference_mode():
        hidden = encoder(**batch).last_hidden_state
    length = int(batch.attention_mask.sum())
    embedding = torch.zeros(64, hidden.shape[-1], dtype=torch.float32)
    embedding[:min(length, 64)] = hidden[0, :min(length, 64)].float()
    torch.save(embedding, FACT / "prompt.pt")
    dump(FACT / "scenario.json", scenario)
    log("FACT_prompt_cached", shape=list(embedding.shape), seconds=time.monotonic() - begun,
        instruction=scenario["instruction"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encode-only", action="store_true")
    args = p.parse_args()
    if args.encode_only:
        encode()
        return
    fact = json.loads((ROOT / ".cache/fact_model_metadata.json").read_text(encoding="utf-8-sig"))
    base = json.loads((ROOT / ".cache/fact_base_metadata.json").read_text(encoding="utf-8-sig"))
    space = json.loads((ROOT / ".cache/fact_space_metadata.json").read_text(encoding="utf-8-sig"))
    text_files = [s for s in base["siblings"] if s["rfilename"].startswith(("text_encoder/", "tokenizer/"))]
    model_files = [s for s in fact["siblings"] if s["rfilename"] in (
        "transformer/config.json", "transformer/diffusion_pytorch_model.bin", "norm_stats_delta.json")]
    vae_files = [s for s in base["siblings"] if s["rfilename"].startswith(("vae/", "scheduler/")) or s["rfilename"] == "model_index.json"]
    example_files = [s for s in space["siblings"] if s["rfilename"] == "examples/scenarios.json"
                     or s["rfilename"].startswith("examples/beat_block_hammer/")]
    FACT.mkdir(exist_ok=True)
    for s in example_files:
        download("Bariona/fact-world-action-model", space["sha"], s, FACT / s["rfilename"], kind="spaces")
    text_ledger = []
    if not (FACT / "prompt.pt").exists():
        for s in text_files:
            path = BASE / s["rfilename"]
            download("Wan-AI/Wan2.2-TI2V-5B-Diffusers", base["sha"], s, path)
            text_ledger.append({"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size})
        dump(FACT / "temporary_text_assets.json", {"files": text_ledger, "purpose": "generate one official example prompt"})
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        subprocess.run([str(ROOT / ".venv-fact/bin/python"), str(ROOT / "fact_assets.py"), "--encode-only"],
                       cwd=ROOT, env=env, check=True)
    # Only files this task downloaded, whose content still matches, can be removed.
    ledger = FACT / "temporary_text_assets.json"
    if ledger.exists():
        for item in json.loads(ledger.read_text())["files"]:
            path = Path(item["path"])
            if path.is_relative_to(BASE / "text_encoder") and path.exists():
                if sha(path) != item["sha256"]:
                    raise RuntimeError("Temporary owned text asset changed; refusing removal")
                path.unlink()
    if not (FACT / "prompt.pt").exists():
        raise RuntimeError("Prompt missing; transformer download forbidden")
    for s in model_files:
        download("Bariona/fact-wam", fact["sha"], s, FACT / "checkpoint" / s["rfilename"])
    for s in vae_files:
        download("Wan-AI/Wan2.2-TI2V-5B-Diffusers", base["sha"], s, BASE / s["rfilename"])
    dump(FACT / "assets.json", {
        "status": "ready", "model_revision": fact["sha"], "base_revision": base["sha"],
        "example_revision": space["sha"], "new_allocation_bytes": new_bytes(),
        "files": {str(p): sha(p) for p in FACT.rglob("*") if p.is_file() and not p.name.endswith(".partial")},
        "temporary_text_weights_removed_after_prompt_cache": True,
        "only_failure_cotrained_checkpoint": True})
    log("FACT_assets_ready", allocated_bytes=new_bytes())


if __name__ == "__main__":
    main()
