"""Bounded local-host download probe; never stores or downloads a full weight."""
import json
from pathlib import Path
import time
import urllib.request


def main():
    cache = Path(__file__).resolve().parent / ".cache"
    metadata = json.loads((cache / "fact_model_metadata.json").read_text(encoding="utf-8-sig"))
    sibling = next(s for s in metadata["siblings"] if s["rfilename"] == "transformer/diffusion_pytorch_model.bin")
    url = f"https://huggingface.co/Bariona/fact-wam/resolve/{metadata['sha']}/{sibling['rfilename']}?download=true"
    nbytes = 0
    begun = time.monotonic()
    result = {"model_revision": metadata["sha"], "path": sibling["rfilename"],
              "max_probe_bytes": 24 * 2**20, "complete_weight_downloaded": False}
    try:
        request = urllib.request.Request(url, headers={"Range": "bytes=0-25165823"})
        with urllib.request.urlopen(request, timeout=25) as response:
            result["status"] = response.status
            while nbytes < 24 * 2**20:
                data = response.read(min(2**20, 24 * 2**20 - nbytes))
                if not data:
                    break
                nbytes += len(data)
            # Closing intentionally ends the bounded probe, even when Range is ignored.
        result["ok"] = nbytes == 24 * 2**20
    except Exception as exc:
        result.update(ok=False, error=type(exc).__name__ + ": " + str(exc))
    result.update(bytes_read=nbytes, seconds=time.monotonic() - begun)
    result["bytes_per_second_including_connection"] = nbytes / result["seconds"]
    result["estimated_full_staged_seconds"] = (
        24589608469 / result["bytes_per_second_including_connection"] if nbytes else None)
    (cache / "fact_network_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
