"""Small shared routines for the Stage 2 experiment."""
import hashlib
import json
from pathlib import Path
import os
import sys
import tempfile

HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent / "stage1"
STAGE0 = HERE.parent / "stage0"


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, payload):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    Path(stream.name).replace(path)


def add_stage1():
    sys.path.insert(0, str(analysis_sources()))
    sys.path.insert(0, str(STAGE0 / "events"))


def analysis_sources():
    return Path(os.environ.get("STAGE2_ANALYSIS_SOURCES", str(STAGE1)))


def seed_for(group, decision, absolute, repetition):
    payload = json.dumps([20261116, group, [decision, absolute, "rep", repetition]], separators=(",", ":"))
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


def sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def block_sha(block):
    return hashlib.sha256(block.tobytes(order="C")).hexdigest()


def check_order(state_id):
    return hashlib.sha256(("stage2-check\0" + state_id).encode("utf-8")).hexdigest()


def state_prefix(chain):
    protocol = read_json(chain / "stage1/protocol.json")
    config = read_json(chain / "stage1/protocol_final.json")["configuration"]
    layers = {layer: protocol["order"][layer][:config[f"n_{layer}"]] for layer in ("M", "F", "S")}
    if [len(states) for states in layers.values()] != [30, 8, 32] or len(set(sum(layers.values(), []))) != 70:
        raise ValueError(f"invalid frozen layer prefixes: {chain / 'stage1/protocol.json'}")
    if config["K"] != 8 or config["repetitions"] != list(range(1, 9)):
        raise ValueError(f"invalid frozen repetition grid: {chain / 'stage1/protocol_final.json'}")
    return layers


def cell(row):
    return row["state_id"], row["offset_slot"], row["repetition"]


def frozen_inputs(chain, recal=False):
    stage2 = chain / "stage2"
    name = "protocol_kappa_recal" if recal else "protocol"
    path = stage2 / f"{name}.json"
    actual = sha(path)
    if (stage2 / f"{name}.sha256").read_text(encoding="ascii").split() != [actual, path.name]:
        raise ValueError(f"broken freeze checksum: {path}")
    protocol = read_json(path)
    if protocol["status"] != "frozen":
        raise ValueError(f"protocol isn't frozen: {path}")
    for relpath, digest in protocol["bound_files"].items():
        if sha(chain / relpath) != digest:
            raise ValueError(f"frozen input changed: {chain / relpath}")
    for name, digest in protocol["analysis_sha256"].items():
        source = analysis_sources() / name
        if sha(source) != digest:
            raise ValueError(f"regressed analysis source changed: {source}")
    return protocol, read_json(chain / protocol["manifest"]), actual
