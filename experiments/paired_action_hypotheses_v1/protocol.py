"""A release has one executable protocol; accept identical copies, not silent overrides."""
import json
from pathlib import Path

from .core import ContractError, file_sha256


def load_protocol(path):
    reference = Path(__file__).with_name('protocol.json')
    digest = file_sha256(path)
    if digest != file_sha256(reference):
        raise ContractError('protocol differs from the reviewed release')
    return json.loads(reference.read_bytes()), digest
