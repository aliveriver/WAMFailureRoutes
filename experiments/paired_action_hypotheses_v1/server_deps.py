"""Byte bindings for read-only components outside this release (Linux deployment)."""
from pathlib import Path

from .core import file_sha256
from .historical import CHAIN, PLAN_HASH, checked_json, need

REPO = Path('/home/duankaidi/expierence/WAMFailureRoutes')
LEGACY = REPO.parent/'CureWM'
PLATFORM = Path('/home/duankaidi/LIBERO-plus')
SIM_PY = PLATFORM/'.venv/bin/python'
MODEL_PY = LEGACY/'.venv-model/bin/python'
RUNS = CHAIN.parent/'paired_action_study_runs'


def dependencies():
    historical = checked_json(CHAIN/'stage2/protocol.json', PLAN_HASH)
    deploy = {REPO/name: digest for name, digest in historical['runtime_sha256'].items()}
    deploy.update({
        REPO/'controlled_consequence.py':'d2b6d26b2e7e92f40df9b552ed14cb271536038cd57255160a6985f5883e2eb4',
        REPO/'plans/libero_spatial_action_consequence_20261116.json':'1b190fcaf5893deab44fb35f46d7c8ac17da2373a8a0cdf0af06594ea9be2071',
        REPO/'plans/libero_spatial_action_consequence_20261116.execution.json':'49fcd7a3fba6d939f994ff00b64089b3c878bb74d90770e403dd16318157a530',
        CHAIN/'stage2/gpu_preflight.py':'66196672277a7faff273cc29304e490980557d463b06c19bc968a5f88b4d8e0b',
        CHAIN/'stage2/egl_uuid.py':'ee86aafccdba18dfb9eb4ddd945870ca1cc5124e57e76ab7ccb48a02bab346a1',
        LEGACY/'scripts/model_runtime.py':'64d91c7333d2dfd6ac30e4705fd67cdc7ea66173eb88d13e971c62af70af8b82',
        LEGACY/'scripts/model_worker.py':'171fd50aa4c0c632fefb2e91fc30dd0fbc0544686ae690cad64d056ad73bf2f3',
        LEGACY/'scripts/diagnosis_runtime.py':'9050dab42aa0d3290c2f43d12ab59871da00c05426d74b3356b3f3baba008fe1',
        LEGACY/'third_party/cosmos-policy/cosmos_policy/experiments/robot/cosmos_utils.py':'a95c74f33f519f4c0ce048c3ba2694989d3a7c431bf0f324a274413cde4c0b47',
        LEGACY/'third_party/cosmos-policy/cosmos_policy/models/policy_text2world_model.py':'d2d6af812e2241fa0d3d8c68620447bd0f23d236412ada9bad5c849df5b848f5',
        LEGACY/'models/libero/policy.pt':'8818528d8c9150cda0ddf8c711b0f221b21dac8ac379bd26d5690235954d33e2',
        LEGACY/'models/tokenizer/tokenizer.pth':'38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981',
        LEGACY/'models/libero/t5_embeddings.pkl':'8a03499676c6c196127c577144b9fd09bb02c30f9caf058adbcef09bb99ad8f5',
        LEGACY/'models/libero/statistics.json':'5b119a98ad7824507ddff3c6c7507ca244261ee416dcfa623876702160c580d3',
    })
    for path,digest in deploy.items():
        need(file_sha256(path) == digest, f'deployment changed: {path}')
    return {str(path):digest for path,digest in deploy.items()}
