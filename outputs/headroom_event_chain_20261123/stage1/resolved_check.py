import json
from pathlib import Path

resolved = Path("/home/Data3/duankaidi/WAMFailureRoutes/实验导航/00_总入口/08_LIBERO-Spatial当前数据")
print("exists", resolved.exists())
for name in ("manifests/sources.json", "manifests/partition_manifest.json",
             "protocol/asset_manifest.json", "raw", "qa/collection_identity.json"):
    path = resolved / name
    print(f"{name}: {path.exists()}")
identity = resolved / "qa/collection_identity.json"
if identity.exists():
    data = json.loads(identity.read_text())
    print("identity protocol_sha256", data.get("protocol_sha256"))
    print("identity keys", sorted(data))
plan = Path("/home/duankaidi/expierence/WAMFailureRoutes/plans/libero_spatial_action_consequence_20261116.json")
import hashlib
print("plan sha256", hashlib.sha256(plan.read_bytes()).hexdigest())
prefix_dirs = list((resolved / "manifests/prefixes").glob("*/"))
print("prefix dirs", len(prefix_dirs))
