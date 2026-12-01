"""Do the two collection plans differ in anything the continuation depends on? (read-only)"""
import json
from pathlib import Path

PLANS = Path("/home/duankaidi/expierence/WAMFailureRoutes/plans")
A = json.loads((PLANS / "libero_spatial_action_consequence_20261118_quantum.json").read_text())
B = json.loads((PLANS / "libero_spatial_action_consequence_20261116.json").read_text())

keys = ("proposal", "proposal_denoising_steps", "candidates_per_state", "candidate_slots",
        "action_shape", "decision_steps", "episode_limit", "protocol_seed",
        "continuation", "candidate_seed_rule", "continuation_seed_rule",
        "source_manifest_sha256", "source_structure_manifest_sha256", "primary_label",
        "short_term_label", "terminal_padding")
print(f"{'key':32s} {'quantum':42s} {'20261116':42s} same")
for key in keys:
    a = A.get("collection", {}).get(key)
    b = B.get("collection", {}).get(key)
    same = a == b
    sa = json.dumps(a, ensure_ascii=False)[:42]
    sb = json.dumps(b, ensure_ascii=False)[:42]
    print(f"{key:32s} {sa:42s} {sb:42s} {same}")

print("\nresearch_scope same:", A.get("research_scope") == B.get("research_scope"))
print("source inventory groups:",
      A.get("source_inventory", {}).get("group_count"),
      B.get("source_inventory", {}).get("group_count"))
print("settling:", A.get("settling_steps"), B.get("settling_steps"))
print("revision block:", json.dumps(A.get("revision", {}), ensure_ascii=False)[:300])
