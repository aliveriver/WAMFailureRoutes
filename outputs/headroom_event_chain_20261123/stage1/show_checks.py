import json
from pathlib import Path

root = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
d = json.loads((root / "stage1a_checks.json").read_text())
c2 = d["check2_prefix_and_seed_sensitivity"]
c3 = d["check3_timing_storage"]
print("== check 2 ==")
print("candidates_compared        ", c2["candidates_compared"])
print("all_prefixes_identical_1_2 ", c2["all_prefixes_identical_1_2"])
print("candidates_changing_after16", c2["candidates_that_change_after_16"])
print("check2 pass                ", c2["pass"])
print("r0_vs_r1 checked           ", c2["r0_vs_r1"]["checked"],
      "all_prefix_identical", c2["r0_vs_r1"]["all_prefixes_identical"])
for entry in c2["entries"]:
    print("  ", entry["state_id"][:16], "slot", entry["slot"],
          "prefix_ok", entry["prefix_identical_1_2"],
          "differs_after16", entry["differs_after_16"],
          entry["first_difference_after_16"])
print("== check 3 ==")
print("seconds", c3["seconds"])
print("bytes  ", c3["bytes"])
print("rows", len(c3["rows"]))
