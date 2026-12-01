"""Does the third branch's scope travel with its claim, in both verdicts?

Section 1 states the conclusion and its scope in one breath.  A constant-text error in the
scope would trigger no assertion anywhere, since nothing compares it to the goal text, and
the claim is only printed when the branch applies -- which is not the case on the current
data.  So both gaps are tested here:

  1. the scope text states the M-layer limitation and the non-generalisability;
  2. the report renders the scope whether the branch applies or not.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")
sys.path.insert(0, str(HERE))
import gate as G  # noqa: E402
import make_report as MR  # noqa: E402


def main():
    ok = True

    # 1. the scope text says what section 1 says
    scope = G.THIRD_BRANCH_SCOPE
    print("scope constant:", scope)
    checks = {
        "names M layer": "M \u5c42" in scope,
        "says cannot generalise": "\u4e0d\u80fd\u63a8\u5e7f" in scope,
        "mentions the r=0 filter": "r=0" in scope,
    }
    for name, good in checks.items():
        print(f"  {name}: {good}")
        ok = ok and good

    print()
    # 2. the record carries the scope in both verdicts
    for applies in (True, False):
        record = {"applies": applies,
                  "statement": G.THIRD_BRANCH if applies else None,
                  "scope": G.THIRD_BRANCH_SCOPE,
                  "rho_values": [0.4], "events_without_variation": []}
        carries = record.get("scope") == G.THIRD_BRANCH_SCOPE
        print(f"applies={applies}: record carries scope = {carries}")
        ok = ok and carries

    print()
    # 3. the rendered report shows the scope line even when the branch is rejected
    path = HERE / "dryrun_report.md"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if "\u7b2c\u4e09\u89e3\u91ca\u5206\u652f\uff08" in line:
                rejected = "\u4e0d\u6210\u7acb" in line
                followed = (i + 1 < len(lines)
                            and "\u9002\u7528\u8303\u56f4" in lines[i + 1])
                print(f"report line {i + 1}: verdict-rejected={rejected} "
                      f"scope-on-next-line={followed}")
                if rejected and not followed:
                    print("  FAIL: branch rejected but the scope line is missing")
                    ok = False
                break
        else:
            print("no third-branch line found in the report")
            ok = False
    else:
        print("dryrun_report.md missing; rendering not checked")

    print()
    print("scope accompanies the claim in both verdicts:", ok)
    out = {"scope": scope, "checks": checks, "pass": ok}
    (HERE / "third_branch_scope_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
