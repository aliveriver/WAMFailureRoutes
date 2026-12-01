"""Every stage1 script that scans runs must skip partially written files.

The collector writes '<key>_rep6.partial.hdf5' and renames it on completion.  The glob
'*_rep*.hdf5' matches the partial name too, so any analysis running concurrently can open a
file that is still being written:

  * at best h5py raises FileNotFoundError because the rename happened between glob and
    open, and the whole analysis dies -- this actually happened to run_analysis.py;
  * at worst it opens and yields a truncated trace, contributing silently wrong cells.

Both outcomes are unacceptable for a measurement whose numbers go into a gate.  This
rewrites each occurrence to filter the suffix, and reports what it changed so nothing
happens invisibly.
"""
import re
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")

# script -> the exact line prefix we expect, so a silent mismatch is caught
PATTERNS = {
    "check_events_pipeline.py": (31, 'runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))[:40]'),
    "check_onset_inblock.py": (40, 'runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))[:60]'),
    "check_seed_rule.py": (25, 'runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))'),
    "check_seed_rule_stored.py": (32, 'runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))'),
    "inspect_metadata.py": (13, 'runs = sorted((HERE / "runs").glob("*/r*/*_rep*.hdf5"))'),
}

NOTE = ("  # skip '.partial.hdf5': the collector still owns that file and opening it races\n"
        "  # the writer -- either FileNotFoundError kills the scan or a truncated trace is read\n")


def main():
    changed = []
    for name, (lineno, expected) in PATTERNS.items():
        path = HERE / name
        if not path.exists():
            print(f"{name}: missing")
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        idx = lineno - 1
        if idx >= len(lines) or lines[idx].strip() != expected:
            actual = lines[idx].strip() if idx < len(lines) else "<EOF>"
            print(f"{name}: line {lineno} does not match\n  want {expected}\n  have {actual}")
            continue
        tail = ""
        prefix = lines[idx]
        if prefix.rstrip().endswith("[:40]"):
            tail = "[:40]"
        elif prefix.rstrip().endswith("[:60]"):
            tail = "[:60]"
        new = ("runs = sorted(p for p in (HERE / \"runs\").glob(\"*/r*/*_rep*.hdf5\")\n"
               "                if not p.name.endswith(\".partial.hdf5\"))")
        if tail:
            new += tail
        lines[idx] = new
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        changed.append(name)
        print(f"{name}: patched")

    print()
    print(f"patched {len(changed)} of {len(PATTERNS)} scripts")
    print("run_analysis.py and stage1a_checks.py were patched by hand; verify their globs:")
    for name in ("run_analysis.py", "stage1a_checks.py"):
        path = HERE / name
        if not path.exists():
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "glob(" in line and "_rep" in line:
                guarded = "partial" in line or "partial" in path.read_text(
                    encoding="utf-8").splitlines()[i]
                print(f"  {name}:{i} guarded={guarded}  {line.strip()[:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
