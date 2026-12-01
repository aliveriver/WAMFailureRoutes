"""Do the local and server copies of the SAME file agree?

The two manifests are not comparable by entry count and should not be: the server holds
the runs and the big data, the local mirror holds the small files and the write-ups.  The
meaningful check is per file -- for every path that exists on both sides, the SHA-256 must
match.  That is what section 9 means by 'verify hashes on both ends', and doing it by hand
for one file at a time is how the repeated_continuation.py drift went unnoticed.

Reads both manifests by basename.  Paths differ between the two trees (outputs/... versus
data-root...), so the basename is the join key, and any file present on both sides with a
different digest is reported.  A file present on only one side is expected and counted,
not flagged.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def read_manifest(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition("  ")
        if digest and name:
            out[name] = digest
    return out


def main(local_root, remote_root):
    stages = ["stage0", "stage1", "stage1a", "stage1b", "stage2", "stage3", "stage4"]
    report = {}
    total_both = total_mismatch = total_local_only = total_remote_only = 0

    for stage in stages:
        local = read_manifest(Path(local_root) / stage / "SHA256SUMS.txt")
        remote = read_manifest(Path(remote_root) / stage / "SHA256SUMS.txt")
        if not local and not remote:
            continue

        l_by_base = defaultdict(list)
        for path, digest in local.items():
            l_by_base[Path(path).name].append((path, digest))
        r_by_base = defaultdict(list)
        for path, digest in remote.items():
            r_by_base[Path(path).name].append((path, digest))

        both = mismatch = 0
        mismatches = []
        for base, l_entries in l_by_base.items():
            if base not in r_by_base:
                continue
            # a basename can repeat across subdirectories; require every pairing to match
            l_digests = {d for _, d in l_entries}
            r_digests = {d for _, d in r_by_base[base]}
            both += 1
            if l_digests != r_digests:
                mismatch += 1
                mismatches.append({"file": base,
                                   "local": sorted(l_digests),
                                   "remote": sorted(r_digests)})
        local_only = len(set(l_by_base) - set(r_by_base))
        remote_only = len(set(r_by_base) - set(l_by_base))
        report[stage] = {"local_entries": len(local), "remote_entries": len(remote),
                         "shared_basenames": both, "mismatch": mismatch,
                         "local_only": local_only, "remote_only": remote_only,
                         "mismatches": mismatches[:20]}
        total_both += both
        total_mismatch += mismatch
        total_local_only += local_only
        total_remote_only += remote_only

    print(f"{'stage':8s} {'local':>7s} {'remote':>7s} {'shared':>7s} {'mismatch':>9s} "
          f"{'local-only':>11s} {'remote-only':>12s}")
    for stage, row in report.items():
        print(f"{stage:8s} {row['local_entries']:7d} {row['remote_entries']:7d} "
              f"{row['shared_basenames']:7d} {row['mismatch']:9d} "
              f"{row['local_only']:11d} {row['remote_only']:12d}")

    print()
    print(f"files present on both sides: {total_both}")
    print(f"  of those, hash mismatches: {total_mismatch}")
    print(f"local-only: {total_local_only}   remote-only: {total_remote_only}")
    print()
    print("local-only and remote-only counts are expected: the server keeps the runs and")
    print("the raw data, the local mirror keeps the small files.  Only the mismatch count")
    print("is a defect.")

    if total_mismatch:
        print()
        for stage, row in report.items():
            for m in row["mismatches"]:
                print(f"  {stage}/{m['file']}")
                print(f"    local : {m['local']}")
                print(f"    remote: {m['remote']}")

    out = {"stages": report, "shared": total_both, "mismatch": total_mismatch,
           "local_only": total_local_only, "remote_only": total_remote_only,
           "pass": total_mismatch == 0}
    (Path(local_root) / "stage1" / "two_side_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if total_mismatch == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
