"""Rebuild SHA256SUMS.txt for a stage directory, with one consistent path convention.

Three problems in the existing stage1 manifest, all of which make it useless as a check:

  * the entries are written 'stage1/protocol.json', i.e. prefixed as if the manifest lived
    at the repository root, but the file itself sits inside stage1/.  Every entry resolves
    to a non-existent path when the manifest is used from its own directory.
  * stage0 uses a different convention ('outputs/.../stage0/...'), so the two stages cannot
    be checked by the same command.
  * it lists 13 of 184 files, and three of the recorded hashes no longer match the files --
    repeated_continuation.py is bit-identical between local and server at 79e44a21..., but
    the manifest still records bfab1e44..., a value from before commit faade24.  A manifest
    that does not verify the current tree records history, not integrity.

This writes repository-relative paths (resolvable from the repo root, which is where the
check is run) and covers every file in the stage except the manifest itself.  It prints
what changed so the rewrite is not silent.

Usage: python make_sums.py <stage_dir> [--check]
"""
import hashlib
import sys
from pathlib import Path


def resolve_repo():
    """Find the root that the manifest paths should be relative to.

    Prefers a .git ancestor (the local repository).  On the server the same artifacts live
    under the data root with no .git and no outputs/ level, so fall back to the ancestor
    that holds this study's own directory.  Paths written here are relative to whatever
    root is found, so local and server manifests are directly comparable: both name
    'headroom_event_chain_20261123/stage1/analysis.py' or 'stage1/analysis.py' depending on
    which root you stand in, and the check is run from the same place that wrote it.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists():
            return parent
    for parent in here.parents:
        if (parent / "outputs").is_dir():
            return parent
        if (parent / "headroom_event_chain_20261123").is_dir():
            return parent
    return None


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path):
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition("  ")
        if digest and name:
            out[name] = digest
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    stage = Path(sys.argv[1]).resolve()
    check_only = "--check" in sys.argv

    root = resolve_repo()
    if root is None:
        print("cannot locate repository root from", Path(__file__).resolve())
        return 2
    try:
        stage_rel = stage.relative_to(root)
    except ValueError:
        print(f"stage {stage} is outside the repository {root}")
        return 2

    manifest = stage / "SHA256SUMS.txt"
    old = read_manifest(manifest)

    entries = {}
    for path in sorted(stage.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        # Skip build artefacts: __pycache__ changes on every import and would make the
        # manifest fail for reasons that have nothing to do with the files it records.
        parts = set(path.relative_to(stage).parts)
        if "__pycache__" in parts or path.suffix in {".pyc", ".pyo"}:
            continue
        rel = (stage_rel / path.relative_to(stage)).as_posix()
        entries[rel] = sha(path)

    print(f"stage: {stage_rel}   files: {len(entries)}   previously listed: {len(old)}")

    # report what would change, keyed by basename so old prefix styles still line up
    old_by_base = {Path(k).name: (k, v) for k, v in old.items()}
    changed, added, dropped = [], [], []
    for rel, digest in entries.items():
        base = Path(rel).name
        if base in old_by_base:
            old_key, old_digest = old_by_base[base]
            if old_digest != digest:
                changed.append((rel, old_digest, digest))
            if old_key != rel:
                changed.append((rel, f"path {old_key}", rel))
        else:
            added.append(rel)
    new_bases = {Path(r).name for r in entries}
    for base, (key, _) in old_by_base.items():
        if base not in new_bases:
            dropped.append(key)

    if changed:
        print(f"\n{len(changed)} entries differ from the old manifest:")
        for rel, old_v, new_v in changed[:20]:
            print(f"  {rel}\n    was {old_v}\n    now {new_v}")
        if len(changed) > 20:
            print(f"  ... and {len(changed) - 20} more")
    if added:
        print(f"\n{len(added)} files were not listed before (first 10):")
        for rel in added[:10]:
            print(f"  {rel}")
    if dropped:
        print(f"\n{len(dropped)} listed entries no longer exist:")
        for key in dropped[:10]:
            print(f"  {key}")

    if check_only:
        bad = bool(changed or added or dropped)
        print("\nmanifest matches the tree:", not bad)
        return 1 if bad else 0

    body = "".join(f"{entries[rel]}  {rel}\n" for rel in sorted(entries))
    manifest.write_text(body, encoding="utf-8")
    print(f"\nwrote {manifest} with {len(entries)} entries (repo-relative paths)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
