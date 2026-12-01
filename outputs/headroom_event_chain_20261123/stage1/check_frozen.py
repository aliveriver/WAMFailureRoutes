"""Are the frozen files still frozen?

Sections 4.2, 5.1 and 5.6 freeze three files and forbid later edits: estimands.md (the estimator
definitions), protocol.json (the sampling frame) and protocol_final.json (the final sample size
and K).  A frozen file that quietly changed would invalidate every number computed after the
change, and nothing in the pipeline would complain -- the analyses would simply read the new
definitions.

So this walks the recorded hashes and compares them with the files on disk.  It also checks the
git history, because a file can be edited and restored, which leaves the content identical while
the definitions were momentarily different for anyone who ran in between.
"""
import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path("F:/实验/WAMFailureRoutes")
ROOT = REPO / "outputs/headroom_event_chain_20261123"
# The frozen hashes live in more than one place: stage0/SHA256SUMS.txt covers estimands.md,
# while protocol.sha256 and protocol_final.sha256 each cover one file.  My first version read
# only the first manifest, so two frozen files reported as 'not covered' and the script
# announced a failure that did not exist -- a check that cannot see the evidence is worse than
# no check, because it produces a confident wrong verdict.
SUMS_FILES = [ROOT / "stage0/SHA256SUMS.txt",
              ROOT / "stage1/SHA256SUMS.txt",
              ROOT / "stage1/protocol.sha256",
              ROOT / "stage1/protocol_final.sha256"]

FROZEN = {
    "stage0/estimands.md": "b104f840",
    "stage1/protocol.json": None,
    "stage1/protocol_final.json": None,
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def recorded():
    """Parse every manifest for the hashes it claims."""
    out = {}
    for sums in SUMS_FILES:
        if not sums.exists():
            continue
        for line in sums.read_text(encoding="utf-8").splitlines():
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            digest, rel = parts
            rel = rel.strip()
            for key in FROZEN:
                if rel.endswith(key):
                    out[key] = digest
    return out


def git_history(path):
    """How many commits touched this path, and when was the first."""
    try:
        res = subprocess.run(
            ["git", "-C", str(REPO), "log", "--format=%h %ad", "--date=short", "--", str(path)],
            capture_output=True, text=True, timeout=60)
        lines = [l for l in res.stdout.strip().splitlines() if l]
        return len(lines), (lines[-1] if lines else None), (lines[0] if lines else None)
    except Exception as exc:
        return None, None, repr(exc)


def main():
    claims = recorded()
    print(f"{'file':34s} {'recorded':>10s} {'on disk':>10s}  match")
    all_ok = True
    for rel in FROZEN:
        path = ROOT / rel
        if not path.exists():
            print(f"{rel:34s} MISSING")
            all_ok = False
            continue
        disk = sha(path)
        claim = claims.get(rel)
        if claim is None:
            print(f"{rel:34s} {'(absent)':>10s} {disk[:10]:>10s}  not covered by manifest")
            all_ok = False
            continue
        ok = disk == claim
        all_ok = all_ok and ok
        print(f"{rel:34s} {claim[:10]:>10s} {disk[:10]:>10s}  {'yes' if ok else 'NO'}")

    print()
    print("git history for each frozen file (commits, first, latest):")
    for rel in FROZEN:
        n, first, latest = git_history(ROOT / rel)
        print(f"  {rel:34s} commits={n}  first={first}  latest={latest}")
    print()
    print("More than one commit on a frozen file is not automatically wrong -- the freeze")
    print("commit itself is one -- but it means the file was touched after being written, and")
    print("the content hash is what settles whether the definitions changed.  A single edit")
    print("that was reverted would leave the hash intact and the history longer, which is why")
    print("both are reported.")

    print()
    if all_ok:
        print("All frozen files match their recorded hashes.")
    else:
        print("A frozen file does NOT match.  Every number computed after the change is")
        print("suspect and must be recomputed against the original definitions.")

    out = {"files": {}, "all_match": all_ok}
    for rel in FROZEN:
        path = ROOT / rel
        out["files"][rel] = {"on_disk": sha(path) if path.exists() else None,
                             "recorded": claims.get(rel)}
    (ROOT / "stage1/frozen_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
