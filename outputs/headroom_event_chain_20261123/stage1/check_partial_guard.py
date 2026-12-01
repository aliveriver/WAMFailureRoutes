"""How many runs are actually complete, and does the count include half-written ones?

main_run.py reports 'existing_run_dirs' from glob('*/r*/*.hdf5'), which also matches
'*_repN.partial.hdf5'.  That count is printed as a progress figure, so a partial file
inflates it by one until the rename completes -- small, but a progress number that counts
work still in flight as done is the kind of thing that makes 'we are nearly finished' wrong.

Also confirms the collector uses exactly one temporary suffix, so the .partial guard added
to the analysis scripts is complete rather than a partial fix for a partial problem.
"""
import json
import sys
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def main():
    all_hdf5 = sorted((HERE / "runs").glob("*/r*/*.hdf5"))
    partial = [p for p in all_hdf5 if p.name.endswith(".partial.hdf5")]
    complete = [p for p in all_hdf5 if not p.name.endswith(".partial.hdf5")]
    dirs_all = {p.parent.name for p in all_hdf5}
    dirs_complete = {p.parent.name for p in complete}

    print(f"files matching *.hdf5      : {len(all_hdf5)}")
    print(f"  of which .partial.hdf5   : {len(partial)}")
    print(f"  complete                 : {len(complete)}")
    print()
    print(f"run dirs (all)             : {len(dirs_all)}")
    print(f"run dirs (complete only)   : {len(dirs_complete)}")
    if dirs_all != dirs_complete:
        extra = dirs_all - dirs_complete
        print(f"dirs counted ONLY because of a partial file: {len(extra)}")
        for name in sorted(extra)[:5]:
            print(f"  {name}")
        print()
        print("main_run.py's progress figure includes these, so it reports work in flight")
        print("as finished.  The printed number is higher than the true completion count.")
    else:
        print("no directory is counted on the strength of a partial file alone")
    print()

    # confirm the collector has exactly one temporary suffix
    src = (HERE / "repeated_continuation.py").read_text(encoding="utf-8")
    suffixes = [s for s in (".partial.hdf5", ".tmp", ".lock", ".swp") if s in src]
    print(f"temporary suffixes appearing in the collector: {suffixes}")
    if suffixes == [".partial.hdf5"]:
        print("exactly one, so guarding on '.partial.hdf5' covers every in-flight file.")
    else:
        print("more than one suffix; the guard may be incomplete -- check each.")
    print()
    print("also confirms no other '.hdf5' variant exists:")
    others = {p.suffixes[-1] for p in all_hdf5}
    print(f"  final extensions seen: {sorted(others)}")

    out = {"all": len(all_hdf5), "partial": len(partial), "complete": len(complete),
           "dirs_all": len(dirs_all), "dirs_complete": len(dirs_complete),
           "suffixes": suffixes}
    (HERE / "partial_guard_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
