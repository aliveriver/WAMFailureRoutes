"""How many continuations does the main run actually have to produce?

The watcher's target of 1840 was written as 240 existing + 1600 new, assuming
40 candidates per column.  This prints the real numbers from states_main.json so
the stop condition can be checked rather than assumed.
"""
import json
from pathlib import Path

HERE = Path("/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1")


def main():
    states = json.loads((HERE / "states_main.json").read_text())
    layout = json.loads((HERE / "protocol_final.json").read_text())["configuration"]
    per_column = len(states) * 4
    columns = [r for r in layout["repetitions"] if r >= 4]
    new = per_column * len(columns)
    existing = len(list((HERE / "runs").glob("*/r[123]/*.hdf5")))
    print(f"states in states_main.json : {len(states)}")
    print(f"candidates per state       : 4")
    print(f"per column                 : {per_column}")
    print(f"new columns                : {columns}  ({len(columns)} of them)")
    print(f"new continuations needed   : {new}")
    print(f"already on disk (r1..r3)   : {existing}")
    print(f"final total                : {existing + new}")
    print()
    print(f"watcher TARGET was          : 1600 (240 + 1600 = 1840)")
    print(f"correct TARGET is           : {new} ({existing} + {new} = {existing + new})")
    print()
    if new != 1600:
        print("MISMATCH: the watcher will stop early or late; "
              "the stop condition must be the count on disk, not a guessed constant.")
    else:
        print("The 1600 figure matches.")


if __name__ == "__main__":
    main()
