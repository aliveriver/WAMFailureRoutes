"""Paired source bootstrap of the predeclared 2k and 8k generator endpoints."""
import json
import numpy as np

from common import STORE, dump
from metrics import report


def main():
    manifest = json.loads((STORE / "manifest.json").read_text())
    rows = [r for r in manifest["queries"] if r["split"] == "eval"]
    scores, contrasts = {}, {}
    for seed in (195, 196, 197):
        for group in ("H", "V"):
            for step, folder in [(2000, "scores_encoded"), (8000, "scores_encoded_step8000")]:
                key = f"{group}_{seed}_{step}"
                scores[key] = np.load(STORE / folder / f"{group}_{seed}/eval_scores.npy")
            contrasts[f"{group}_{seed}_8k-2k"] = (f"{group}_{seed}_8000", f"{group}_{seed}_2000")
    result = report(rows, scores, contrasts)
    result["controlled_change"] = "generator training endpoint; same data, model, scoring initialization, sample order and budget"
    dump(STORE / "training_extension_analysis.json", result)
    print(json.dumps(result["contrasts"]))


if __name__ == "__main__":
    main()
