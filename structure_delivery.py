"""Verify the new round without modifying historical delivery or test contents."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from common import ROOT, STORE, dump, sha
from metrics import auc, pairing
from model import Config
from structure_pipeline import window_range_conflicts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    protocol = json.loads((ROOT / "structure_protocol.json").read_text())
    out = Path(protocol["output_root"])
    manifest = json.loads((STORE / "manifest.json").read_text())
    assert sha(STORE / "manifest.json") == protocol["manifest_sha256"]
    assignments = {}
    for row in manifest["queries"] + manifest["windows"]:
        key = (row["task"], row["source_demo_id"])
        assert row["split"] in ("train", "eval") and row["future_t"] == row["t"] + 16
        assert assignments.setdefault(key, row["split"]) == row["split"]
    test_locks = json.loads((STORE / "audit.json").read_text())["test_locks"]
    assert all(sha(path) == digest for path, digest in test_locks.items())
    names = [f"{mode}_{seed}" for seed in protocol["generator_seeds"] for mode in protocol["main_variants"]]
    auxiliary_seeds = [195]
    if (out / "auxiliary_decision.json").exists():
        if json.loads((out / "auxiliary_decision.json").read_text())["expand"]:
            auxiliary_seeds += [196, 197]
    names += [f"{mode}_{seed}" for seed in auxiliary_seeds for mode in protocol["auxiliary_variants"]]
    missing, completed, scorers = [], {}, {}
    eval_rows = [r for r in manifest["queries"] if r["split"] == "eval"]
    labels = np.asarray([r["failure"] for r in eval_rows])
    cfg = asdict(Config(width=192, encoder_layers=2, decoder_layers=2))
    for name in names:
        run = out / name
        if not (run / "result.json").exists():
            missing.append(name + ":training")
            continue
        result = json.loads((run / "result.json").read_text())
        mode, seed = name.rsplit("_", 1)
        assert result["steps"] == 8000 and result["seed"] == int(seed) and result["config"]["future_mode"] == mode
        assert result["effective_batch"] == 16 and result["micro_batch"] == 4 and result["training_windows"] == 3347
        assert result["checkpoint_sha256"] == sha(run / "latest.pt")
        completed[name] = {"checkpoint_sha256": result["checkpoint_sha256"], "generator_seed": int(seed),
                           "training_code": result["code"], "training_cache_sha256": result.get("training_cache_sha256")}
        if args.final:
            for filename in ("export.json", "model_inference.pt", "local_inference.json"):
                if not (run / filename).exists():
                    missing.append(name + ":" + filename)
        if (run / "export.json").exists():
            export = json.loads((run / "export.json").read_text())
            assert export["source_checkpoint_sha256"] == result["checkpoint_sha256"]
            assert export["sha256"] == sha(run / "model_inference.pt")
            completed[name]["portable_export"] = export
            if (run / "local_inference.json").exists():
                portable = json.loads((run / "local_inference.json").read_text())
                assert portable["model_sha256"] == export["sha256"]
                assert portable["source_checkpoint_sha256"] == result["checkpoint_sha256"]
                assert portable["generator_seed"] == int(seed) and portable["future_mode"] == mode
                assert portable["step"] == 8000 and portable["train_statistics_equal_historical"]
                assert portable["inference"]["specified_action_unchanged"]
                assert portable["inference"]["future_shape"] == [1, 2, 3, 224, 224]
                assert portable["inference"]["proposal_shape"] == [1, 16, 7]
                completed[name]["local_inference"] = portable
        for filename in ("evaluation.json", "rgb/cache.json", "rgb_diagnostics.json", "scores/scores.json"):
            if not (run / filename).exists():
                missing.append(name + ":" + filename)
        if not (run / "scores/scores.json").exists():
            continue
        score_record = json.loads((run / "scores/scores.json").read_text())
        assert score_record["status"] == "complete" and score_record["generator_seed"] == int(seed)
        assert set(score_record["scorer_seeds"]) == {str(s) for s in protocol["scorer"]["seeds"]}
        for scorer_seed in protocol["scorer"]["seeds"]:
            values = {}
            for group in ("D", "H", "V", "R"):
                folder = run / "scores" / f"{group}_{scorer_seed}"
                if group == "D":
                    folder = STORE / "scores" / folder.name
                if group == "R":
                    folder = STORE / "scores_encoded" / folder.name
                saved = torch.load(folder / "model.pt", weights_only=False, map_location="cpu")
                assert saved["group"] == group and saved["seed"] == scorer_seed and saved["step"] == 1000
                assert asdict(Config(**saved["config"])) == cfg
                assert saved.get("encode_future", False) == (group != "D")
                if group in ("H", "V"):
                    assert saved["cache"]["checkpoint_sha256"] == result["checkpoint_sha256"]
                prediction = np.load(folder / "eval_scores.npy")
                assert prediction.shape == (406,) and np.isfinite(prediction).all()
                values[group] = prediction
                reported = score_record["scorer_seeds"][str(scorer_seed)]["groups"][group]
                assert abs(auc(labels, prediction) - reported["auroc"]) < 1e-12
                assert abs(pairing(eval_rows, prediction)["source_pair_accuracy"] - reported["source_pair_accuracy"]) < 1e-12
                assert reported["auroc_bootstrap"]["independent_sources"] == 17
                assert reported["auroc_bootstrap"]["attempted"] == 2000
                scorers[str(folder)] = {"model_sha256": sha(folder / "model.pt"), "scores_sha256": sha(folder / "eval_scores.npy")}
            hd = score_record["scorer_seeds"][str(scorer_seed)]["contrasts"]["H-D"]["auroc_difference"]
            assert abs(hd - (auc(labels, values["H"]) - auc(labels, values["D"]))) < 1e-12
    fixed_files = 0
    if args.final:
        if not missing and window_range_conflicts(out, protocol["generator_seeds"]) and auxiliary_seeds == [195]:
            missing.append("auxiliary expansion: all-window range effects disagree")
        for path, digest in manifest["files"].items():
            assert sha(path) == digest, "Original input changed: " + path
            fixed_files += 1
        for filename in ("analysis.json", "auxiliary_decision.json", "training_curves.png", "failure_scores.png", "fixed_comparison_seed195.png", "local_sync.json"):
            if not (out / filename).exists():
                missing.append(filename)
        if not missing:
            sync = json.loads((out / "local_sync.json").read_text())
            assert sync["status"] == "verified"
            assert sync["code_commit"] == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            assert sync["protocol_sha256"] == sha(ROOT / "structure_protocol.json")
            assert set(sync["reports"]) == {"local", "server", "blog"}
            assert all(digest == sha(ROOT / "RESEARCH.md") for digest in sync["reports"].values())
            required = {"analysis.json", "auxiliary_decision.json", "checks.json", "production_checks.json",
                        "bootstrap_equivalence.json", "training_curves.png", "failure_scores.png",
                        "fixed_comparison_seed195.png"}
            for name in names:
                required.update(f"{name}/{filename}" for filename in
                                ("result.json", "evaluation.json", "rgb/cache.json", "rgb_diagnostics.json",
                                 "scores/scores.json", "model_inference.pt", "export.json", "local_inference.json"))
            assert required <= sync["shared_files"].keys()
            for relative, digest in sync["shared_files"].items():
                assert not Path(relative).is_absolute() and ".." not in Path(relative).parts
                assert sha(out / relative) == digest, "Synchronized artifact differs: " + relative
            for filename in ("training_curves.png", "failure_scores.png", "fixed_comparison_seed195.png"):
                assert sync["blog_figures"][filename] == sha(out / filename)
    budget = json.loads((ROOT / "storage.json").read_text())
    total = sum(int(subprocess.check_output(["du", "-sb", p], text=True).split()[0]) for p in budget["paths"])
    cumulative = max(0, total - budget["baseline_bytes"]) + budget.get("already_added_bytes", 0)
    free = {p: shutil.disk_usage(p).free for p in budget["paths"]}
    assert cumulative < budget["limit_bytes"] and min(free.values()) > 30 * 2**30
    verified = args.final and not missing
    record = {"status": "complete" if verified else "in_progress",
              "goal_complete": verified, "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "research_sha256": sha(ROOT / "RESEARCH.md"), "protocol_sha256": sha(ROOT / "structure_protocol.json"),
              "gpu_limit": 1, "completed_generator_runs": completed, "certified_unique_scorers": scorers,
              "scorer_reuse": "D/R shared across generators; counted once by path", "missing": missing,
              "test_locks": test_locks, "test_content_opened": False, "fixed_files_verified_this_audit": fixed_files,
              "source_counts": {s: sum(v == s for v in assignments.values()) for s in ("train", "eval")},
              "cumulative_server_added_bytes": cumulative, "historical_limit_bytes": budget["limit_bytes"], "free_bytes": free}
    dump(out / "delivery.json", record)
    print(json.dumps({"status": record["status"], "completed_generators": list(completed),
                      "scorers": len(scorers), "missing_count": len(missing), "cumulative_bytes": cumulative}), flush=True)
    if args.final:
        assert not missing, "Incomplete delivery; inspect delivery.json"


if __name__ == "__main__":
    main()
