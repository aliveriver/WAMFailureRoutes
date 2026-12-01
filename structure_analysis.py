"""Source-cluster diagnostics of actual decoded RGB and fixed-candidate scores."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from common import ROOT, STORE, dump, sha
from metrics import pair_table, report


def source_ci(values):
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 1 and np.isfinite(values).all()
    ids = np.random.default_rng(195).integers(len(values), size=(2000, len(values)))
    return {"source_equal_mean": float(values.mean()),
            "ci95": np.quantile(values[ids].mean(1), [.025, .975]).tolist(),
            "independent_sources": len(values), "bootstrap_repeats": 2000}


def seed_variation(scores):
    """Describe the crossed seed grid without treating its cells as independent."""
    grouped = defaultdict(dict)
    for name, result in scores.items():
        mode, seed = name.rsplit("_", 1)
        grouped[mode][seed] = result["scorer_seeds"]
    summaries = {}
    for mode, generators in grouped.items():
        generator_ids = sorted(generators)
        scorer_ids = sorted(next(iter(generators.values())))
        assert all(sorted(v) == scorer_ids for v in generators.values())
        metrics = {}
        for metric in ("H-D", "V_AUROC", "V_pair_accuracy", "R-V"):
            def value(row):
                if metric in ("H-D", "R-V"):
                    return row["contrasts"][metric]["auroc_difference"]
                key = "auroc" if metric == "V_AUROC" else "source_pair_accuracy"
                return row["groups"]["V"][key]

            grid = np.asarray([[value(generators[g][s]) for s in scorer_ids] for g in generator_ids])
            metrics[metric] = {
                "grid_generator_by_scorer": grid.tolist(),
                "mean_over_prescribed_grid": float(grid.mean()),
                "scorer_mean_by_generator": dict(zip(generator_ids, grid.mean(1).tolist())),
                "generator_sd_of_scorer_means": float(grid.mean(1).std(ddof=1)) if len(generator_ids) > 1 else None,
                "scorer_sd_within_generator": {g: float(v.std(ddof=1)) if len(v) > 1 else None
                                               for g, v in zip(generator_ids, grid)},
            }
        summaries[mode] = {"generator_seeds": generator_ids, "scorer_seeds": scorer_ids,
                           "metrics": metrics,
                           "scope": "Descriptive seed spread, not a confidence interval or independent pooled sample; D/R are reused"}
    return summaries


def summarize(records):
    dynamic_elements = sum(r["dynamic_elements"] for r in records)
    static_elements = sum(r["static_elements"] for r in records)
    elements = dynamic_elements + static_elements
    return {"images": len(records), "rgb_l1": float(np.mean([r["rgb_l1"] for r in records])),
            "copy_l1": float(np.mean([r["copy_l1"] for r in records])),
            "dynamic_l1": sum(r["dynamic_error"] for r in records) / max(1, sum(r["dynamic_elements"] for r in records)),
            "copy_dynamic_l1": sum(r["copy_dynamic_error"] for r in records) / max(1, sum(r["dynamic_elements"] for r in records)),
            "static_l1": sum(r["static_error"] for r in records) / max(1, sum(r["static_elements"] for r in records)),
            "copy_static_l1": sum(r["copy_static_error"] for r in records) / max(1, static_elements),
            "dynamic_fraction": dynamic_elements / elements,
            "dynamic_contribution_global_l1": sum(r["dynamic_error"] for r in records) / elements,
            "static_contribution_global_l1": sum(r["static_error"] for r in records) / elements}


def rgb_analysis(run, rows):
    cache = json.loads((run / "rgb/cache.json").read_text())
    assert cache["manifest_sha256"] == sha(STORE / "manifest.json")
    current, real, pred = [np.load(run / "rgb" / f"{name}.npy", mmap_mode="r")
                           for name in ("current", "real", "predicted")]
    records, groups, sources = [], defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        if row["split"] != "eval":
            continue
        truth = real[i].astype(np.float32) / 255
        error = np.abs(pred[i].astype(np.float32) / 255 - truth)
        copy = np.abs(current[i].astype(np.float32) / 255 - truth)
        mask = np.broadcast_to(copy.mean(1, keepdims=True) > .05, copy.shape)
        for camera in range(2):
            e, c, m = error[camera], copy[camera], mask[camera]
            r = {"index": i, "camera": camera, "task": row["task"], "failure": row["failure"],
                 "source": [row["task"], row["source_demo_id"]], "rgb_l1": float(e.mean()),
                 "copy_l1": float(c.mean()), "dynamic_error": float(e[m].sum(dtype=np.float64)),
                 "copy_dynamic_error": float(c[m].sum(dtype=np.float64)), "dynamic_elements": int(m.sum()),
                 "static_error": float(e[~m].sum(dtype=np.float64)),
                 "copy_static_error": float(c[~m].sum(dtype=np.float64)), "static_elements": int((~m).sum())}
            records.append(r)
            sources[tuple(r["source"])].append(r)
            for key in (f"task/{row['task']}", f"camera/{camera}", f"failure/{row['failure']}",
                        f"task_camera_failure/{row['task']}/{camera}/{row['failure']}"):
                groups[key].append(r)
    pairs, by_source = [], defaultdict(list)
    for source, success, failure in pair_table(rows):
        if rows[success]["split"] != "eval":
            continue
        assert np.array_equal(current[success], current[failure])
        dp = (pred[failure].astype(np.float32) - pred[success].astype(np.float32)) / 255
        dr = (real[failure].astype(np.float32) - real[success].astype(np.float32)) / 255
        dot = float(np.sum(dp * dr, dtype=np.float64))
        pn = float(np.sqrt(np.sum(dp * dp, dtype=np.float64)))
        rn = float(np.sqrt(np.sum(dr * dr, dtype=np.float64)))
        assert rn > 0, "Unexpected identical real futures; inspect rather than replace"
        p = {"source": list(source), "success_index": success, "failure_index": failure,
             "predicted_pair_l1": float(np.abs(dp).mean()), "real_pair_l1": float(np.abs(dr).mean()),
             "cosine": dot / (pn * rn) if pn else 0., "l2_amplitude_ratio": pn / rn,
             "signed_projection": dot / (rn * rn), "pair_difference_error_l1": float(np.abs(dp - dr).mean())}
        pairs.append(p)
        by_source[source].append(p)
    metrics = ("predicted_pair_l1", "real_pair_l1", "cosine", "l2_amplitude_ratio", "signed_projection", "pair_difference_error_l1")
    result = {"generator_seed": cache["generator_seed"], "checkpoint_sha256": cache["checkpoint_sha256"],
              "unique_eval_queries": len(records) // 2, "overall": summarize(records),
              "groups": {k: summarize(v) for k, v in groups.items()},
              "source_summaries": [{"source": list(k), **summarize(v)} for k, v in sorted(sources.items())],
              "pair_summary": {m: source_ci([np.mean([p[m] for p in v]) for v in by_source.values()]) for m in metrics},
              "pairs": pairs, "per_query_camera": records,
              "RGB_precision": "uint8 rounded actual RGB as supplied to frozen-generator scorers",
              "dynamic_mask": "abs(real-current).mean(RGB)>0.05; complement called static, neither is an object annotation",
              "CI_scope": "source-equal bootstrap conditional on this generator; independent from training-seed variation"}
    dump(run / "rgb_diagnostics.json", result)
    return result


def training_resources(run, result):
    history = [json.loads(line) for line in (run / "learning.jsonl").read_text().splitlines() if line.strip()]
    segments = []
    for record in history:
        if not segments or record["elapsed_seconds"] <= segments[-1][-1]["elapsed_seconds"] or record["step"] <= segments[-1][-1]["step"]:
            segments.append([])
        segments[-1].append(record)
    seconds = sum(s[-1]["elapsed_seconds"] for s in segments[:-1]) + result["seconds"]
    updates = sum(s[-1]["step"] - s[0]["step"] + 1 for s in segments)
    return {"recorded_training_segments": len(segments), "training_seconds": seconds,
            "recorded_executed_updates_including_replay": updates,
            "training_updates_per_second": updates / seconds,
            "training_windows_per_second": 16 * updates / seconds,
            "timing_scope": "Training loop including scheduled train monitors; sums interrupted segments; excludes data/stat initialization and initial monitor"}


def figures(out, names, analysis):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw

    colors = {"A0": "#536475", "A1": "#ba582b", "B1": "#087e8b", "A0_fast": "#a78a28", "A1_raw": "#43834d"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    metrics = [("rgb_l1", "Train-monitor RGB L1"), ("change_l1", "Train-monitor dynamic L1"),
               ("success_action_mse", "Train-monitor action MSE"),
               ("gripper_physical_sign_accuracy", "Train-monitor gripper sign accuracy")]
    for name in names:
        mode, seed = name.rsplit("_", 1)
        monitors = [(0, out / name / "initial.json")]
        monitors += [(s, out / name / f"train_monitor_{s}.json") for s in (2000, 4000, 6000, 8000)]
        points = [(s, json.loads(path.read_text())["overall"]) for s, path in monitors if path.exists()]
        for ax, (metric, title) in zip(axes.flat, metrics):
            ax.plot([s for s, _ in points], [v[metric] for _, v in points], marker={"195": "o", "196": "s", "197": "^"}[seed],
                    ms=3, lw=1, color=colors[mode], alpha=.8, label=name)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Scheduled optimizer updates")
            ax.grid(alpha=.18)
            ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(fontsize=7, ncol=3)
    fig.suptitle("Fixed train monitors; colors = architectures, markers = generator seeds")
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=180)
    plt.close(fig)
    scored = analysis["scoring"]
    if scored:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
        for name, score in scored.items():
            mode, seed = name.rsplit("_", 1)
            x = list(colors).index(mode) + (int(seed) - 196) * .2
            for ss, row in score["scorer_seeds"].items():
                xx = x + (int(ss) - 196) * .045
                entries = [(row["contrasts"]["H-D"]["auroc_difference"], row["contrasts"]["H-D"]["auroc_bootstrap"]["ci95"]),
                           (row["groups"]["V"]["auroc"], row["groups"]["V"]["auroc_bootstrap"]["ci95"]),
                           (row["groups"]["V"]["source_pair_accuracy"], row["groups"]["V"]["pair_bootstrap"]["ci95"])]
                for ax, (value, ci) in zip(axes, entries):
                    ax.vlines(xx, *ci, colors=colors[mode], alpha=.3, lw=.9)
                    ax.scatter(xx, value, s=19, color=colors[mode], marker={"195": "o", "196": "s", "197": "^"}[ss])
        for ax, title in zip(axes, ("H - D AUROC", "V AUROC", "V source-equal paired accuracy")):
            ax.set_title(title)
            ax.set_xticks(range(5), list(colors), rotation=20)
            ax.grid(axis="y", alpha=.18)
            ax.spines[["right", "top"]].set_visible(False)
        axes[0].axhline(0, color="#777777", lw=.8, ls="--")
        fig.suptitle("Each point: one generator / scorer seed; intervals: conditional source bootstrap", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / "failure_scores.png", dpi=180)
        plt.close(fig)
    main_names = [f"{mode}_195" for mode in ("A0", "A1", "B1")]
    if all(name in names and (out / name / "rgb/cache.json").exists() for name in main_names):
        selected = json.loads((out / "checks.json").read_text())["fixed_representative_indices"]
        queries = json.loads((STORE / "manifest.json").read_text())["queries"]
        arrays = {mode: np.load(out / f"{mode}_195/rgb/predicted.npy", mmap_mode="r") for mode in ("A0", "A1", "B1")}
        arrays["current"] = np.load(out / "A0_195/rgb/current.npy", mmap_mode="r")
        arrays["real"] = np.load(out / "A0_195/rgb/real.npy", mmap_mode="r")
        columns = ("current", "A0", "A1", "B1", "real")
        image = Image.new("RGB", (10 * 224, len(selected) * 248 + 24), "white")
        draw = ImageDraw.Draw(image)
        for j, label in enumerate(columns):
            draw.text((j * 448 + 4, 4), label + " | primary, wrist", fill="black")
        for y, idx in enumerate(selected):
            row = queries[idx]
            outcome = "failure" if row["failure"] else "success"
            draw.text((4, 24 + y * 248),
                      f"Fixed query {idx} | {row['task']} | {outcome} | t={row['t']}", fill="black")
            for j, label in enumerate(columns):
                for camera in range(2):
                    tile = Image.fromarray(arrays[label][idx, camera].transpose(1, 2, 0))
                    image.paste(tile, ((2 * j + camera) * 224, 48 + y * 248))
        image.save(out / "fixed_comparison_seed195.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+")
    args = p.parse_args()
    protocol = json.loads((ROOT / "structure_protocol.json").read_text())
    out = Path(protocol["output_root"])
    manifest = json.loads((STORE / "manifest.json").read_text())
    rows = manifest["queries"]
    prescribed = [f"{mode}_{seed}" for seed in protocol["generator_seeds"]
                  for mode in protocol["main_variants"] + protocol["auxiliary_variants"]]
    names = args.runs or [name for name in prescribed if (out / name / "rgb/cache.json").exists()]
    rgb, scores, resources = {}, {}, {}
    for name in names:
        run = out / name
        rgb[name] = rgb_analysis(run, rows)
        result = json.loads((run / "result.json").read_text())
        cache = json.loads((run / "rgb/cache.json").read_text())
        resources[name] = {"parameters": result["parameters"], "seconds_last_training_segment": result["seconds"],
                           "peak_allocated": result["peak_allocated"], "peak_reserved": result["peak_reserved"],
                           "inference_ms_per_query": cache["milliseconds_per_query"],
                           "training_code": result["code"], "checkpoint_sha256": result["checkpoint_sha256"]}
        resources[name].update(training_resources(run, result))
        resources[name]["training_input_backend"] = "verified shared train cache" if result.get("training_cache_sha256") else "original JPEG reader"
        if (run / "benchmark.json").exists():
            resources[name]["matched_compute_benchmark"] = json.loads((run / "benchmark.json").read_text())
        if (run / "scores/scores.json").exists():
            scores[name] = json.loads((run / "scores/scores.json").read_text())
    contrasts = {}
    for seed in protocol["generator_seeds"]:
        for left, right in (("A1", "A0"), ("B1", "A1"), ("A1_raw", "A0_fast")):
            l, r = f"{left}_{seed}", f"{right}_{seed}"
            if l not in rgb or r not in rgb:
                continue
            ls, rs = rgb[l]["source_summaries"], rgb[r]["source_summaries"]
            assert [v["source"] for v in ls] == [v["source"] for v in rs]
            c = {"RGB_source_equal_paired_differences": {
                m: source_ci([a[m] - b[m] for a, b in zip(ls, rs)])
                for m in ("rgb_l1", "dynamic_l1", "static_l1", "dynamic_contribution_global_l1", "static_contribution_global_l1")}}
            pair_metrics = ("predicted_pair_l1", "cosine", "l2_amplitude_ratio",
                            "signed_projection", "pair_difference_error_l1")
            pair_differences = defaultdict(list)
            for a, b in zip(rgb[l]["pairs"], rgb[r]["pairs"], strict=True):
                assert all(a[k] == b[k] for k in ("source", "success_index", "failure_index"))
                pair_differences[tuple(a["source"])].append([a[m] - b[m] for m in pair_metrics])
            source_differences = np.asarray([np.mean(v, axis=0) for _, v in sorted(pair_differences.items())])
            c["pair_source_equal_paired_differences"] = {
                m: source_ci(source_differences[:, i]) for i, m in enumerate(pair_metrics)}
            if l in scores and r in scores:
                ev = [row for row in rows if row["split"] == "eval"]
                c["scorer_seeds"] = {}
                for ss in protocol["scorer"]["seeds"]:
                    arrays = {f"{m}{g}": np.load(out / m / "scores" / f"{g}_{ss}" / "eval_scores.npy")
                              for m in (l, r) for g in ("H", "V")}
                    c["scorer_seeds"][str(ss)] = report(ev, arrays,
                        {f"{g}_left-right": (f"{l}{g}", f"{r}{g}") for g in ("H", "V")})
            contrasts[f"{l}-{r}"] = c
    analysis = {"runs": names, "resources": resources, "contrasts": contrasts,
         "rgb_summary": {k: {m: v[m] for m in ("overall", "pair_summary")} for k, v in rgb.items()},
         "scoring": scores, "seed_variation": seed_variation(scores), "test_content_opened": False,
         "uncertainty": "Data bootstrap conditional on fixed models; generator/scorer seeds each listed separately"}
    dump(out / "analysis.json", analysis)
    figures(out, names, analysis)
    print(json.dumps({"analyzed_runs": names, "paired_contrasts": list(contrasts)}), flush=True)


if __name__ == "__main__":
    main()
