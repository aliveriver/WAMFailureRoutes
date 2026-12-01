"""Finite single-card continuation of the prescribed architecture experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT, STORE, LEGACY, dump, sha


def command(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def window_range_conflicts(out, seeds):
    def window_metric(mode, seed, metric):
        return json.loads((out / f"{mode}_{seed}/evaluation.json").read_text())["metrics"]["overall"][metric]

    reasons = []
    for metric in ("rgb_l1", "change_l1"):
        main = [window_metric("A1", s, metric) - window_metric("A0", s, metric) for s in seeds]
        auxiliary = window_metric("A1_raw", 195, metric) - window_metric("A0_fast", 195, metric)
        if auxiliary * main[0] < 0 or auxiliary * (sum(main) / len(main)) < 0:
            reasons.append(f"Opposite all-window {metric} range-effect direction")
    return reasons


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--after-pid", type=int)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--start", action="store_true")
    args = p.parse_args()
    protocol = json.loads((ROOT / "structure_protocol.json").read_text())
    out = Path(protocol["output_root"])
    if args.start:
        handle = out / "serial.process.json"
        assert not handle.exists(), "Existing queue must be inspected before another start"
        argv = [sys.executable, str(ROOT / "structure_pipeline.py")]
        if args.after_pid:
            argv += ["--after-pid", str(args.after_pid)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1")
        with (out / "serial.log").open("ab", buffering=0) as log:
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        dump(handle, {"pid": process.pid, "command": argv, "gpu_limit": 1})
        print(json.dumps({"pid": process.pid, "waiting_for": args.after_pid}), flush=True)
        return
    if not args.execute:
        if args.after_pid:
            while True:
                process = subprocess.run(["ps", "-p", str(args.after_pid), "-o", "stat=,args="],
                                         capture_output=True, text=True).stdout.strip()
                if not process or process.split()[0].startswith("Z"):
                    break
                assert "structure_A0A1_seed195.guard.json" in process, "Wait PID identity changed"
                dump(out / "serial_queue.json", {"status": "waiting_for_owned_seed195",
                     "after_pid": args.after_pid, "gpu_limit": 1})
                time.sleep(15)
            old = json.loads((STORE / "structure_A0A1_seed195.guard.json").read_text())
            assert old["status"] == "finished" and old["returncode"] == 0, "Prior worker needs inspection"
        subprocess.run([sys.executable, str(LEGACY / "scripts/guard.py"), "--gpu", "0",
                        "--root", str(out), "--budget-file", str(ROOT / "storage.json"),
                        "--record", str(out / "serial.guard.json"), "--", sys.executable,
                        str(ROOT / "structure_pipeline.py"), "--execute"], cwd=ROOT, check=True)
        return
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    from structure_worker import wait_idle
    dump(out / "serial_queue.json", {"status": "training", "gpu_limit": 1,
         "protocol_sha256": sha(ROOT / "structure_protocol.json")})
    command(ROOT / "structure_worker.py", "--variants", *protocol["main_variants"],
            "--seeds", *protocol["generator_seeds"])
    command(ROOT / "structure_worker.py", "--variants", *protocol["auxiliary_variants"], "--seeds", 195)
    names = [f"{mode}_{seed}" for seed in protocol["generator_seeds"] for mode in protocol["main_variants"]]
    names += [f"{mode}_195" for mode in protocol["auxiliary_variants"]]
    for name in names:
        run = out / name
        seed = int(name.rsplit("_", 1)[1])
        dump(out / "serial_queue.json", {"status": "evaluation", "run": name, "gpu_limit": 1})
        if not (run / "evaluation.json").exists():
            wait_idle()
            command(ROOT / "structure_evaluate.py", "--run", run)
        if seed == 195 and not (run / "benchmark.json").exists():
            wait_idle()
            command(ROOT / "structure_evaluate.py", "--run", run, "--benchmark-only")
        wait_idle()
        command(ROOT / "cache_rgb.py", "--seed", seed, "--checkpoint", run / "latest.pt",
                "--required-step", 8000, "--output", run / "rgb",
                "--shared-inputs", STORE / "rgb_195_step8000")
        wait_idle()
        command(ROOT / "score.py", "--generator-seed", seed, "--encode-future",
                "--cache-path", run / "rgb", "--output-root", run / "scores")
    command(ROOT / "structure_analysis.py", "--runs", *names)
    command(ROOT / "structure_delivery.py")
    analysis = json.loads((out / "analysis.json").read_text())
    reasons = []
    for metric in ("rgb_l1", "dynamic_l1"):
        deltas = [analysis["contrasts"][f"A1_{s}-A0_{s}"]["RGB_source_equal_paired_differences"][metric]["source_equal_mean"]
                  for s in protocol["generator_seeds"]]
        aux = analysis["contrasts"]["A1_raw_195-A0_fast_195"]["RGB_source_equal_paired_differences"][metric]["source_equal_mean"]
        if aux * deltas[0] < 0 or aux * (sum(deltas) / len(deltas)) < 0:
            reasons.append(f"Opposite {metric} range-effect direction at matched seed195 or across main seeds")
    reasons.extend(window_range_conflicts(out, protocol["generator_seeds"]))
    def mean_hd(mode, seeds):
        values = [analysis["scoring"][f"{mode}_{s}"]["scorer_seeds"][str(ss)]["contrasts"]["H-D"]["auroc_difference"]
                  for s in seeds for ss in protocol["scorer"]["seeds"]]
        return sum(values) / len(values)
    aux_hd = mean_hd("A1_raw", [195]) - mean_hd("A0_fast", [195])
    for seeds in ([195], protocol["generator_seeds"]):
        if aux_hd * (mean_hd("A1", seeds) - mean_hd("A0", seeds)) < 0:
            reasons.append(f"Opposite H-D range-effect direction against main generator seeds {seeds}")
    dump(out / "auxiliary_decision.json", {"expand": bool(reasons), "reasons": reasons,
         "rule": "Fixed effects compared at matched seed195 and mean across prescribed main seeds; no seed selection",
         "decision_changes_architecture_or_metrics": False})
    if reasons:
        command(ROOT / "structure_worker.py", "--variants", *protocol["auxiliary_variants"], "--seeds", 196, 197)
        extra = [f"{mode}_{seed}" for seed in (196, 197) for mode in protocol["auxiliary_variants"]]
        for name in extra:
            run = out / name
            seed = int(name.rsplit("_", 1)[1])
            if not (run / "evaluation.json").exists():
                wait_idle()
                command(ROOT / "structure_evaluate.py", "--run", run)
            wait_idle()
            command(ROOT / "cache_rgb.py", "--seed", seed, "--checkpoint", run / "latest.pt",
                    "--required-step", 8000, "--output", run / "rgb",
                    "--shared-inputs", STORE / "rgb_195_step8000")
            wait_idle()
            command(ROOT / "score.py", "--generator-seed", seed, "--encode-future",
                    "--cache-path", run / "rgb", "--output-root", run / "scores")
        names.extend(extra)
        command(ROOT / "structure_analysis.py", "--runs", *names)
        command(ROOT / "structure_delivery.py")
    dump(out / "serial_queue.json", {"status": "scheduled_training_and_scoring_complete",
         "runs": names, "gpu_limit": 1, "remaining": "CPU analysis and conditional auxiliary expansion audit"})


if __name__ == "__main__":
    main()
