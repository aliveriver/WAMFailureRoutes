#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
stage=$(pwd -P)
evidence="$stage/repair_evidence"
work="$evidence/complete_analysis"
mkdir "$work"
export CUDA_VISIBLE_DEVICES= MUJOCO_EGL_DEVICE_ID=-1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin=${1:?pass the CPU analysis Python interpreter}
protocol="$stage/protocol.json"
manifest="$stage/../stage0/candidates.json"
heights="$stage/../stage0/events/initial_heights.json"
inblock="$stage/../stage0/events/events_r0.csv"
args=(--root "$stage" --protocol "$protocol" --manifest "$manifest" --heights "$heights")

"$python_bin" -B validate_stage1_complete.py --root "$stage" --protocol "$protocol" \
    --protocol-final "$stage/protocol_final.json" --out repair_complete_grid.json
"$python_bin" -B finalize_repair_checks.py --pre-analysis
"$python_bin" -B run_analysis.py "${args[@]}" --inblock "$inblock" --out "$work/results.json"
"$python_bin" -B gate.py "${args[@]}" --results "$work/results.json" --out "$work/gate.json"
"$python_bin" -B make_report.py --results "$work/results.json" --gate "$work/gate.json" --out "$work/report.md"
"$python_bin" -B finalize_repair_checks.py --post-analysis "$work"

for artifact in results.json gate.json report.md estimator_checks.json; do
    cp -- "$work/$artifact" "$stage/.$artifact.ready"
    mv -- "$stage/.$artifact.ready" "$stage/$artifact"
done
"$python_bin" -B compare_repair_snapshot.py --final
"$python_bin" -B numbers_check.py --render
"$python_bin" -B numbers_check.py
printf '%s\n' "complete at $(date -Is)" > "$work/status.txt"
