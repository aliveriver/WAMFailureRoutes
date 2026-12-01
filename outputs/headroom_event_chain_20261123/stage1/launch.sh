#!/bin/bash
# Launch a stage-1 GPU job inside the LIBERO-plus environment.
#
#   bash launch.sh <gpu_index> <job_name> <script> [args...]
#
# Does not modify the environment beyond sourcing env.sh, and never touches
# other users' processes.  Prints the GPU state before and after.
set -u

GPU=${1:?gpu index required}
JOB=${2:?job name required}
shift 2

STAGE1=/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1
REPO=/home/duankaidi/expierence/WAMFailureRoutes

echo "=== nvidia-smi before ($(date -Is)) ==="
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader

cd "$STAGE1" || exit 1
# shellcheck disable=SC1091
source /home/duankaidi/LIBERO-plus/env.sh

export CUDA_VISIBLE_DEVICES="$GPU"
export MUJOCO_EGL_DEVICE_ID="$GPU"
export CONTROLLED_JOB_ID="$JOB"
export CONTROLLED_JOB_DEADLINE=$(( $(date +%s) + 21600 ))
export PYTHONPATH="$REPO:$STAGE1"
export PYTHONIOENCODING=utf-8

echo "=== launching $JOB on GPU $GPU ==="
python -B "$@"
rc=$?
echo "=== finished with $rc at $(date -Is) ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
exit "$rc"
