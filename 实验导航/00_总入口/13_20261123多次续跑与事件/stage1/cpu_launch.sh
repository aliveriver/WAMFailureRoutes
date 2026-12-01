#!/bin/bash
# Run a CPU-only script inside the LIBERO-plus environment (no GPU needed).
#   bash cpu_launch.sh <script> [args...]
set -u
STAGE1=/srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1
REPO=/srv/wam/code/WAMFailureRoutes
source /srv/wam/user/LIBERO-plus/env.sh
export PYTHONPATH="$REPO:$STAGE1"
export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "$1")" || exit 1
python -B "$@"
