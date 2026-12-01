#!/bin/bash
# Wait for a clean RTX 4090, then run stage 1a.
#
# "Clean" means: no compute app on that UUID, 0% utilisation, <512 MiB used.
# Never kills, renames or reprioritises anything; only observes and waits.
#
#   nohup bash gpu_watch_stage1a.sh > watch_stage1a.log 2>&1 &
#
# Every poll appends one JSON line to gpu_wait.jsonl so the wait is auditable.
#
# NOTE ON PARSING: nvidia-smi --format=csv,noheader emits values like "0 %" and
# "5410 MiB".  The unit suffix must be stripped before comparison; the first
# version of this script compared "0%" against "0" and therefore never
# recognised a free card (43 wasted polls).  Parsing is now done in python.
set -u

STAGE1=/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1
INTERVAL=${INTERVAL:-600}
MAX_POLLS=${MAX_POLLS:-72}
PY=/home/duankaidi/LIBERO-plus/.venv/bin/python

cd "$STAGE1" || exit 1

pick_gpu() {
  nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader \
    | "$PY" -c '
import subprocess, sys
busy = {line.split(",")[0].strip() for line in subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
    text=True).splitlines() if line.strip()}
for line in sys.stdin:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 5:
        continue
    index, uuid, name, used, util = parts
    used_mib = float(used.split()[0])
    util_pct = float(util.split()[0])
    if uuid in busy or "4090" not in name or util_pct != 0 or used_mib >= 512:
        continue
    print(index, uuid)
    break
'
}

for poll in $(seq 1 "$MAX_POLLS"); do
  ts=$(date -Is)
  if pick=$(pick_gpu) && [ -n "$pick" ]; then
    idx=${pick%% *}
    uuid=${pick##* }
    printf '{"time":"%s","poll":%d,"event":"free_gpu","index":"%s","uuid":"%s"}\n' \
      "$ts" "$poll" "$idx" "$uuid" >> gpu_wait.jsonl
    echo "[$ts] launching stage1a on GPU $idx ($uuid)"
    "$PY" -B driver.py --step stage1a > "stage1a_run_${ts//[:+]/}.log" 2>&1
    rc=$?
    printf '{"time":"%s","poll":%d,"event":"stage1a_finished","returncode":%d}\n' \
      "$(date -Is)" "$poll" "$rc" >> gpu_wait.jsonl
    echo "[$(date -Is)] stage1a finished with $rc"
    exit "$rc"
  fi
  busy=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';')
  printf '{"time":"%s","poll":%d,"event":"busy","gpus":"%s"}\n' "$ts" "$poll" "$busy" >> gpu_wait.jsonl
  echo "[$ts] poll $poll: no clean 4090, sleeping ${INTERVAL}s"
  sleep "$INTERVAL"
done
echo "[$(date -Is)] gave up after $MAX_POLLS polls"
exit 3
