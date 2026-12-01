#!/bin/bash
# Wait for a clean RTX 4090, then run the stage-1 main measurement.
#
# "Clean" = no compute app on that UUID, 0% utilisation, <512 MiB used.
# Observes and waits only; never kills or reprioritises anything.
#
#   nohup bash gpu_watch_main.sh > watch_main.log 2>&1 &
#
# Parsing note: nvidia-smi emits "0 %" and "5410 MiB"; the unit suffix is
# stripped before comparison (the first watcher compared "0%" to "0" and never
# recognised a free card).
set -u

STAGE1=/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1
INTERVAL=${INTERVAL:-600}
MAX_POLLS=${MAX_POLLS:-144}      # 24 hours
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
    if uuid in busy or "4090" not in name:
        continue
    if float(util.split()[0]) != 0 or float(used.split()[0]) >= 512:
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
      "$ts" "$poll" "$idx" "$uuid" >> gpu_wait_main.jsonl
    echo "[$ts] launching main measurement on GPU $idx ($uuid)"
    bash launch.sh "$idx" headroom_main main_run.py --repeats 4,5,6,7,8 \
      > "main_run_${ts//[:+]/}.log" 2>&1
    rc=$?
    printf '{"time":"%s","poll":%d,"event":"main_finished","returncode":%d}\n' \
      "$(date -Is)" "$poll" "$rc" >> gpu_wait_main.jsonl
    echo "[$(date -Is)] main finished with $rc"
    exit "$rc"
  fi
  busy=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';')
  printf '{"time":"%s","poll":%d,"event":"busy","gpus":"%s"}\n' "$ts" "$poll" "$busy" >> gpu_wait_main.jsonl
  echo "[$ts] poll $poll: no clean 4090, sleeping ${INTERVAL}s"
  sleep "$INTERVAL"
done
echo "[$(date -Is)] gave up after $MAX_POLLS polls"
exit 3
