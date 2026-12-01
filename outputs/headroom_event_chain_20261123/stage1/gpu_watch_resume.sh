#!/bin/bash
# Wait for a clean RTX 4090, then drive the stage-1 main measurement to
# completion, resuming across interruptions.
#
# "Clean" = no compute app on that UUID, 0% utilisation, <512 MiB used.
# Observes and waits only; never kills or reprioritises anything.
#
#   nohup bash gpu_wait_resume.sh > watch_resume.log 2>&1 &
#
# Why a loop and not a single launch: another user's job on this box oscillated
# between 3% and 100% utilisation while we waited.  If it reclaims the card
# mid-run, `main_run.py` dies but is idempotent (repeated_continuation.py skips
# continuations already on disk), so the right response is to wait for a clean
# card again and relaunch -- not to give up.
#
# Every attempt and every observed card state is appended to gpu_wait_resume.jsonl
# so the whole history is auditable.
set -u

STAGE1=/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1
INTERVAL=${INTERVAL:-600}
MAX_POLLS=${MAX_POLLS:-288}          # 48 hours at 10 min
MAX_ATTEMPTS=${MAX_ATTEMPTS:-6}
TARGET=${TARGET:-1400}               # r=4..8 continuations still to produce: 70 states x 4 candidates x 5 columns
PY=/home/duankaidi/LIBERO-plus/.venv/bin/python

cd "$STAGE1" || exit 1

count_runs() {
  find "$STAGE1/runs" -name '*.hdf5' 2>/dev/null | wc -l
}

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

attempt=0
for poll in $(seq 1 "$MAX_POLLS"); do
  ts=$(date -Is)
  have=$(count_runs)
  if [ "$have" -ge "$((240 + TARGET))" ]; then
    printf '{"time":"%s","poll":%d,"event":"target_reached","runs":%d}\n' \
      "$ts" "$poll" "$have" >> gpu_wait_resume.jsonl
    echo "[$ts] target reached: $have runs on disk"
    exit 0
  fi

  if pick=$(pick_gpu) && [ -n "$pick" ]; then
    idx=${pick%% *}
    uuid=${pick##* }
    attempt=$((attempt + 1))
    printf '{"time":"%s","poll":%d,"event":"free_gpu","attempt":%d,"index":"%s","uuid":"%s","runs":%d}\n' \
      "$ts" "$poll" "$attempt" "$idx" "$uuid" "$have" >> gpu_wait_resume.jsonl
    echo "[$ts] attempt $attempt: launching on GPU $idx ($uuid), $have runs present"
    log="main_run_${ts//[:+]/}.log"
    bash launch.sh "$idx" headroom_main main_run.py --repeats 4,5,6,7,8 > "$log" 2>&1
    rc=$?
    after=$(count_runs)
    printf '{"time":"%s","poll":%d,"event":"main_finished","attempt":%d,"returncode":%d,"runs":%d}\n' \
      "$(date -Is)" "$poll" "$attempt" "$rc" "$after" >> gpu_wait_resume.jsonl
    echo "[$(date -Is)] attempt $attempt finished rc=$rc, runs now $after"
    if [ "$after" -ge "$((240 + TARGET))" ]; then
      echo "[$(date -Is)] target reached after attempt $attempt"
      exit 0
    fi
    if [ "$attempt" -ge "$MAX_ATTEMPTS" ]; then
      echo "[$(date -Is)] giving up after $MAX_ATTEMPTS attempts; $after/2640 runs on disk"
      exit 4
    fi
    # the card was taken away mid-run: go back to waiting, do not spin
    sleep "$INTERVAL"
    continue
  fi

  busy=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';')
  printf '{"time":"%s","poll":%d,"event":"busy","runs":%d,"gpus":"%s"}\n' \
    "$ts" "$poll" "$have" "$busy" >> gpu_wait_resume.jsonl
  echo "[$ts] poll $poll: no clean 4090, $have runs present, sleeping ${INTERVAL}s"
  sleep "$INTERVAL"
done
echo "[$(date -Is)] gave up after $MAX_POLLS polls"
exit 3
