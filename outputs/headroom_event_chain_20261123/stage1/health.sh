#!/bin/bash
# One-shot health check for the stage-1 main measurement.
#   bash health.sh
# Prints the process, the rate of new continuations, and the GPU state, so a
# claim of "it is running" can be checked rather than asserted.
S=/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123/stage1

echo "=== time ==="
date -Is

echo "=== processes ==="
ps -ef | grep -E 'main_run|repeated_continuation' | grep -v grep | head -5
echo "(empty above means no python driver is running)"

echo "=== continuation count, two samples 40 s apart ==="
first=$(find "$S/runs" -name '*.hdf5' | wc -l)
echo "t0 = $first"
sleep 40
second=$(find "$S/runs" -name '*.hdf5' | wc -l)
echo "t1 = $second"
echo "delta in 40 s = $((second - first))"

echo "=== per repeat ==="
for r in 1 2 3 4 5 6 7 8; do
  n=$(find "$S/runs" -path "*/r$r/*.hdf5" | wc -l)
  echo "  r$r: $n"
done

echo "=== partial files (should be 0) ==="
find "$S" -name '*.partial*' | wc -l

echo "=== gpu ==="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

echo "=== watcher ==="
ps -ef | grep -E 'gpu_watch_resume' | grep -v grep | head -2

echo "=== newest log line ==="
log=$(ls -t "$S"/main_run_*.log 2>/dev/null | head -1)
echo "log: $log"
tail -3 "$log" 2>/dev/null
