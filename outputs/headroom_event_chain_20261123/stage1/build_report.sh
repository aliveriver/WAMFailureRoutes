#!/bin/bash
# Regenerate the stage-1 report from results.json + gate.json.
# Kept as a script so no shell quoting can mangle the arguments.
set -u
S=/home/Data3/duankaidi/WAMFailureRoutes/headroom_event_chain_20261123
PY=/home/duankaidi/expierence/WAMFailureRoutes/.venv/bin/python
LABEL=${1:-main}
RESULTS=${2:-results.json}
GATE=${3:-gate.json}
OUT=${4:-report.md}

cd "$S/stage1" || exit 1
PYTHONIOENCODING=utf-8 "$PY" make_report.py \
  --results "$RESULTS" \
  --gate "$GATE" \
  --baseline ../stage0/baseline.json \
  --label "$LABEL" \
  --out "$OUT"
rc=$?
echo "make_report rc=$rc"
head -4 "$OUT" 2>/dev/null
exit "$rc"
