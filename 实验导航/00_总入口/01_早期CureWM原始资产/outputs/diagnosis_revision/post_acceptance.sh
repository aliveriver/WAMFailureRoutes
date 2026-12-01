#!/usr/bin/env bash
set -euo pipefail
cd /srv/wam/code/CureWM
while [[ -e /proc/1410946/stat ]] && [[ "$(awk '{print $3}' /proc/1410946/stat)" != Z ]]; do
    sleep 30
done
grep -q ready_for_final_report_and_commit logs/diagnosis_revision_stages.log || { echo 'Pipeline did not reach final stage'; exit 2; }
CPU=(python3 scripts/guard.py --gpu none --root /srv/wam/legacy-data/CureWM --budget-file configs/diagnosis_storage.json)
CUDA_VISIBLE_DEVICES= "${CPU[@]}" --record logs/diagnosis_revision_acceptance.guard.json -- bash scripts/run_model.sh scripts/verify_full_diagnosis.py
CUDA_VISIBLE_DEVICES= "${CPU[@]}" --record logs/diagnosis_revision_e4_clipping.guard.json -- bash scripts/run_model.sh outputs/diagnosis_revision/posthoc_e4_clipping.py
printf 'POST_ACCEPTANCE_COMPLETE\n'
