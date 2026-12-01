set -euo pipefail
cd /srv/wam/data/WAMFailureRoutes/headroom_event_chain_20261123/stage1
check="$PWD/repair_evidence/recomputed_cpu"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
py=/srv/wam/user/LIBERO-plus/.venv/bin/python
"$py" -B - "$check" <<'PY'
from pathlib import Path
import sys
import checks_flow_pairing as flow
import checks_known_answer as known
import checks_known_answer_retest as retest
import checks_permutation as perm
from compare_repair_snapshot import read
out = Path(sys.argv[1])
flow.CANDIDATES = Path('../stage0/candidates.json')
flow.OUT = out / 'flow_and_pairing.json'
flow.main()
known.OUT = out / 'known_answer_protocol.json'
known.main()
if not read(known.OUT)['variance_component_tests']['all_pass']:
    retest.PREV = known.OUT
    retest.OUT = out / 'known_answer_protocol_retest.json'
    retest.main()
perm.OUT = out / 'permutation_synthetic.json'
perm.main()
PY
cp -- "$check"/*.json repair_evidence/
"$py" -B check_repair_guard.py > "$check/guard_fixtures.json"
printf '%s\n' "completed at $(date -Is)" > "$check/status.txt"
