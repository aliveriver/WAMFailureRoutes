# Future Goal entry

The next Goal may call only this package after a human review has recorded the
SHA-256 of `protocol.json`, the package code digest, data adapter digest, and
the selected method/adapter configuration. The Goal must:

1. Pass `check-input`, `make-split`, and the local synthetic tests before any model or simulator process.
2. Use only the frozen historical Spatial non-test cohort described by `protocol.json`; this release does not accept an independent-confirmation configuration. Record input and outcome hashes and verify the full identity grid. Historical `stage1/` and `stage2/` outputs are development/replay only.
3. Use a frozen split manifest, protocol hash, code hash, candidate method, repeat allocation, and query budget. It may not edit code, thresholds, event definitions, candidate counts, or statistics during execution.
4. Follow the numbered server phases below exactly; do not add a confirmation config or substitute an external cohort. Each CLI phase rechecks the release hashes. A hash mismatch, duplicate unit, incomplete grid, split overlap, missing source mapping, non-finite action, missing acquisition timestamp, or future-label leak stops the run and preserves its error/attempt record.
5. Report the four hypotheses separately: event prediction metrics, event-by-event selection gains, reliability metrics, and active-generation method comparisons. Oracle is an upper bound only.

`server.py` provides explicit supervised phases (`forecast-smoke`, `forecast`, `rollout-smoke`, `rollout`) and may start Cosmos or MuJoCo only through its private child entry after the parent records GPU inventory, mapping, headroom and budget. External process identities are not required. The ordinary CPU CLI never starts these jobs. The current cohort is historical Spatial development data, not independent confirmation. The Goal must not write code or alter any metric, event definition, repeat allocation, candidate budget, or gate. If a required adapter, GPU mapping, timestamp, or resource contract fails, stop and preserve the failed attempt record.

## Server phase order

After a human has copied the reviewed release and confirmed its protocol/code hashes on the server, use only a new absolute run directory under `/home/Data3/duankaidi/WAMFailureRoutes/paired_action_study_runs/`:

1. `server.py prepare --run RUN --gpu-hours 8` performs the CPU preparation, historical replay extraction, and seals the inputs/budget.
2. `server.py cpu-replay --run RUN` checks the frozen development readout without GPU.
3. Stop before GPU until the human confirms the deployed protocol/code hashes equal the reviewed values printed locally. If they differ, do not repair files inside this run or continue.
4. Only after that confirmation: `server.py forecast-smoke --run RUN`, then `server.py forecast`. A smoke or forecast failure blocks later phases; do not edit/retry around failed records.
5. `server.py freeze --run RUN` freezes predictions/candidates after the complete future cache is verified.
6. `server.py rollout-smoke --run RUN`, then `server.py rollout`, then `server.py score --run RUN`. A smoke failure blocks full rollout; scoring requires complete rollout coverage.

Invoke each phase with the server environment's reviewed CPU interpreter and `-B` from the verified checkout, for example `SIM_PY -B -m experiments.paired_action_hypotheses_v1.server prepare --run RUN --gpu-hours 8`. Do not use the local Windows `synthetic-run` output as server input.

The runner accepts no replacement GPU cap after preparation and enforces an aggregate ceiling of 8 GPU hours across all `paired_*` runs. Select the card with the most free memory among cards with at least 10,240 MiB free. Recheck that threshold immediately before worker launch. Do not add a peak estimate or extra reserve, filter by model, temperature, utilization or external processes, or require 10 GiB to remain free while running. Device identity is verified separately. Record an actual OOM as a worker failure; only terminate this job's supervised process group. Do not restart in a run with an incomplete or failed attempt; preserve it for human review.

The total GPU cap includes smoke attempts and retries, not just the successful phases. No GPU work is required to produce a synthetic CPU smoke test. Do not use an external idle-only GPU polling wrapper.

## Score-only repair for the completed `paired_20261128_reviewed_v1` acquisition

For that existing run **only**, resume at `server score` with `CUDA_VISIBLE_DEVICES=''` and the SIM Python interpreter. Do not re-run prepare, freeze, forecast, rollout, or any smoke phase. Do not update the acquisition seals. The scoring release must match `score_repair_code.sha256`; the run's original `frozen_trials.json` must match `7ef80accb65702780ccd77b244b28138612e45ebc2dffe01441c38ca496a2d8e`. Predictions and candidates are still validated against their acquisition release, and the analysis records both code hashes. Preserve any prior outputs or failure records; do not overwrite partial reports.

