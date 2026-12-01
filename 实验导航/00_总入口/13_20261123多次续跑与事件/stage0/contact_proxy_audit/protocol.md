# Physical divergence / co-movement proxy audit protocol

- Fixed at: 2026-11-20T22:11:36.3049333+08:00
- Scope: fixed anonymous 124-candidate manifest from carry_event_server_readonly_20261120T2137Z; fixed 186 unordered within-state pairs. No reselection.
- Strata: 23 non-development mixed-outcome discovery states; 7 development mixed-outcome directional-review states; one all-success counterexample state state_77e17c0bab74b37cb0b802f7af24572d, reported separately.
- Server mode: read-only HDF5 access via existing Python/h5py; no env.step, replay, GPU, training, download, or server writes.

## Blindness

The server script receives only anonymous candidate IDs and non-outcome metadata. Before outcome reveal it reads only object_pose, proprio[:,2:5] (recorded robot0_eef_pos/grip_site world position in metres), finger_contacts, and truth/t_plus_16 fields for alignment. It does not read success, reward, termination, outcome-named filenames, or pair labels. The blind JSON is hashed and copied into the local blinded tables before the frozen index success field is read. Any unavoidable prior disclosure is limited to the already-existing geometry-stop report and is not treated as new evidence.

## Fixed measurements and engineering thresholds

- State index 0 is branch t=0. The verified truth/t_plus_16 record equals state index 16; t+16 means the observation after the 16th action, not array index 16 by assumption.
- Contact baseline C: any recorded finger_contacts true. Contact pair divergence requires different binary contact state for 3 consecutive comparable states; first start and confirmation state are both recorded.
- Target divergence: candidate target translation differs by >= 0.005 m or quaternion angular difference >= 5 degrees for 3 consecutive comparable states.
- EEF divergence: recorded grip_site position differs by >= 0.005 m for 3 consecutive comparable states. This is an execution-difference control, not a physical outcome by itself.
- Comprehensive physical divergence: target divergence OR contact divergence, with the same 3-state confirmation rule. EEF-only differences never trigger it.
- ef_object_comovement_proxy: within one candidate, target single-step translation >= 0.002 m, EEF single-step translation >= 0.003 m, target/EEF displacement residual <= 0.015 m, movement cosine >= 0.5, and at least one finger contact, for 3 consecutive transitions. This is an engineering screening proxy, not proof of grasp/carry; pushing, collision, and brushing cannot always be separated by these saved fields.
- Proxy state is 0 before confirmation, 1 after confirmation, and 2 after the first subsequent confirmed absence. A candidate with contact but no proxy confirmation is proxy_uncertain; no contact and no confirmation is proxy_not_established.
- All thresholds and persistence rules were fixed before reading outcomes. They are not validated physical equivalence standards.

## Time and missingness

A confirmation at state 1--15 is lock; 16--18 is oundary; >=19 is continuation. A start at 15 confirmed at 18 is boundary, not block-confirmed. Pair comparisons use the common observed interval only. A shorter branch is marked cannot_compare_after; no missing tail is called no divergence. 
ot_observed means no confirmed event in the comparable interval; alignment failure aborts the batch rather than being called negative.

## Planned reveal

First save anonymous_candidate_manifest.csv, event_annotations_blinded.csv, pair_metrics_blinded.csv, and their blind hash. Only then join frozen success labels from the existing index, generate revealed_pair_analysis.csv and summaries. This audit is descriptive and does not estimate model prediction or execution benefit.
