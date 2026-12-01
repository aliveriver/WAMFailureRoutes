# Frozen Cosmos and RGB encoder: consequence readout comparison

All results below use the development eval pool. Formal test remains sealed. Scores use real episode-level executed success labels, not success at step 16. Candidate selection is offline and is not a closed-loop success rate.

New heads predict binary success probabilities. Released Cosmos scores are one-step native discounted values and are not calibrated success probabilities. All new heads share generated RGB, a frozen pure-RGB Wan encoder, data, losses, source-balanced schedules and fixed 2000-step endpoints. No eval checkpoint selection.

## Main and preregistered family holdout results

Mean and sample standard deviation across seeds 195/196/197 are reported for new heads. Confidence intervals resample association groups 2000 times and retain candidate and pair reuse inside groups. They are intervals of the three-seed mean, not intervals from treating all pairs as independent. Native Cosmos has no readout-training seed replication.

### primary

Subset `full`: 17 candidate groups, 17 pair groups, 1425 unique candidates, 7108 pairs and 3299 mixed-outcome pairs.

| Readout | AUROC mean | Mixed accuracy mean +/- seed SD | Mixed accuracy group CI95 | Selected success all |
| --- | --- | --- | --- | --- |
| Native Cosmos | 0.5623 | 0.6654 +/- 0.0000 | [0.5674, 0.7591] | 0.4975 |
| Single future Transformer | 0.5942 | 0.4884 +/- 0.0314 | [0.4499, 0.5237] | 0.4153 |
| Dual future Transformer | 0.5981 | 0.6889 +/- 0.0097 | [0.6546, 0.7190] | 0.5084 |
| Matched dual future difference | 0.6029 | 0.6714 +/- 0.0061 | [0.6103, 0.7224] | 0.5003 |
| Current and two actions Transformer | 0.8863 | 0.9316 +/- 0.0086 | [0.9031, 0.9587] | 0.6210 |

| Readout | Seed | AUROC | Joint mixed accuracy | Independent-value mixed accuracy |
| --- | --- | --- | --- | --- |
| Single future Transformer | 195 | 0.6009 | 0.5186 | 0.5183 |
| Single future Transformer | 196 | 0.6170 | 0.4559 | 0.4559 |
| Single future Transformer | 197 | 0.5648 | 0.4906 | 0.4906 |
| Dual future Transformer | 195 | 0.6059 | 0.6781 | 0.4467 |
| Dual future Transformer | 196 | 0.6033 | 0.6969 | 0.4577 |
| Dual future Transformer | 197 | 0.5850 | 0.6919 | 0.4588 |
| Matched dual future difference | 195 | 0.6013 | 0.6716 | 0.4732 |
| Matched dual future difference | 196 | 0.6021 | 0.6775 | 0.4754 |
| Matched dual future difference | 197 | 0.6053 | 0.6652 | 0.4429 |
| Current and two actions Transformer | 195 | 0.8859 | 0.9386 | 0.9045 |
| Current and two actions Transformer | 196 | 0.8813 | 0.9219 | 0.9142 |
| Current and two actions Transformer | 197 | 0.8917 | 0.9342 | 0.9233 |

Subset `fixed_near`: 17 candidate groups, 17 pair groups, 354 unique candidates, 634 pairs and 241 mixed-outcome pairs.

| Readout | AUROC mean | Mixed accuracy mean +/- seed SD | Mixed accuracy group CI95 | Selected success all |
| --- | --- | --- | --- | --- |
| Native Cosmos | 0.4277 | 0.1950 +/- 0.0000 | [0.1130, 0.3048] | 0.5662 |
| Single future Transformer | 0.5334 | 0.4903 +/- 0.1271 | [0.4348, 0.5519] | 0.6785 |
| Dual future Transformer | 0.4942 | 0.4799 +/- 0.0625 | [0.3895, 0.5614] | 0.6746 |
| Matched dual future difference | 0.4974 | 0.4474 +/- 0.0179 | [0.3371, 0.5428] | 0.6622 |
| Current and two actions Transformer | 0.5775 | 0.8001 +/- 0.0263 | [0.6907, 0.8963] | 0.7963 |

| Readout | Seed | AUROC | Joint mixed accuracy | Independent-value mixed accuracy |
| --- | --- | --- | --- | --- |
| Single future Transformer | 195 | 0.5498 | 0.5768 | 0.5768 |
| Single future Transformer | 196 | 0.5340 | 0.5498 | 0.5498 |
| Single future Transformer | 197 | 0.5166 | 0.3444 | 0.3444 |
| Dual future Transformer | 195 | 0.4811 | 0.4606 | 0.7220 |
| Dual future Transformer | 196 | 0.5268 | 0.5498 | 0.5477 |
| Dual future Transformer | 197 | 0.4747 | 0.4295 | 0.5083 |
| Matched dual future difference | 195 | 0.4699 | 0.4668 | 0.6909 |
| Matched dual future difference | 196 | 0.4954 | 0.4440 | 0.6888 |
| Matched dual future difference | 197 | 0.5270 | 0.4315 | 0.6432 |
| Current and two actions Transformer | 195 | 0.5787 | 0.8050 | 0.6888 |
| Current and two actions Transformer | 196 | 0.5715 | 0.8237 | 0.8693 |
| Current and two actions Transformer | 197 | 0.5824 | 0.7718 | 0.7386 |

Paired differences use the same source-group draws for both models.

| Comparison | Metric | Mean difference | Paired group CI95 |
| --- | --- | --- | --- |
| full/current_dual_future_transformer_minus_current_single_future_transformer | mixed_accuracy | 0.2006 | [0.1440, 0.2522] |
| full/current_dual_future_transformer_minus_current_single_future_transformer | AUROC | 0.0038 | [-0.0146, 0.0203] |
| full/current_dual_future_transformer_minus_current_single_future_transformer | selected_success_all | 0.0931 | [0.0644, 0.1192] |
| full/current_matched_dual_future_difference_minus_current_dual_future_transformer | mixed_accuracy | -0.0175 | [-0.0603, 0.0193] |
| full/current_matched_dual_future_difference_minus_current_dual_future_transformer | AUROC | 0.0048 | [-0.0209, 0.0348] |
| full/current_matched_dual_future_difference_minus_current_dual_future_transformer | selected_success_all | -0.0081 | [-0.0278, 0.0087] |
| full/current_matched_dual_future_difference_minus_current_single_future_transformer | mixed_accuracy | 0.1830 | [0.1101, 0.2524] |
| full/current_matched_dual_future_difference_minus_current_single_future_transformer | AUROC | 0.0087 | [-0.0179, 0.0397] |
| full/current_matched_dual_future_difference_minus_current_single_future_transformer | selected_success_all | 0.0850 | [0.0510, 0.1187] |
| full/current_matched_dual_future_difference_minus_current_dual_action_transformer | mixed_accuracy | -0.2602 | [-0.3294, -0.2045] |
| full/current_matched_dual_future_difference_minus_current_dual_action_transformer | AUROC | -0.2834 | [-0.3140, -0.2477] |
| full/current_matched_dual_future_difference_minus_current_dual_action_transformer | selected_success_all | -0.1208 | [-0.1531, -0.0962] |
| fixed_near/current_dual_future_transformer_minus_current_single_future_transformer | mixed_accuracy | -0.0104 | [-0.1130, 0.0874] |
| fixed_near/current_dual_future_transformer_minus_current_single_future_transformer | AUROC | -0.0392 | [-0.0748, -0.0003] |
| fixed_near/current_dual_future_transformer_minus_current_single_future_transformer | selected_success_all | -0.0039 | [-0.0440, 0.0330] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_future_transformer | mixed_accuracy | -0.0325 | [-0.1077, 0.0350] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_future_transformer | AUROC | 0.0032 | [-0.0454, 0.0564] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_future_transformer | selected_success_all | -0.0124 | [-0.0410, 0.0130] |
| fixed_near/current_matched_dual_future_difference_minus_current_single_future_transformer | mixed_accuracy | -0.0429 | [-0.1625, 0.0660] |
| fixed_near/current_matched_dual_future_difference_minus_current_single_future_transformer | AUROC | -0.0360 | [-0.0999, 0.0292] |
| fixed_near/current_matched_dual_future_difference_minus_current_single_future_transformer | selected_success_all | -0.0163 | [-0.0642, 0.0242] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_action_transformer | mixed_accuracy | -0.3527 | [-0.5080, -0.2067] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_action_transformer | AUROC | -0.0801 | [-0.1865, 0.0354] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_action_transformer | selected_success_all | -0.1341 | [-0.2056, -0.0722] |

### wrist_tilt_holdout

Subset `full`: 17 candidate groups, 17 pair groups, 549 unique candidates, 1729 pairs and 856 mixed-outcome pairs.

| Readout | AUROC mean | Mixed accuracy mean +/- seed SD | Mixed accuracy group CI95 | Selected success all |
| --- | --- | --- | --- | --- |
| Native Cosmos | 0.5953 | 0.5304 +/- 0.0000 | [0.4096, 0.6774] | 0.4060 |
| Single future Transformer | 0.4991 | 0.5058 +/- 0.0472 | [0.4475, 0.5501] | 0.3939 |
| Dual future Transformer | 0.5238 | 0.6435 +/- 0.0505 | [0.6004, 0.6950] | 0.4620 |
| Matched dual future difference | 0.4983 | 0.5843 +/- 0.0321 | [0.5130, 0.6773] | 0.4327 |
| Current and two actions Transformer | 0.7736 | 0.9124 +/- 0.0253 | [0.8645, 0.9492] | 0.5951 |

| Readout | Seed | AUROC | Joint mixed accuracy | Independent-value mixed accuracy |
| --- | --- | --- | --- | --- |
| Single future Transformer | 195 | 0.4773 | 0.4539 | 0.4539 |
| Single future Transformer | 196 | 0.4833 | 0.5175 | 0.5175 |
| Single future Transformer | 197 | 0.5367 | 0.5461 | 0.5461 |
| Dual future Transformer | 195 | 0.5312 | 0.5853 | 0.5426 |
| Dual future Transformer | 196 | 0.5025 | 0.6706 | 0.4661 |
| Dual future Transformer | 197 | 0.5377 | 0.6746 | 0.6250 |
| Matched dual future difference | 195 | 0.5230 | 0.5473 | 0.4182 |
| Matched dual future difference | 196 | 0.5181 | 0.6040 | 0.4679 |
| Matched dual future difference | 197 | 0.4537 | 0.6016 | 0.4369 |
| Current and two actions Transformer | 195 | 0.7791 | 0.8914 | 0.8318 |
| Current and two actions Transformer | 196 | 0.7512 | 0.9404 | 0.8008 |
| Current and two actions Transformer | 197 | 0.7906 | 0.9054 | 0.8230 |

Subset `fixed_near`: 12 candidate groups, 12 pair groups, 58 unique candidates, 49 pairs and 22 mixed-outcome pairs.

| Readout | AUROC mean | Mixed accuracy mean +/- seed SD | Mixed accuracy group CI95 | Selected success all |
| --- | --- | --- | --- | --- |
| Native Cosmos | 0.6282 | 0.2273 +/- 0.0000 | [0.0625, 0.4211] | 0.5918 |
| Single future Transformer | 0.4476 | 0.5833 +/- 0.0798 | [0.2917, 0.7322] | 0.7517 |
| Dual future Transformer | 0.4491 | 0.6667 +/- 0.0694 | [0.4804, 0.9259] | 0.7891 |
| Matched dual future difference | 0.4863 | 0.6894 +/- 0.0798 | [0.4706, 0.9167] | 0.7993 |
| Current and two actions Transformer | 0.4870 | 0.9242 +/- 0.0946 | [0.8529, 1.0000] | 0.9048 |

| Readout | Seed | AUROC | Joint mixed accuracy | Independent-value mixed accuracy |
| --- | --- | --- | --- | --- |
| Single future Transformer | 195 | 0.4375 | 0.5909 | 0.5909 |
| Single future Transformer | 196 | 0.4097 | 0.5000 | 0.5000 |
| Single future Transformer | 197 | 0.4956 | 0.6591 | 0.6591 |
| Dual future Transformer | 195 | 0.4848 | 0.7273 | 0.4773 |
| Dual future Transformer | 196 | 0.4470 | 0.6818 | 0.5227 |
| Dual future Transformer | 197 | 0.4154 | 0.5909 | 0.6364 |
| Matched dual future difference | 195 | 0.5429 | 0.6136 | 0.3636 |
| Matched dual future difference | 196 | 0.4381 | 0.6818 | 0.3636 |
| Matched dual future difference | 197 | 0.4779 | 0.7727 | 0.3182 |
| Current and two actions Transformer | 195 | 0.5587 | 1.0000 | 0.5227 |
| Current and two actions Transformer | 196 | 0.3832 | 0.9545 | 0.3409 |
| Current and two actions Transformer | 197 | 0.5189 | 0.8182 | 0.4091 |

Paired differences use the same source-group draws for both models.

| Comparison | Metric | Mean difference | Paired group CI95 |
| --- | --- | --- | --- |
| full/current_dual_future_transformer_minus_current_single_future_transformer | mixed_accuracy | 0.1377 | [0.0742, 0.2191] |
| full/current_dual_future_transformer_minus_current_single_future_transformer | AUROC | 0.0247 | [-0.0094, 0.0667] |
| full/current_dual_future_transformer_minus_current_single_future_transformer | selected_success_all | 0.0682 | [0.0343, 0.1113] |
| full/current_matched_dual_future_difference_minus_current_dual_future_transformer | mixed_accuracy | -0.0592 | [-0.1166, 0.0169] |
| full/current_matched_dual_future_difference_minus_current_dual_future_transformer | AUROC | -0.0255 | [-0.0743, 0.0080] |
| full/current_matched_dual_future_difference_minus_current_dual_future_transformer | selected_success_all | -0.0293 | [-0.0606, 0.0078] |
| full/current_matched_dual_future_difference_minus_current_single_future_transformer | mixed_accuracy | 0.0785 | [-0.0198, 0.2088] |
| full/current_matched_dual_future_difference_minus_current_single_future_transformer | AUROC | -0.0008 | [-0.0506, 0.0391] |
| full/current_matched_dual_future_difference_minus_current_single_future_transformer | selected_success_all | 0.0388 | [-0.0100, 0.1025] |
| full/current_matched_dual_future_difference_minus_current_dual_action_transformer | mixed_accuracy | -0.3281 | [-0.4104, -0.2191] |
| full/current_matched_dual_future_difference_minus_current_dual_action_transformer | AUROC | -0.2754 | [-0.3834, -0.1756] |
| full/current_matched_dual_future_difference_minus_current_dual_action_transformer | selected_success_all | -0.1624 | [-0.2175, -0.0963] |
| fixed_near/current_dual_future_transformer_minus_current_single_future_transformer | mixed_accuracy | 0.0833 | [-0.2174, 0.6061] |
| fixed_near/current_dual_future_transformer_minus_current_single_future_transformer | AUROC | 0.0015 | [-0.1040, 0.1333] |
| fixed_near/current_dual_future_transformer_minus_current_single_future_transformer | selected_success_all | 0.0374 | [-0.1042, 0.2698] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_future_transformer | mixed_accuracy | 0.0227 | [-0.3847, 0.3182] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_future_transformer | AUROC | 0.0372 | [-0.0768, 0.1550] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_future_transformer | selected_success_all | 0.0102 | [-0.1759, 0.1307] |
| fixed_near/current_matched_dual_future_difference_minus_current_single_future_transformer | mixed_accuracy | 0.1061 | [-0.1190, 0.5154] |
| fixed_near/current_matched_dual_future_difference_minus_current_single_future_transformer | AUROC | 0.0387 | [-0.0496, 0.1174] |
| fixed_near/current_matched_dual_future_difference_minus_current_single_future_transformer | selected_success_all | 0.0476 | [-0.0547, 0.1980] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_action_transformer | mixed_accuracy | -0.2348 | [-0.4314, -0.0667] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_action_transformer | AUROC | -0.0006 | [-0.3981, 0.4101] |
| fixed_near/current_matched_dual_future_difference_minus_current_dual_action_transformer | selected_success_all | -0.1054 | [-0.2191, -0.0199] |

## Absolute scores and threshold diagnostics

Means below average the three readout seeds; native values retain their own discounted scale. Threshold is 0.5. Failure scores at least 0.5 are false success predictions; successful candidates below 0.5 are misses.

| Readout | Success mean | Failure mean / optimism | Score gap | Failure >= 0.5 | Success < 0.5 |
| --- | --- | --- | --- | --- | --- |
| Native Cosmos | 0.6405 | 0.5849 | 0.0556 | 0.8237 | 0.1417 |
| Single future Transformer | 0.4311 | 0.3648 | 0.0662 | 0.1804 | 0.6873 |
| Dual future Transformer | 0.4426 | 0.3870 | 0.0556 | 0.1644 | 0.7058 |
| Matched dual future difference | 0.4309 | 0.3434 | 0.0874 | 0.1484 | 0.6721 |
| Current and two actions Transformer | 0.7462 | 0.1531 | 0.5931 | 0.1537 | 0.2438 |

## Task, family, severity and clipping checks

Pair family/severity strata require both candidates to have unambiguous singleton metadata and at least one candidate in the named category. Candidate metrics use each candidate's own metadata. Clipped pair strata mean at least one candidate was clipped. These cohorts therefore need not contain the same candidate set as the corresponding pair set.

| Stratum | Readout | Candidate groups | Mixed pairs | AUROC mean | Mixed accuracy mean |
| --- | --- | --- | --- | --- | --- |
| task/put_the_bowl_on_the_plate | Native Cosmos | 2 | 378 | 0.5505 | 0.7222 |
| task/put_the_bowl_on_the_plate | Single future Transformer | 2 | 378 | 0.6819 | 0.5198 |
| task/put_the_bowl_on_the_plate | Dual future Transformer | 2 | 378 | 0.7023 | 0.6292 |
| task/put_the_bowl_on_the_plate | Matched dual future difference | 2 | 378 | 0.7074 | 0.5516 |
| task/put_the_bowl_on_the_plate | Current and two actions Transformer | 2 | 378 | 0.8627 | 0.8995 |
| task/put_the_bowl_on_the_stove | Native Cosmos | 3 | 691 | 0.5764 | 0.7366 |
| task/put_the_bowl_on_the_stove | Single future Transformer | 3 | 691 | 0.5886 | 0.5251 |
| task/put_the_bowl_on_the_stove | Dual future Transformer | 3 | 691 | 0.6142 | 0.6966 |
| task/put_the_bowl_on_the_stove | Matched dual future difference | 3 | 691 | 0.6068 | 0.6220 |
| task/put_the_bowl_on_the_stove | Current and two actions Transformer | 3 | 691 | 0.9338 | 0.9723 |
| task/put_the_bowl_on_top_of_the_cabinet | Native Cosmos | 3 | 454 | 0.4943 | 0.6256 |
| task/put_the_bowl_on_top_of_the_cabinet | Single future Transformer | 3 | 454 | 0.6049 | 0.5062 |
| task/put_the_bowl_on_top_of_the_cabinet | Dual future Transformer | 3 | 454 | 0.6138 | 0.6968 |
| task/put_the_bowl_on_top_of_the_cabinet | Matched dual future difference | 3 | 454 | 0.6220 | 0.6850 |
| task/put_the_bowl_on_top_of_the_cabinet | Current and two actions Transformer | 3 | 454 | 0.9244 | 0.9541 |
| task/put_the_cream_cheese_in_the_bowl | Native Cosmos | 3 | 783 | 0.5751 | 0.5147 |
| task/put_the_cream_cheese_in_the_bowl | Single future Transformer | 3 | 783 | 0.5972 | 0.5426 |
| task/put_the_cream_cheese_in_the_bowl | Dual future Transformer | 3 | 783 | 0.5834 | 0.7058 |
| task/put_the_cream_cheese_in_the_bowl | Matched dual future difference | 3 | 783 | 0.6051 | 0.7410 |
| task/put_the_cream_cheese_in_the_bowl | Current and two actions Transformer | 3 | 783 | 0.8608 | 0.9051 |
| task/put_the_wine_bottle_on_the_rack | Native Cosmos | 3 | 361 | 0.5382 | 0.5623 |
| task/put_the_wine_bottle_on_the_rack | Single future Transformer | 3 | 361 | 0.6012 | 0.4432 |
| task/put_the_wine_bottle_on_the_rack | Dual future Transformer | 3 | 361 | 0.5627 | 0.6214 |
| task/put_the_wine_bottle_on_the_rack | Matched dual future difference | 3 | 361 | 0.6364 | 0.5974 |
| task/put_the_wine_bottle_on_the_rack | Current and two actions Transformer | 3 | 361 | 0.8695 | 0.9058 |
| task/put_the_wine_bottle_on_top_of_the_cabinet | Native Cosmos | 3 | 632 | 0.4952 | 0.8275 |
| task/put_the_wine_bottle_on_top_of_the_cabinet | Single future Transformer | 3 | 632 | 0.5879 | 0.3753 |
| task/put_the_wine_bottle_on_top_of_the_cabinet | Dual future Transformer | 3 | 632 | 0.5956 | 0.7284 |
| task/put_the_wine_bottle_on_top_of_the_cabinet | Matched dual future difference | 3 | 632 | 0.5842 | 0.7434 |
| task/put_the_wine_bottle_on_top_of_the_cabinet | Current and two actions Transformer | 3 | 632 | 0.9095 | 0.9378 |
| singleton_family/approach_overshoot | Native Cosmos | 17 | 406 | 0.8174 | 0.7291 |
| singleton_family/approach_overshoot | Single future Transformer | 17 | 406 | 0.5937 | 0.5653 |
| singleton_family/approach_overshoot | Dual future Transformer | 17 | 406 | 0.5986 | 0.6605 |
| singleton_family/approach_overshoot | Matched dual future difference | 17 | 406 | 0.6964 | 0.6125 |
| singleton_family/approach_overshoot | Current and two actions Transformer | 17 | 406 | 0.8043 | 0.8005 |
| singleton_family/carry_slip | Native Cosmos | 17 | 1100 | 0.5399 | 0.6955 |
| singleton_family/carry_slip | Single future Transformer | 17 | 1100 | 0.5608 | 0.4432 |
| singleton_family/carry_slip | Dual future Transformer | 17 | 1100 | 0.6139 | 0.7098 |
| singleton_family/carry_slip | Matched dual future difference | 17 | 1100 | 0.5342 | 0.6917 |
| singleton_family/carry_slip | Current and two actions Transformer | 17 | 1100 | 0.8962 | 0.9444 |
| singleton_family/contact_oscillation | Native Cosmos | 17 | 1265 | 0.3867 | 0.6885 |
| singleton_family/contact_oscillation | Single future Transformer | 17 | 1265 | 0.4930 | 0.4532 |
| singleton_family/contact_oscillation | Dual future Transformer | 17 | 1265 | 0.4219 | 0.6435 |
| singleton_family/contact_oscillation | Matched dual future difference | 17 | 1265 | 0.4275 | 0.6545 |
| singleton_family/contact_oscillation | Current and two actions Transformer | 17 | 1265 | 0.5545 | 0.8652 |
| singleton_family/insufficient_grip | Native Cosmos | 17 | 941 | 0.5467 | 0.8385 |
| singleton_family/insufficient_grip | Single future Transformer | 17 | 941 | 0.5055 | 0.4890 |
| singleton_family/insufficient_grip | Dual future Transformer | 17 | 941 | 0.4862 | 0.7597 |
| singleton_family/insufficient_grip | Matched dual future difference | 17 | 941 | 0.4891 | 0.7313 |
| singleton_family/insufficient_grip | Current and two actions Transformer | 17 | 941 | 0.9814 | 0.9642 |
| singleton_family/nominal | Native Cosmos | 17 | 14 | NA | 0.0000 |
| singleton_family/nominal | Single future Transformer | 17 | 14 | NA | 0.6786 |
| singleton_family/nominal | Dual future Transformer | 17 | 14 | NA | 0.5714 |
| singleton_family/nominal | Matched dual future difference | 17 | 14 | NA | 0.5595 |
| singleton_family/nominal | Current and two actions Transformer | 17 | 14 | NA | 1.0000 |
| singleton_family/premature_release | Native Cosmos | 17 | 721 | 0.8355 | 0.7309 |
| singleton_family/premature_release | Single future Transformer | 17 | 721 | 0.8172 | 0.4901 |
| singleton_family/premature_release | Dual future Transformer | 17 | 721 | 0.8266 | 0.7647 |
| singleton_family/premature_release | Matched dual future difference | 17 | 721 | 0.8886 | 0.7228 |
| singleton_family/premature_release | Current and two actions Transformer | 17 | 721 | 0.9237 | 0.9866 |
| singleton_family/wrist_tilt | Native Cosmos | 17 | 856 | 0.6320 | 0.5304 |
| singleton_family/wrist_tilt | Single future Transformer | 17 | 856 | 0.5325 | 0.5019 |
| singleton_family/wrist_tilt | Dual future Transformer | 17 | 856 | 0.5438 | 0.7033 |
| singleton_family/wrist_tilt | Matched dual future difference | 17 | 856 | 0.4503 | 0.6785 |
| singleton_family/wrist_tilt | Current and two actions Transformer | 17 | 856 | 0.8111 | 0.9484 |
| singleton_severity/0 | Native Cosmos | 17 | 14 | NA | 0.0000 |
| singleton_severity/0 | Single future Transformer | 17 | 14 | NA | 0.6786 |
| singleton_severity/0 | Dual future Transformer | 17 | 14 | NA | 0.5714 |
| singleton_severity/0 | Matched dual future difference | 17 | 14 | NA | 0.5595 |
| singleton_severity/0 | Current and two actions Transformer | 17 | 14 | NA | 1.0000 |
| singleton_severity/0.2 | Native Cosmos | 17 | 1357 | 0.4894 | 0.6595 |
| singleton_severity/0.2 | Single future Transformer | 17 | 1357 | 0.5957 | 0.4888 |
| singleton_severity/0.2 | Dual future Transformer | 17 | 1357 | 0.6224 | 0.6694 |
| singleton_severity/0.2 | Matched dual future difference | 17 | 1357 | 0.5465 | 0.6657 |
| singleton_severity/0.2 | Current and two actions Transformer | 17 | 1357 | 0.7051 | 0.9310 |
| singleton_severity/0.4 | Native Cosmos | 17 | 1158 | 0.5002 | 0.6563 |
| singleton_severity/0.4 | Single future Transformer | 17 | 1158 | 0.5641 | 0.4839 |
| singleton_severity/0.4 | Dual future Transformer | 17 | 1158 | 0.5935 | 0.7001 |
| singleton_severity/0.4 | Matched dual future difference | 17 | 1158 | 0.5832 | 0.6888 |
| singleton_severity/0.4 | Current and two actions Transformer | 17 | 1158 | 0.8678 | 0.9249 |
| singleton_severity/0.6 | Native Cosmos | 17 | 1034 | 0.4243 | 0.6518 |
| singleton_severity/0.6 | Single future Transformer | 17 | 1034 | 0.5011 | 0.4877 |
| singleton_severity/0.6 | Dual future Transformer | 17 | 1034 | 0.4963 | 0.7037 |
| singleton_severity/0.6 | Matched dual future difference | 17 | 1034 | 0.4917 | 0.6702 |
| singleton_severity/0.6 | Current and two actions Transformer | 17 | 1034 | 0.8874 | 0.9365 |
| singleton_severity/0.8 | Native Cosmos | 17 | 1101 | 0.5250 | 0.6939 |
| singleton_severity/0.8 | Single future Transformer | 17 | 1101 | 0.5804 | 0.4855 |
| singleton_severity/0.8 | Dual future Transformer | 17 | 1101 | 0.5849 | 0.7004 |
| singleton_severity/0.8 | Matched dual future difference | 17 | 1101 | 0.5759 | 0.6714 |
| singleton_severity/0.8 | Current and two actions Transformer | 17 | 1101 | 0.8827 | 0.9242 |
| singleton_severity/1.0 | Native Cosmos | 17 | 1135 | 0.4383 | 0.7330 |
| singleton_severity/1.0 | Single future Transformer | 17 | 1135 | 0.6128 | 0.4794 |
| singleton_severity/1.0 | Dual future Transformer | 17 | 1135 | 0.5758 | 0.7134 |
| singleton_severity/1.0 | Matched dual future difference | 17 | 1135 | 0.5864 | 0.6934 |
| singleton_severity/1.0 | Current and two actions Transformer | 17 | 1135 | 0.8137 | 0.9159 |
| unclipped | Native Cosmos | 17 | 1917 | 0.5950 | 0.7397 |
| unclipped | Single future Transformer | 17 | 1917 | 0.5975 | 0.4704 |
| unclipped | Dual future Transformer | 17 | 1917 | 0.5991 | 0.7092 |
| unclipped | Matched dual future difference | 17 | 1917 | 0.6043 | 0.6904 |
| unclipped | Current and two actions Transformer | 17 | 1917 | 0.9216 | 0.9654 |
| clipped | Native Cosmos | 17 | 1382 | 0.4457 | 0.5622 |
| clipped | Single future Transformer | 17 | 1382 | 0.5826 | 0.5134 |
| clipped | Dual future Transformer | 17 | 1382 | 0.5930 | 0.6609 |
| clipped | Matched dual future difference | 17 | 1382 | 0.6012 | 0.6451 |
| clipped | Current and two actions Transformer | 17 | 1382 | 0.7386 | 0.8847 |
| same_family_same_severity | Native Cosmos | 0 | 0 | NA | NA |
| same_family_same_severity | Single future Transformer | 0 | 0 | NA | NA |
| same_family_same_severity | Dual future Transformer | 0 | 0 | NA | NA |
| same_family_same_severity | Matched dual future difference | 0 | 0 | NA | NA |
| same_family_same_severity | Current and two actions Transformer | 0 | 0 | NA | NA |

Same-family and same-severity strict pairs are absent. That check has insufficient data; no broader or relabeled cohort substitutes for it.

## Measured cost

Readout latency uses resident cached features, batch one pair, five warmups and 20 measured CUDA-event repetitions. It excludes RGB generation and encoding. The complete latency measurement below includes the official five-step initialization, two one-step future generations and six camera encodes.

| Pool | Readout | Seed | Trainable parameters | Training seconds this session | Resume step | Peak allocated GiB | Both values ms | Values + preference ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary | Current and two actions Transformer | 195 | 1197185 | 122.26 | 0 | 0.789 | 4.550 | 8.571 |
| primary | Current and two actions Transformer | 196 | 1197185 | 122.74 | 0 | 0.843 | 4.563 | 8.579 |
| primary | Current and two actions Transformer | 197 | 1197185 | 123.70 | 0 | 0.898 | 4.572 | 8.604 |
| primary | Dual future Transformer | 195 | 1194113 | 119.45 | 0 | 1.267 | 4.600 | 8.589 |
| primary | Dual future Transformer | 196 | 1194113 | 120.04 | 0 | 1.322 | 4.633 | 8.642 |
| primary | Dual future Transformer | 197 | 1194113 | 120.08 | 0 | 1.376 | 4.629 | 8.633 |
| primary | Matched dual future difference | 195 | 1201218 | 134.95 | 0 | 1.093 | 6.914 | 11.486 |
| primary | Matched dual future difference | 196 | 1201218 | 134.18 | 0 | 1.147 | 6.892 | 11.449 |
| primary | Matched dual future difference | 197 | 1201218 | 134.99 | 0 | 1.202 | 6.897 | 11.467 |
| primary | Single future Transformer | 195 | 1193601 | 118.42 | 0 | 0.867 | 8.007 | 7.993 |
| primary | Single future Transformer | 196 | 1193601 | 117.06 | 0 | 0.922 | 8.030 | 8.058 |
| primary | Single future Transformer | 197 | 1193601 | 117.45 | 0 | 0.976 | 8.016 | 8.034 |
| wrist_tilt_holdout | Current and two actions Transformer | 195 | 1197185 | 123.30 | 0 | 0.774 | 4.547 | 8.845 |
| wrist_tilt_holdout | Current and two actions Transformer | 196 | 1197185 | 122.92 | 0 | 0.829 | 4.552 | 8.555 |
| wrist_tilt_holdout | Current and two actions Transformer | 197 | 1197185 | 224.64 | 0 | 0.883 | 4.557 | 8.586 |
| wrist_tilt_holdout | Dual future Transformer | 195 | 1194113 | 121.01 | 0 | 1.431 | 4.623 | 8.626 |
| wrist_tilt_holdout | Dual future Transformer | 196 | 1194113 | 120.87 | 0 | 1.308 | 4.687 | 8.589 |
| wrist_tilt_holdout | Dual future Transformer | 197 | 1194113 | 250.90 | 0 | 1.363 | 4.633 | 8.628 |
| wrist_tilt_holdout | Matched dual future difference | 195 | 1201218 | 135.41 | 0 | 1.079 | 6.873 | 11.681 |
| wrist_tilt_holdout | Matched dual future difference | 196 | 1201218 | 134.62 | 0 | 1.133 | 6.906 | 12.223 |
| wrist_tilt_holdout | Matched dual future difference | 197 | 1201218 | 261.18 | 0 | 1.188 | 7.190 | 11.396 |
| wrist_tilt_holdout | Single future Transformer | 195 | 1193601 | 117.68 | 0 | 1.031 | 8.061 | 8.044 |
| wrist_tilt_holdout | Single future Transformer | 196 | 1193601 | 117.08 | 0 | 0.908 | 7.984 | 8.019 |
| wrist_tilt_holdout | Single future Transformer | 197 | 1193601 | 141.51 | 0 | 0.963 | 8.087 | 8.045 |

Late holdout training shared GPU 0 with another workload: a 2026-11-09 resource snapshot recorded 18,740 MiB allocated to that other process while this task used about 1,900 MiB. Training wall times therefore include resource contention and are not controlled throughput comparisons. The other workload was left untouched. The snapshot is retained in pipeline.log. PyTorch peak allocation reports this task's tensors, not total device occupancy.

| Readout | Mean complete seconds per two-candidate query | Three measured repetitions seconds |
| --- | --- | --- |
| Single future Transformer | 1.7033 | 2.3690, 1.5045, 1.2364 |
| Dual future Transformer | 1.7034 | 2.3691, 1.5045, 1.2364 |
| Matched dual future difference | 1.7081 | 2.3753, 1.5077, 1.2412 |

Generator load time, separately: 55.47 s. Cache construction: 1349.57 s; shared HDF5: 0.765 GiB. Three complete timings use a fixed train pair and are descriptive, not a workload-wide latency estimate.

Project apparent storage: 60.110 GiB. Historical raw migration and optimizer cleanup details remain in delivery.json. Data1 was not accessed.

## Interpretation boundaries and next-step gate

Preregistered allowed-ablation trigger: **False**. Rule: `matched_difference_mean_mixed_accuracy_exceeds_strong_dual_in_full_and_near_and_all_three_seeds_full`.

A positive mean alone is not evidence of a stable architectural gain. Inspect all seeds, paired group intervals, fixed-near results and the preregistered wrist_tilt holdout. An action comparator can demonstrate that current/task/actions suffice for this dataset; it cannot establish which information a visual readout internally uses. The empty same-family/severity cohort prevents ruling out that shortcut.

Clipped action conditions differ from original executed actions for affected candidates. Matching is soft feature correspondence, not validated optical flow or physical tracking. No generator dynamics were trained or improved; no physical causality or generalization to all world models is established. CureWM exports available locally are two-step smoke artifacts and do not constitute a paper-scale repair reference. No FACT training was run.

## Provenance

- Protocol SHA-256: `1b669c3c5f67ac87f732bfe612fa8b578a70402a577ec693921543a67791c722`
- Evaluation SHA-256: `34d27b40f1aae86cf076fd03fa6721ffe512ff475150434bed354dadc43841ba`
- Cache SHA-256: `d74e7a008ea1c297fbcb3fc384adb567b0b30f865adf707d04d7f0e55d36b31c`
- Readout code SHA-256: `65c12290a30d4240089013d5bc0c0dda60c5a3146c28e267e0ed86559ca9c9b0`
- Training Torch: `2.7.0+cu128`
- Evaluation Torch: `2.7.0+cu128`
- Report code commit: `c4c4bafba40f4e939c01917db48edf753e32f4e6`
