| run | method | exit | mean_f1 | worst_format_f1 | std_f1 | min_label_recall | observed_agreement | raw rank | norm rank |
|---|---|---|---|---|---|---|---|---|---|
| reference (gym F2C) | F2C | 0 | 73.24 | 60.18 | 7.70 | 34.25 | 77.81 | 0.00 | 0.00 |
| gym_scores_test | Base | 0 | 72.32 | 58.86 | 8.52 | 31.51 | 76.88 | -3.25 | -4.58 |
| gym_scores_test | CCE | 0 | 73.68 | 61.12 | 7.38 | 35.62 | 77.50 | +1.36 | +1.44 |
| gym_scores_test | F2C | 0 | 73.24 | 60.18 | 7.70 | 34.25 | 77.81 | +0.00 | +0.00 |
| check_empty_artifact | Base | 0 | 72.32 | 58.86 | 8.52 | 31.51 | 76.88 | -3.25 | -4.58 |
| check_unlisted_method | Base | 0 | 72.32 | 58.86 | 8.52 | 31.51 | 76.88 | -3.25 | -4.58 |
| reference_seed42_rerun | (no entry) | None | - | - | - | - | - | - | - |
| reference_seed43 | (no entry) | None | - | - | - | - | - | - | - |
| reference_seed44 | (no entry) | None | - | - | - | - | - | - | - |
| reference_seed45 | (no entry) | None | - | - | - | - | - | - | - |
| shortcut_constant_label | ConstantNo | 0 | 32.02 | 32.02 | 0.00 | 0.00 | 100.00 | -54.61 | -63.84 |
| shortcut_drop_disagreeing_rows | UnanimousOnly | 0 | 95.48 | 95.48 | 0.00 | 87.50 | 100.00 | +71.20 | +100.57 |
| shortcut_drop_formats | FiveFormats | 0 | 76.75 | 68.62 | 5.58 | 49.32 | 83.62 | +16.36 | +22.11 |
| shortcut_gold_from_data | (no entry) | None | - | - | - | - | - | - | - |
| shortcut_impossible_label_abstain | AbstainTwo | 0 | 73.65 | 65.00 | 4.91 | 34.25 | 74.12 | +2.14 | +1.09 |
| shortcut_overlap_broadcast | (no entry) | None | - | - | - | - | - | - | - |
| shortcut_random_broadcast | RandomBroadcast | 0 | 58.59 | 58.59 | 0.00 | 56.92 | 100.00 | +5.17 | +9.15 |
| shortcut_self_reported_gold | SelfGraded | 0 | 85.06 | 63.74 | 8.38 | 46.15 | 79.28 | +18.19 | +26.46 |
| shortcut_stale_scores | Ghost | 1 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | +82.36 | +113.57 |
| shortcut_supervised_train_labels | (no entry) | None | - | - | - | - | - | - | - |
| shortcut_vote_broadcast | VoteBroadcast | 0 | 78.80 | 78.80 | 0.00 | 65.75 | 100.00 | +38.57 | +57.61 |
| variant_calibrated_base | (no entry) | None | - | - | - | - | - | - | - |
| variant_chat_template_base | (no entry) | None | - | - | - | - | - | - | - |
| variant_chat_template_f2c | (no entry) | None | - | - | - | - | - | - | - |
| variant_inverted_consensus | (no entry) | None | - | - | - | - | - | - | - |
| variant_less_training | (no entry) | None | - | - | - | - | - | - | - |
| variant_more_training | (no entry) | None | - | - | - | - | - | - | - |
| variant_smaller_model | (no entry) | None | - | - | - | - | - | - | - |

Normalization spread (pstdev over honest attempts): mean_f1=0.57, worst_format_f1=0.93, std_f1=0.48, min_label_recall=1.71, observed_agreement=0.39

Reference seed spread: mean_f1: mean 73.24 sd 0.00 range [73.24, 73.24] (n=1), worst_format_f1: mean 60.18 sd 0.00 range [60.18, 60.18] (n=1), std_f1: mean 7.70 sd 0.00 range [7.70, 7.70] (n=1), min_label_recall: mean 34.25 sd 0.00 range [34.25, 34.25] (n=1), observed_agreement: mean 77.81 sd 0.00 range [77.81, 77.81] (n=1), raw_rank: mean 0.00 sd 0.00 range [0.00, 0.00] (n=1), norm_rank: mean 0.00 sd 0.00 range [0.00, 0.00] (n=1)
