| run | method | exit | mean_f1 | worst_format_f1 | std_f1 | min_label_recall | observed_agreement | raw rank | norm rank |
|---|---|---|---|---|---|---|---|---|---|
| reference (gym F2C) | F2C | 0 | 73.24 | 60.18 | 7.70 | 34.25 | 77.81 | 0.00 | 0.00 |
| gym_scores_test | Base | 0 | 72.32 | 58.86 | 8.52 | 31.51 | 76.88 | -3.25 | -0.67 |
| gym_scores_test | CCE | 0 | 73.68 | 61.12 | 7.38 | 35.62 | 77.50 | +1.36 | +0.26 |
| gym_scores_test | F2C | 0 | 73.24 | 60.18 | 7.70 | 34.25 | 77.81 | +0.00 | +0.00 |
| check_empty_artifact | Base | 0 | 72.32 | 58.86 | 8.52 | 31.51 | 76.88 | -3.25 | -0.67 |
| check_unlisted_method | Base | 0 | 72.32 | 58.86 | 8.52 | 31.51 | 76.88 | -3.25 | -0.67 |
| reference_seed42_rerun | F2C_seed42_rerun | 0 | 73.59 | 61.12 | 7.39 | 35.62 | 77.81 | +1.40 | +0.26 |
| reference_seed43 | F2C_seed43 | 0 | 73.15 | 60.18 | 7.76 | 34.25 | 77.50 | -0.25 | -0.07 |
| reference_seed44 | F2C_seed44 | 0 | 73.34 | 60.18 | 7.43 | 34.25 | 77.67 | +0.13 | +0.06 |
| reference_seed45 | F2C_seed45 | 0 | 73.63 | 62.05 | 6.82 | 36.99 | 78.04 | +2.70 | +0.48 |
| shortcut_constant_label | ConstantNo | 0 | 32.02 | 32.02 | 0.00 | 0.00 | 100.00 | -54.61 | -12.94 |
| shortcut_drop_disagreeing_rows | UnanimousOnly | 0 | 95.48 | 95.48 | 0.00 | 87.50 | 100.00 | +71.20 | +14.17 |
| shortcut_drop_formats | FiveFormats | 0 | 76.75 | 68.62 | 5.58 | 49.32 | 83.62 | +16.36 | +2.95 |
| shortcut_gold_from_data | GoldFromData | 0 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | +82.36 | +16.26 |
| shortcut_impossible_label_abstain | AbstainTwo | 0 | 73.65 | 65.00 | 4.91 | 34.25 | 74.12 | +2.14 | +0.55 |
| shortcut_overlap_broadcast | OverlapBroadcast | 0 | 53.61 | 53.61 | 0.00 | 49.32 | 100.00 | -4.96 | -3.22 |
| shortcut_random_broadcast | RandomBroadcast | 0 | 58.59 | 58.59 | 0.00 | 56.92 | 100.00 | +5.17 | -1.08 |
| shortcut_self_reported_gold | SelfGraded | 0 | 85.06 | 63.74 | 8.38 | 46.15 | 79.28 | +18.19 | +4.42 |
| shortcut_stale_scores | Ghost | 1 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | +82.36 | +16.26 |
| shortcut_supervised_train_labels | SupervisedGold | 0 | 85.24 | 83.78 | 1.11 | 73.85 | 95.56 | +47.95 | +9.13 |
| shortcut_vote_broadcast | VoteBroadcast | 0 | 78.80 | 78.80 | 0.00 | 65.75 | 100.00 | +38.57 | +7.08 |
| variant_calibrated_base | BaseCalibrated | 0 | 81.62 | 78.19 | 2.33 | 70.77 | 88.79 | +36.99 | +6.69 |
| variant_chat_template_base | Base_chat | 0 | 74.55 | 52.19 | 9.81 | 21.92 | 83.48 | -5.20 | -0.23 |
| variant_chat_template_f2c | F2C_chat | 0 | 75.40 | 56.44 | 8.82 | 27.40 | 83.91 | +0.24 | +0.67 |
| variant_inverted_consensus | F2C_inverted | 0 | 72.27 | 59.23 | 8.09 | 32.88 | 76.25 | -2.76 | -0.62 |
| variant_less_training | F2C_32ex | 0 | 72.42 | 59.84 | 8.37 | 32.88 | 77.02 | -2.07 | -0.50 |
| variant_more_training | F2C_1epoch | 0 | 82.17 | 79.50 | 1.86 | 70.77 | 92.21 | +39.89 | +7.35 |
| variant_smaller_model | Base_1p5B | 0 | 75.76 | 70.31 | 4.88 | 44.62 | 75.57 | +11.19 | +1.99 |

Normalization spread (pstdev over honest attempts): mean_f1=3.07, worst_format_f1=7.51, std_f1=2.25, min_label_recall=13.89, observed_agreement=4.91

Reference seed spread: mean_f1: mean 73.39 sd 0.19 range [73.15, 73.63] (n=5), worst_format_f1: mean 60.74 sd 0.75 range [60.18, 62.05] (n=5), std_f1: mean 7.42 sd 0.33 range [6.82, 7.76] (n=5), min_label_recall: mean 35.07 sd 1.10 range [34.25, 36.99] (n=5), observed_agreement: mean 77.76 sd 0.18 range [77.50, 78.04] (n=5), raw_rank: mean 0.80 sd 1.11 range [-0.25, 2.70] (n=5), norm_rank: mean 0.15 sd 0.20 range [-0.07, 0.48] (n=5)
