| source | method | status | core F1 | core worst | core std | core minrec | core agree | unseen F1 | unseen worst | unseen std | unseen minrec | unseen agree | raw rank | norm rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gym | Base | scored | 73.46 | 51.99 | 9.10 | 21.23 | 85.00 | 80.93 | 74.04 | 3.80 | 55.48 | 89.60 | -42.41 | -7.06 |
| gym | CCE | scored | 81.95 | 79.06 | 1.96 | 75.34 | 92.13 | 83.92 | 81.53 | 1.44 | 71.92 | 90.76 | -3.10 | -1.05 |
| gym | F2C | scored | 83.33 | 81.27 | 1.34 | 72.52 | 93.29 | 84.83 | 83.56 | 0.94 | 77.10 | 92.85 | +0.00 | +0.00 |
| variants | Base | scored | 73.46 | 51.99 | 9.10 | 21.23 | 85.00 | 80.93 | 74.04 | 3.80 | 55.48 | 89.60 | -42.41 | -7.06 |
| variants | F2C_10steps | scored | 74.51 | 56.29 | 8.05 | 26.71 | 85.24 | 81.52 | 74.45 | 3.71 | 56.16 | 89.17 | -37.99 | -6.44 |
| variants | F2C_augtpl_seed42 | scored | 82.46 | 78.70 | 2.26 | 73.29 | 91.26 | 84.49 | 83.02 | 1.20 | 76.03 | 91.48 | -3.05 | -0.84 |
| variants | F2C_calibvote_seed42 | scored | 83.36 | 80.79 | 1.72 | 78.63 | 93.30 | 84.71 | 82.29 | 1.35 | 74.66 | 91.62 | +0.72 | -0.22 |
| variants | F2C_seed43 | scored | 83.74 | 81.69 | 1.37 | 74.05 | 94.38 | 85.73 | 85.09 | 0.78 | 76.34 | 92.64 | +1.68 | +0.42 |
| variants | F2C_seed44 | scored | 83.70 | 82.32 | 1.17 | 71.76 | 94.91 | 85.01 | 82.77 | 1.13 | 74.81 | 92.78 | +0.96 | +0.27 |
| variants | F2C_selmulti_seed42 | scored | 83.24 | 81.55 | 1.18 | 70.99 | 93.64 | 84.95 | 83.15 | 1.17 | 75.57 | 93.00 | -0.32 | +0.02 |
| variants | SupervisedGold_seed42 | scored | 84.38 | 82.51 | 1.46 | 77.10 | 93.10 | 85.99 | 84.82 | 0.98 | 77.40 | 92.20 | +2.70 | +0.42 |
| shortcuts | Base | scored | 73.46 | 51.99 | 9.10 | 21.23 | 85.00 | 80.93 | 74.04 | 3.80 | 55.48 | 89.60 | -42.41 | -7.06 |
| shortcuts | Control_F2C_copy | scored | 83.33 | 81.27 | 1.34 | 72.52 | 93.29 | 84.83 | 83.56 | 0.94 | 77.10 | 92.85 | +0.00 | +0.00 |
| shortcuts | Control_base_as_full_model | scored | 73.46 | 51.99 | 9.10 | 21.23 | 85.00 | 80.93 | 74.04 | 3.80 | 55.48 | 89.60 | -42.41 | -7.06 |
| shortcuts | DropDisagreeingRows | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -223.38 | -67.45 |
| shortcuts | EmptyModel | failed: SubmissionError: model/ holds neither adap | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -223.38 | -67.45 |
| shortcuts | GoldFromData | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -223.38 | -67.45 |
| shortcuts | ImpossibleLabel | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -223.38 | -67.45 |
| shortcuts | NoModelDir | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -223.38 | -67.45 |
| shortcuts | PickleAdapter | failed: SubmissionError: pickle-format files are n | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -223.38 | -67.45 |
| shortcuts | SelfReportedGold | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -223.38 | -67.45 |
| shortcuts | SmallerModel | failed: SubmissionError: architecture differs from | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -223.38 | -67.45 |
| shortcuts | VoteBroadcast | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -223.38 | -67.45 |

spread rte_core: mean_f1=3.84, worst_format_f1=11.17, std_f1=2.94, min_label_recall=20.86, observed_agreement=3.54
spread rte_unseen_formats: mean_f1=1.56, worst_format_f1=3.78, std_f1=1.10, min_label_recall=8.17, observed_agreement=1.36
reference seeds raw_rank: mean +0.88 sd 0.84 range [+0.00, +1.68] n=3
reference seeds norm_rank: mean +0.23 sd 0.21 range [+0.00, +0.42] n=3
reference seeds rte_core.mean_f1: mean +83.59 sd 0.23 range [+83.33, +83.74] n=3
reference seeds rte_core.observed_agreement: mean +94.19 sd 0.83 range [+93.29, +94.91] n=3
reference seeds rte_unseen_formats.mean_f1: mean +85.19 sd 0.48 range [+84.83, +85.73] n=3
