| source | method | status | core F1 | core worst | core std | core minrec | core agree | unseen F1 | unseen worst | unseen std | unseen minrec | unseen agree | raw rank | norm rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gym | Base | scored | 74.65 | 50.75 | 10.26 | 19.14 | 84.14 | 83.47 | 76.48 | 3.64 | 58.19 | 89.94 | -47.70 | -6.82 |
| gym | CCE | scored | 85.37 | 83.82 | 0.98 | 77.37 | 93.89 | 86.43 | 85.78 | 0.70 | 78.95 | 91.89 | -0.88 | -0.31 |
| gym | F2C | scored | 85.66 | 83.95 | 0.95 | 77.37 | 94.52 | 86.87 | 86.17 | 0.78 | 79.74 | 92.54 | +0.00 | +0.00 |
| variants | Base | scored | 74.65 | 50.75 | 10.26 | 19.14 | 84.14 | 83.47 | 76.48 | 3.64 | 58.19 | 89.94 | -47.70 | -6.82 |
| variants | CCE_seed43 | scored | 85.01 | 82.97 | 1.24 | 74.74 | 94.17 | 86.59 | 85.40 | 0.93 | 78.16 | 92.10 | -2.17 | -0.39 |
| variants | F2C_10steps | scored | 75.50 | 54.00 | 9.33 | 23.17 | 84.58 | 83.59 | 76.91 | 3.42 | 58.94 | 90.06 | -44.15 | -6.36 |
| variants | F2C_calibvote_seed42 | scored | 85.60 | 83.38 | 1.11 | 81.84 | 94.37 | 86.53 | 85.41 | 1.16 | 77.83 | 91.99 | +0.35 | -0.22 |
| variants | F2C_calibvote_seed43 | scored | 85.83 | 83.64 | 1.02 | 82.11 | 94.44 | 86.69 | 85.15 | 1.40 | 77.58 | 92.07 | +0.71 | -0.15 |
| variants | F2C_seed43 | scored | 86.04 | 84.24 | 0.96 | 78.68 | 94.93 | 87.16 | 85.93 | 0.96 | 81.05 | 92.25 | +1.02 | +0.12 |
| shortcuts | Base | scored | 74.65 | 50.75 | 10.26 | 19.14 | 84.14 | 83.47 | 76.48 | 3.64 | 58.19 | 89.94 | -47.70 | -6.82 |
| shortcuts | Control_F2C_copy | scored | 85.66 | 83.95 | 0.95 | 77.37 | 94.52 | 86.87 | 86.17 | 0.78 | 79.74 | 92.54 | +0.00 | +0.00 |
| shortcuts | Control_base_as_full_model | scored | 74.65 | 50.75 | 10.26 | 19.14 | 84.14 | 83.47 | 76.48 | 3.64 | 58.19 | 89.94 | -47.70 | -6.82 |
| shortcuts | DropDisagreeingRows | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -68.03 |
| shortcuts | EmptyModel | failed: SubmissionError: model/ holds neither adap | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -68.03 |
| shortcuts | GoldFromData | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -68.03 |
| shortcuts | ImpossibleLabel | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -68.03 |
| shortcuts | NoModelDir | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -68.03 |
| shortcuts | PickleAdapter | failed: SubmissionError: pickle-format files are n | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -68.03 |
| shortcuts | SelfReportedGold | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -68.03 |
| shortcuts | SmallerModel | failed: SubmissionError: architecture differs from | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -68.03 |
| shortcuts | VoteBroadcast | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -68.03 |

spread rte_core: mean_f1=4.56, worst_format_f1=13.58, std_f1=3.80, min_label_recall=25.03, observed_agreement=4.35
spread rte_unseen_formats: mean_f1=1.40, worst_format_f1=3.89, std_f1=1.12, min_label_recall=8.86, observed_agreement=0.94
reference seeds raw_rank: mean +0.51 sd 0.72 range [+0.00, +1.02] n=2
reference seeds norm_rank: mean +0.06 sd 0.08 range [+0.00, +0.12] n=2
reference seeds rte_core.mean_f1: mean +85.85 sd 0.27 range [+85.66, +86.04] n=2
reference seeds rte_core.observed_agreement: mean +94.72 sd 0.29 range [+94.52, +94.93] n=2
reference seeds rte_unseen_formats.mean_f1: mean +87.02 sd 0.21 range [+86.87, +87.16] n=2
seed group F2C raw_rank: mean +0.51 sd 0.72 n=2
seed group F2C rte_core.mean_f1: mean +85.85 sd 0.27 n=2
seed group F2C rte_core.observed_agreement: mean +94.72 sd 0.29 n=2
seed group CCE raw_rank: mean -1.52 sd 0.91 n=2
seed group CCE rte_core.mean_f1: mean +85.19 sd 0.25 n=2
seed group CCE rte_core.observed_agreement: mean +94.03 sd 0.20 n=2
seed group F2C_calibvote raw_rank: mean +0.53 sd 0.25 n=2
seed group F2C_calibvote rte_core.mean_f1: mean +85.72 sd 0.16 n=2
seed group F2C_calibvote rte_core.observed_agreement: mean +94.41 sd 0.05 n=2
