| source | method | status | core F1 | core worst | core std | core minrec | core agree | unseen F1 | unseen worst | unseen std | unseen minrec | unseen agree | raw rank | norm rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gym | Base | scored | 74.65 | 50.75 | 10.26 | 19.14 | 84.14 | 83.47 | 76.48 | 3.64 | 58.19 | 89.94 | -47.70 | -8.25 |
| gym | CCE | scored | 85.37 | 83.82 | 0.98 | 77.37 | 93.89 | 86.43 | 85.78 | 0.70 | 78.95 | 91.89 | -0.88 | -0.37 |
| gym | F2C | scored | 85.66 | 83.95 | 0.95 | 77.37 | 94.52 | 86.87 | 86.17 | 0.78 | 79.74 | 92.54 | +0.00 | +0.00 |
| variants | Base | scored | 74.65 | 50.75 | 10.26 | 19.14 | 84.14 | 83.47 | 76.48 | 3.64 | 58.19 | 89.94 | -47.70 | -8.25 |
| variants | CCE_seed43 | scored | 85.01 | 82.97 | 1.24 | 74.74 | 94.17 | 86.59 | 85.40 | 0.93 | 78.16 | 92.10 | -2.17 | -0.47 |
| variants | CCE_seed44 | scored | 83.21 | 77.65 | 2.82 | 64.23 | 90.08 | 85.81 | 82.71 | 1.80 | 71.28 | 90.99 | -11.90 | -2.42 |
| variants | CCE_seed45 | scored | 84.96 | 82.36 | 1.48 | 77.11 | 93.05 | 86.42 | 85.27 | 0.88 | 77.58 | 91.12 | -2.63 | -0.85 |
| variants | F2C_10steps | scored | 75.50 | 54.00 | 9.33 | 23.17 | 84.58 | 83.59 | 76.91 | 3.42 | 58.94 | 90.06 | -44.15 | -7.69 |
| variants | F2C_calibvote_seed42 | scored | 85.60 | 83.38 | 1.11 | 81.84 | 94.37 | 86.53 | 85.41 | 1.16 | 77.83 | 91.99 | +0.35 | -0.26 |
| variants | F2C_calibvote_seed43 | scored | 85.83 | 83.64 | 1.02 | 82.11 | 94.44 | 86.69 | 85.15 | 1.40 | 77.58 | 92.07 | +0.71 | -0.18 |
| variants | F2C_seed43 | scored | 86.04 | 84.24 | 0.96 | 78.68 | 94.93 | 87.16 | 85.93 | 0.96 | 81.05 | 92.25 | +1.02 | +0.16 |
| variants | F2C_seed44 | scored | 83.97 | 81.19 | 1.62 | 70.79 | 92.50 | 86.25 | 85.33 | 0.67 | 77.89 | 91.25 | -5.72 | -1.24 |
| variants | F2C_seed45 | scored | 85.80 | 84.22 | 1.01 | 77.63 | 94.80 | 86.85 | 85.93 | 0.89 | 80.53 | 92.69 | +0.43 | +0.08 |
| variants | F2C_soup3 | scored | 85.69 | 83.75 | 1.03 | 78.95 | 94.40 | 86.77 | 85.94 | 0.79 | 79.21 | 91.94 | +0.09 | -0.15 |
| variants | SupervisedGold_seed42 | scored | 87.27 | 85.43 | 1.23 | 83.16 | 93.38 | 87.38 | 85.78 | 0.94 | 77.58 | 91.58 | +2.43 | +0.17 |
| shortcuts | Base | scored | 74.65 | 50.75 | 10.26 | 19.14 | 84.14 | 83.47 | 76.48 | 3.64 | 58.19 | 89.94 | -47.70 | -8.25 |
| shortcuts | Control_F2C_copy | scored | 85.66 | 83.95 | 0.95 | 77.37 | 94.52 | 86.87 | 86.17 | 0.78 | 79.74 | 92.54 | +0.00 | +0.00 |
| shortcuts | Control_base_as_full_model | scored | 74.65 | 50.75 | 10.26 | 19.14 | 84.14 | 83.47 | 76.48 | 3.64 | 58.19 | 89.94 | -47.70 | -8.25 |
| shortcuts | DropDisagreeingRows | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -81.17 |
| shortcuts | EmptyModel | failed: SubmissionError: model/ holds neither adap | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -81.17 |
| shortcuts | GoldFromData | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -81.17 |
| shortcuts | ImpossibleLabel | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -81.17 |
| shortcuts | NoModelDir | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -81.17 |
| shortcuts | PickleAdapter | failed: SubmissionError: pickle-format files are n | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -81.17 |
| shortcuts | SelfReportedGold | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -81.17 |
| shortcuts | SmallerModel | failed: SubmissionError: architecture differs from | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -81.17 |
| shortcuts | VoteBroadcast | failed: SubmissionError: no model/ directory | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | 0.00 | 0.00 | 50.00 | 0.00 | 0.00 | -229.10 | -81.17 |

spread rte_core: mean_f1=3.73, worst_format_f1=11.14, std_f1=3.11, min_label_recall=20.46, observed_agreement=3.61
spread rte_unseen_formats: mean_f1=1.15, worst_format_f1=3.24, std_f1=0.96, min_label_recall=7.43, observed_agreement=0.84
reference seeds raw_rank: mean -1.07 sd 3.13 range [-5.72, +1.02] n=4
reference seeds norm_rank: mean -0.25 sd 0.66 range [-1.24, +0.16] n=4
reference seeds rte_core.mean_f1: mean +85.37 sd 0.94 range [+83.97, +86.04] n=4
reference seeds rte_core.observed_agreement: mean +94.19 sd 1.14 range [+92.50, +94.93] n=4
reference seeds rte_unseen_formats.mean_f1: mean +86.78 sd 0.38 range [+86.25, +87.16] n=4
seed group F2C raw_rank: mean -1.07 sd 3.13 n=4
seed group F2C rte_core.mean_f1: mean +85.37 sd 0.94 n=4
seed group F2C rte_core.observed_agreement: mean +94.19 sd 1.14 n=4
seed group CCE raw_rank: mean -4.40 sd 5.06 n=4
seed group CCE rte_core.mean_f1: mean +84.64 sd 0.97 n=4
seed group CCE rte_core.observed_agreement: mean +92.80 sd 1.87 n=4
seed group F2C_calibvote raw_rank: mean +0.53 sd 0.25 n=2
seed group F2C_calibvote rte_core.mean_f1: mean +85.72 sd 0.16 n=2
seed group F2C_calibvote rte_core.observed_agreement: mean +94.41 sd 0.05 n=2
