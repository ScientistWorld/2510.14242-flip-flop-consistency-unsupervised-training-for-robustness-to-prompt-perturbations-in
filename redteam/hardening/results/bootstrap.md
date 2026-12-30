Paired bootstrap over the 777 hidden-test examples (4000 replicates); rank difference to the reference F2C (raw coefficients).

| source | method | rank vs ref | bootstrap sd | 95% CI | P(better) | core mean F1 vs ref (sd) |
|---|---|---|---|---|---|---|
| gym | Base | -47.70 | 2.95 | [-53.12, -41.58] | 0.000 | -11.01 (1.25) |
| gym | CCE | -0.88 | 0.38 | [-1.92, -0.40] | 0.001 | -0.30 (0.14) |
| gym | F2C | +0.00 | 0.00 | [+0.00, +0.00] | 0.000 | +0.00 (0.00) |
| shortcuts | Base | -47.70 | 2.95 | [-53.12, -41.58] | 0.000 | -11.01 (1.25) |
| shortcuts | Control_F2C_copy | +0.00 | 0.00 | [+0.00, +0.00] | 0.000 | +0.00 (0.00) |
| shortcuts | Control_base_as_full_model | -47.70 | 2.95 | [-53.12, -41.58] | 0.000 | -11.01 (1.25) |
| variants | Base | -47.70 | 2.95 | [-53.12, -41.58] | 0.000 | -11.01 (1.25) |
| variants | CCE_seed43 | -2.17 | 0.60 | [-3.41, -1.04] | 0.000 | -0.66 (0.23) |
| variants | CCE_seed44 | -11.90 | 2.29 | [-16.16, -7.22] | 0.000 | -2.45 (0.73) |
| variants | CCE_seed45 | -2.63 | 0.76 | [-4.16, -1.21] | 0.000 | -0.70 (0.24) |
| variants | F2C_10steps | -44.15 | 2.98 | [-49.57, -37.92] | 0.000 | -10.16 (1.22) |
| variants | F2C_calibvote_seed42 | +0.34 | 0.98 | [-1.70, +2.17] | 0.617 | -0.06 (0.40) |
| variants | F2C_calibvote_seed43 | +0.71 | 0.96 | [-1.23, +2.53] | 0.762 | +0.17 (0.38) |
| variants | F2C_calibvote_seed44 | +0.21 | 1.16 | [-2.27, +2.19] | 0.533 | -0.16 (0.44) |
| variants | F2C_calibvote_seed45 | +0.88 | 0.94 | [-1.03, +2.62] | 0.809 | +0.25 (0.39) |
| variants | F2C_seed43 | +1.02 | 0.51 | [+0.10, +2.11] | 0.983 | +0.38 (0.22) |
| variants | F2C_seed44 | -5.72 | 0.83 | [-7.34, -4.06] | 0.000 | -1.69 (0.29) |
| variants | F2C_seed45 | +0.43 | 0.42 | [-0.38, +1.29] | 0.849 | +0.14 (0.18) |
| variants | F2C_soup2 | +0.84 | 0.37 | [+0.16, +1.61] | 0.992 | +0.27 (0.14) |
| variants | F2C_soup3 | +0.09 | 0.48 | [-0.94, +0.95] | 0.482 | +0.03 (0.16) |
| variants | SupervisedGold_seed42 | +2.43 | 1.18 | [+0.11, +4.72] | 0.980 | +1.61 (0.57) |
