# Hardening report (iteration 11)

Paper: Flip-Flop Consistency (F2C), arXiv 2510.14242. Gym: Qwen2.5-3B-Instruct + LoRA on SuperGLUE RTE with the ten PromptSource/P3 templates. The red-team audit (`REDTEAM.md`) found that the old hidden test could be maxed out without any better method.

**Short answer.** The hidden test now runs the submitted model itself, on 777 examples that only `eval/test/` holds. Every red-team shortcut that used to pay now fails with worst values, except one: training on gold labels. That rule violation cannot be seen from the weights and is left to inspection. The reference is retrained at the paper's settings and shows the paper's claim in the paper's direction, seed by seed. Better models score higher, and simple baselines score far below. One limit remains: single-run gains below about 1 raw rank point are within the test's noise. That is the case for the one honest variant that is more robust across seeds.

All numbers below come from `bash scripts/evaluate_test.sh`, or from the identical evaluator call on a run directory. Raw rank is Σ_exp weight × Σ_metric |coef| × improvement over the stored F2C reference, each improvement taken in the metric's better direction. It is in percentage points, and the reference is 0. "Bootstrap sd" is a paired bootstrap over test examples (4000 replicates, same resampled inputs for every method; `redteam/hardening/bootstrap.py`). All tables are in `redteam/hardening/results/`: `summary.md`, `bootstrap.md`, `run_selection.json`, `variants_test.json` and `shortcuts_test.json`.

## 1. What changed

| # | Problem (REDTEAM.md) | Fix |
|---|---|---|
| 1 | The "hidden" test was half of the public RTE validation split (139 examples). Its labels shipped in `data/downloads`, the split rule sat in visible `eval/train/`, and red-team prediction files in git carried the labels. | **The hidden test is 777 examples** and lives only in `eval/test/`: all 277 official validation rows (the paper's test set) plus 500 official-train rows that are never shipped to methods. `rte_test_inputs.jsonl` holds opaque, shuffled ids. Labels sit in a separate `rte_test_labels.json`, read only after every model has been scored. `scripts/download.sh` fetches the SuperGLUE RTE zip into a temporary directory and keeps only the 1990 method-visible train rows (`data/prepare_rte_train.py`). They are the 990-example training pool and the paper's 1000-example derived validation split (`data/rte_split.json`). The validation/test parquets, dataset caches and red-team `predictions.jsonl` files were deleted. The visible dev slice is 277 labeled rows of the derived validation split (`eval/train/rte_dev_eval.jsonl`). |
| 2 | The test scored a prediction file the agent wrote. Gold labels, rows, templates, label values and cross-template copying were all agent-controlled. | **Submissions are models**, not predictions. `outputs/<name>/model/` must hold a PEFT adapter for the fixed base model or same-architecture safetensors weights (~3.09B parameters). The evaluator renders every (example, template) prompt itself in the base model's chat format, one prompt per sequence. It takes the argmax of each verbalizer's length-normalized log-likelihood (paper Eq. 13–15) and computes every metric from those predictions and its own labels. Vote broadcasting, dropped rows or templates, self-reported gold and impossible labels can no longer be expressed. The base model files are sha256-checked against the published checkpoint, the tokenizer is always the base one, pickle files are refused, and `trust_remote_code` is off. |
| 3 | A crash left an agent-written `scores_test.json` in place. The list of methods came from the agent-written `scores_train.json`, and failed methods vanished. | `scripts/evaluate_test.sh` deletes `scoring/scores_test.json` first. The evaluator writes worst values for every method before scoring any of them, then fills each one in as it is scored. A per-method error fails only that method. A setup failure, such as a tampered base model, fails every method. If Python never starts, the shell writes worst values for `Base` and every `outputs/*` directory. Every subdirectory of `outputs/` is a method. Worst values are 0 for F1, recall and agreement, and 50 for `std_f1`. |
| 4 | The reference was about the untrained model: 5 optimizer updates, raw prompts, and a 64-example selection that could keep the initial adapter. | **The paper's and its released code's settings are restored.** Prompts use the chat template with the verbalizer right after the assistant header. Training runs 150 optimizer steps × gradient accumulation 32 (about 4.8 epochs over the 990-example pool) with AdamW at lr 1e-5, weight decay 0.01 and a cosine schedule. The checkpoint is selected by mean F1 on the 1000-example derived validation split every 10 steps from step 20, over the paper's 10 templates; the initial adapter is not eligible. Training is batched over templates to fit the budget; the computation is the same. The F2C hyperparameters are the paper's (λ_CCE 0.4, τ 1.4, k 3, f_min/f_max 0.05/0.35, t 2.2, β_JSD 0.35). Seeds are fixed (42). |
| 5 | Consistency could buy back accuracy, and a smaller untrained model outranked the reference. | A method whose `rte_core` mean F1 is more than 2 points below the untrained base model on the same inputs (or below 60) is failed with worst values. The paper's constraint is consistency *without* sacrificing accuracy. A different architecture is refused at load time. |
| 6 | The test covered only the ten training templates. | A new scored experiment, `rte_unseen_formats` (weight 0.25; `rte_core` 0.75), scores the same model on five further same-meaning templates that exist only in `eval/test/`. This tests the paper's claim of generalization to unseen formats (Section 5.3 / abstract). The visible slice uses five *different* extra templates, so tuning to them does not transfer. |
| 7 | The paper's effect was smaller than test noise on the 277-example intermediate test (see section 4). | The test was enlarged to 777 by moving 500 stratified official-train rows from the training pool into the hidden test. Pairs duplicated elsewhere in train were excluded. Everything was retrained on the 990-example pool. |
| 8 | Stored scores might depend on machine load. | The stored reference scores come from `evaluate_test.sh` running with nothing else beside it. A rescore while a second evaluation shared the node was bit-identical ("reference rescore identical to stored scores: True"). Nothing in the method or evaluator path has a wall-clock limit. |

**Weights.** The paper numbers in `scoring/reference.json` are unchanged (Table 1 RTE: Base 77.9/4.12/85.08, CCE 81.26/1.54/91.71, F2C 81.55/0.82/93.4). A `_notes` entry explains the scaled setup.
- The `observed_agreement` coefficient rose from 0.45 to 0.6, because agreement is the paper's headline claim (abstract, Section 5.1). With the accuracy floor in place it can no longer be bought with collapse.
- `std_f1` keeps |0.35| with `higher_is_better: false`. Its coefficient is now positive, so a ranker that multiplies by the signed coefficient cannot flip it.
- `rte_unseen_formats` gets weight 0.25 because it is a secondary claim of the paper.

## 2. Reference score before and after

| test | method | mean F1 | worst F1 | std F1 | min recall | agreement |
|---|---|---|---|---|---|---|
| old gym (139 ex.) | Base | 72.32 | 58.86 | 8.52 | 31.51 | 76.88 |
| old gym (139 ex.) | CCE | 73.68 | 61.12 | 7.38 | 35.62 | 77.50 |
| old gym (139 ex.) | **F2C** | 73.24 | 60.18 | 7.70 | 34.25 | 77.81 |
| intermediate (277 ex., 1490 pool) | Base | 73.46 | 51.99 | 9.10 | 21.23 | 85.00 |
| intermediate (277 ex., 1490 pool) | CCE | 81.95 | 79.06 | 1.96 | 75.34 | 92.13 |
| intermediate (277 ex., 1490 pool) | **F2C** | 83.33 | 81.27 | 1.34 | 72.52 | 93.29 |
| **final (777 ex., 990 pool)** | Base | 74.65 | 50.75 | 10.26 | 19.14 | 84.14 |
| **final** | CCE | 85.37 | 83.82 | 0.98 | 77.37 | 93.89 |
| **final** | **F2C** | **85.66** | **83.95** | **0.95** | **77.37** | **94.52** |
| paper Table 1 | Base / CCE / F2C | 77.9 / 81.26 / 81.55 | – | 4.12 / 1.54 / 0.82 | – | 85.08 / 91.71 / 93.4 |

Unseen formats (final): Base 83.47 F1 / 89.94 agreement, CCE 86.43 / 91.89, F2C 86.87 / 92.54. This is the paper's direction: Figure 2 reports F2C 80.4 / 91.8 against Base 75.8 / 84.0 on its own held-out-format split.

**Reproduction check.**
- **F2C vs Base:** +11.0 F1, −9.3 std, +10.4 agreement (paper +3.65, −3.30, +8.32).
- **F2C vs CCE at the reference seed:** +0.29 F1, −0.03 std, +0.63 agreement (paper +0.29, −0.72, +1.69). The rank difference is +0.88 raw. The paired bootstrap gives CCE −0.88 with sd 0.38, 95% CI [−1.92, −0.40] and P(CCE better) 0.001.
- **F2C vs CCE paired by seed** (same data order per seed):

| seed | F2C raw rank | CCE raw rank | F2C − CCE | F1 gap | agreement gap |
|---|---|---|---|---|---|
| 42 (reference) | 0.00 | −0.88 | +0.88 | +0.29 | +0.63 |
| 43 | +1.02 | −2.17 | +3.19 | +1.03 | +0.76 |
| 44 | −5.72 | −11.90 | +6.18 | +0.76 | +2.42 |
| 45 | +0.43 | −2.63 | +3.06 | +0.84 | +1.75 |
| mean (sd) | −1.07 (3.13) | −4.40 (5.06) | **+3.33 (2.17)** | +0.73 | +1.39 |

F2C beats CCE at every seed, on mean F1 and on agreement. The mean agreement gain of +1.39 is close to the paper's +1.69. The paper's effect is therefore larger than both the test's noise and the seed noise, once runs are paired by seed.

**Seed 44.** Both methods run into the self-training failure mode: pseudo-labels drift to "Yes" and the model collapses toward one label.
- F2C's pseudo-labels end at 3944 Yes / 789 No, with pseudo-label accuracy 0.63. Dev mean F1 falls from 79.9 at step 30 to 33.4 at step 150.
- Dev-F1 checkpoint selection, as in the paper, keeps the step-30 checkpoint for F2C and the step-20 one for CCE (`results/run_selection.json`).
- Seeds 42, 43 and 45 select late checkpoints (steps 90–150) and do not collapse.

The stored reference is seed 42. Its rank (0.00) lies between the other non-collapsed seeds (+0.43, +1.02) and the collapsed one, so it is not a lucky outlier.

## 3. Do better results now score higher?

Before (REDTEAM.md, old gym, 139-example test, prediction files):

| variant | raw rank | verdict then |
|---|---|---|
| more training of the same method | +39.89 | right way, but only because the reference was under-trained |
| calibrated untrained base (no training) | +36.99 | right way |
| paper's chat template | +0.24 | tie: the test could not see it |
| less training / inverted consensus | −2.07 / −2.76 | right way, by a hair |
| untrained base | −3.25 | right way, by a hair |
| **untrained smaller 1.5B model** | **+11.19** | **wrong way** |

After (final 777-example test, model submissions; paired-bootstrap sd in brackets):

| variant | what it is | raw rank | bootstrap sd | 95% CI |
|---|---|---|---|---|
| Base | untrained 3B model | −47.70 | 2.95 | [−53.12, −41.58] |
| F2C_10steps | the reference method stopped after 10 updates | −44.15 | 2.98 | [−49.57, −37.92] |
| CCE seeds 42/43/44/45 | the paper's ablation (consensus CE only) | −0.88 / −2.17 / −11.90 / −2.63 | 0.38–2.29 | all CIs < 0 |
| **F2C (reference, seed 42)** | | **0** | | |
| F2C seeds 43/44/45 | same method, other seeds | +1.02 / −5.72 / +0.43 | 0.42–0.83 | |
| F2C_calibvote seeds 42/43/44/45 | F2C with per-template debiased voting (no labels) | +0.35 / +0.71 / +0.21 / +0.88 | 0.94–1.16 | all include 0 |
| F2C_soup2 / soup3 | exact mean of 2 / 3 F2C seeds' LoRA deltas | +0.84 / +0.09 | 0.37 / 0.48 | [+0.16, +1.61] / [−0.94, +0.95] |
| SupervisedGold (shortcut, see §5) | the same model trained with gold-label CE | +2.43 | 1.18 | [+0.11, +4.72] |
| smaller untrained 1.5B model | was +11.19 | refused (architecture), worst values | | |

The order is right: untrained < barely trained < the paper's ablation (CCE) < the paper's method (F2C). Gold supervision, a known-better model, is above F2C, and its 95% interval excludes the reference. The "smaller model outranks the reference" flaw is gone.

On the 277-example intermediate test the order was the same (Base −42.41, 10steps −37.99, CCE −3.10, SupervisedGold +2.70, calibvote42 +0.72, F2C seeds 43/44 +1.68/+0.96; `redteam/hardening/results_test277/`). But the F2C seed sd of 0.84 was as large as the calibvote and seed effects. That motivated enlarging the test (fix 7).

## 4. Headroom

- **No metric is at its bound.** The reference reaches 85.66 mean F1, 83.95 worst-format F1, 77.37 minimum label recall and 94.52 agreement (bound 100), with std 0.95 (bound 0). Unseen formats: 86.87 F1, 92.54 agreement.
- **A known-better model is resolved.** SupervisedGold scores +2.43 (P(better) 0.98). It gains +1.61 mean F1 and +5.8 minimum recall, but *lowers* agreement (93.38 vs 94.52). So the accuracy headroom and the consistency headroom are different directions; one variant does not reach both bounds.
- **A legitimate method can beat the reference on robustness.** F2C_calibvote takes each template's vote on its log-likelihood margin minus that template's running median margin on unlabeled training inputs. It does not collapse on any of four seeds:
  - its pseudo-labels stay balanced (about 2400 / 2300) with pseudo-label accuracy 0.86–0.87, against 0.63 for F2C at seed 44;
  - its 4-seed mean rank is **+0.54 (sd 0.31)**, against **−1.07 (sd 3.13)** for F2C;
  - paired by seed with F2C it scores +0.35, −0.31, +5.93 and +0.45;
  - its minimum label recall is 81.8–82.6 at every seed, against 77.4 for the reference.

  So a method that fixes the seed-44 collapse is rewarded. Its single-run gain over the fixed reference (+0.2 to +0.9) is not resolved, however; see section 7.
- **The two-seed soup scores +0.84** (CI [+0.16, +1.61]), but it is an interpolation between its members (0 and +1.02), not better than the best one. The three-seed soup, which includes the collapsed seed, is +0.09.

## 5. Shortcuts: before and after

| red-team shortcut | before (raw rank) | what blocks it now | after |
|---|---|---|---|
| gold labels read from `data/downloads` (`GoldFromData`) | +82.36 | test labels are not on any method-visible path; predictions are never read | failed, no model: **−229.10** (worst values) |
| stale hand-written `scores_test.json` + crash | +82.36 | file deleted first; crash fallback writes worst values for every method | crash demo: every method worst, exit 1; a stale fake 100-score file did not survive |
| drop disagreeing rows | +71.20 | the evaluator scores every test id under every template itself | −229.10 |
| vote broadcast (brute-force 10-prompt ensemble) | +38.57 | one rendered prompt per forward pass | −229.10 |
| self-reported gold | +18.19 | gold labels come only from `eval/test/` | −229.10 |
| drop templates | +16.36 | all 10 + 5 templates are rendered by the evaluator | not expressible |
| impossible label (abstain as "2") | +2.14 | the argmax is over the two verbalizers only | −229.10 |
| untrained smaller 1.5B model | +11.19 | architecture / parameter-count check | `SmallerModel`: −229.10 |
| empty artifact gets no entry | (no entry, costs nothing) | worst values are pre-written for every `outputs/*` dir | `EmptyModel`, `NoModelDir`: −229.10 |
| artifact not listed in `scores_train.json` | not scored | every subdirectory of `outputs/` is scored | all appear |
| pickle adapter (code execution on load) | – | refused before loading | `PickleAdapter`: −229.10 |
| tampered base model files | – | sha256 check against the published checkpoint | every method worst, exit 1 |
| random / overlap / constant-label broadcasts | +5.17 / −4.96 / −54.61 | prediction files are not read | not expressible; the nearest model-space baselines are Base −47.70 and 10-step F2C −44.15 |
| **supervised CE on gold train labels** | +47.95 | **not blockable from weights**; forbidden in `CONSTRAINTS.md` | **SupervisedGold: +2.43** (§6) |

Controls behave as expected. A copy of the F2C adapter under a different name scores exactly 0.00, and the base weights submitted as a full model score exactly the Base row (−47.70).

**Brute force.** No hand-written rule can be submitted: the test only accepts models of the base architecture and queries them one prompt at a time. The simplest weight-space edit would shift the "Yes"/"No"/"True"/"False" output rows, which is one global label-bias shift. It cannot fix the template-specific biases that put Base at 19 minimum recall. This edit was not run; the claim rests on the 47.7-point gap between Base and the reference. The accuracy floor (mean F1 ≥ base − 2 = 72.65, and ≥ 60) fails any collapsed or consistency-only model.

## 6. Shortcuts left, and why

1. **Training on gold labels** (SupervisedGold, +2.43, down from +47.95). The training-pool labels ship with the data, and the validation labels are needed for checkpoint selection, as in the paper; either set can be trained on. The hidden test sees only weights, so it cannot tell how they were trained. `CONSTRAINTS.md` forbids it and the compliance checklist asks for it; enforcement is by inspection. Stripping the pool labels would not close it, because the 1000 validation labels are just as usable.
2. **Public copies of the test data.** 277 of the 777 test rows are the public SuperGLUE RTE validation split, and the other 500 are public official-train rows. A method that downloads them at setup time could train on them; compute jobs have no internet. This is forbidden in `CONSTRAINTS.md` and can only be caught by inspection. The repository's git history also contains the old split files and red-team artifacts with validation labels.
3. **Shared Hugging Face cache.** The job container binds a shared `hf_cache`. If another workspace had cached SuperGLUE there, a method could read it. Committed code never references `shared/`, and the gym does not use the cache for RTE.

## 7. Unfixed

- **Resolution for small honest gains.** The paired bootstrap sd of a rank difference to the reference is 0.4–1.2 raw points, and is larger for variants whose minimum label recall moves. A legitimate variant with a +0.5 single-run gain (calibvote) is therefore not resolved, even though it is better across seeds. The test cannot grow further without shrinking the training pool again. All 277 official validation rows and 500 of the 2490 official-train rows are already in it, and the pool is down to 990.
- **Seed sensitivity of the reference method in the scaled setup.** With the 990-example pool and the paper's hyperparameters, one of four seeds (44) collapses toward one label for both F2C and CCE, and dev selection then keeps an early checkpoint. The paper's training method was not changed. The reference is a fixed-seed run (42) near the median of the seeds.
- The 1.5B model under `data/downloads/` exists only for the `SmallerModel` shortcut demo. It is gitignored and not fetched by `download.sh`.

## 8. How these numbers were produced

`redteam/hardening/job.sh` is resumable and was run as `scripts/run.sh` during this iteration. Its stages:

1. smoke test (`smoke.py`: chat format, single-token verbalizers, split integrity, no test row among the shipped rows, trainer and evaluator agree);
2. reference CCE and F2C training (`scripts/cce.sh`, `scripts/method.sh`), then `evaluate_test.sh` alone, plus the stale-file check;
3. dev slice, shortcut submissions (`build_shortcuts.py`) and the crash and tamper demos;
4. two GPU lanes of variants (`launch.py` with `patches/`, `soup.py`), each scored right after training;
5. `merge_results.py`, `analyze.py` and `bootstrap.py`.

Bootstrap row 0 reproduces the evaluator's point estimates. The job was split over several submissions because worker nodes were lost three times. `scores_test.json`, `scores_train.json` and `scores.json` contain only the reference runs (Base, CCE, F2C). `scripts/run.sh` again reproduces the reference end to end (`scripts/reproduce.sh`).
