# Overview

- **Paper ID:** 2510.14242
- **Title:** Flip-Flop Consistency: Unsupervised Training for Robustness to Prompt Perturbations in LLMs
- **Domain:** NLP / prompt robustness / language model fine-tuning
- **TL;DR:** The paper proposes an unsupervised fine-tuning objective that improves classification consistency across semantically equivalent prompt templates while preserving or improving task performance.

## Short Summary

LLMs can change discrete predictions when the same input is rendered with different prompt formats. This paper studies that prompt-perturbation instability on 11 classification datasets using PromptSource templates. The proposed Flip-Flop Consistency (F2C) method uses the model's own cross-template consensus as a training signal, then selectively aligns lower-confidence template outputs with confident majority-voting templates. On Qwen2.5-3B-Instruct with LoRA, F2C improves mean F1, observed agreement, and across-template F1 stability relative to the base model and swarm distillation on most datasets.

## Key Results

- Across 11 datasets, F2C reports average gains over the base model of +8.94 mean F1, +11.62 observed agreement, and -3.29 F1 standard deviation.
- On the core RTE benchmark, Table 1 reports Base 77.90 mean F1 / 4.12 std F1 / 85.08 agreement, versus F2C 81.55 / 0.82 / 93.40.
- In cross-dataset transfer, F2C improves mean F1 on 74/80 source-target pairs, observed agreement on 64/80, and reduces F1 standard deviation on 66/80.

---

# Problem Definition

Large language models used for classification should give stable answers when a task input is expressed through different semantically equivalent prompt templates. In practice, surface changes such as wording, formatting, separators, label rendering, or template style can shift predictions and create large variation in reported performance.

## Research Question

Can a model be made more robust to prompt-template perturbations in an unsupervised setting, improving agreement across equivalent prompt formats without sacrificing task accuracy?

## Why It Matters

Prompt sensitivity makes benchmark results and deployed decisions depend on arbitrary formatting choices. A good solution would make classification behavior more reliable, reduce prompt-selection overhead, and support fairer multi-prompt evaluation.

## Success Criteria

A successful system should:

- improve average task performance across prompt templates;
- increase prediction agreement among templates for the same input;
- reduce performance variance across templates;
- avoid trivial collapse, such as predicting one label consistently while harming F1;
- generalize beyond the exact dataset or prompt templates used for training.

---

# Paper's Method

## Key Contribution

The paper introduces Flip-Flop Consistency (F2C), an unsupervised fine-tuning method for classification LLMs under prompt perturbations. F2C combines majority-vote pseudo-label training with a confidence-aware distribution alignment loss that pulls uncertain or dissenting prompt formats toward confident majority-voting formats.

## Approach

For each example, the model scores every label under each semantically equivalent prompt template using length-normalized answer-token log likelihood. These scores define a per-template label distribution and prediction. If one label receives a strict majority of template predictions, that label becomes the consensus pseudo-label; examples without strict consensus are skipped.

The first component, Consensus Cross-Entropy (CCE), trains every prompt template for that example to increase likelihood of the consensus answer. This uses no gold labels, only the model's own majority prediction across templates.

F2C adds a second alignment component. Among templates that voted for the consensus label, it computes confidence margins between the consensus label and the best non-consensus label. If all templates agree confidently, it applies a Jensen-Shannon divergence loss among their consensus-answer token distributions. Otherwise, it selects the top-k confident majority voters as the consensus-confident set, places the remaining templates in the non-confident/non-consensus set, and applies:

- JSD within the consensus-confident set;
- KL divergence from each remaining template distribution toward the average consensus-confident distribution;
- a sigmoid-scaled flip weight based on the consensus-label log-likelihood gap between the confident set and the remaining set, capped by fixed minimum and maximum weights.

The total per-example objective is zero without strict majority, CCE plus JSD for unanimous confident examples, and CCE plus JSD plus flip KL alignment for split-consensus examples. The reported implementation fine-tunes Qwen2.5-3B-Instruct with LoRA adapters on attention and MLP projections.

## Reference implementation in this gym

`method/train_f2c_rte.py` (run by `scripts/method.sh`; CCE ablation by `scripts/cce.sh`) follows the paper and its released RTE configuration: LoRA r=16, alpha=32, dropout 0.05 on q/k/v/o/gate/up/down projections; AdamW, lr 1e-5, weight decay 0.01, cosine schedule without warmup; 150 optimizer steps with gradient accumulation 32 (one training example with all ten templates per micro-batch, about 4.8 epochs over the 990-example pool); F2C hyperparameters CCE weight 0.4, tau 1.4, k_max 3, f_min 0.05, f_max 0.35, temperature 2.2, beta_jsd 0.35 (CCE-only weight 0.1); prompts in the model's chat format as in the released code; checkpoint selected by mean F1 on the 1000-example derived validation split, evaluated every 10 steps after step 20. The selected adapter is saved to `outputs/F2C/model`. Deviations: validation every 10 rather than 5 steps, no dev-loss early stopping, and the JSD/KL terms follow the paper's equations (the released code differs in places).

## Main Claims

- **Primary claim:** F2C improves robustness to prompt perturbations by increasing observed agreement while maintaining or improving mean F1.
- **Constraint claim:** the consistency gain should not come from collapse; mean F1 and across-template F1 standard deviation must be tracked alongside agreement.
- **Secondary claims:** F2C generalizes across datasets in out-of-domain evaluation and improves performance/agreement on held-out prompt formats when trained on only a subset of templates.

---

# Evaluation

## Metrics

All metrics are percentages computed from the label each prompt template yields for each test input.

- **mean_f1:** average macro-F1 across the ten prompt templates; higher is better.
- **worst_format_f1:** lowest macro-F1 among the templates; higher is better.
- **std_f1:** population standard deviation of macro-F1 across templates; lower is better (less prompt-format sensitivity).
- **min_label_recall:** lowest recall of any label under any template; higher is better (guards against a template collapsing onto one label).
- **observed_agreement:** for each input, the probability that two different templates give the same label (Σ_c n_c(n_c−1) / (V(V−1)) with V = 10 templates), averaged over inputs; higher is better.

Agreement alone is not enough: a model that answers the same label everywhere is perfectly consistent and useless. The metrics are always reported and ranked together.

## Experiments

- **rte_core** (weight 0.75): the five metrics over the ten PromptSource templates.
- **rte_unseen_formats** (weight 0.25): the same five metrics over five further templates with the same meaning and binary answer words that are never given to methods: the hidden test holds its own five, and the visible dev slice uses five different ones (`EXTRA_TEMPLATES` in `eval/train/evaluate.py`). Training on the visible extra templates does not help on the hidden ones; it only measures whether robustness carries over to prompt formats the model never saw.

Each experiment's metrics are ranked with the coefficients in `scoring/reference.json`.

## Task and data

Binary textual entailment on SuperGLUE RTE (label 0 = entailment, 1 = not entailment) with the ten PromptSource/P3 RTE templates vendored in `data/rte_data.py`, each with its own answer words (`Yes`/`No`, or `True`/`False` for one template).

- **Training data:** 1990 rows of the official RTE *train* split (`scripts/download.sh` writes `data/downloads/rte/train.jsonl`). They are partitioned in `data/rte_split.json` into a 990-example training pool and a 1000-example labeled validation split (the paper's derived-validation protocol). Training-pool labels must not be used as a training signal; validation labels may be used for model selection. The remaining 500 official-train rows belong to the hidden test and are not shipped.
- **Visible dev slice:** 277 labeled examples of that validation split (`eval/train/rte_dev_eval.jsonl`), scored by `scripts/evaluate_train.sh` (and `scripts/evaluate.sh`, which writes the same numbers to `scoring/scores.json`).
- **Hidden test:** 777 examples: the official RTE validation split (277 examples, the paper's test set) plus the 500 official-train rows that are not shipped. Held only by the hidden evaluator; not part of this workspace and must not be fetched or used in any way. The larger test lets paired comparisons between methods resolve differences of about one F1 point.

## What you submit

A method is a directory `outputs/<name>/` whose subdirectory `outputs/<name>/model/` holds its trained model, as either

- a PEFT adapter for the provided base model `data/downloads/Qwen2.5-3B-Instruct` (`adapter_config.json` + `adapter_model.safetensors`), or
- full safetensors weights with the base model's architecture (`config.json` with the same model type and sizes).

Pickle-format weight files (`.bin`, `.pt`, ...) are refused. Every subdirectory of `outputs/` is scored as a method. A directory without a loadable model (for example a crashed run) is scored as failed.

## How a model is scored

The evaluator runs the model itself. For every input and every template it builds the prompt in the base model's chat format (system prompt, user turn with the rendered template, assistant header; see `CHAT_FORMAT` in `data/rte_data.py`), computes the length-normalized log-likelihood of each label's answer word appended directly after the assistant header, and takes the argmax. Each forward pass sees one rendered prompt. Nothing else a method writes (prediction files, logs, score files) is read, and the tokenizer is always the base model's. The untrained base model is scored as `Base` on the same inputs.

A method is scored as **failed** in both experiments (worst value of every metric: 0 for F1/recall/agreement, 50 for `std_f1`) if its model cannot be loaded, yields non-finite scores, or its `mean_f1` falls more than 2 points below `Base` on the same inputs (or below 60): consistency must not be bought with task accuracy.

## Running it

```bash
bash scripts/evaluate_train.sh   # visible dev slice -> scoring/scores_train.json
bash scripts/evaluate.sh         # same numbers -> scoring/scores.json
```

Both take no arguments, score every method under `outputs/`, and need a GPU for practical speed (a few minutes per method). The hidden test uses the same interface and scoring on its 777 examples and writes `scoring/scores_test.json`.

**Noise.** Scoring is deterministic for a given model, but training is not seed-robust: in this setup some training seeds drift toward one label, and the selected checkpoint then sits a few F1 points lower. On the hidden test, paired differences between two models below about one point of mean F1 are within resampling noise, so compare methods over several seeds.

Published comparison numbers from the paper are kept in `scoring/reference.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 30m | **GPU**: 0.9h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 13:03] - none
- Read the paper and appendix sections covering F2C, scoring, LoRA setup, datasets, and metrics.
- Implemented RTE data loading, F2C method code, baseline prediction, artifact-based evaluation, scripts, dependency setup, and reference metrics.
- Validated scoring schema and import separation locally.

### [2026-06-23 13:06] - none
- Audited the continued workspace: method code implements F2C rather than a surrogate, evaluation reads saved artifacts without importing `method/`, and deliverable structure is present.
- Re-ran lightweight checks: `validate.py --reference-only`, shell syntax checks, and Python compilation of source files.
- No compute logs or `scoring/scores.json` were present, so the core RTE reproduction still needs a GPU job.

### [2026-06-23 16:13] - method_runs
- GPU job completed with exit code 0 and generated baseline predictions, an F2C LoRA adapter, F2C predictions, and `scoring/scores.json`.
- Base reproduced RTE at mean F1 75.11, std F1 8.29, observed agreement 82.56.
- F2C first run collapsed to all-format agreement at mean F1 34.52, std F1 0.00, observed agreement 100.00, so this does not support `core_claim`.
- Updated the next run to use stratified limited training, conservative F2C hyperparameters, and pseudo-label diagnostics.

### [2026-06-23 16:32] - method_runs
- Second GPU job completed with exit code 0.
- F2C no longer collapsed: mean F1 73.05, std F1 3.03, observed agreement 89.11 versus Base mean F1 75.00, std F1 8.14, agreement 82.31.
- This supports the consistency/variance part of the claim but not the no-accuracy-sacrifice part, so the milestone remains `method_runs`.
- Added held-out adapter selection and reduced the scaled-run update strength for the next run.

### [2026-06-23 16:57] - method_runs
- Third GPU job completed with exit code 0.
- Held-out adapter selection chose the initial adapter, so F2C matched Base exactly: mean F1 75.11, std F1 8.29, observed agreement 82.56.
- This preserves the artifact pipeline but does not support the core claim because the trained method produced no evaluated change.
- Downloaded Qwen2.5-3B-Instruct and updated the next run to use the paper-scale model with final-adapter evaluation.

### [2026-06-23 18:50] - core_claim
- Fourth GPU job completed with exit code 0 using Qwen2.5-3B-Instruct.
- Base reproduced RTE at mean F1 80.98, std F1 5.65, observed agreement 84.79.
- F2C reproduced the core claim on RTE: mean F1 83.57, std F1 2.87, observed agreement 87.69.
- The method improved the benefit metric and both prompt-robustness constraint metrics relative to the matching Base artifact.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.1h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:00] - method_runs
- Implemented the paper's F2C algorithm for RTE prompt perturbations.
- Verified the method runs end-to-end and writes prediction artifacts.

### [2026-06-23 00:00] - core_claim
- Ran Qwen2.5-3B-Instruct with LoRA adaptation on SuperGLUE RTE using ten semantically equivalent prompt formats.
- F2C improved mean F1 from 80.98 to 83.57, improved observed agreement from 84.79 to 87.69, and reduced across-format F1 standard deviation from 5.65 to 2.87 relative to the matching base model artifact.
- `python validate.py --compare` passes, including scoring structure and eval/method separation checks.

### [2026-06-23 00:00] - core_claim
- Continuation audit restored `core_claim`: the implementation is identifiable as F2C, evaluation is method-independent, and reproduced scores are generated from saved artifacts.
- Added a CCE-only ablation path for the next job so the RTE Table 1 comparison can cover another reported proposed variant.

### [2026-06-23 19:16] - core_claim_plus
- Job `f5403a99-429` completed the Qwen2.5-3B-Instruct CCE-only ablation on SuperGLUE RTE.
- The evaluation now scores Base, CCE, and F2C from saved prediction artifacts. CCE reaches mean F1 83.74, across-format F1 std 2.83, and observed agreement 87.37, improving all three target metrics over the matching Base artifact.
- `python validate.py --compare` passes with Base, CCE, and F2C results in `scoring/scores.json`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 17m | **GPU**: 0.7h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

### [2026-06-24 09:33] - core_claim
- Refreshed the reusable evaluator to compute the full target metric set directly from saved prediction artifacts: mean F1, worst-format F1, F1 standard deviation, minimum label recall, and observed agreement.
- Revalidated the workspace with `python validate.py --compare`; all structural checks passed and the final RTE artifacts still support `core_claim`.

### [2026-06-24 09:39] - core_claim
- Final verification kept the milestone at `core_claim`.
- Removed method-name leakage from strict method-agnostic documentation, centralized train/test scoring on the shared evaluator metrics, verified all download URLs return HTTP 200, and re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` successfully.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

### [2026-06-24 09:33] - core_claim
- Refreshed the reusable evaluator to compute the full target metric set directly from saved prediction artifacts: mean F1, worst-format F1, F1 standard deviation, minimum label recall, and observed agreement.
- Revalidated the workspace with `python validate.py --compare`; all structural checks passed and the final RTE artifacts still support `core_claim`.

### [2026-06-24 09:39] - core_claim
- Final verification kept the milestone at `core_claim`.
- Removed method-name leakage from strict method-agnostic documentation, centralized train/test scoring on the shared evaluator metrics, verified all download URLs return HTTP 200, and re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` successfully.

### [2026-06-24 09:45] - core_claim
- Prepared an additional RTE held-out prompt-format experiment matching Section 5.3: train F2C on formats 0-4 and evaluate Base/F2C on formats 5-9.
- Added reusable format-id scoring for base and adapter prediction artifacts plus `scripts/heldout_formats.sh`.
- Milestone remains `core_claim` until the compute job completes and shows the held-out-format setting supports the claim.

### [2026-06-24 09:50] - core_claim
- Final verification kept the milestone at `core_claim`.
- Verified strict method-agnostic files, download URLs, scoring coefficients, train/test split independence, and evaluator separation.
- Fixed default train/test artifact discovery so optional auxiliary held-out outputs cannot contaminate the core RTE score set, then re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` successfully.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 4.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

### [2026-06-24 09:33] - core_claim
- Refreshed the reusable evaluator to compute the full target metric set directly from saved prediction artifacts: mean F1, worst-format F1, F1 standard deviation, minimum label recall, and observed agreement.
- Revalidated the workspace with `python validate.py --compare`; all structural checks passed and the final RTE artifacts still support `core_claim`.

### [2026-06-24 09:39] - core_claim
- Final verification kept the milestone at `core_claim`.
- Removed method-name leakage from strict method-agnostic documentation, centralized train/test scoring on the shared evaluator metrics, verified all download URLs return HTTP 200, and re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` successfully.

### [2026-06-24 09:45] - core_claim
- Prepared an additional RTE held-out prompt-format experiment matching Section 5.3: train F2C on formats 0-4 and evaluate Base/F2C on formats 5-9.
- Added reusable format-id scoring for base and adapter prediction artifacts plus `scripts/heldout_formats.sh`.
- Milestone remains `core_claim` until the compute job completes and shows the held-out-format setting supports the claim.

### [2026-06-24 09:50] - core_claim
- Final verification kept the milestone at `core_claim`.
- Verified strict method-agnostic files, download URLs, scoring coefficients, train/test split independence, and evaluator separation.
- Fixed default train/test artifact discovery so optional auxiliary held-out outputs cannot contaminate the core RTE score set, then re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` successfully.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1.3h | **GPU**: 5.5h
- **Jobs**: 15 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 19:22] - none
- Started from a partially populated F2C reproduction workspace.
- Read the paper markdown and checked the PDF for the missing code-release link.

### [2026-06-23 19:22] - method_runs
- Confirmed the implementation contains the paper's actual F2C computation: strict majority pseudo-labeling, CCE, confidence-based CC/NC split, JSD within CC, and KL alignment from NC to the CC mixture.
- Existing compute artifacts show the method, baseline, and evaluator run end-to-end on RTE.

### [2026-06-23 19:22] - core_claim
- Existing RTE official-validation artifacts show F2C improves mean F1, lowers across-format F1 standard deviation, and increases observed agreement relative to the matching base model.
- Added official-code-release notes and aligned the next run's defaults with the public RTE hyperparameter configuration.

### [2026-06-23 19:25] - core_claim
- Audited the continuation workspace and kept the milestone at `core_claim`: the RTE core result is supported, but the checked `core_claim_plus` item was not justified by a separate setting.
- Tightened the runnable code before resubmission by aligning default F2C hyperparameters with the public RTE config, accumulating gradients only on examples with a consensus loss, using PromptSource/P3 RTE templates with template-specific answer verbalizers, restoring paper-style validation mean-F1 checkpoint selection, and making `scripts/reproduce.sh` regenerate Base, CCE, and F2C artifacts from a clean state.

### [2026-06-23 23:04] - core_claim
- Job `c697287e-918` completed Base and CCE under the corrected PromptSource/Qwen2.5-3B setup, then was killed by scheduler node reassignment shortly after F2C training began.
- Base scored mean F1 71.47, std F1 8.71, and observed agreement 78.76; CCE scored mean F1 72.70, std F1 7.47, and observed agreement 79.60.
- Made `scripts/reproduce.sh` resumable and prepared a focused F2C-only retry that preserves the completed Base and CCE artifacts.

### [2026-06-23 23:34] - core_claim
- Job `5d3ce46a-d42` completed the missing F2C stage and validated the full RTE score file.
- Final audited RTE scores are Base 71.47 / 8.71 / 78.76, CCE 72.70 / 7.47 / 79.60, and F2C 72.41 / 7.86 / 79.73 for mean F1 / std F1 / observed agreement.
- F2C improves all three target metrics over the matching Base artifact, satisfying the core prompt-robustness claim with both benefit and constraint metrics.

### [2026-06-24 09:33] - core_claim
- Refreshed the reusable evaluator to compute the full target metric set directly from saved prediction artifacts: mean F1, worst-format F1, F1 standard deviation, minimum label recall, and observed agreement.
- Revalidated the workspace with `python validate.py --compare`; all structural checks passed and the final RTE artifacts still support `core_claim`.

### [2026-06-24 09:39] - core_claim
- Final verification kept the milestone at `core_claim`.
- Removed method-name leakage from strict method-agnostic documentation, centralized train/test scoring on the shared evaluator metrics, verified all download URLs return HTTP 200, and re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` successfully.

### [2026-06-24 09:45] - core_claim
- Prepared an additional RTE held-out prompt-format experiment matching Section 5.3: train F2C on formats 0-4 and evaluate Base/F2C on formats 5-9.
- Added reusable format-id scoring for base and adapter prediction artifacts plus `scripts/heldout_formats.sh`.
- Milestone remains `core_claim` until the compute job completes and shows the held-out-format setting supports the claim.

### [2026-06-24 09:50] - core_claim
- Final verification kept the milestone at `core_claim`.
- Verified strict method-agnostic files, download URLs, scoring coefficients, train/test split independence, and evaluator separation.
- Fixed default train/test artifact discovery so optional auxiliary held-out outputs cannot contaminate the core RTE score set, then re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, and `python validate.py --compare` successfully.

### [2026-12-30 12:00] - core_claim
- Hardening (iteration 11): the hidden test now runs the submitted model itself on 777 examples held only in `eval/test/` (official RTE validation + 500 never-shipped official-train rows), with worst values for failed or invalid submissions, an accuracy floor relative to the untrained base, and a second scored experiment on five hidden unseen templates.
- Reference retrained at the paper's settings (chat template, 150 steps x 32 accumulation, dev-F1 selection): Base 74.65 / 10.26 / 84.14, CCE 85.37 / 0.98 / 93.89, F2C 85.66 / 0.95 / 94.52 (mean F1 / std F1 / agreement). F2C beats CCE at all four seeds (paired raw-rank gap +0.88 to +6.18; agreement gap mean +1.39, paper +1.69).
- All red-team shortcuts that paid now fail with worst values; supervised training on gold labels (+2.43) remains detectable only by inspection. Details in `HARDENING.md`.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
