# Progress

## What Works

- Paper analysis completed for the core method and RTE benchmark.
- Implemented RTE prompt-format data loader with ten semantically equivalent templates.
- Implemented the paper's F2C computation: strict-majority pseudo-labeling, CCE over consensus answers, confidence-based CC/NC split, JSD within the confident consensus set, and KL alignment from remaining formats to the confident mixture.
- Implemented base-model and F2C prediction artifact generation plus method-agnostic evaluation over saved artifacts.
- Verified `scripts/download.sh` uses reachable Hugging Face URLs for SuperGLUE RTE and Qwen2.5-3B-Instruct.
- Continuation audit on 2026-06-23 found the implementation identifiable as the paper's actual F2C algorithm and evaluation independent from `method/`.
- Found the official code release at `https://github.com/ParsaHejabi/Flip-Flop-Consistency-Unsupervised-Training-for-Robustness-to-Prompt-Perturbations-in-LLMs` and checked its public RTE configuration.
- First compute job completed end-to-end, produced checkpoints and prediction artifacts, and validated `scoring/scores.json`.
- Downloaded Qwen2.5-3B-Instruct into `data/downloads/` and updated the runnable scripts to use the paper-scale model for the next core run.
- Paper-scale Qwen2.5-3B-Instruct run reproduced the RTE core claim: F2C improves mean F1, lowers across-format F1 variance, and increases observed agreement relative to the matching Base artifact.
- CCE-only ablation run completed on the same RTE setup, producing an additional saved artifact and scored result for a paper-reported proposed variant.
- Updated the runnable defaults to the official public RTE settings where available: seed 42, learning rate 1e-5, LoRA rank 16/alpha 32/dropout 0.05, CCE weight 0.4 for F2C, tau 1.4, top-k 3, flip weight range 0.05-0.35, temperature 2.2, beta JSD 0.35, and CCE-only weight 0.1.
- Continuation audit on 2026-06-23 corrected the milestone bookkeeping: CCE is a useful ablation artifact for the same RTE target, but it does not by itself constitute a separate setting for `core_claim_plus`.
- Replaced the local hand-written RTE prompts with the verified upstream PromptSource/P3 SuperGLUE RTE templates and template-specific answer verbalizers vendored into `data/rte_data.py`.
- Corrected checkpoint selection to follow the paper's validation mean-F1 rule rather than a composite of evaluation benefit and constraint metrics.
- The audited rerun completed Base and CCE with the corrected PromptSource setup before an infrastructure kill interrupted F2C; both completed artifacts are reusable and scored by the common evaluator.
- `scripts/reproduce.sh` is now resumable: it reuses completed Base/CCE/F2C artifacts and reruns only missing stages, avoiding loss of completed work after scheduler interruptions.
- The focused F2C retry completed successfully and `validate.py --compare` passes with Base, CCE, and F2C all scored in `scoring/scores.json`.
- Refreshed `scoring/scores.json` on 2026-06-24 so it includes every declared target metric: mean F1, worst-format F1, F1 standard deviation, minimum label recall, and observed agreement.
- Added an auxiliary held-out-format runner for the Section 5.3 RTE protocol: training on the first five prompt formats and evaluating on the remaining five formats. Final verification keeps these outputs outside default core scorer discovery so optional experiments cannot overwrite the main RTE result set.

## Results

- RTE official validation, ten prompt formats:
  - Base: mean F1 75.11, std F1 8.29, observed agreement 82.56.
  - F2C first run: mean F1 34.52, std F1 0.00, observed agreement 100.00.
  - F2C second run: mean F1 73.05, std F1 3.03, observed agreement 89.11, compared with its rerun Base at mean F1 75.00, std F1 8.14, agreement 82.31.
  - F2C third run with held-out adapter selection: mean F1 75.11, std F1 8.29, observed agreement 82.56, identical to Base because the selector chose the initial adapter.
  - Paper-scale fourth run: Base mean F1 80.98, std F1 5.65, observed agreement 84.79; F2C mean F1 83.57, std F1 2.87, observed agreement 87.69.
  - Paper-scale CCE ablation: mean F1 83.74, std F1 2.83, observed agreement 87.37.
- Audited PromptSource/Qwen2.5-3B rerun completed before F2C:
  - Base: mean F1 71.47, worst-format F1 58.25, std F1 8.71, min label recall 30.14, observed agreement 78.76.
  - CCE: mean F1 72.70, worst-format F1 61.18, std F1 7.47, min label recall 34.25, observed agreement 79.60.
  - F2C: mean F1 72.41, worst-format F1 60.22, std F1 7.86, min label recall 32.88, observed agreement 79.73.
- The fourth run reaches `core_claim`: F2C improves mean F1 by 2.59 points, reduces std F1 by 2.77 points, and improves observed agreement by 2.90 points versus the matching Base artifact.
- The CCE run adds ablation coverage within the same RTE target: another Table 1 proposed-method variant improves over Base on the same benefit and constraint metrics.
- The audited final run independently supports `core_claim`: F2C improves over the matching Base by +0.94 mean F1, +1.96 worst-format F1, -0.85 std F1, +2.74 min label recall, and +0.96 observed agreement. CCE is slightly stronger than F2C on mean F1, worst-format F1, min label recall, and std F1 in this run, while F2C has the best observed agreement.

## Remaining

- Higher milestones would require additional datasets from the paper, held-out prompt-format experiments, cross-dataset transfer, or additional baselines such as Swarm.
- Held-out prompt-format experiments from Section 5.3 are not added to scoring because the markdown does not provide exact RTE held-out-format numeric references; adding invented reference values would violate the reproduction protocol.
- Run and inspect the optional held-out-format RTE expansion. If F2C improves held-out mean F1 and agreement without worsening collapse diagnostics, document it as support for `core_claim_plus`; otherwise keep it as an informative failed expansion.

## Issues

- The first F2C run overfit/collapsed to label `yes`, improving agreement only by making every prompt output the same label. Stratified limited training and conservative hyperparameters fixed the collapse, but the second run still traded off accuracy for consistency.
- Held-out adapter selection on the 1.5B run selected the initial adapter, preserving F1 but removing the consistency gain. Selection is disabled for the next run so the trained final adapter is evaluated.
- The final 3B run did not match the paper's RTE agreement value exactly, but it improved all three target metrics relative to its own Base run and is numerically in the same range as the paper.
- Job `c697287e-918` was killed with exit code -9 after Hive reported the node was reassigned. This was an infrastructure interruption, not a model or data failure; Base and CCE artifacts from the same job remain valid and F2C is being retried alone.
- Job `5d3ce46a-d42` completed the F2C retry successfully. The F2C gains are modest, so the final milestone is kept at `core_claim` rather than promoted to a higher milestone.
- Figure 2 provides held-out-format trends but no exact numeric table in the markdown. The auxiliary scorer writes `scoring/scores_heldout_formats.json`; it is intentionally not folded into `reference.json` until a numeric reference can be justified.

## Deviations from Paper

- **Model scale:** the first three exploratory RTE runs used Qwen2.5-1.5B-Instruct because it was already available locally. The final core run uses the paper's Qwen2.5-3B-Instruct scale after downloading the public checkpoint into `data/downloads/`.
- **Prompt templates:** resolved. The reproduction now vendors the upstream PromptSource/P3 SuperGLUE RTE templates directly in `data/rte_data.py` to keep compute-node evaluation offline and portable.
- **Experiment coverage:** the paper evaluates 11 datasets. The current core target is RTE first; additional datasets remain future expansion after the core run is validated.
- **Scaled-run hyperparameters:** after the first scaled run collapsed, later runs lower learning rate and loss weights while preserving the same F2C computation. This is a stability adjustment for the smaller 1.5B model and limited-step reproduction, not a replacement of the method.
- **Training loop scale:** the local lightweight trainer processes one example at a time and treats `max_steps` as processed examples rather than Hugging Face optimizer-update steps. The submitted rerun keeps this bounded for the 10 GPU-hour budget while preserving the paper's scoring, consensus, CCE, and F2C loss computations.
- **Checkpoint selection:** exploratory 1.5B runs used a composite selector and one run selected the initial adapter. The current code follows the paper-style validation mean-F1 selection rule on a held-out slice of the training set; no official validation labels are used for training or selection.
- **Ablation coverage:** CCE is reproduced as a local ablation using the same trainer with flip-flop alignment disabled. Swarm and the remaining paper datasets are not implemented in this workspace.
