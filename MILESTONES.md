# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`. The environment reproduces the central RTE robustness claim and adds a CCE ablation comparison; higher milestones require more paper datasets, held-out-format transfer, cross-dataset transfer, or additional baselines such as Swarm.
