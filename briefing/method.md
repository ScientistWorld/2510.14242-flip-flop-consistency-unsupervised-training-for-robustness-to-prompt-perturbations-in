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

`method/train_f2c_rte.py` (run by `scripts/method.sh`; CCE ablation by `scripts/cce.sh`) follows the paper and its released RTE configuration: LoRA r=16, alpha=32, dropout 0.05 on q/k/v/o/gate/up/down projections; AdamW, lr 1e-5, weight decay 0.01, cosine schedule without warmup; 150 optimizer steps with gradient accumulation 32 (one training example with all ten templates per micro-batch, about 3.2 epochs over the 1490-example pool); F2C hyperparameters CCE weight 0.4, tau 1.4, k_max 3, f_min 0.05, f_max 0.35, temperature 2.2, beta_jsd 0.35 (CCE-only weight 0.1); prompts in the model's chat format as in the released code; checkpoint selected by mean F1 on the 1000-example derived validation split, evaluated every 10 steps after step 20. The selected adapter is saved to `outputs/F2C/model`. Deviations: validation every 10 rather than 5 steps, no dev-loss early stopping, and the JSD/KL terms follow the paper's equations (the released code differs in places).

## Main Claims

- **Primary claim:** F2C improves robustness to prompt perturbations by increasing observed agreement while maintaining or improving mean F1.
- **Constraint claim:** the consistency gain should not come from collapse; mean F1 and across-template F1 standard deviation must be tracked alongside agreement.
- **Secondary claims:** F2C generalizes across datasets in out-of-domain evaluation and improves performance/agreement on held-out prompt formats when trained on only a subset of templates.
