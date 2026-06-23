# Progress

## What Works

- Paper analysis completed for the core method and RTE benchmark.
- Implemented RTE prompt-format data loader with ten semantically equivalent templates.
- Implemented the paper's F2C computation: strict-majority pseudo-labeling, CCE over consensus answers, confidence-based CC/NC split, JSD within the confident consensus set, and KL alignment from remaining formats to the confident mixture.
- Implemented base-model and F2C prediction artifact generation plus method-agnostic evaluation over saved artifacts.
- Verified `scripts/download.sh` uses reachable Hugging Face URLs for SuperGLUE RTE and Qwen2.5-1.5B-Instruct.
- Continuation audit on 2026-06-23 found the implementation identifiable as the paper's actual F2C algorithm, evaluation independent from `method/`, and no generated `scoring/scores.json` or compute logs yet.

## Results

No compute-node results yet. The first submitted job will train a scaled F2C LoRA adapter on RTE and evaluate Base versus F2C on the official validation split.

## Remaining

- Run the compute job and inspect `scoring/scores.json`.
- If the method runs but the core claim is not supported, tune training scale or hyperparameters and resubmit.
- If RTE core succeeds, expand to additional datasets or held-out-format experiments.

## Issues

- The paper used Qwen2.5-3B-Instruct. This workspace currently has Qwen2.5-1.5B-Instruct cached, so the first reproduction uses the same method at smaller model scale to fit available resources.
- No completed compute-node job artifacts were present at continuation time, so the RTE core reproduction is being resubmitted.

## Deviations from Paper

- **Model scale:** the paper fine-tunes Qwen2.5-3B-Instruct. This reproduction uses Qwen2.5-1.5B-Instruct for the first RTE run because it is already available in the shared model cache and keeps the full F2C procedure within budget.
- **Prompt templates:** the paper uses PromptSource/P3 templates. This reproduction implements ten fixed RTE templates directly in `data/rte_data.py` to keep compute-node evaluation offline and portable.
- **Experiment coverage:** the paper evaluates 11 datasets. The current core target is RTE first; additional datasets remain future expansion after the core run is validated.
