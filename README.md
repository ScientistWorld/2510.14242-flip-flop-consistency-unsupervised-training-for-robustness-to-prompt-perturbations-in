# Flip-Flop Consistency: Unsupervised Training for Robustness to Prompt Perturbations in LLMs

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.14242"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.14242-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.14242](https://arxiv.org/abs/2510.14242) |
|:---|:---|
| **Domain** | NLP / prompt robustness / language model fine-tuning |
| **TL;DR** | The paper proposes an unsupervised fine-tuning objective that improves classification consistency across semantically equivalent prompt templates while preserving or improving task performance. |

## Summary

LLMs can change discrete predictions when the same input is rendered with different prompt formats. This paper studies that prompt-perturbation instability on 11 classification datasets using PromptSource templates. The proposed Flip-Flop Consistency (F2C) method uses the model's own cross-template consensus as a training signal, then selectively aligns lower-confidence template outputs with confident majority-voting templates. On Qwen2.5-3B-Instruct with LoRA, F2C improves mean F1, observed agreement, and across-template F1 stability relative to the base model and swarm distillation on most datasets.

## Problem

Can a model be made more robust to prompt-template perturbations in an unsupervised setting, improving agreement across equivalent prompt formats without sacrificing task accuracy?

## The paper's method

The paper introduces Flip-Flop Consistency (F2C), an unsupervised fine-tuning method for classification LLMs under prompt perturbations. F2C combines majority-vote pseudo-label training with a confidence-aware distribution alignment loss that pulls uncertain or dissenting prompt formats toward confident majority-voting formats.

## Key results of the paper

- Across 11 datasets, F2C reports average gains over the base model of +8.94 mean F1, +11.62 observed agreement, and -3.29 F1 standard deviation.
- On the core RTE benchmark, Table 1 reports Base 77.90 mean F1 / 4.12 std F1 / 85.08 agreement, versus F2C 81.55 / 0.82 / 93.40.
- In cross-dataset transfer, F2C improves mean F1 on 74/80 source-target pairs, observed agreement on 64/80, and reduces F1 standard deviation on 66/80.

## Run it

```bash
pip install sciworld
sw research 2510.14242 --mode innovate --agent claude-code
sw evaluate 2510.14242
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

