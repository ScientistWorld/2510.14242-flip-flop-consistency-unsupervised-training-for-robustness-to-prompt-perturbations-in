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
