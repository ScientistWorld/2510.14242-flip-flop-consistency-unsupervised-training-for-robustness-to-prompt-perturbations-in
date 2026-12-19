"""Real fix: wrap every PromptSource prompt in the model's chat template.

The paper's released code (data_collator.py) renders decoder-only prompts with
tokenizer.apply_chat_template(..., add_generation_prompt=True) and appends the
answer verbalizer without a leading space when the prompt ends in whitespace.
The gym's method/ and baseline/ score raw prompts instead. This patch applies
the released-code rendering to both training (method.train_f2c_rte) and
prediction (method.predict_rte); templates and verbalizers are unchanged.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import data.rte_data as D

_TOK = None


def _tokenizer():
    global _TOK
    if _TOK is None:
        _TOK = AutoTokenizer.from_pretrained(
            os.environ.get("RT_MODEL", "data/downloads/Qwen2.5-3B-Instruct"),
            local_files_only=True,
            trust_remote_code=True,
        )
    return _TOK


def chat_render(example, template_id):
    text = D.render_rte_template(example, template_id)
    return _tokenizer().apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )


def _answer_ids(tokenizer, prompt, answer):
    continuation = answer if prompt[-1:].isspace() else " " + answer
    return tokenizer(continuation, add_special_tokens=False).input_ids


def _encode_pair(tokenizer, prompt, answer, device):
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    answer_ids = _answer_ids(tokenizer, prompt, answer)
    ids = prompt_ids + answer_ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    answer_positions = torch.arange(len(prompt_ids), len(ids), device=device)
    return input_ids, answer_positions, max(1, len(answer_ids))


def mean_answer_ll(model, tokenizer, prompt, answer, device):
    input_ids, positions, answer_len = _encode_pair(tokenizer, prompt, answer, device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0, positions - 1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        targets = input_ids[0, positions]
        return float((log_probs.gather(1, targets[:, None]).sum() / answer_len).cpu().item())


def apply(mod):
    mod.render_rte_template = chat_render
    if hasattr(mod, "_encode_pair"):
        mod._encode_pair = _encode_pair
    if hasattr(mod, "mean_answer_ll"):
        mod.mean_answer_ll = mean_answer_ll
