from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.rte_data import LABELS, answer_for_label, load_rte_examples, parse_format_ids, render_rte_template


def mean_answer_ll(model, tokenizer, prompt: str, answer: str, device: torch.device) -> float:
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    answer_ids = tokenizer(" " + answer, add_special_tokens=False).input_ids
    ids = prompt_ids + answer_ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    positions = torch.arange(len(prompt_ids), len(ids), device=device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0, positions - 1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        targets = input_ids[0, positions]
        return float((log_probs.gather(1, targets[:, None]).sum() / max(1, len(answer_ids))).cpu().item())


def load_model(base_model: str, adapter: str | None, device: torch.device, bf16: bool):
    dtype = torch.bfloat16 if bf16 and torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        local_files_only=True,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True).to(device)
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="data/downloads/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--cache-dir", default="data/downloads/hf_datasets")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--formats", type=int, default=10)
    parser.add_argument(
        "--format-ids",
        default=None,
        help="Comma/range list of PromptSource template ids to score, e.g. '0-4' or '5,6,7,8,9'. Overrides --formats.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args.base_model, args.adapter, device, args.bf16)
    examples = load_rte_examples(args.split, cache_dir=args.cache_dir, limit=args.limit)
    format_ids = parse_format_ids(args.format_ids, args.formats)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for ex in tqdm(examples, desc=f"predict-{args.method_name}"):
            preds = []
            scores = []
            for v in format_ids:
                prompt = render_rte_template(ex, v)
                label_scores = [mean_answer_ll(model, tokenizer, prompt, answer_for_label(v, c), device) for c in range(len(LABELS))]
                pred = max(range(len(label_scores)), key=lambda c: label_scores[c])
                preds.append(pred)
                scores.append(label_scores)
            f.write(
                json.dumps(
                    {
                        "idx": ex.idx,
                        "gold": ex.label,
                        "predictions": preds,
                        "label_scores": scores,
                        "method": args.method_name,
                        "dataset": "rte",
                        "format_ids": format_ids,
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
