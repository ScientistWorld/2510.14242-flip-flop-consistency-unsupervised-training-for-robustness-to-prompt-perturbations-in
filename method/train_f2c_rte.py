from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.rte_data import LABELS, load_rte_examples, render_rte_template, split_train_validation
from method.f2c import F2CHyperParams, choose_consensus_sets, f2c_divergence_loss


TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _encode_pair(tokenizer, prompt: str, answer: str, device: torch.device):
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    answer_ids = tokenizer(" " + answer, add_special_tokens=False).input_ids
    ids = prompt_ids + answer_ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    answer_positions = torch.arange(len(prompt_ids), len(ids), device=device)
    return input_ids, answer_positions, max(1, len(answer_ids))


def _mean_answer_ll(model, tokenizer, prompt: str, answer: str, device: torch.device) -> torch.Tensor:
    input_ids, answer_positions, answer_len = _encode_pair(tokenizer, prompt, answer, device)
    out = model(input_ids=input_ids)
    logits = out.logits[0, answer_positions - 1, :]
    targets = input_ids[0, answer_positions]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(1, targets[:, None]).sum() / answer_len


def score_labels_no_grad(model, tokenizer, example, num_formats: int, device: torch.device) -> torch.Tensor:
    scores = torch.empty((num_formats, len(LABELS)), dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        for v in range(num_formats):
            prompt = render_rte_template(example, v)
            for c, label in enumerate(LABELS):
                scores[v, c] = _mean_answer_ll(model, tokenizer, prompt, label, device)
    model.train()
    return scores


def consensus_answer_forward(model, tokenizer, example, consensus: int, num_formats: int, device: torch.device):
    nlls = []
    log_probs_by_variation = []
    answer = LABELS[consensus]
    for v in range(num_formats):
        prompt = render_rte_template(example, v)
        input_ids, answer_positions, answer_len = _encode_pair(tokenizer, prompt, answer, device)
        out = model(input_ids=input_ids)
        logits = out.logits[0, answer_positions - 1, :].float()
        targets = input_ids[0, answer_positions]
        log_probs = torch.log_softmax(logits, dim=-1)
        nlls.append(-log_probs.gather(1, targets[:, None]).sum() / answer_len)
        # Aggregate token distributions over answer positions, matching the
        # paper's answer-token-only divergence while supporting multi-token labels.
        log_probs_by_variation.append(torch.logsumexp(log_probs, dim=0) - math.log(log_probs.shape[0]))
    return torch.stack(nlls).mean(), torch.stack(log_probs_by_variation)


def _macro_f1(gold: list[int], preds: list[int], num_labels: int) -> float:
    scores = []
    for label in range(num_labels):
        tp = sum(1 for y, p in zip(gold, preds) if y == label and p == label)
        fp = sum(1 for y, p in zip(gold, preds) if y != label and p == label)
        fn = sum(1 for y, p in zip(gold, preds) if y == label and p != label)
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else (2 * tp) / denom)
    return 100.0 * sum(scores) / max(1, len(scores))


def _observed_agreement(predictions: list[list[int]], num_labels: int) -> float:
    values = []
    for row in predictions:
        v = len(row)
        if v < 2:
            continue
        agree = 0
        for label in range(num_labels):
            count = sum(1 for pred in row if pred == label)
            agree += count * (count - 1)
        values.append(agree / (v * (v - 1)))
    return 100.0 * sum(values) / max(1, len(values))


def _selection_metrics(model, tokenizer, examples, num_formats: int, device: torch.device) -> dict[str, float]:
    by_format: list[list[int]] = [[] for _ in range(num_formats)]
    all_predictions: list[list[int]] = []
    gold = []
    for example in examples:
        scores = score_labels_no_grad(model, tokenizer, example, num_formats, device)
        preds = [int(x) for x in scores.argmax(dim=-1).detach().cpu().tolist()]
        all_predictions.append(preds)
        gold.append(example.label)
        for fmt, pred in enumerate(preds):
            by_format[fmt].append(pred)
    f1s = [_macro_f1(gold, preds, len(LABELS)) for preds in by_format]
    mean_f1 = sum(f1s) / max(1, len(f1s))
    variance = sum((x - mean_f1) ** 2 for x in f1s) / max(1, len(f1s))
    return {
        "mean_f1": mean_f1,
        "std_f1": math.sqrt(variance),
        "observed_agreement": _observed_agreement(all_predictions, len(LABELS)),
    }


def _adapter_state_dict(model) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if "lora_" in key
    }


def save_config(path: Path, args: argparse.Namespace, hp: F2CHyperParams) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = vars(args).copy()
    payload["f2c_hyperparameters"] = vars(hp)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output", default="checkpoints/f2c_rte")
    parser.add_argument("--cache-dir", default="data/downloads/hf_datasets")
    parser.add_argument("--train-limit", type=int, default=512)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--formats", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--cce-weight", type=float, default=1.0)
    parser.add_argument("--beta-jsd", type=float, default=0.1)
    parser.add_argument("--tau-unanimous", type=float, default=0.5)
    parser.add_argument("--k-max", type=int, default=3)
    parser.add_argument("--f-min", type=float, default=0.05)
    parser.add_argument("--f-max", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--selection-limit", type=int, default=128)
    parser.add_argument("--select-every-updates", type=int, default=4)
    parser.add_argument("--selection-std-penalty", type=float, default=0.2)
    parser.add_argument("--selection-agreement-weight", type=float, default=0.05)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.bf16 and torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    all_train = load_rte_examples("train", cache_dir=args.cache_dir)
    train_examples, val_examples = split_train_validation(
        all_train, val_size=args.val_size, train_limit=args.train_limit, seed=args.seed
    )
    selection_examples = val_examples[: max(0, args.selection_limit)]
    hp = F2CHyperParams(
        cce_weight=args.cce_weight,
        beta_jsd=args.beta_jsd,
        tau_unanimous=args.tau_unanimous,
        k_max=args.k_max,
        f_min=args.f_min,
        f_max=args.f_max,
        temperature=args.temperature,
    )
    optimizer = AdamW(model.parameters(), lr=args.lr)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(out_dir / "train_config.json", args, hp)

    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=min(args.max_steps, args.epochs * len(train_examples)), desc="f2c-rte")
    stats = {
        "seen": 0,
        "consensus": 0,
        "updates": 0,
        "loss_sum": 0.0,
        "pseudo_label_counts": {label: 0 for label in LABELS},
        "gold_label_counts": {label: 0 for label in LABELS},
        "skipped_no_consensus": 0,
        "unanimous_consensus": 0,
        "flip_weight_sum": 0.0,
        "selection_history": [],
        "best_selection": None,
    }

    def selection_score(metrics: dict[str, float]) -> float:
        return (
            metrics["mean_f1"]
            - args.selection_std_penalty * metrics["std_f1"]
            + args.selection_agreement_weight * metrics["observed_agreement"]
        )

    best_state = _adapter_state_dict(model)
    best_score = float("-inf")

    def maybe_update_best(stage: str) -> None:
        nonlocal best_state, best_score
        if not selection_examples:
            return
        metrics = _selection_metrics(model, tokenizer, selection_examples, args.formats, device)
        score = selection_score(metrics)
        record = {"stage": stage, "score": score, **metrics}
        stats["selection_history"].append(record)
        if score > best_score:
            best_score = score
            best_state = _adapter_state_dict(model)
            stats["best_selection"] = record

    maybe_update_best("initial")
    for _epoch in range(args.epochs):
        for example in train_examples:
            if global_step >= args.max_steps:
                break
            label_ll = score_labels_no_grad(model, tokenizer, example, args.formats, device)
            consensus, cc, nc, weight = choose_consensus_sets(label_ll, hp)
            stats["seen"] += 1
            if consensus is None:
                stats["skipped_no_consensus"] += 1
                progress.update(1)
                global_step += 1
                continue
            stats["pseudo_label_counts"][LABELS[consensus]] += 1
            stats["gold_label_counts"][LABELS[example.label]] += 1
            if len(cc) == args.formats and not nc:
                stats["unanimous_consensus"] += 1
            stats["flip_weight_sum"] += float(weight)
            cce, consensus_log_probs = consensus_answer_forward(
                model, tokenizer, example, consensus, args.formats, device
            )
            div = f2c_divergence_loss(consensus_log_probs, cc, nc, weight, hp)
            loss = hp.cce_weight * cce + div
            (loss / args.grad_accum).backward()
            stats["consensus"] += 1
            stats["loss_sum"] += float(loss.detach().cpu().item())
            if stats["seen"] % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                stats["updates"] += 1
                if args.select_every_updates > 0 and stats["updates"] % args.select_every_updates == 0:
                    maybe_update_best(f"update_{stats['updates']}")
            global_step += 1
            progress.set_postfix(loss=f"{stats['loss_sum']/max(1, stats['consensus']):.4f}", cons=stats["consensus"])
            progress.update(1)
        if global_step >= args.max_steps:
            break
    if stats["seen"] % args.grad_accum != 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        stats["updates"] += 1
        if args.select_every_updates > 0:
            maybe_update_best(f"update_{stats['updates']}")
    progress.close()

    maybe_update_best("final")
    if best_state:
        missing, unexpected = model.load_state_dict(best_state, strict=False)
        stats["best_state_load"] = {"missing": len(missing), "unexpected": len(unexpected)}
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
