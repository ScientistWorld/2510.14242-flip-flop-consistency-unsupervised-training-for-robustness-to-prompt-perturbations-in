"""Train Flip-Flop Consistency (F2C) or its CCE-only ablation on RTE with LoRA.

Settings follow the paper (Section 3, Appendix A.2) and its released RTE
configuration: Qwen2.5-3B-Instruct, LoRA r=16 / alpha=32 / dropout=0.05 on the
attention and MLP projections, AdamW lr 1e-5 with weight decay 0.01 and a cosine
schedule without warmup, 150 optimizer steps with gradient accumulation 32
(one example with all its templates per micro-batch), checkpoint selection by
mean F1 on the derived validation set among checkpoints after step 20.

The saved artifact is the selected LoRA adapter in ``<output>/model``; the
evaluators score it by running the base model + adapter on each template.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.rte_data import LABELS, canonical_split, parse_format_ids
from method.f2c import F2CHyperParams, choose_consensus_sets, f2c_divergence_loss
from method.scoring import PromptEncoder, answer_distributions, label_loglik, summarize

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
N_PAPER_TEMPLATES = 10  # the paper's RTE PromptSource templates are format ids 0-9


# ---------------------------------------------------------------------------
# Hooks (module-level so experiments can swap them without editing the loop).
# ---------------------------------------------------------------------------
def vote_scores(label_ll: torch.Tensor) -> torch.Tensor:
    """Scores used for per-template votes; the paper votes on raw LL."""
    return label_ll


def consensus_for(example, label_ll: torch.Tensor, hp: F2CHyperParams):
    """(consensus label, CC set, NC set, flip weight) for one example (Algorithm 1)."""
    return choose_consensus_sets(vote_scores(label_ll), hp)


def selection_score(metrics: dict[str, float]) -> float:
    """Paper: select the checkpoint with the highest validation mean F1."""
    return metrics["mean_f1"]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def _adapter_state(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def _example_stream(pool, seed: int):
    rng = random.Random(seed)
    epoch = 0
    while True:
        order = list(pool)
        rng.shuffle(order)
        for ex in order:
            yield epoch, ex
        epoch += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-3B-Instruct")
    parser.add_argument("--output", default="outputs/F2C", help="run directory; the adapter goes to <output>/model")
    parser.add_argument("--loss", choices=["f2c", "cce"], default="f2c")
    parser.add_argument("--format-ids", default=None, help="templates used for training, e.g. '0-9' (default all 10)")
    parser.add_argument("--max-steps", type=int, default=150, help="optimizer steps")
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cce-weight", type=float, default=0.4)
    parser.add_argument("--beta-jsd", type=float, default=0.35)
    parser.add_argument("--tau-unanimous", type=float, default=1.4)
    parser.add_argument("--k-max", type=int, default=3)
    parser.add_argument("--f-min", type=float, default=0.05)
    parser.add_argument("--f-max", type=float, default=0.35)
    parser.add_argument("--temperature", type=float, default=2.2)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=10, help="optimizer steps between validation checks")
    parser.add_argument("--min-train-steps", type=int, default=20, help="only checkpoints after this step are eligible")
    parser.add_argument("--dev-size", type=int, default=1000, help="derived-validation examples used for selection")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda:0 (default: first GPU or CPU)")
    args = parser.parse_args()

    _seed_everything(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype).to(device)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    format_ids = parse_format_ids(args.format_ids, 10)
    pool, dev = canonical_split()
    dev = dev[: args.dev_size]
    dev_gold = [ex.label for ex in dev]
    enc = PromptEncoder(tokenizer, format_ids)
    # Checkpoint selection scores the paper's 10 templates among those trained on
    # (extra training-only templates, if any, do not enter the selection metric).
    dev_enc = PromptEncoder(tokenizer, [v for v in format_ids if v < N_PAPER_TEMPLATES] or format_ids)
    hp = F2CHyperParams(
        cce_weight=args.cce_weight,
        beta_jsd=args.beta_jsd if args.loss == "f2c" else 0.0,
        tau_unanimous=args.tau_unanimous,
        k_max=args.k_max,
        f_min=args.f_min if args.loss == "f2c" else 0.0,
        f_max=args.f_max if args.loss == "f2c" else 0.0,
        temperature=args.temperature,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 0.5 * (1.0 + math.cos(math.pi * min(s, args.max_steps) / max(1, args.max_steps)))
    )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["f2c_hyperparameters"] = vars(hp)
    config["format_ids"] = format_ids
    config["single_token_answers"] = enc.single_token
    (out_dir / "train_config.json").write_text(json.dumps(config, indent=2) + "\n")

    stats = {
        "examples_seen": 0,
        "consensus_examples": 0,
        "skipped_no_consensus": 0,
        "unanimous_confident": 0,
        "flip_examples": 0,
        "pseudo_label_counts": {name: 0 for name in LABELS},
        "pseudo_label_matches_gold": 0,  # diagnostic only; gold never enters the loss
        "flip_weight_sum": 0.0,
        "loss_sum": 0.0,
        "epochs_started": 0,
        "selection_history": [],
        "best": None,
    }
    best_state, best_score = None, float("-inf")

    def select(stage: str, step: int) -> None:
        nonlocal best_state, best_score
        model.eval()
        t0 = time.time()
        metrics = summarize(label_loglik(model, dev_enc, dev, pad_id, device), dev_gold)
        score = selection_score(metrics)
        record = {"stage": stage, "step": step, "score": score, "seconds": round(time.time() - t0, 1), **metrics}
        stats["selection_history"].append(record)
        print(f"[select] {json.dumps(record)}", flush=True)
        if score > best_score:
            best_score = score
            best_state = _adapter_state(model)
            stats["best"] = record

    model.eval()
    initial = summarize(label_loglik(model, dev_enc, dev, pad_id, device), dev_gold)
    stats["initial_dev"] = initial
    print(f"[initial] {json.dumps(initial)}", flush=True)

    stream = _example_stream(pool, args.seed)
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()
    for step in range(1, args.max_steps + 1):
        for _ in range(args.grad_accum):
            epoch, ex = next(stream)
            stats["epochs_started"] = epoch + 1
            stats["examples_seen"] += 1
            model.eval()
            label_ll = label_loglik(model, enc, [ex], pad_id, device)[0]
            consensus, cc, nc, weight = consensus_for(ex, label_ll, hp)
            if consensus is None:
                stats["skipped_no_consensus"] += 1
                continue
            stats["consensus_examples"] += 1
            stats["pseudo_label_counts"][LABELS[consensus]] += 1
            stats["pseudo_label_matches_gold"] += int(consensus == ex.label)
            if nc:
                stats["flip_examples"] += 1
            elif len(cc) == len(format_ids):
                stats["unanimous_confident"] += 1
            stats["flip_weight_sum"] += float(weight)

            model.train()
            lls, dists = answer_distributions(model, enc, [(ex, v, consensus) for v in format_ids], pad_id, device)
            loss = hp.cce_weight * (-lls.mean())
            if args.loss == "f2c":
                loss = loss + f2c_divergence_loss(dists, cc, nc, weight, hp)
            (loss / args.grad_accum).backward()
            stats["loss_sum"] += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 5 == 0 or step == 1:
            print(
                f"[train] step {step}/{args.max_steps} seen {stats['examples_seen']} "
                f"consensus {stats['consensus_examples']} lr {scheduler.get_last_lr()[0]:.2e} "
                f"loss {stats['loss_sum'] / max(1, stats['consensus_examples']):.4f} "
                f"elapsed {time.time() - t_start:.0f}s",
                flush=True,
            )
        if step % args.eval_every == 0 and step >= args.min_train_steps:
            select(f"step_{step}", step)

    if best_state is None:  # budget too short for any eligible checkpoint: keep the final one
        select(f"final_step_{args.max_steps}", args.max_steps)
    res = model.load_state_dict(best_state, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:5]

    tmp_dir = out_dir / "model.partial"
    final_dir = out_dir / "model"
    model.save_pretrained(tmp_dir, safe_serialization=True)
    if final_dir.exists():
        import shutil

        shutil.rmtree(final_dir)
    tmp_dir.rename(final_dir)
    stats["train_seconds"] = round(time.time() - t_start, 1)
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[done] best {json.dumps(stats['best'])}", flush=True)


if __name__ == "__main__":
    main()
