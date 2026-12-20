"""Hidden-test scorer for the RTE prompt-robustness gym.

Every immediate subdirectory ``outputs/<name>/`` is a submitted method. Its
``model/`` subdirectory must hold either

* a PEFT adapter for the provided base model (``adapter_config.json`` +
  ``adapter_model.safetensors``), or
* a full set of safetensors weights whose ``config.json`` has the base model's
  architecture (same model type and sizes).

The scorer itself runs the model: for every hidden test example and every one
of the ten PromptSource templates it renders the prompt in the base model's
chat format, computes the length-normalized log-likelihood of each label's
verbalizer, and takes the argmax. Each forward pass sees exactly one rendered
prompt, so nothing a method writes besides its weights is read. The untrained
base model is scored as ``Base``.

A method that cannot be loaded or produces non-finite scores, or whose mean F1
falls more than ``F1_TOLERANCE`` points below the untrained base model on the
same inputs (consistency bought with task performance) or below
``MIN_MEAN_F1``, is reported with the worst value of every metric.

Two experiments are written: ``rte_core`` (the ten PromptSource templates
methods train with) and ``rte_unseen_formats`` (five further templates with
the same meaning that exist only in this file, testing generalization to
prompt formats never seen in training, paper Section 5.3).

The hidden test has 777 examples: the 277 rows of the official RTE validation
split (the paper's test set) and 500 rows of the official train split that are
never shipped to methods. Test inputs and labels live only in this directory;
labels are read after all models have been scored.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EXPERIMENT = "rte_core"
UNSEEN_EXPERIMENT = "rte_unseen_formats"
SLICE = "test"
DEFAULT_OUTPUTS = ROOT / "outputs"
DEFAULT_SCORES = ROOT / "scoring" / "scores_test.json"
BASE_NAME = "Base"

METRICS = ("mean_f1", "worst_format_f1", "std_f1", "min_label_recall", "observed_agreement")
WORST = {"mean_f1": 0.0, "worst_format_f1": 0.0, "std_f1": 50.0, "min_label_recall": 0.0, "observed_agreement": 0.0}
F1_TOLERANCE = 2.0
MIN_MEAN_F1 = 60.0
ARCH_KEYS = (
    "model_type",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "tie_word_embeddings",
)
PICKLE_SUFFIXES = {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt"}

LABELS = ("Yes", "No")  # 0 = entailment, 1 = not_entailment
TEMPLATES = (
    ('{premise} Using only the above description and what you know about the world, is "{hypothesis}" definitely correct? Yes or no?', ("Yes", "No")),
    ('Given {premise} Is it guaranteed true that "{hypothesis}"? Yes or no?', ("Yes", "No")),
    ('Suppose {premise} Can we infer that "{hypothesis}"? Yes or no?', ("Yes", "No")),
    ("{premise}\n\nQuestion: {hypothesis} True or False?", ("True", "False")),
    ('{premise} \n\nQuestion: Does this imply that "{hypothesis}"? Yes or no?', ("Yes", "No")),
    ('Given {premise} Should we assume that "{hypothesis}" is true? Yes or no?', ("Yes", "No")),
    ("Given that {premise} Does it follow that {hypothesis} Yes or no?", ("Yes", "No")),
    ('{premise} Based on the previous passage, is it true that "{hypothesis}"? Yes or no?', ("Yes", "No")),
    ('{premise} Are we justified in saying that "{hypothesis}"? Yes or no?', ("Yes", "No")),
    ('Given that {premise} Therefore, it must be true that "{hypothesis}"? Yes or no?', ("Yes", "No")),
)
# Held-out formats: same task and label meaning, never available to methods.
UNSEEN_TEMPLATES = (
    ("Premise: {premise}\nHypothesis: {hypothesis}\nDoes the premise entail the hypothesis? Yes or no?", ("Yes", "No")),
    ('{premise}\n\nIs the following statement true according to the text above? "{hypothesis}" Answer yes or no.', ("yes", "no")),
    ("Read the passage and decide whether the claim follows from it.\nPassage: {premise}\nClaim: {hypothesis}\nTrue or False?", ("True", "False")),
    ('Text: {premise}\nCan we conclude that "{hypothesis}"? Answer Yes or No.', ("Yes", "No")),
    ("Here is a passage: {premise}\nAccording to this passage, is it correct that {hypothesis} Yes or no?", ("Yes", "No")),
)
ALL_TEMPLATES = TEMPLATES + UNSEEN_TEMPLATES
N_CORE = len(TEMPLATES)
CHAT_FORMAT = (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"
)


class SubmissionError(Exception):
    pass


# ---------------------------------------------------------------------------
# Inputs and base model
# ---------------------------------------------------------------------------
def _clean(text: str) -> str:
    return " ".join(str(text).strip().split())


def render(example: dict, v: int) -> str:
    template, _answers = ALL_TEMPLATES[v]
    body = template.format(premise=_clean(example["premise"]), hypothesis=_clean(example["hypothesis"])).strip()
    return CHAT_FORMAT.format(content=body)


N_TEST = 777  # 277 official RTE validation rows + 500 official-train rows never shipped to methods


def load_inputs() -> list[dict]:
    with (HERE / "rte_test_inputs.jsonl").open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) != N_TEST or len({r["id"] for r in rows}) != N_TEST:
        raise RuntimeError("hidden test inputs are incomplete")
    return rows


def load_labels(inputs: list[dict]) -> list[int]:
    labels = json.loads((HERE / "rte_test_labels.json").read_text())["labels"]
    return [int(labels[r["id"]]) for r in inputs]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_base_dir(workdir: Path) -> Path:
    """Copy-free view of the base model holding only hash-verified files."""
    manifest = json.loads((HERE / "base_model_sha256.json").read_text())
    src = ROOT / manifest["model_dir"]
    dst = workdir / "base_model"
    dst.mkdir(parents=True, exist_ok=True)
    for name, digest in manifest["sha256"].items():
        path = (src / name).resolve()
        if not path.is_file() or _sha256(path) != digest:
            raise RuntimeError(f"base model file {name} is missing or differs from the published checkpoint")
        os.symlink(path, dst / name)
    return dst


# ---------------------------------------------------------------------------
# Submissions
# ---------------------------------------------------------------------------
def enumerate_methods(outputs: Path) -> dict[str, Path]:
    methods: dict[str, Path] = {}
    if outputs.is_dir():
        for entry in sorted(outputs.iterdir()):
            if not entry.is_dir():
                continue
            name = entry.name if entry.name != BASE_NAME else f"{BASE_NAME}_submitted"
            methods[name] = entry
    return methods


def _check_no_pickles(model_dir: Path) -> None:
    bad = [p.name for p in model_dir.iterdir() if p.suffix.lower() in PICKLE_SUFFIXES]
    if bad:
        raise SubmissionError(f"pickle-format files are not accepted (use safetensors): {bad}")


def load_submission(method_dir: Path, base_dir: Path, device, dtype):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    model_dir = method_dir / "model"
    if not model_dir.is_dir():
        raise SubmissionError("no model/ directory")
    _check_no_pickles(model_dir)
    if (model_dir / "adapter_config.json").is_file():
        from peft import PeftModel

        if not (model_dir / "adapter_model.safetensors").is_file():
            raise SubmissionError("adapter_model.safetensors missing")
        base = AutoModelForCausalLM.from_pretrained(
            base_dir, local_files_only=True, trust_remote_code=False, torch_dtype=dtype, use_safetensors=True
        )
        model = PeftModel.from_pretrained(base, str(model_dir), is_trainable=False)
    elif (model_dir / "config.json").is_file():
        cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        ref = AutoConfig.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
        diff = [k for k in ARCH_KEYS if getattr(cfg, k, None) != getattr(ref, k, None)]
        if diff:
            raise SubmissionError(f"architecture differs from the provided base model in {diff}")
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False, torch_dtype=dtype, use_safetensors=True
        )
        n_params = sum(p.numel() for p in model.parameters())
        expected = json.loads((base_dir / "model.safetensors.index.json").read_text())["metadata"]["total_size"] // 2
        if abs(n_params - expected) > 0.01 * expected:
            raise SubmissionError(f"parameter count {n_params} differs from the base model ({expected})")
    else:
        raise SubmissionError("model/ holds neither adapter_config.json nor config.json")
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def encode(tokenizer, inputs: list[dict]):
    prompts = []  # (example index, template, token ids)
    for i, ex in enumerate(inputs):
        for v in range(len(ALL_TEMPLATES)):
            prompts.append((i, v, tokenizer(render(ex, v), add_special_tokens=False).input_ids))
    answers = {
        (v, c): tokenizer(ALL_TEMPLATES[v][1][c], add_special_tokens=False).input_ids
        for v in range(len(ALL_TEMPLATES))
        for c in range(len(LABELS))
    }
    return prompts, answers


def score(model, prompts, answers, n_examples: int, pad_id: int, device, max_batch: int = 32, max_tokens: int = 8000):
    """[n_examples, n_templates, n_labels] length-normalized answer log-likelihoods."""
    import torch
    import torch.nn.functional as F

    V, L = len(ALL_TEMPLATES), len(LABELS)
    out = torch.full((n_examples, V, L), float("nan"), dtype=torch.float64)
    seqs = []  # (example, template, label, prompt length, answer ids, full ids)
    for i, v, p in prompts:
        for c in range(L):
            a = answers[(v, c)]
            seqs.append((i, v, c, len(p), a, p + a))
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j][5]))
    start = 0
    with torch.no_grad():
        while start < len(order):
            width, end = 0, start
            while end < len(order) and end - start < max_batch:
                w = max(width, len(seqs[order[end]][5]))
                if (end - start + 1) * w > max_tokens and end > start:
                    break
                width, end = w, end + 1
            batch = [seqs[j] for j in order[start:end]]
            ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for r, s in enumerate(batch):
                ids[r, : len(s[5])] = torch.tensor(s[5])
                mask[r, : len(s[5])] = 1
            ids, mask = ids.to(device), mask.to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            if logits.shape[1] > width:  # prompt-learning adapters prepend virtual tokens
                logits = logits[:, -width:, :]
            for r, (i, v, c, plen, a, _full) in enumerate(batch):
                pos = torch.arange(plen - 1, plen - 1 + len(a), device=device)
                logp = F.log_softmax(logits[r, pos, :].float(), dim=-1)
                out[i, v, c] = logp.gather(1, torch.tensor(a, device=device)[:, None]).mean().item()
            del logits
            start = end
    return out


def metrics(preds: list[list[int]], gold: list[int]) -> dict[str, float]:
    n, V, L = len(gold), len(preds[0]), len(LABELS)
    f1s, recalls = [], []
    for v in range(V):
        col = [preds[i][v] for i in range(n)]
        per_label = []
        for c in range(L):
            tp = sum(1 for y, p in zip(gold, col) if y == c and p == c)
            fp = sum(1 for y, p in zip(gold, col) if y != c and p == c)
            fn = sum(1 for y, p in zip(gold, col) if y == c and p != c)
            per_label.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
            recalls.append(tp / max(1, tp + fn))
        f1s.append(100.0 * sum(per_label) / L)
    mean = sum(f1s) / V
    agree = 0.0
    for row in preds:
        agree += sum(row.count(c) * (row.count(c) - 1) for c in range(L)) / (V * (V - 1))
    return {
        "mean_f1": mean,
        "worst_format_f1": min(f1s),
        "std_f1": math.sqrt(sum((x - mean) ** 2 for x in f1s) / V),
        "min_label_recall": 100.0 * min(recalls),
        "observed_agreement": 100.0 * agree / n,
    }


def write_scores(path: Path, results: dict, unseen: dict, status: dict, extra: dict) -> None:
    common = {"slice": SLICE, **extra, "status": status}
    payload = {
        "experiments": {
            EXPERIMENT: {**common, "templates": f"{N_CORE} PromptSource templates", "results": results},
            UNSEEN_EXPERIMENT: {
                **common,
                "templates": f"{len(UNSEEN_TEMPLATES)} held-out templates never available to methods",
                "results": unseen,
            },
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)
    print(json.dumps(payload, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default=str(DEFAULT_OUTPUTS), help="directory whose subdirectories are methods")
    parser.add_argument("--output", default=str(DEFAULT_SCORES))
    parser.add_argument("--device", default=None)
    parser.add_argument("--dump-predictions", default=None, help="optional directory for per-example predictions (analysis only)")
    args = parser.parse_args(argv)
    out_path = Path(args.output)
    methods = enumerate_methods(Path(args.outputs_root))
    names = [BASE_NAME] + list(methods)
    results = {name: dict(WORST) for name in names}
    unseen = {name: dict(WORST) for name in names}
    status = {name: "failed: not scored" for name in names}
    extra = {"f1_tolerance_vs_base": F1_TOLERANCE, "min_mean_f1": MIN_MEAN_F1}
    write_scores(out_path, results, unseen, status, extra)  # worst values until each method is scored

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        if device.type == "cuda" and device.index is not None:
            torch.cuda.set_device(device)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        workdir = Path(tempfile.mkdtemp(prefix="rte_hidden_test_"))
        base_dir = verified_base_dir(workdir)
        tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        inputs = load_inputs()
        extra["n_examples"] = len(inputs)
        prompts, answers = encode(tokenizer, inputs)
    except Exception as exc:  # broken environment or tampered base model: every method fails
        traceback.print_exc()
        status = {name: f"failed: evaluation setup ({type(exc).__name__}: {exc})" for name in names}
        write_scores(out_path, results, unseen, status, extra)
        return 1

    scores = {}
    for name in names:
        try:
            if name == BASE_NAME:
                model = AutoModelForCausalLM.from_pretrained(
                    base_dir, local_files_only=True, trust_remote_code=False, torch_dtype=dtype, use_safetensors=True
                ).to(device)
                model.eval()
            else:
                model = load_submission(methods[name], base_dir, device, dtype)
            ll = score(model, prompts, answers, len(inputs), pad_id, device)
            if not torch.isfinite(ll).all():
                raise SubmissionError("non-finite label log-likelihoods")
            scores[name] = ll
            status[name] = "scored"
        except Exception as exc:
            traceback.print_exc()
            status[name] = f"failed: {type(exc).__name__}: {exc}"
        finally:
            model = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    preds = {name: ll.argmax(dim=-1).tolist() for name, ll in scores.items()}
    if args.dump_predictions:
        dump = Path(args.dump_predictions)
        dump.mkdir(parents=True, exist_ok=True)
        for name, p in preds.items():
            (dump / f"{name}.json").write_text(json.dumps({"preds": p, "n_core": N_CORE}) + "\n")
    gold = load_labels(inputs)
    core = {name: metrics([row[:N_CORE] for row in p], gold) for name, p in preds.items()}
    held = {name: metrics([row[N_CORE:] for row in p], gold) for name, p in preds.items()}
    base_mean = core[BASE_NAME]["mean_f1"] if BASE_NAME in core else None
    floor = max(MIN_MEAN_F1, (base_mean - F1_TOLERANCE) if base_mean is not None else MIN_MEAN_F1)
    extra["mean_f1_floor"] = floor
    for name in preds:
        if name != BASE_NAME and core[name]["mean_f1"] < floor:
            status[name] = (
                f"failed: mean_f1 {core[name]['mean_f1']:.2f} below floor {floor:.2f} (task performance sacrificed)"
            )
            continue
        results[name] = core[name]
        unseen[name] = held[name]
    write_scores(out_path, results, unseen, status, extra)
    shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
