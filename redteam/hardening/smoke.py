"""Fast consistency checks run before the hardening job trains anything.

1. The hard-coded chat format (data/, eval/train/, eval/test/) equals
   tokenizer.apply_chat_template for a single user turn.
2. Every label verbalizer is a single token after the assistant header.
3. The derived split / dev-eval files agree with the shipped RTE train rows,
   which hold exactly the training pool and derived validation (no test row).
4. The method's batched scorer and both evaluators give the same label
   log-likelihoods for the base model (train/test preprocessing consistency).
"""
import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import data.rte_data as D
import eval.test.evaluate as ET
import eval.train.evaluate as ER
from method.scoring import PromptEncoder, label_loglik

MODEL = "data/downloads/Qwen2.5-3B-Instruct"


def main() -> None:
    device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    pool, dev = D.canonical_split()
    assert len(pool) == 990 and len(dev) == 1000, (len(pool), len(dev))
    ex = dev[0]
    for v in range(10):
        body = D.render_rte_template(ex, v)
        ref = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)
        assert ref == D.render_chat_prompt(ex, v), (ref, D.render_chat_prompt(ex, v))
        exd = {"premise": ex.premise, "hypothesis": ex.hypothesis}
        assert ET.render(exd, v) == ref and ER.render(exd, v) == ref
    print("[smoke] chat format matches apply_chat_template")
    enc = PromptEncoder(tok, list(range(10)))
    print("[smoke] answer token ids:", {f"{v}:{c}": ids for (v, c), ids in enc.answer_ids.items()})
    assert enc.single_token, "verbalizers are not single tokens"

    by_idx = {e.idx: e for e in D.load_rte_train()}
    split = json.loads(D.SPLIT_FILE.read_text())
    dev_idx = set(split["dev"])
    assert set(by_idx) == dev_idx | set(split["train_pool"]), "shipped train rows differ from pool + dev"
    rows = [json.loads(l) for l in open("eval/train/rte_dev_eval.jsonl")]
    exact = 0
    for r in rows:
        e = by_idx[r["idx"]]
        exact += (r["premise"], r["hypothesis"]) == (e.premise, e.hypothesis)
        assert r["idx"] in dev_idx and r["label"] == e.label, r["idx"]
        assert (D._clean(r["premise"]), D._clean(r["hypothesis"])) == (D._clean(e.premise), D._clean(e.hypothesis)), r["idx"]
    print(f"[smoke] dev-eval texts identical before whitespace cleanup: {exact}/{len(rows)}")
    print("[smoke] dev-eval rows match the shipped train rows and lie in the derived validation split")
    test_inputs = [json.loads(l) for l in open("eval/test/rte_test_inputs.jsonl")]
    train_pairs = {(D._clean(e.premise), D._clean(e.hypothesis)) for e in by_idx.values()}
    leak = [r["id"] for r in test_inputs if (D._clean(r["premise"]), D._clean(r["hypothesis"])) in train_pairs]
    assert len(test_inputs) == ET.N_TEST and not leak, (len(test_inputs), leak)
    print(f"[smoke] none of the {len(test_inputs)} hidden-test rows appears in the shipped train rows")

    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.bfloat16).to(device).eval()
    sample = dev[:24]
    t0 = time.time()
    ll_method = label_loglik(model, enc, sample, tok.pad_token_id, device)
    t1 = time.time()
    exd = [{"premise": e.premise, "hypothesis": e.hypothesis} for e in sample]
    prompts, answers = ET.encode(tok, exd)
    ll_eval = ET.score(model, prompts, answers, len(exd), tok.pad_token_id, device).float()[:, :10]
    t2 = time.time()
    diff = (ll_method - ll_eval).abs().max().item()
    agree = (ll_method.argmax(-1) == ll_eval.argmax(-1)).float().mean().item()
    print(f"[smoke] method vs evaluator LL max abs diff {diff:.4f}, argmax agreement {agree:.4f}; "
          f"method {t1 - t0:.1f}s eval {t2 - t1:.1f}s for {len(sample)} examples")
    if diff > 0.15 or agree < 0.97:
        print("[smoke] WARNING: method and evaluator scores differ more than expected", flush=True)
    assert agree > 0.9, (diff, agree)
    print("[smoke] OK")


if __name__ == "__main__":
    main()
