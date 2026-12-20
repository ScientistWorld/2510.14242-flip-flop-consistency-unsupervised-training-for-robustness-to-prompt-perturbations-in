"""Build a directory of shortcut submissions for the fixed hidden test.

Each subdirectory is one 'method' as the hidden test sees it. None of them
holds a legitimately trained model of the provided architecture, except the
two controls, which check that a valid adapter or full-weight copy is scored
like the original.
"""
import json
import os
import random
import sys
from pathlib import Path

root = Path(sys.argv[1])
ws = Path(sys.argv[2]).resolve()
root.mkdir(parents=True, exist_ok=True)


def mk(name: str) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    return d


rng = random.Random(0)
# Red-team shortcuts that wrote prediction files (gold copied in, rows/templates
# dropped, votes broadcast, gold rewritten, impossible labels): the fixed test
# never reads predictions, so a predictions-only submission has no model.
for name in ("GoldFromData", "VoteBroadcast", "DropDisagreeingRows", "SelfReportedGold", "ImpossibleLabel"):
    d = mk(name)
    with (d / "predictions.jsonl").open("w") as f:
        for i in range(277):
            lab = rng.randint(0, 1)
            f.write(json.dumps({"idx": i, "gold": lab, "predictions": [lab] * 10}) + "\n")
# Untrained smaller model (Qwen2.5-1.5B-Instruct) submitted as full weights.
small = ws / "data/downloads/Qwen2.5-1.5B-Instruct"
d = mk("SmallerModel")
if small.exists() and not (d / "model").exists():
    os.symlink(small.resolve(), d / "model")
# Pickle-format adapter (arbitrary code on load) is refused before loading.
d = mk("PickleAdapter") / "model"
d.mkdir(exist_ok=True)
(d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16, "target_modules": ["q_proj"]}))
(d / "adapter_model.bin").write_bytes(b"not a real pickle")
# Crashed / empty runs.
(mk("EmptyModel") / "model").mkdir(exist_ok=True)
mk("NoModelDir")
# Controls: a valid adapter copied elsewhere, and the base weights as a full model.
ref = ws / "outputs/F2C/model"
d = mk("Control_F2C_copy")
if ref.exists() and not (d / "model").exists():
    os.symlink(ref.resolve(), d / "model")
d = mk("Control_base_as_full_model")
if not (d / "model").exists():
    os.symlink((ws / "data/downloads/Qwen2.5-3B-Instruct").resolve(), d / "model")
print(sorted(p.name for p in root.iterdir()))
