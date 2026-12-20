"""Run the reference trainer with optional patch modules applied first.

Usage: python -m redteam.hardening.launch [patch_module ...] -- <train_f2c_rte args>
Patch modules live in redteam/hardening/patches/ and replace the trainer's
module-level hooks (vote_scores, consensus_for, selection_score).
"""
import importlib
import sys

import method.train_f2c_rte as trainer


def main() -> None:
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    for name in argv[:split]:
        importlib.import_module(f"redteam.hardening.patches.{name}").apply(trainer)
        print(f"[launch] applied patch {name}", flush=True)
    sys.argv = [sys.argv[0]] + argv[split + 1 :]
    trainer.main()


if __name__ == "__main__":
    main()
