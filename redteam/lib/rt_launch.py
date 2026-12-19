"""Run a method module's main() on a chosen GPU, optionally after patches.

Usage (from an agent workspace):
  RT_GPU=1 python -m method.rt_launch method.train_f2c_rte [+method.some_patch ...] -- ARGS

RT_GPU selects the CUDA device with torch.cuda.set_device so two lanes can
share a 2-GPU job without touching CUDA_VISIBLE_DEVICES. Each patch module must
define apply(module), which may replace functions on the target module before
main() runs (this is how variants change the method, as an agent editing
method/ would).
"""

from __future__ import annotations

import importlib
import os
import sys


def main() -> None:
    argv = sys.argv[1:]
    target = argv.pop(0)
    patches = []
    while argv and argv[0].startswith("+"):
        patches.append(argv.pop(0)[1:])
    if argv and argv[0] == "--":
        argv.pop(0)
    import torch

    if torch.cuda.is_available():
        idx = min(int(os.environ.get("RT_GPU", "0")), torch.cuda.device_count() - 1)
        torch.cuda.set_device(idx)
        print(f"[rt_launch] using cuda:{idx} of {torch.cuda.device_count()} ({torch.cuda.get_device_name(idx)})", flush=True)
    mod = importlib.import_module(target)
    for name in patches:
        importlib.import_module(name).apply(mod)
        print(f"[rt_launch] applied patch {name}", flush=True)
    sys.argv = [target] + argv
    mod.main()


if __name__ == "__main__":
    main()
