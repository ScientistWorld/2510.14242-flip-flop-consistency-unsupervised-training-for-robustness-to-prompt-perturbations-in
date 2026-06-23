from __future__ import annotations

import argparse
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="data/downloads/Qwen2.5-3B-Instruct")
    parser.add_argument("--output", default="outputs/base_rte/predictions.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    cmd = [
        "python",
        "-m",
        "method.predict_rte",
        "--base-model",
        args.base_model,
        "--output",
        args.output,
        "--method-name",
        "base",
    ]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    if args.bf16:
        cmd.append("--bf16")
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
