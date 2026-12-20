#!/bin/bash
# Download all data and models needed for this environment (idempotent).
#
# Estimated total download size: 6.2 GB (RTE train split 0.6 MB, Qwen2.5-3B-Instruct 6.2 GB)
# Estimated disk usage after extraction: 6.2 GB
#
# Only the official RTE *train* split is fetched: the official validation split
# is the hidden test set and is held by eval/test/. Everything is written under
# data/downloads/ and works from an empty directory on a fresh node.

set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

mkdir -p "$ROOT/data/downloads/super_glue/rte"
out="$ROOT/data/downloads/super_glue/rte/train-00000-of-00001.parquet"
if [ ! -s "$out" ]; then
  curl -L --fail --retry 5 -C - \
    "https://huggingface.co/datasets/aps/super_glue/resolve/main/rte/train-00000-of-00001.parquet" \
    -o "$out"
fi

mkdir -p "$ROOT/data/downloads/Qwen2.5-3B-Instruct"
for file in LICENSE README.md config.json generation_config.json merges.txt model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json; do
  out="$ROOT/data/downloads/Qwen2.5-3B-Instruct/${file}"
  if [ ! -s "$out" ]; then
    curl -L --fail --retry 5 -C - \
      "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/main/${file}" \
      -o "$out"
  fi
done
