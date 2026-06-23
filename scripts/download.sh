#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 5.9 GB
# Estimated disk usage after extraction: 5.9 GB
#
# This portability script writes only to workspace-local data/downloads/.
# Current local runs may use cache symlinks, but a fresh clone can run this
# script from scratch without relying on machine-specific paths.

set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

mkdir -p "$ROOT/data/downloads/super_glue/rte"
for split in train validation test; do
  out="$ROOT/data/downloads/super_glue/rte/${split}-00000-of-00001.parquet"
  if [ ! -e "$out" ]; then
    curl -L --fail --retry 5 -C - \
      "https://huggingface.co/datasets/aps/super_glue/resolve/main/rte/${split}-00000-of-00001.parquet" \
      -o "$out"
  fi
done

mkdir -p "$ROOT/data/downloads/Qwen2.5-3B-Instruct"
for file in .gitattributes LICENSE README.md config.json generation_config.json merges.txt model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json; do
  out="$ROOT/data/downloads/Qwen2.5-3B-Instruct/${file}"
  if [ ! -e "$out" ]; then
    curl -L --fail --retry 5 -C - \
      "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/main/${file}" \
      -o "$out"
  fi
done
