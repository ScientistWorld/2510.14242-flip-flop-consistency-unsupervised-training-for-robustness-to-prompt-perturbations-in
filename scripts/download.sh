#!/bin/bash
# Download all data and models needed for this environment (idempotent).
#
# Estimated total download size: 6.2 GB (SuperGLUE RTE archive 0.75 MB, Qwen2.5-3B-Instruct 6.2 GB)
# Estimated disk usage after extraction: 6.2 GB
#
# Only the RTE train rows methods may use are kept (1990 of the official train
# split): the official validation split and 500 further train rows form the
# hidden test set held by eval/test/. Everything is written under
# data/downloads/ and works from an empty directory on a fresh node.

set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

# RTE: the SuperGLUE release archive is fetched to a temporary directory and
# only the train rows listed in data/rte_split.json (training pool + derived
# validation) are kept; the archive (which also holds the official validation
# split, part of the hidden test) is deleted.
mkdir -p "$ROOT/data/downloads/rte"
out="$ROOT/data/downloads/rte/train.jsonl"
if [ ! -s "$out" ]; then
  tmpd="$(mktemp -d)"
  trap 'rm -rf "$tmpd"' EXIT
  curl -L --fail --retry 5 \
    "https://dl.fbaipublicfiles.com/glue/superglue/data/v2/RTE.zip" \
    -o "$tmpd/RTE.zip"
  python3 -I "$ROOT/data/prepare_rte_train.py" "$tmpd/RTE.zip" "$ROOT/data/rte_split.json" "$out.partial"
  mv "$out.partial" "$out"
  rm -rf "$tmpd"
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
