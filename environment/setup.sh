#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv
fi

uv pip install --system \
  "torch==2.8.0" \
  "transformers==4.56.1" \
  "peft==0.17.1" \
  "accelerate==1.10.1" \
  "datasets==4.1.0" \
  "tokenizers==0.22.0" \
  "sentencepiece==0.2.1" \
  "scikit-learn==1.5.2" \
  "numpy==2.1.3" \
  "tqdm==4.67.1" \
  "pyarrow==21.0.0" \
  "safetensors==0.6.2"
