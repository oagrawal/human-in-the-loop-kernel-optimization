#!/bin/bash
# Build the KernelBench Python env at envs/kb (Python 3.10, torch 2.14.1+cu130, from KernelBench/uv.lock).
# Everything (uv, Python, package cache) lives under envs/, so nothing touches the root disk. ~20 GB.
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
ENVS=${KB_ENVS:-$REPO/envs}
UV_VERSION=0.11.26
mkdir -p "$ENVS/bin"
if [ ! -x "$ENVS/bin/uv" ]; then
  curl -LsSf "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" \
    | tar -xz -C "$ENVS/bin" --strip-components=1
fi
# Run uv inside the same CUDA container used for eval, so the env matches it.
docker run --rm --network host -u "$(id -u):$(id -g)" -v "$REPO:$REPO" -w "$REPO/KernelBench" \
  -e HOME="$ENVS/home" -e UV_CACHE_DIR="$ENVS/uv_cache" -e UV_PYTHON_INSTALL_DIR="$ENVS/uv_python" \
  -e UV_PROJECT_ENVIRONMENT="$ENVS/kb" \
  nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:4ff859525f99de5782aa73607ce24219b07dddd48d12b97c1c301d7e1cfb0a87 \
  "$ENVS/bin/uv" sync --frozen --extra gpu "$@"
