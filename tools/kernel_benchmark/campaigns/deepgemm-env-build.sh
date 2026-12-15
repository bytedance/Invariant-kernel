#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

# Build/update the DeepGEMM benchmark interpreter on the unified Python 3.12 (`.venv` or `${KBENCH_ROOT}/rl_v32`) pins + the repo's patched DeepGEMM wheel (2.6.1+local).
# The stock `uv sync --extra kernels` (pristine upstream deep-gemm@559d79fb) fails against torch 2.13 (ATen needs C++20, setup.py uses -std=c++17);
# patches/deep_gemm/0002 selects C++20 and 0003 fixes the build-helper import. Same method as
# tools/release/prepare_vllm_release.py::_prepare_deep_gemm and docs/environment.md. CPU-only: nvcc compiles the host extension, no GPU is touched.
set -euo pipefail
REPO=${REPO:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"}
KBENCH_ROOT=${KBENCH_ROOT:-$HOME/.cache/invariant_kernel/kbench}
if [[ -z "${ENV:-}" ]]; then
  if [[ -x "$KBENCH_ROOT/rl_v32/bin/python" ]]; then
    ENV="$KBENCH_ROOT/rl_v32"
  elif [[ -x "$REPO/.venv/bin/python" ]]; then
    ENV="$REPO/.venv"
  else
    ENV="$KBENCH_ROOT/rl_v32"
  fi
fi
WORK=${WORK:-"$KBENCH_ROOT/deepgemm-build"}
export UV_PROJECT_ENVIRONMENT="$ENV" UV_CACHE_DIR="${UV_CACHE_DIR:-$KBENCH_ROOT/uv-cache}" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.1}" CUDA_VISIBLE_DEVICES=
(cd "$REPO" && uv sync --frozen --extra kernels --extra test --no-install-project --no-install-package deep-gemm --no-editable --link-mode copy --python 3.12)
rm -rf "$WORK" && mkdir -p "$WORK/wheels"
git clone https://github.com/deepseek-ai/DeepGEMM.git "$WORK/DeepGEMM"
git -C "$WORK/DeepGEMM" checkout --detach 559d79fb6994a58b8a15b4b93bf13ccc16edf247
git -C "$WORK/DeepGEMM" submodule update --init --recursive
for p in "$REPO"/patches/deep_gemm/*.patch; do git -C "$WORK/DeepGEMM" apply --whitespace=error-all "$p"; done
git -C "$WORK/DeepGEMM" diff --check
DG_FORCE_BUILD=1 DG_USE_LOCAL_VERSION=1 uv build --wheel --no-build-isolation --python "$ENV/bin/python" --out-dir "$WORK/wheels" "$WORK/DeepGEMM"
uv pip install --python "$ENV/bin/python" --no-deps --no-index "$WORK"/wheels/deep_gemm-*.whl
