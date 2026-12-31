# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
#
# Thin-shell open-source runtime image for Invariant-kernel (linux/amd64 + linux/arm64).
# Delegates all Python/CUDA dependency locking to pyproject.toml, uv.lock, and
# tools/init_rl_node.sh so this Dockerfile never drifts from the repository pins.
#
# Build knobs:
#   - BASE_IMAGE: base CUDA devel image (override with any site/cluster base image)
#   - VLLM_SOURCE_BUILD: 1 builds patched vLLM against container nvcc; 0 reuses precompiled wheel
#   - KERNELS_ONLY: 1 installs standalone kernels + DeepGEMM only (skips vLLM/VeRL/VeOmni)
# Everything is installed under ${INSTALL_PREFIX} (/opt/invariant-kernel) so custom
# cluster base images can reuse the exact verified runtime via multi-stage COPY --from.

ARG BASE_IMAGE=nvidia/cuda:13.0.3-devel-ubuntu24.04
FROM ${BASE_IMAGE}

ARG INSTALL_PREFIX=/opt/invariant-kernel
ARG TORCH_CUDA_ARCH_LIST="10.0a"
ARG VLLM_SOURCE_BUILD=1
ARG KERNELS_ONLY=0
ARG MAX_JOBS=24
ARG NVCC_THREADS=2

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ENV CUDA_HOME=/usr/local/cuda \
    UV_NO_PROGRESS=1 \
    UV_SYSTEM_CERTS=true \
    UV_PYTHON_INSTALL_DIR=${INSTALL_PREFIX}/uv_python \
    VIRTUAL_ENV=${INSTALL_PREFIX}/venv \
    VLLM_TARGET_DEVICE=cuda \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS} \
    NVCC_THREADS=${NVCC_THREADS} \
    PATH="${INSTALL_PREFIX}/venv/bin:/usr/local/cuda/bin:/usr/local/bin:${PATH}"

RUN DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git curl ca-certificates build-essential ninja-build pkg-config ccache libdw-dev libnuma-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && uv --version

WORKDIR ${INSTALL_PREFIX}/src
COPY . ${INSTALL_PREFIX}/src

RUN export UV_CACHE_DIR=/tmp/invkernel_build_cache/uv \
    && export CCACHE_DIR=/tmp/invkernel_build_cache/ccache \
    && FLA_DIR="${INSTALL_PREFIX}/src/third_party/flash-linear-attention" \
    && mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" "${CCACHE_DIR}" \
    && uv python install 3.12 \
    && PY312="$(uv python find 3.12)" \
    && ARGS=( \
         --step env \
         --python "$PY312" \
         --venv "${VIRTUAL_ENV}" \
         --fla-source "${FLA_DIR}" \
         --cache-root /tmp/invkernel_build_cache \
         --uv-cache-dir "${UV_CACHE_DIR}" \
       ) \
    && CHECK_ARGS=( \
         --check \
         --step env \
         --venv "${VIRTUAL_ENV}" \
         --fla-source "${FLA_DIR}" \
         --cache-root /tmp/invkernel_build_cache \
       ) \
    && if [ "${KERNELS_ONLY}" = "1" ]; then ARGS+=(--kernels-only); CHECK_ARGS+=(--kernels-only); fi \
    && if [ "${VLLM_SOURCE_BUILD}" = "1" ] && [ "${KERNELS_ONLY}" != "1" ]; then ARGS+=(--vllm-source-build); fi \
    && bash tools/init_rl_node.sh "${ARGS[@]}" \
    && bash tools/init_rl_node.sh "${CHECK_ARGS[@]}" \
    && git config --system --add safe.directory "${FLA_DIR}" \
    && "${VIRTUAL_ENV}/bin/python" -c "import torch, triton, invariant_kernel; print('OK:', torch.__version__, triton.__version__)" \
    && rm -rf /tmp/invkernel_build_cache /root/.cache/uv /root/.cache/pip /root/.cache/ccache /root/.ccache \
    && chmod -R a+rX "${INSTALL_PREFIX}"
