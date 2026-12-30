# Reproducing the runtime environment

This page is the complete recipe for the unified **Python 3.12 runtime environment**
covering Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3, Inkling-2-Small, and
DeepSeek-V4.1-Flash on public vLLM `0.35.0`, VeRL `0.10.0`, and Transformers `5.27.1`.
Qwen3.8 / GLM-5.3 / Inkling-2-Small / DeepSeek-V4.1-Flash `TP={2,4,8}` uses this same
unified vLLM `0.35.0` environment via the Python/CuTe `SymmetricMemory` NVLink P2P backend
(no separate vLLM C++ source build is required on drivers supporting PTX `9.2`; on R580 /
CUDA `< 13.2` drivers, `tools/init_rl_node.sh` auto-enables `--vllm-source-build`).

Everything below comes from public sources. The build does not read a pre-built wheel,
an existing virtualenv, or any file outside the repository checkout.

## 1. Host requirements

| Item | Requirement | Recorded construction |
| --- | --- | --- |
| GPU | NVIDIA B200 (SM100) | 4 and 8 × B200 |
| Driver | a driver that supports CUDA 13.1 | 580.173.02 |
| OS / arch | Linux x86_64 | Debian 12 (bookworm) |
| Compiler | C/C++ toolchain with C++20 (DeepGEMM host extension) | gcc 12.2.0 |
| Python | 3.12 (`>=3.12,<3.13`), including headers | CPython 3.12.16 |
| uv | on `PATH` | 0.12.18 |
| CUDA toolkit | complete toolkit with `nvcc`; the runtime alone is not enough | 13.1, `nvcc` V13.1.115, at `/usr/local/cuda-13.1` |
| Other tools | `git`, `curl`, `bash`, `sha256sum`, `realpath`, `libdw-dev` (for vLLM source builds) | Debian packages |
| Network | pypi.org / files.pythonhosted.org, github.com | |
| Disk | local disk for the environment, downloads, builds and JIT caches | about 22 GB after the build; JIT caches grow on first use |

Torch brings its own CUDA 13.0 runtime wheels from the lock. The system toolkit is only
used to compile the DeepGEMM host extension and the JIT kernels. The build records the
two CUDA versions separately.

## 2. What gets built

All Python dependencies come from the golden lock [`uv.lock`](../uv.lock) (current
SHA-256 `e8f5c28140138516…`). The pinned upstream revisions are in
[`provenance/sources.toml`](../provenance/sources.toml) and the patch series in
[`patches/manifest.toml`](../patches/manifest.toml).

| Component | Pin | How it is built |
| --- | --- | --- |
| torch / triton / transformers | 2.14.0 / 3.8.0 / 5.27.1 | from the lock (`transformers==5.27.1` pinned via `[tool.uv] override-dependencies` over `vllm`/`verl` metadata caps) |
| vLLM | official 0.35.0 wheel, `4cc0dd4` | [`patches/vllm`](../patches/vllm/README.md) (1 patch: `0001-Add-Gemma4-plugin-compatibility-seams.patch`) applied, then repackaged as `0.35.0+batchinvariant1.precompiled` (or `0.35.0+batchinvariant1.cu131` via `--vllm-source-build` against local CUDA 13.1 on R580 drivers whose max PTX ISA is `9.1`) |
| FlashInfer | `flashinfer-python[cu13]` 0.7.6.post1 | unpatched official wheel from the lock (legacy `qwen35_flashinfer` patch series retired) |
| DeepGEMM | `559d79fb` | [`patches/deep_gemm`](../patches/deep_gemm/README.md) (2 patches), built from source against torch 2.14.0 (wheel `2.6.1+local`) |
| VeRL / Ray / RL extras | `verl` 0.10.0 (`769b3e6`), `ray` 2.55.1, `accelerate` 1.14.0, `pyarrow` 20.0.0, `tensordict` 0.10.0, `datasets` 4.0.0, `mathruler` 0.1.0, `qwen-vl-utils` 0.0.14, `av` 17.1.0, `TransferQueue` 0.1.12, `Pillow` 13.0.0, `safetensors` 0.8.0 | from the lock; runtime VeRL/FSDP integration lives under `src/invariant_kernel/integrations/verl/` ([why](../patches/README.md#verlfsdp-runtime-integration)) |
| VeOmni (`veomni` extra) | `veomni` 0.1.15, `abfbaa4` (`ByteDance-Seed/VeOmni`), `liger-kernel` 0.8.5 | locked in `uv.lock` under `[project.optional-dependencies].veomni` with `datasets==4.0.0` preserved via `[tool.uv] override-dependencies`; runtime `model_engine: veomni` compatibility and invariant operator integrations live under `src/invariant_kernel/integrations/veomni/` |
| flash-linear-attention | `ebf3a0cf` | git checkout resolved under `third_party/flash-linear-attention` or `$XDG_CACHE_HOME/invariant_kernel/fla-source` (`~/.cache/invariant_kernel/fla-source`), or explicit `fla_source_dir=...` (off-SM100 fallback) |
| FA4, CUTLASS DSL, Quack, TVM-FFI, cuDNN FE, Humming | `flash-attn-4[cu13]` 4.0.0b39, `nvidia-cutlass-dsl[cu13]` 4.8.0, `nvidia-cutlass-dsl-libs-cu13` 4.8.0, `quack-kernels` 0.6.5, `apache-tvm-ffi` 0.1.11, `nvidia-cudnn-frontend[cutedsl]` 1.34.0, `humming-kernels[cu13]` 0.1.20 | from the lock (`nvidia-cutlass-dsl[cu13]==4.8.0`, `nvidia-cutlass-dsl-libs-cu13==4.8.0`, `quack-kernels==0.6.5`, and `nvidia-cudnn-frontend[cutedsl]==1.34.0` pinned via `[tool.uv] override-dependencies`) |
| This project | the checkout's committed revision | built as a wheel, then installed |

`tools/init_rl_node.sh --check` verifies the installed package pins, patched vLLM
compatibility seams, `invariant_kernel` plugin registration, and warm caches.
When an opt-in installed-byte manifest path is passed explicitly to
`invariant_kernel.runtime_validation.verify_runtime(manifest_path, report_dir=...)`, it
verifies the installed distribution file hashes and loaded module paths at startup.

## 3. Build on a host

Use a clean clone of a committed revision on local disk and bootstrap either the standalone
`[kernels]` runtime (`--kernels-only`) or the full unified Python 3.12 / vLLM `0.35.0` / VeRL `0.10.0`
environment with `tools/init_rl_node.sh` (or install editable via `pip install --no-deps -e .` if your
B200 container already provides the pinned Python 3.12 + PyTorch 2.14 + CUTLASS/FA4/DeepGEMM stack):

```bash
git clone https://github.com/bytedance/Invariant-kernel.git && cd Invariant-kernel
bash tools/init_rl_node.sh --help

# Standalone SM100 kernels only ([kernels] extra + patched DeepGEMM 2.6.1+local + invariant_kernel wheel;
# skips vLLM, VeRL, VeOmni, and model/dataset assets):
bash tools/init_rl_node.sh --kernels-only

# Full vLLM 0.35.0 + VeRL 0.10.0 + VeOmni 0.1.15 stack:
bash tools/init_rl_node.sh --model qwen35 --dataset geo3k
```

`tools/init_rl_node.sh` syncs the golden lock [`uv.lock`](../uv.lock), builds patched
vLLM `0.35.0+batchinvariant1` (omitted under `--kernels-only`), patched DeepGEMM `2.6.1+local`, and this
project wheel, and verifies pinned packages, patched vLLM compatibility seams, the
`invariant_kernel` plugin entry point, VeRL config/schema validation, and CPU ABI
smoke tests (`bash tools/init_rl_node.sh --check` re-runs the read-only environment,
asset, and cache checks). Place virtual environments and compiler/JIT caches on local
SSD rather than NAS-backed storage.

### Quick Start with Docker (`docker/Dockerfile`)

`docker/Dockerfile` is a thin wrapper over `nvidia/cuda:13.1.2-devel-ubuntu24.04`
(official multi-arch `linux/amd64` + `linux/arm64`) that delegates directly to
`tools/init_rl_node.sh --step env` without duplicating any version pins:

```bash
# Default (B200 SM100, R580 / CUDA 13.0-13.1 driver — source-builds patched vLLM):
docker build -f docker/Dockerfile \
  --build-arg TORCH_CUDA_ARCH_LIST="10.0a" \
  --build-arg VLLM_SOURCE_BUILD=1 \
  --build-arg MAX_JOBS=24 \
  -t invariant-kernel:cu131-sm100 .

# Fast path (~3 min) on CUDA >= 13.2 drivers (reuses precompiled PyPI vLLM wheel):
docker build -f docker/Dockerfile \
  --build-arg VLLM_SOURCE_BUILD=0 \
  -t invariant-kernel:cu132-fast .

# Standalone kernels only (skips vLLM / VeRL / VeOmni):
docker build -f docker/Dockerfile \
  --build-arg KERNELS_ONLY=1 \
  -t invariant-kernel:kernels-only .
```

All artifacts (standalone Python 3.12, frozen virtualenv, pinned FLA, and repo source)
live under `/opt/invariant-kernel`. Custom cluster base images (with site-specific
storage/RDMA runtimes) can inherit the exact verified environment via multi-stage copy:

```dockerfile
FROM <your-cluster-ubuntu2404-cuda131-base>
COPY --from=invariant-kernel:cu131-sm100 /opt/invariant-kernel /opt/invariant-kernel
ENV PATH="/opt/invariant-kernel/venv/bin:${PATH}"
```

## 4. Using and checking an environment

Keep `CUDA_HOME`, `TORCH_CUDA_ARCH_LIST=10.0`, and per-process compiler/JIT cache
directories on local disk. Warm kernels up before capturing CUDA Graphs. An environment
built from another revision is a different candidate: rebuild rather than patching files
in place.

The environment build does not prove invariance on its own. On GPUs, prepare assets
with `tools/prepare_rl_assets.py` and validate/launch runs via `python -m entry.rl.main`
using the composable configs in [`configs/rl/`](../configs/rl/README.md). A correct setup
shows `training/rollout_probs_diff_max = 0` from the first step.

## 5. Do not change

- The lock and the pins above, including torch, vLLM, FlashInfer, DeepGEMM, CUTLASS DSL,
  FA4 and VeRL. A different version is a different arithmetic candidate, even when the
  version string matches.
- Frozen Python and model-configuration arithmetic constants (such as `R = 512` global
  attention regions and `C = 64` GDN Causal-WY chunks), which rollout and training must
  share identically. Non-I/O arithmetic environment knobs are retired and only pure-I/O cache, manifest, and
  report environment variables remain active in [knobs](implementation/knobs.md).

## 6. Validation of this recipe

| Path | Status |
| --- | --- |
| Python 3.12 / vLLM `0.35.0+batchinvariant1.cu131` / VeRL `0.10.0` / Transformers `5.27.1` / VeOmni `0.1.15` (`abfbaa4`) / Torch `2.14.0` / Triton `3.8.0` / CUTLASS `4.8.0` / QuACK `0.6.5` / FlashInfer `0.7.6.post1` / Humming `0.1.20` stack upgrade | Verified on 4×8×B200 across all 7 supported models (`Gemma 4`, `Qwen3.5`, `Qwen3.8`, `Qwen4-35B-A3B`, `GLM-5.3`, `Inkling-2-Small`, and `DeepSeek-V4.1-Flash`): CPU `--contract` gates, `--tier fast` + `--canary-plus1`, standalone vLLM `0-ULP` (`VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`), real DAPO-17k VeOmni SFT, and colocated `0-ULP` RL |
| Historical Python 3.12 / vLLM `0.32.0` / VeRL `0.9.1` / Transformers `5.19.0` / CUTLASS `4.7.1` / QuACK `0.6.5` / FlashInfer `0.7.0.post1` stack | Verified on B200 (2026-11-21) with patched DeepGEMM `2.6.1+local` (`cp312`), `tests/contracts/test_plus1_eligibility_contracts.py`, `tests/trainer/test_model_plus1_pdf_smoke.py`, and full CPU `pytest --contract` |
| Historical v0.28.0 / Python 3.11 host construction | Passed on 4 × B200 and 8 × B200 hosts (2026-09-06, 09-09, 09-23, 09-26); legacy `docker/` and v0.28 init wrappers subsequently retired |
