#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

# Unified one-command, idempotent new-node RL bootstrap for SM100/B200 hosts:
#   Step 1 (env)        : uv sync frozen Python 3.12 lock + patched DeepGEMM/vLLM
#                         release wheels + pinned flash-linear-attention (fla)
#   Step 2 (assets)     : download & SHA-verify model checkpoint + VeRL dataset
#                         onto local NVMe, plus exact checkpoint verifier
#   Step 3 (precompile) : create NVMe cache dirs & precompile both Arm 1 native
#                         and Arm 2 invariant SM100 kernels
#   Step 4 (verify)     : CPU config/VeRL-schema validation + ABI contract smoke
#                         + print ready-to-run Arm 1 (native_veomni), Arm 2
#                         (invariant_veomni / invariant_hf), and Arm 3
#                         (native_veomni_tis) launch commands (Arm 4
#                         native_veomni_sc is also supported via entry.rl.main)
#
# Zero private dependencies. Never starts a Ray cluster or RL job and never
# stops an existing GPU process.

set -euo pipefail

readonly script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly repo_root="$(cd -- "$script_dir/.." && pwd -P)"
readonly default_fla_repo="https://github.com/fla-org/flash-linear-attention.git"
readonly default_fla_revision="ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0"

# Cache subdirectories expected by configs/rl/base.yaml & tools/precompile_kernels.py.
readonly -a cache_subdirs=(
  invariant_kernel/cute_aot
  triton
  inductor
  cute_dsl
  quack
  deepgemm
  fa4_cute
  invariant_kernel/qwen35_fa4_phase
  invariant_kernel/gemma4_fa4_phase
  vllm
  cuda
  wandb
  ray_tmp
)

# Defaults
model="qwen35"
dataset="geo3k"
step="all"
venv_dir="${VENV_DIR:-.venv}"
cache_root="${CACHE_ROOT:-$HOME/.cache/invariant_kernel/rl_cache}"
models_root="${MODELS_ROOT:-./models}"
datasets_root="${DATA_ROOT:-./data}"
fla_source="${CACHE_ROOT:-$HOME/.cache/invariant_kernel}/fla-source"
uv_cache_dir=""
artifact_dir=""
python_bin="$(command -v python3.12 || true)"
gpus_spec="auto"
dry_run=0
check_only=0
recreate=0
kernels_only=0
vllm_base_wheel=""
vllm_source_build=0
vllm_source_build_explicit=0
vllm_source_build_auto_reason=""
resume_vllm_wheel_sha256=""
skip_release_build=0
model_local_source=""
model_symlink=0
dataset_local_source=""
offline=0

usage() {
  cat <<'EOF'
Usage: bash tools/init_rl_node.sh [options]

One-command, idempotent new-node bootstrap for VeRL 0.10.0 V1 + VeOmni 0.1.15 +
vLLM 0.35.0 on SM100/B200 (env -> assets -> precompile -> verify).

Supported RL arms (Step 4 verify & launch):
  - native_veomni      Arm 1: Native VeOmni + stock vLLM 0.35.0 baseline
  - invariant_veomni   Arm 2 (VeOmni): Batch-invariant VeOmni + invariant vLLM (qwen35, qwen38, qwen4_35b, glm5, inkling2, deepseek_v41)
  - invariant_veomni_fp8
                       Arm 2-FP8 (VeOmni): SM100 FP8 W8A8 batch-invariant VeOmni + vLLM (qwen35, qwen38, qwen4_35b, glm5, inkling2, deepseek_v41)
  - invariant_hf       Arm 2 (HF/FSDP2): Batch-invariant HF/FSDP2 + invariant vLLM (gemma4, qwen38)
  - native_veomni_tis  Arm 3: Native VeOmni + stock vLLM 0.35.0 + Token-TIS rollout correction
  - native_veomni_sc   Arm 4: Native VeOmni + stock vLLM 0.35.0 + Score Centering (Top-K=128)

Core options:
  --model <qwen35|gemma4|qwen38|qwen4_35b|glm5|inkling2|deepseek_v41>
                              Target model profile (default: qwen35).
  --dataset <geo3k|dapo17k|mmr1_rl>
                              Target RL dataset preset (default: geo3k; alias: mmr1 -> mmr1_rl).
  --step <env|assets|precompile|verify|all>
                              Stage to execute (default: all).
  --venv PATH                 Target Python 3.12 virtualenv on local NVMe
                              (default: .venv; alias: --env-dir).
  --cache-root PATH           Node-local NVMe cache root for CuTe AOT, Triton,
                              Inductor, QuACK, DeepGEMM, FA4, vLLM, W&B, Ray
                              (default: ${CACHE_ROOT:-~/.cache/invariant_kernel/rl_cache}).
  --kernels-only              Bootstrap standalone SM100 kernels only ([kernels] +
                              patched DeepGEMM + invariant-kernel wheel), skipping
                              vLLM, VeRL/VeOmni extras, model/dataset assets, and
                              RL verify.
  --dry-run                   Validate arguments and print the exact execution
                              plan on CPU without mutating anything (alias: --plan-only).
  --check                     Read-only status check of env, assets, and caches
                              without mutating anything (exits 0 if ready, 1 otherwise).

Additional options:
  --models-root PATH          Base directory for model checkpoints
                              (default: ./models).
  --datasets-root PATH        Base directory for VeRL parquet datasets
                              (default: ./data).
  --fla-source PATH           Local checkout path for pinned flash-linear-attention
                              (default: ${CACHE_ROOT:-~/.cache/invariant_kernel}/fla-source; alias: --qwen-fla-source).
  --model-local-source PATH   Stage model checkpoint from an existing local/NAS mirror.
  --model-symlink             Symlink checkpoint files from --model-local-source instead of
                              copying onto local NVMe (ideal for 1.5 TB GLM-5.3 on shared NAS).
  --dataset-local-source PATH Stage raw dataset source files from a local directory.
  --offline                   Avoid Hugging Face Hub network calls during asset verification.
  --gpus <auto|csv>           Comma-separated CUDA device indices for parallel Step 3
                              precompile (default: auto via nvidia-smi --list-gpus,
                              fallback 0).
  --gpu ID                    Single CUDA device index override for Step 3 precompile.
  --python PATH               Host Python 3.12 interpreter for Step 1 uv sync.
  --uv-cache-dir PATH         Explicit uv download/build cache directory (alias: --cache-dir).
  --artifact-dir PATH         Logs/wheels/provenance directory for Step 1 release build
                              (default: <cache-root>/node_init/<UTC timestamp>).
  --recreate                  Move an existing virtualenv aside before rebuilding Step 1.
  --vllm-base-wheel PATH      Reuse an existing verified official vLLM 0.35.0 wheel.
  --vllm-source-build         Compile patched vLLM from source (skip official wheel install;
                              auto-enabled on R580 / driver < 590 / CUDA < 13.2 hosts due to
                              PTX 9.2 kernels in PyPI vllm==0.35.0).
  --resume-vllm-wheel-sha256 HASH
                              Resume a completed vLLM source-build wheel stage.
  --skip-release-build        Skip tools/release/prepare_vllm_release.py if patched wheels are
                              already managed externally.
  -h, --help                  Show this help message.

Examples:
  # Full idempotent bootstrap on a brand-new B200 node (Qwen3.5 + Geo3K)
  bash tools/init_rl_node.sh --model qwen35 --dataset geo3k

  # Check node readiness (env, assets, precompile cache) without mutating
  bash tools/init_rl_node.sh --model qwen35 --dataset geo3k --check

  # Preview exact commands on CPU without touching disk or GPUs
  bash tools/init_rl_node.sh --model gemma4 --dataset dapo17k --dry-run

  # Run a single stage only
  bash tools/init_rl_node.sh --model qwen35 --step precompile --gpu 0
EOF
}

die() {
  printf '[init-rl-node] ERROR: %s\n' "$*" >&2
  exit 2
}

log() {
  printf '[init-rl-node] %s\n' "$*"
}

section() {
  printf '\n[init-rl-node] === %s ===\n' "$*"
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || die "required command is missing: $1"
}

sha256_file() {
  sha256sum "$1" | awk '{print $1}'
}

format_cmd() {
  local out="" arg
  for arg in "$@"; do
    out+="$(printf '%q ' "$arg")"
  done
  printf '%s' "${out% }"
}

run_cmd() {
  if ((dry_run)); then
    printf '  [dry-run] %s\n' "$(format_cmd "$@")"
    return 0
  fi
  log "run: $(format_cmd "$@")"
  "$@"
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

while (($#)); do
  case "$1" in
    --model)
      (($# >= 2)) || die "--model requires a value"
      model="$2"
      shift 2
      ;;
    --dataset)
      (($# >= 2)) || die "--dataset requires a value"
      dataset="$2"
      shift 2
      ;;
    --step)
      (($# >= 2)) || die "--step requires a value"
      step="$2"
      shift 2
      ;;
    --venv|--env-dir)
      (($# >= 2)) || die "$1 requires a value"
      venv_dir="$2"
      shift 2
      ;;
    --cache-root)
      (($# >= 2)) || die "--cache-root requires a value"
      cache_root="$2"
      shift 2
      ;;
    --models-root)
      (($# >= 2)) || die "--models-root requires a value"
      models_root="$2"
      shift 2
      ;;
    --datasets-root)
      (($# >= 2)) || die "--datasets-root requires a value"
      datasets_root="$2"
      shift 2
      ;;
    --fla-source|--qwen-fla-source)
      (($# >= 2)) || die "$1 requires a value"
      fla_source="$2"
      shift 2
      ;;
    --model-local-source)
      (($# >= 2)) || die "--model-local-source requires a value"
      model_local_source="$2"
      shift 2
      ;;
    --model-symlink)
      model_symlink=1
      shift
      ;;
    --dataset-local-source)
      (($# >= 2)) || die "--dataset-local-source requires a value"
      dataset_local_source="$2"
      shift 2
      ;;
    --offline)
      offline=1
      shift
      ;;
    --gpu)
      (($# >= 2)) || die "--gpu requires a value"
      [[ "$2" =~ ^[0-9]+$ ]] || die "--gpu requires a non-negative integer GPU index (got: '$2')"
      gpus_spec="$2"
      shift 2
      ;;
    --gpus)
      (($# >= 2)) || die "--gpus requires a value"
      [[ "$2" == "auto" || "$2" =~ ^[0-9]+(,[0-9]+)*$ ]] || \
        die "--gpus must be 'auto' or a comma-separated list of GPU indices (got: '$2')"
      gpus_spec="$2"
      shift 2
      ;;
    --python)
      (($# >= 2)) || die "--python requires a value"
      python_bin="$2"
      shift 2
      ;;
    --uv-cache-dir|--cache-dir)
      (($# >= 2)) || die "$1 requires a value"
      uv_cache_dir="$2"
      shift 2
      ;;
    --artifact-dir)
      (($# >= 2)) || die "--artifact-dir requires a value"
      artifact_dir="$2"
      shift 2
      ;;
    --recreate)
      recreate=1
      shift
      ;;
    --vllm-base-wheel)
      (($# >= 2)) || die "--vllm-base-wheel requires a value"
      vllm_base_wheel="$2"
      shift 2
      ;;
    --vllm-source-build)
      vllm_source_build=1
      vllm_source_build_explicit=1
      shift
      ;;
    --resume-vllm-wheel-sha256)
      (($# >= 2)) || die "--resume-vllm-wheel-sha256 requires a value"
      resume_vllm_wheel_sha256="$2"
      shift 2
      ;;
    --skip-release-build)
      skip_release_build=1
      shift
      ;;
    --kernels-only)
      kernels_only=1
      shift
      ;;
    --dry-run|--plan-only)
      dry_run=1
      shift
      ;;
    --check)
      check_only=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1 (run with --help for usage)"
      ;;
  esac
done

case "$model" in
  qwen35|gemma4|qwen38|qwen4_35b|glm5|inkling2|deepseek_v41) ;;
  *) die "unsupported --model '$model' (expected: qwen35, gemma4, qwen38, qwen4_35b, glm5, inkling2, deepseek_v41)" ;;
esac

case "$dataset" in
  geo3k|dapo17k|mmr1_rl) ;;
  mmr1) dataset="mmr1_rl" ;;
  *) die "unsupported --dataset '$dataset' (expected: geo3k, dapo17k, mmr1_rl)" ;;
esac

case "$step" in
  env|assets|precompile|verify|all) ;;
  *) die "unsupported --step '$step' (expected: env, assets, precompile, verify, all)" ;;
esac

((vllm_source_build == 0)) || [[ -z "$vllm_base_wheel" ]] || \
  die "--vllm-source-build and --vllm-base-wheel are mutually exclusive"
((dry_run == 0 || check_only == 0)) || \
  die "--dry-run and --check are mutually exclusive"
((model_symlink == 0)) || [[ -n "$model_local_source" ]] || \
  die "--model-symlink requires --model-local-source PATH"
if ((kernels_only)); then
  ((vllm_source_build == 0)) && [[ -z "$vllm_base_wheel" && -z "$resume_vllm_wheel_sha256" ]] || \
    die "--kernels-only cannot be combined with vLLM wheel/source-build flags"
  case "$step" in
    all|env|precompile) ;;
    *) die "--kernels-only skips assets and RL verify (unsupported --step '$step')" ;;
  esac
fi

# Normalize paths cleanly without creating anything on disk.
venv_dir="$(realpath -m "$venv_dir")"
cache_root="$(realpath -m "$cache_root")"
models_root="$(realpath -m "$models_root")"
datasets_root="$(realpath -m "$datasets_root")"
fla_source="$(realpath -m "$fla_source")"

[[ "$venv_dir" != "/" && "$venv_dir" != "$repo_root" ]] || die "unsafe --venv target: $venv_dir"
[[ "$cache_root" != "/" && "$cache_root" != "$repo_root" ]] || die "unsafe --cache-root target: $cache_root"

for required_path in \
  "$repo_root/pyproject.toml" \
  "$repo_root/uv.lock" \
  "$repo_root/provenance/sources.toml" \
  "$repo_root/tools/prepare_rl_assets.py" \
  "$repo_root/tools/precompile_kernels.py"; do
  [[ -f "$required_path" ]] || die "required repository file is missing: $required_path"
done

# Resolve provenance pins from provenance/sources.toml (falling back to recorded FLA SHA).
if [[ -z "$python_bin" ]] && command -v uv >/dev/null 2>&1; then
  python_bin="$(uv python find 3.12 2>/dev/null || true)"
fi
host_probe_python="${python_bin:-$(command -v python3 || true)}"
if [[ -z "$host_probe_python" && -x "$venv_dir/bin/python" ]]; then
  host_probe_python="$venv_dir/bin/python"
fi

readonly run_timestamp="$(date -u '+%Y%m%dT%H%M%SZ')"
effective_uv_cache="${uv_cache_dir:-$(dirname "$cache_root")/uv-cache}"
effective_artifact_dir="${artifact_dir:-$cache_root/node_init/$run_timestamp}"
log_dir="$effective_artifact_dir/logs"

recorded_fla_repo="$default_fla_repo"
recorded_fla_revision="$default_fla_revision"
pinned_torch="2.14.0"
pinned_transformers="5.27.1"
pinned_vllm="0.35.0"
pinned_verl="0.10.0"
pinned_veomni="0.1.15"
pinned_transfer_queue="0.1.12"
pinned_liger_kernel="0.8.5"
if [[ -n "$host_probe_python" && -x "$host_probe_python" ]]; then
  read -r recorded_fla_repo recorded_fla_revision pinned_torch pinned_transformers pinned_vllm pinned_verl pinned_veomni pinned_transfer_queue pinned_liger_kernel < <(
    "$host_probe_python" - "$repo_root/provenance/sources.toml" "$default_fla_repo" "$default_fla_revision" <<'PY'
import sys
import tomllib
from pathlib import Path

data = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
upstream = data.get("upstream", {})
env = data.get("environment", {})
fla_cfg = upstream.get("fla", {})
fla_repo = fla_cfg.get("repository") or sys.argv[2]
fla_rev = fla_cfg.get("revision") or env.get("fla_revision") or sys.argv[3]
print(
    fla_repo,
    fla_rev,
    env.get("torch", "2.14.0"),
    upstream.get("transformers", {}).get("version", "5.27.1"),
    upstream.get("vllm", {}).get("version", "0.35.0"),
    upstream.get("verl", {}).get("version", "0.10.0"),
    upstream.get("veomni", {}).get("version", "0.1.15"),
    env.get("transferqueue", "0.1.12"),
    env.get("liger_kernel", "0.8.5"),
)
PY
  )
fi

# Model / dataset / recipe resolution
case "$model" in
  qwen35)
    model_dir_name="Qwen3.5-35B-A3B"
    checkpoint_verifier="$repo_root/tools/checkpoints/qwen35_verify_checkpoint.py"
    ;;
  gemma4)
    model_dir_name="gemma-4-26B-A4B-it"
    checkpoint_verifier="module:invariant_kernel.models.gemma4_26b_a4b:verify_checkpoint"
    ;;
  qwen38)
    model_dir_name="Qwen3.8-Flash-Next"
    checkpoint_verifier="$repo_root/tools/checkpoints/qwen38_verify_checkpoint.py"
    ;;
  qwen4_35b)
    model_dir_name="Qwen4-35B-A3B"
    checkpoint_verifier=""
    ;;
  glm5)
    model_dir_name="GLM-5.3-BF16"
    checkpoint_verifier=""
    ;;
  inkling2)
    model_dir_name="Inkling-2-Small-MXFP8"
    checkpoint_verifier=""
    ;;
  deepseek_v41)
    model_dir_name="DeepSeek-V4.1-Flash-1214"
    checkpoint_verifier=""
    ;;
esac

model_dir="$models_root/$model_dir_name"
dataset_dir="$datasets_root/$dataset"
case "$dataset" in
  geo3k)
    dataset_required_files=("train.parquet" "test.parquet")
    ;;
  dapo17k|mmr1_rl)
    dataset_required_files=("train.parquet" "input-check.parquet")
    ;;
esac

recipe_rel=""
recipe_path=""
recipe_default_arm=""
diff_against_arm=""
recipe_dataset_override=0
if ((kernels_only)); then
  recipe_rel="(skipped: --kernels-only)"
else
  case "${model}:${dataset}" in
    qwen35:geo3k)   recipe_rel="configs/rl/recipes/qwen35_geo3k.yaml" ;;
    qwen35:dapo17k) recipe_rel="configs/rl/recipes/qwen35_dapo.yaml" ;;
    qwen35:mmr1_rl) recipe_rel="configs/rl/recipes/qwen35_mmr1_rl.yaml" ;;
    gemma4:geo3k)   recipe_rel="configs/rl/recipes/gemma4_geo3k.yaml" ;;
    gemma4:dapo17k) recipe_rel="configs/rl/recipes/gemma4_dapo.yaml" ;;
    gemma4:mmr1_rl)
      recipe_rel="configs/rl/recipes/gemma4_geo3k.yaml"
      recipe_dataset_override=1
      ;;
    qwen38:geo3k)   recipe_rel="configs/rl/recipes/qwen38_geo3k_8gpu.yaml" ;;
    qwen38:dapo17k)
      recipe_rel="configs/rl/recipes/qwen38_geo3k_8gpu.yaml"
      recipe_dataset_override=1
      ;;
    qwen38:mmr1_rl)
      recipe_rel="configs/rl/recipes/qwen38_geo3k_8gpu.yaml"
      recipe_dataset_override=1
      ;;
    qwen4_35b:geo3k)   recipe_rel="configs/rl/recipes/qwen4_35b_geo3k.yaml" ;;
    qwen4_35b:dapo17k) recipe_rel="configs/rl/recipes/qwen4_35b_dapo.yaml" ;;
    qwen4_35b:mmr1_rl)
      recipe_rel="configs/rl/recipes/qwen4_35b_geo3k.yaml"
      recipe_dataset_override=1
      ;;
    glm5:dapo17k)
      recipe_rel="configs/rl/recipes/glm5_dapo.yaml"
      ;;
    glm5:geo3k|glm5:mmr1_rl)
      die "unsupported model/dataset combination 'glm5:${dataset}' (GLM-5.3 is text-only; use --dataset dapo17k)"
      ;;
    inkling2:geo3k)
      recipe_rel="configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml"
      ;;
    inkling2:dapo17k)
      recipe_rel="configs/rl/recipes/inkling2_small_dapo_fp8_32gpu.yaml"
      ;;
    inkling2:mmr1_rl)
      recipe_rel="configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml"
      recipe_dataset_override=1
      ;;
    deepseek_v41:geo3k)
      recipe_rel="configs/rl/recipes/deepseek_v41_geo3k_fp8_32gpu.yaml"
      ;;
    deepseek_v41:dapo17k)
      recipe_rel="configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml"
      ;;
    deepseek_v41:mmr1_rl)
      recipe_rel="configs/rl/recipes/deepseek_v41_geo3k_fp8_32gpu.yaml"
      recipe_dataset_override=1
      ;;
  esac
  recipe_path="$repo_root/$recipe_rel"
  [[ -f "$recipe_path" ]] || die "recipe YAML is missing: $recipe_path"
  recipe_default_arm="$(sed -nE 's/^[[:space:]]*-[[:space:]]*arms\/([A-Za-z0-9_]+).*$/\1/p' "$recipe_path" | head -n 1)"
  : "${recipe_default_arm:=invariant_veomni}"
  if [[ "$recipe_default_arm" == "native_veomni" ]]; then
    diff_against_arm="invariant_veomni"
  else
    diff_against_arm="native_veomni"
  fi
fi

env_python="$venv_dir/bin/python"
env_pytest="$venv_dir/bin/pytest"

should_run_step() {
  [[ "$step" == "all" || "$step" == "$1" ]]
}

_active_bg_pids=()

cleanup_bg_pids() {
  local pid
  for pid in "${_active_bg_pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}

trap cleanup_bg_pids INT TERM

wait_parallel_group() {
  local phase_label="$1"
  shift
  local -a specs=("$@")
  local -a failed_msgs=()
  local spec pid label log_file rc
  for spec in "${specs[@]}"; do
    IFS='|' read -r pid label log_file <<<"$spec"
    set +e
    wait "$pid"
    rc=$?
    set -e
    if ((rc != 0)); then
      failed_msgs+=("${label}|${rc}|${log_file}")
    else
      log "[OK] ${phase_label}: '${label}' finished (log: ${log_file})"
    fi
  done
  _active_bg_pids=()
  if ((${#failed_msgs[@]} > 0)); then
    local item fail_label fail_rc fail_log
    for item in "${failed_msgs[@]}"; do
      IFS='|' read -r fail_label fail_rc fail_log <<<"$item"
      printf '[init-rl-node] ERROR: %s job \x27%s\x27 failed (exit=%s, log=%s)\n' \
        "$phase_label" "$fail_label" "$fail_rc" "$fail_log" >&2
      if [[ -f "$fail_log" ]]; then
        printf '[init-rl-node] --- tail -n 50 %s ---\n' "$fail_log" >&2
        tail -n 50 "$fail_log" >&2 || true
        printf '[init-rl-node] --- end tail ---\n' >&2
      fi
    done
    return 1
  fi
  return 0
}

_resolved_gpus=()
resolve_gpu_list() {
  _resolved_gpus=()
  if [[ "$gpus_spec" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      local line
      while IFS= read -r line; do
        [[ -n "$line" ]] && _resolved_gpus+=("$line")
      done < <(nvidia-smi --list-gpus 2>/dev/null | sed -nE 's/^GPU[[:space:]]+([0-9]+):.*/\1/p' || true)
    fi
    if ((${#_resolved_gpus[@]} == 0)); then
      _resolved_gpus=("0")
    fi
  else
    local -a raw_gpus=()
    local g seen_list=","
    IFS=',' read -r -a raw_gpus <<<"$gpus_spec"
    for g in "${raw_gpus[@]}"; do
      [[ -n "$g" ]] || continue
      if [[ "$seen_list" != *",$g,"* ]]; then
        _resolved_gpus+=("$g")
        seen_list+="$g,"
      fi
    done
    if ((${#_resolved_gpus[@]} == 0)); then
      _resolved_gpus=("0")
    fi
  fi
}

_resolved_suites=()
resolve_model_suites() {
  _resolved_suites=()
  local probe_py="$host_probe_python"
  if [[ -x "$env_python" ]]; then
    probe_py="$env_python"
  elif [[ -z "$probe_py" || ! -x "$probe_py" ]]; then
    probe_py="$(command -v python3 || true)"
  fi
  [[ -n "$probe_py" && -x "$probe_py" ]] || return 0
  local suite_line=""
  suite_line="$("$probe_py" - "$repo_root/tools/precompile_kernels.py" "$model" <<'PY' 2>/dev/null || true
import json
import subprocess
import sys

script_path, model_name = sys.argv[1], sys.argv[2]
res = subprocess.run(
    [sys.executable, script_path, "--model", model_name, "--dry-run", "--json"],
    text=True,
    capture_output=True,
    check=False,
)
if res.returncode != 0:
    raise SystemExit(0)
data = json.loads(res.stdout)
print(" ".join(s.split(".", 1)[-1] for s in data.get("suites", [])))
PY
  )"
  if [[ -n "$suite_line" ]]; then
    local -a raw_suites=()
    read -r -a raw_suites <<<"$suite_line"
    local s
    for s in "${raw_suites[@]}"; do
      if ((kernels_only)) && [[ "$s" == "veomni_native" ]]; then
        continue
      fi
      _resolved_suites+=("$s")
    done
  fi
}

precompile_supports_model() {
  # Check whether tools/precompile_kernels.py registers $model (via MODEL_SUITES or choices=...).
  grep -Eq "^[[:space:]]*\"$1\"[[:space:]]*:" "$repo_root/tools/precompile_kernels.py" || \
    grep -Eq "choices=\([^)]*\"$1\"" "$repo_root/tools/precompile_kernels.py"
}

prepare_assets_supports_model() {
  grep -Eq "^[[:space:]]*\"$1\"[[:space:]]*:[[:space:]]*ModelPreset\(" "$repo_root/tools/prepare_rl_assets.py"
}

export_cache_env() {
  export XDG_CACHE_HOME="$cache_root"
  export TRITON_CACHE_DIR="$cache_root/triton"
  export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor"
  export CUTE_DSL_CACHE_DIR="$cache_root/cute_dsl"
  export QUACK_CACHE_ENABLED="1"
  export QUACK_CACHE_DIR="$cache_root/quack"
  export DG_JIT_CACHE_DIR="$cache_root/deepgemm"
  export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED="1"
  export FLASH_ATTENTION_CUTE_DSL_CACHE_DIR="$cache_root/fa4_cute"
  export VLLM_CACHE_ROOT="$cache_root/vllm"
  export CUDA_CACHE_PATH="$cache_root/cuda"
  export WANDB_DIR="$cache_root/wandb"
  export RAY_TMPDIR="$cache_root/ray_tmp"
}

print_launch_commands() {
  local run_tag="${model}_${dataset}"
  local out_base="${OUTPUT_ROOT:-./outputs}"
  local arm2_label="Batch-Invariant VeOmni + SM100 invariant vLLM 0.35.0"
  if [[ "$recipe_default_arm" == "invariant_hf" ]]; then
    arm2_label="Batch-Invariant HF/FSDP2 + SM100 invariant vLLM 0.35.0"
  elif [[ "$recipe_default_arm" == "invariant_veomni_fp8" ]]; then
    arm2_label="SM100 FP8 W8A8 Batch-Invariant VeOmni + invariant vLLM 0.35.0"
  fi
  local nccl_prefix=""
  local topology_label="single-node 8xB200"
  if [[ "$model" != "qwen38" && "$model" != "glm5" && "$model" != "inkling2" && "$model" != "deepseek_v41" ]]; then
    nccl_prefix="env -u NCCL_TUNER_CONFIG_PATH -u NCCL_DEBUG_SUBSYS NCCL_NET=Socket NCCL_IB_DISABLE=1 "
  elif [[ "$model" == "qwen38" || "$model" == "inkling2" || "$model" == "deepseek_v41" ]]; then
    topology_label="4x8 B200 Ray cluster"
  elif [[ "$model" == "glm5" ]]; then
    topology_label="8x8 B200 Ray cluster"
  fi
  cat <<EOF

Ready-to-run ${topology_label} RL launch commands (${model} / ${dataset}):

  # Arm 1: Native VeOmni baseline (stock vLLM 0.35.0 + VeOmni native kernels)
  ${nccl_prefix}RAY_TMPDIR=$cache_root/ray_tmp \\
    $env_python -m entry.rl.main launch \\
      --recipe $recipe_rel \\
      --arm native_veomni \\
      --model-path $model_dir \\
      --data-dir $dataset_dir \\
      --output-dir $out_base/${run_tag}_native_veomni

  # Arm 2: ${arm2_label}
  ${nccl_prefix}RAY_TMPDIR=$cache_root/ray_tmp \\
    $env_python -m entry.rl.main launch \\
      --recipe $recipe_rel \\
      --arm $recipe_default_arm \\
      --model-path $model_dir \\
      --data-dir $dataset_dir \\
      --output-dir $out_base/${run_tag}_${recipe_default_arm}

  # Arm 3: Native VeOmni + stock vLLM 0.35.0 + Token-level Truncated IS (Token-TIS)
  ${nccl_prefix}RAY_TMPDIR=$cache_root/ray_tmp \\
    $env_python -m entry.rl.main launch \\
      --recipe $recipe_rel \\
      --arm native_veomni_tis \\
      --model-path $model_dir \\
      --data-dir $dataset_dir \\
      --output-dir $out_base/${run_tag}_native_veomni_tis
EOF
  if [[ "$model" == "glm5" ]]; then
    cat <<EOF

  # Arm 2-FP8 (GLM-5.3 primary; use configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml for 4x8 B200):
  # SM100 FP8 W8A8 batch-invariant VeOmni + vLLM 0.35.0
  RAY_TMPDIR=$cache_root/ray_tmp \\
    $env_python -m entry.rl.main launch \\
      --recipe configs/rl/recipes/glm5_dapo_fp8.yaml \\
      --arm invariant_veomni_fp8 \\
      --model-path $model_dir \\
      --data-dir $dataset_dir \\
      --output-dir $out_base/${run_tag}_invariant_veomni_fp8
EOF
  fi
}

verify_patched_vllm_and_packages() {
  local check_fla="${1:-1}"
  "$env_python" - "$pinned_torch" "$pinned_transformers" "$pinned_vllm" "$pinned_verl" "$pinned_veomni" "$pinned_transfer_queue" "$pinned_liger_kernel" "$check_fla" <<'PY'
import importlib.util
from importlib import metadata
from pathlib import Path
import sys

expected = {
    "torch": sys.argv[1],
    "transformers": sys.argv[2],
    "vllm": sys.argv[3],
    "verl": sys.argv[4],
    "veomni": sys.argv[5],
    "TransferQueue": sys.argv[6],
    "liger-kernel": sys.argv[7],
    "deep-gemm": None,
    "invariant-kernel": None,
}
check_fla = sys.argv[8] == "1"
bad = []
for pkg, prefix in expected.items():
    try:
        ver = metadata.version(pkg)
    except metadata.PackageNotFoundError:
        print(f"  [MISSING] package {pkg} not installed")
        bad.append(pkg)
        continue
    if prefix is not None and not ver.startswith(prefix):
        print(f"  [WARN]    package {pkg}=={ver} (expected {prefix}*)")
        bad.append(pkg)
    else:
        print(f"  [OK]      package {pkg}=={ver}")

# Verify patched vLLM compatibility seams from patches/vllm/0001-Add-Gemma4-plugin-compatibility-seams.patch
# rather than trusting version string prefixes alone (stock vllm==0.35.0 also starts with 0.35.0).
patch_markers = {
    "vllm/compilation/backends.py": "FXGraphCacheMiss",
    "vllm/compilation/compiler_interface.py": "standalone-cache-scope-v2",
    "vllm/model_executor/models/gemma4.py": '@PluggableLayer.register("gemma4_decoder_layer")',
    "vllm/model_executor/models/gemma4_mm.py": '@PluggableLayer.register("gemma4_conditional_generation")',
    "vllm/multimodal/processing/context.py": "preserve_float32_fields",
    "vllm/v1/worker/gpu/sample/logprob.py": "is_exact_gemma4_candidate_active",
}
try:
    vllm_dist = metadata.distribution("vllm")
    missing_seams = []
    for rel_path, marker in patch_markers.items():
        fpath = Path(vllm_dist.locate_file(rel_path))
        if not fpath.is_file() or marker not in fpath.read_text(encoding="utf-8", errors="ignore"):
            missing_seams.append(rel_path)
    if missing_seams:
        print(f"  [WARN]    vllm lacks patched compatibility seam(s): {', '.join(missing_seams)}")
        bad.append("vllm-patches")
    else:
        print("  [OK]      vllm patched compatibility seams verified (6/6)")
except metadata.PackageNotFoundError:
    pass

plugin_eps = {ep.name for ep in metadata.entry_points(group="vllm.general_plugins")}
if "invariant_kernel" in plugin_eps:
    print("  [OK]      vllm.general_plugins entry point 'invariant_kernel' registered")
else:
    print("  [MISSING] vllm.general_plugins entry point 'invariant_kernel' missing")
    bad.append("vllm-plugin-ep")

if check_fla:
    if importlib.util.find_spec("fla.modules") is not None:
        try:
            fla_ver = metadata.version("flash-linear-attention")
        except metadata.PackageNotFoundError:
            fla_ver = "source"
        print(f"  [OK]      fla.modules importable ({fla_ver})")
    else:
        print("  [MISSING] fla.modules not importable (install pinned flash-linear-attention)")
        bad.append("fla.modules")

raise SystemExit(1 if bad else 0)
PY
}

verify_kernels_only_packages() {
  local skip_shared="${1:-0}"
  "$env_python" - "$pinned_torch" "$skip_shared" <<'PY'
from importlib import metadata
from pathlib import Path
import sys

skip_shared = sys.argv[2] == "1"
expected = {
    "triton": None,
    "flash-attn-4": None,
    "nvidia-cutlass-dsl": None,
    "quack-kernels": None,
}
if not skip_shared:
    expected = {
        "torch": sys.argv[1],
        **expected,
        "deep-gemm": None,
        "invariant-kernel": None,
    }
bad = []
for pkg, prefix in expected.items():
    try:
        ver = metadata.version(pkg)
    except metadata.PackageNotFoundError:
        print(f"  [MISSING] package {pkg} not installed")
        bad.append(pkg)
        continue
    if prefix is not None and not ver.startswith(prefix):
        print(f"  [WARN]    package {pkg}=={ver} (expected {prefix}*)")
        bad.append(pkg)
    else:
        print(f"  [OK]      package {pkg}=={ver}")

try:
    import deep_gemm
    if hasattr(deep_gemm, "bf16_gemm_nt"):
        print("  [OK]      import deep_gemm (bf16_gemm_nt present)")
    else:
        print("  [MISSING] deep_gemm missing patched bf16_gemm_nt entrypoint")
        bad.append("deep_gemm.bf16_gemm_nt")
except (ImportError, OSError) as exc:
    # During GPU-less docker build, libcuda.so.1 is not mounted; fall back to static wheel inspection.
    if "libcuda.so" in str(exc):
        try:
            dg_dist = metadata.distribution("deep-gemm")
            dg_files = [str(f) for f in (dg_dist.files or ())]
            has_ext = any(f.endswith(".so") for f in dg_files)
            init_py = Path(dg_dist.locate_file("deep_gemm/__init__.py"))
            has_bf16 = init_py.is_file() and "bf16_gemm_nt" in init_py.read_text(encoding="utf-8", errors="ignore")
            if has_ext and has_bf16:
                print("  [OK]      deep_gemm installed with bf16_gemm_nt (no libcuda driver; static check)")
            else:
                print(f"  [MISSING] deep_gemm incomplete under static check (ext={has_ext}, bf16_gemm_nt={has_bf16})")
                bad.append("deep_gemm")
        except Exception as static_exc:
            print(f"  [MISSING] deep_gemm static check failed: {static_exc}")
            bad.append("deep_gemm")
    else:
        print(f"  [MISSING] import deep_gemm failed: {exc}")
        bad.append("deep_gemm")
except Exception as exc:
    print(f"  [MISSING] import deep_gemm failed: {exc}")
    bad.append("deep_gemm")

try:
    import invariant_kernel  # noqa: F401
    print("  [OK]      import invariant_kernel")
except Exception as exc:
    print(f"  [MISSING] import invariant_kernel failed: {exc}")
    bad.append("invariant_kernel")

raise SystemExit(1 if bad else 0)
PY
}

# ---------------------------------------------------------------------------
# Read-only status check (--check)
# ---------------------------------------------------------------------------

run_check() {
  if ((kernels_only)); then
    section "Standalone Kernels Readiness Check (--kernels-only, read-only)"
    log "repo=$repo_root"
    log "venv=$venv_dir"
    printf '\n[check] Step 1 (env --kernels-only): %s\n' "$venv_dir"
    local k_ok=1
    if [[ -x "$env_python" ]]; then
      local py_ver
      py_ver="$("$env_python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "unknown")"
      if [[ "$py_ver" == "3.12" ]]; then
        printf '  [OK]      python %s (%s)\n' "$py_ver" "$env_python"
      else
        printf '  [MISSING] expected Python 3.12, found %s\n' "$py_ver"
        k_ok=0
      fi
      if ! verify_kernels_only_packages; then
        k_ok=0
      fi
    else
      printf '  [MISSING] virtualenv interpreter not found: %s\n' "$env_python"
      k_ok=0
    fi
    printf '\n'
    if ((k_ok)); then
      log "CHECK PASSED: standalone [kernels], patched deep-gemm, and invariant-kernel are ready."
      return 0
    fi
    log "CHECK INCOMPLETE: run 'bash tools/init_rl_node.sh --kernels-only --venv $venv_dir'"
    return 1
  fi

  local missing=0
  local missing_steps=()

  section "Node Readiness Check (read-only, no mutations)"
  log "repo=$repo_root"
  log "model=$model ($model_dir)"
  log "dataset=$dataset ($dataset_dir)"
  log "recipe=$recipe_rel"
  log "venv=$venv_dir"
  log "cache_root=$cache_root"
  log "fla_pin=${recorded_fla_revision:0:12} ($fla_source)"

  # 1. Env check
  printf '\n[check] Step 1 (env): %s\n' "$venv_dir"
  local env_ok=1
  if [[ -x "$env_python" ]]; then
    local py_ver
    py_ver="$("$env_python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "unknown")"
    if [[ "$py_ver" == "3.12" ]]; then
      printf '  [OK]      python %s (%s)\n' "$py_ver" "$env_python"
    else
      printf '  [MISSING] expected Python 3.12, found %s\n' "$py_ver"
      env_ok=0
    fi
    if ! verify_patched_vllm_and_packages 1; then
      env_ok=0
    fi
    if ! verify_kernels_only_packages 1; then
      env_ok=0
    fi
  else
    printf '  [MISSING] virtualenv interpreter not found: %s\n' "$env_python"
    env_ok=0
  fi
  if ((env_ok == 0)); then
    missing=1
    missing_steps+=("env")
  fi
  if [[ "$step" == "env" ]]; then
    printf '\n'
    if ((env_ok)); then
      log "CHECK PASSED: environment (Python 3.12, patched vLLM, DeepGEMM, VeRL, VeOmni, FLA, invariant-kernel) is ready."
      return 0
    fi
    log "CHECK INCOMPLETE: missing step(s): env"
    return 1
  fi

  # 2. Assets check
  printf '\n[check] Step 2 (assets): model=%s dataset=%s\n' "$model_dir" "$dataset_dir"
  local assets_ok=1
  if [[ -d "$model_dir" && -f "$model_dir/config.json" ]]; then
    local shard_count
    shard_count="$(find "$model_dir/" -maxdepth 1 -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ')"
    if ((shard_count > 0)); then
      printf '  [OK]      model checkpoint %s (%s safetensors shard(s))\n' "$model_dir" "$shard_count"
    else
      printf '  [MISSING] model directory has no .safetensors shards: %s\n' "$model_dir"
      assets_ok=0
    fi
  else
    printf '  [MISSING] model checkpoint missing or incomplete: %s\n' "$model_dir"
    assets_ok=0
  fi

  local ds_ok=1
  local pq
  for pq in "${dataset_required_files[@]}"; do
    if [[ -f "$dataset_dir/$pq" ]]; then
      printf '  [OK]      dataset file %s/%s\n' "$dataset_dir" "$pq"
    else
      printf '  [MISSING] dataset file missing: %s/%s\n' "$dataset_dir" "$pq"
      ds_ok=0
    fi
  done
  if ((ds_ok == 0)); then
    assets_ok=0
  fi
  if ((assets_ok == 0)); then
    missing=1
    missing_steps+=("assets")
  fi

  # 3. Precompile cache check
  printf '\n[check] Step 3 (precompile cache): %s\n' "$cache_root"
  local cache_ok=1
  local missing_dirs=()
  local sub
  for sub in "${cache_subdirs[@]}"; do
    if [[ ! -d "$cache_root/$sub" ]]; then
      missing_dirs+=("$sub")
    fi
  done
  if ((${#missing_dirs[@]} == 0)); then
    printf '  [OK]      all %d cache subdirectories present under %s\n' "${#cache_subdirs[@]}" "$cache_root"
  else
    printf '  [MISSING] missing cache subdirectories under %s: %s\n' "$cache_root" "${missing_dirs[*]}"
    cache_ok=0
  fi
  local aot_count=0 triton_count=0 quack_count=0 dg_count=0
  if [[ -d "$cache_root/invariant_kernel/cute_aot" ]]; then
    aot_count="$(find "$cache_root/invariant_kernel/cute_aot" -maxdepth 1 \( -name '*.o' -o -name '*.so' \) 2>/dev/null | wc -l | tr -d ' ')"
  fi
  if [[ -d "$cache_root/triton" ]]; then
    triton_count="$(find "$cache_root/triton" -type f 2>/dev/null | wc -l | tr -d ' ')"
  fi
  if [[ -d "$cache_root/quack" ]]; then
    quack_count="$(find "$cache_root/quack" -type f 2>/dev/null | wc -l | tr -d ' ')"
  fi
  if [[ -d "$cache_root/deepgemm" ]]; then
    dg_count="$(find "$cache_root/deepgemm" -type f 2>/dev/null | wc -l | tr -d ' ')"
  fi
  if ((aot_count > 0)); then
    printf '  [OK]      warm caches: cute_aot=%d (.o/.so), triton=%d, quack=%d, deepgemm=%d\n' \
      "$aot_count" "$triton_count" "$quack_count" "$dg_count"
  else
    printf '  [MISSING] cute_aot cache is empty (0 compiled .o/.so files in %s/invariant_kernel/cute_aot)\n' "$cache_root"
    cache_ok=0
  fi
  if ((cache_ok == 0)); then
    missing=1
    missing_steps+=("precompile")
  fi

  # 4. Summary & remediation
  printf '\n'
  if ((missing == 0)); then
    log "CHECK PASSED: env, assets, and precompile cache are ready for $model / $dataset."
    print_launch_commands
    return 0
  else
    log "CHECK INCOMPLETE: missing step(s): ${missing_steps[*]}"
    log "Run full bootstrap or targeted stage(s):"
    log "  bash tools/init_rl_node.sh --model $model --dataset $dataset --venv $venv_dir --cache-root $cache_root"
    local ms
    for ms in "${missing_steps[@]}"; do
      log "  bash tools/init_rl_node.sh --model $model --dataset $dataset --step $ms --venv $venv_dir --cache-root $cache_root"
    done
    return 1
  fi
}

if ((check_only)); then
  run_check
  exit $?
fi

# ---------------------------------------------------------------------------
# Step 1: env
# ---------------------------------------------------------------------------

detect_host_driver_cuda_ptx_guard() {
  # Official PyPI vllm==0.35.0 cu132 wheels embed 2,537 PTX 9.2 kernels that fail
  # with cudaErrorUnsupportedPtxVersion on R580 drivers (< 590 / CUDA < 13.2, max PTX 9.1).
  # Auto-enable --vllm-source-build when neither --vllm-source-build nor --vllm-base-wheel
  # is explicitly provided.
  if ((vllm_source_build != 0 || skip_release_build != 0)) || [[ -n "$vllm_base_wheel" ]]; then
    return 0
  fi
  command -v nvidia-smi >/dev/null 2>&1 || return 0

  local driver_ver="" driver_major=0 cuda_ver="" cuda_major=0 cuda_minor=0
  driver_ver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  if [[ "$driver_ver" =~ ^([0-9]+)\. ]]; then
    driver_major="${BASH_REMATCH[1]}"
  fi

  local smi_header=""
  smi_header="$(nvidia-smi 2>/dev/null | head -n 6 || true)"
  if [[ "$smi_header" =~ CUDA[[:space:]]+Version:[[:space:]]*([0-9]+)\.([0-9]+) ]]; then
    cuda_major="${BASH_REMATCH[1]}"
    cuda_minor="${BASH_REMATCH[2]}"
    cuda_ver="${cuda_major}.${cuda_minor}"
  fi

  if ((driver_major > 0 && driver_major < 590)); then
    vllm_source_build=1
    vllm_source_build_auto_reason="host NVIDIA driver ${driver_ver} (< 590 / max PTX < 9.2)"
  elif ((cuda_major > 0 && (cuda_major < 13 || (cuda_major == 13 && cuda_minor < 2)))); then
    vllm_source_build=1
    vllm_source_build_auto_reason="host NVIDIA CUDA ${cuda_ver} (< 13.2 / max PTX < 9.2)"
  fi
}

step_env() {
  section "Step 1/4 (env): Frozen Python 3.12 virtualenv + patched DeepGEMM/vLLM + pinned FLA"

  detect_host_driver_cuda_ptx_guard
  if [[ -n "$vllm_source_build_auto_reason" ]]; then
    log "auto-enabling --vllm-source-build: ${vllm_source_build_auto_reason} (PyPI vllm==${pinned_vllm} embeds PTX 9.2 kernels incompatible with R580 max PTX 9.1)"
  fi

  if ((dry_run == 0)); then
    if [[ -n "$python_bin" ]]; then
      [[ -x "$python_bin" ]] || die "Python interpreter is not executable: $python_bin"
      local py_ver
      py_ver="$("$python_bin" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
      [[ "$py_ver" == "3.12" ]] || die "Step 1 requires Python 3.12, found $py_ver"
    fi
    require_command curl
    require_command git
    require_command sha256sum
    require_command uv
  fi

  local sync_py="${python_bin:-3.12}"

  local sync_extra=()
  local defer_verl=0
  if ((vllm_source_build)); then
    sync_extra+=(--no-install-package vllm)
    # Defer verl until after prepare_vllm_release.py: verl ships a top-level
    # regular `scripts/__init__.py` package that shadows vLLM's vendored
    # DeepGEMM `scripts/` namespace directory during --no-build-isolation builds.
    sync_extra+=(--no-install-package verl)
    defer_verl=1
  fi

  if ((recreate)) && [[ -e "$venv_dir" || -L "$venv_dir" ]]; then
    run_cmd mkdir -p "$effective_artifact_dir"
    run_cmd mv -- "$venv_dir" "$effective_artifact_dir/previous-environment"
  fi

  if ((dry_run == 0)); then
    mkdir -p "$effective_uv_cache" "$log_dir"
    export UV_CACHE_DIR="$effective_uv_cache"
    export UV_PROJECT_ENVIRONMENT="$venv_dir"
    export UV_NO_PROGRESS=1
    export UV_SYSTEM_CERTS=true
  else
    log "UV_PROJECT_ENVIRONMENT=$venv_dir"
    log "UV_CACHE_DIR=$effective_uv_cache"
  fi

  # Determine independent network fetches that can overlap uv sync:
  #   1) uv sync --frozen ...
  #   2) locked vLLM base wheel download (curl)
  #   3) pinned flash-linear-attention git clone/fetch
  local need_vllm_prefetch=0
  local vllm_lock_git_source=0
  local locked_vllm_url="" locked_vllm_sha="" locked_vllm_size="" locked_vllm_filename=""
  local downloaded_wheel=""
  if ((skip_release_build == 0 && vllm_source_build == 0)) && [[ -z "$vllm_base_wheel" ]]; then
    if ((dry_run == 1 || recreate == 1)) || [[ ! -x "$env_python" ]] || ! verify_patched_vllm_and_packages 0 >/dev/null 2>&1; then
      need_vllm_prefetch=1
    fi
  fi
  if ((need_vllm_prefetch)); then
    local lock_probe_py="${host_probe_python:-$python_bin}"
    if [[ -n "$lock_probe_py" && -x "$lock_probe_py" ]]; then
      read -r locked_vllm_url locked_vllm_sha locked_vllm_size locked_vllm_filename < <(
        "$lock_probe_py" - "$repo_root/uv.lock" "$pinned_vllm" <<'PY'
import platform
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

lock = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
wanted_ver = sys.argv[2]
packages = [p for p in lock["package"] if p["name"] == "vllm"]
if len(packages) != 1 or packages[0].get("version") != wanted_ver:
    raise SystemExit(f"uv.lock must contain exactly vllm {wanted_ver}")
machine = platform.machine().lower()
arch_tag = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}.get(machine)
if arch_tag is None:
    raise SystemExit(f"unsupported architecture: {platform.machine()}")
wheels = [
    w for w in packages[0].get("wheels", ())
    if f"manylinux_2_28_{arch_tag}" in w["url"] and "cp38-abi3" in w["url"]
]
if len(wheels) == 1:
    w = wheels[0]
    print(w["url"], w["hash"].removeprefix("sha256:"), w["size"], Path(urlsplit(w["url"]).path).name)
elif not wheels and "git" in packages[0].get("source", {}):
    print("__GIT_SOURCE__ - 0 -")
else:
    raise SystemExit(f"exact {arch_tag} vLLM base wheel absent from uv.lock")
PY
      )
      if [[ "$locked_vllm_url" == "__GIT_SOURCE__" ]]; then
        need_vllm_prefetch=0
        vllm_lock_git_source=1
        sync_extra+=(--no-install-package vllm --no-install-package verl)
        defer_verl=1
        locked_vllm_url=""
        locked_vllm_sha=""
        locked_vllm_size=""
        locked_vllm_filename=""
      fi
    else
      local _arch_tag
      case "$(uname -m)" in
        aarch64|arm64) _arch_tag="aarch64" ;;
        *) _arch_tag="x86_64" ;;
      esac
      locked_vllm_filename="vllm-${pinned_vllm}-cp38-abi3-manylinux_2_28_${_arch_tag}.whl"
    fi
    if ((need_vllm_prefetch)); then
      downloaded_wheel="$effective_artifact_dir/inputs/$locked_vllm_filename"
    fi
  fi

  local need_fla_action="none"
  if [[ ! -d "$fla_source/.git" ]]; then
    need_fla_action="clone"
  elif ((dry_run == 0)); then
    local cur_fla_rev
    cur_fla_rev="$(git -C "$fla_source" rev-parse HEAD 2>/dev/null || true)"
    if [[ "$cur_fla_rev" != "$recorded_fla_revision" ]]; then
      need_fla_action="fetch"
    fi
  fi

  # DeepGEMM is excluded here so it is built only after applying patches/deep_gemm/.
  local -a uv_sync_cmd=(
    uv sync
    --frozen
    --extra kernels
    --extra training
    --extra rollout
    --extra rl
    --extra veomni
    --extra test
    --extra qualification
    --no-install-package deep-gemm
    ${sync_extra[@]+"${sync_extra[@]}"}
    --link-mode copy
    --python "$sync_py"
  )

  if ((dry_run)); then
    log "Step 1 parallel fetches: uv sync || vllm wheel prefetch || fla git clone/fetch"
    run_cmd "${uv_sync_cmd[@]}"
    if ((need_vllm_prefetch)) && [[ -n "$locked_vllm_url" ]]; then
      run_cmd mkdir -p "$effective_artifact_dir/inputs"
      run_cmd curl --fail --location --retry 3 --output "$downloaded_wheel" "$locked_vllm_url"
    elif ((need_vllm_prefetch)); then
      log "[dry-run] prefetch locked vLLM base wheel -> $downloaded_wheel"
    elif ((vllm_lock_git_source)); then
      log "[dry-run] vLLM pinned to git source in uv.lock (no precompiled base wheel prefetch; source build)"
    elif ((vllm_source_build)); then
      log "[dry-run] vLLM source build enabled (skipping precompiled PyPI base wheel prefetch)"
    fi
    if [[ "$need_fla_action" == "clone" ]]; then
      run_cmd git clone --filter=blob:none "$recorded_fla_repo" "$fla_source"
      run_cmd git -C "$fla_source" checkout --detach "$recorded_fla_revision"
    elif [[ "$need_fla_action" == "fetch" ]]; then
      run_cmd git -C "$fla_source" fetch --depth 1 origin "$recorded_fla_revision"
      run_cmd git -C "$fla_source" checkout --detach "$recorded_fla_revision"
    fi
  else
    local -a fetch_specs=()
    local uv_sync_log="$log_dir/step1_uv_sync_${run_timestamp}.log"
    log "parallel fetch [step1]: launching uv sync (log: $uv_sync_log)"
    (
      "${uv_sync_cmd[@]}"
    ) >"$uv_sync_log" 2>&1 &
    local pid_uv=$!
    _active_bg_pids+=("$pid_uv")
    fetch_specs+=("${pid_uv}|uv_sync|${uv_sync_log}")

    if ((need_vllm_prefetch)); then
      mkdir -p "$effective_artifact_dir/inputs"
      local wheel_log="$log_dir/step1_vllm_wheel_${run_timestamp}.log"
      log "parallel fetch [step1]: prefetching $locked_vllm_filename (log: $wheel_log)"
      (
        set -euo pipefail
        curl --fail --location --retry 3 --output "$downloaded_wheel" "$locked_vllm_url"
        actual_sha="$(sha256_file "$downloaded_wheel")"
        [[ "$actual_sha" == "$locked_vllm_sha" ]] || {
          printf 'vLLM base wheel SHA-256 mismatch: actual=%s expected=%s\n' "$actual_sha" "$locked_vllm_sha" >&2
          exit 1
        }
        actual_size="$(stat -c '%s' "$downloaded_wheel")"
        [[ "$actual_size" == "$locked_vllm_size" ]] || {
          printf 'vLLM base wheel size mismatch: actual=%s expected=%s\n' "$actual_size" "$locked_vllm_size" >&2
          exit 1
        }
        printf 'Verified %s (sha256=%s, size=%s)\n' "$downloaded_wheel" "$actual_sha" "$actual_size"
      ) >"$wheel_log" 2>&1 &
      local pid_wheel=$!
      _active_bg_pids+=("$pid_wheel")
      fetch_specs+=("${pid_wheel}|vllm_wheel_prefetch|${wheel_log}")
    fi

    if [[ "$need_fla_action" != "none" ]]; then
      local fla_log="$log_dir/step1_fla_${run_timestamp}.log"
      log "parallel fetch [step1]: syncing flash-linear-attention ($need_fla_action, log: $fla_log)"
      (
        set -euo pipefail
        if [[ "$need_fla_action" == "clone" ]]; then
          git clone --filter=blob:none "$recorded_fla_repo" "$fla_source"
        else
          git -C "$fla_source" fetch --depth 1 origin "$recorded_fla_revision"
        fi
        git -C "$fla_source" checkout --detach "$recorded_fla_revision"
      ) >"$fla_log" 2>&1 &
      local pid_fla=$!
      _active_bg_pids+=("$pid_fla")
      fetch_specs+=("${pid_fla}|fla_git_${need_fla_action}|${fla_log}")
    fi

    wait_parallel_group "Step 1 (env) fetches" "${fetch_specs[@]}" || return 1
  fi

  # Build and install patched DeepGEMM, patched vLLM, and invariant-kernel wheels
  # when needed (skipped idempotently if already installed unless --recreate/--vllm-source-build).
  local need_release_build=1
  if ((skip_release_build)); then
    need_release_build=0
    log "skipping tools/release/prepare_vllm_release.py (--skip-release-build)"
  elif ((dry_run == 0 && recreate == 0 && vllm_source_build_explicit == 0)) && [[ -x "$env_python" ]]; then
    if verify_patched_vllm_and_packages 0 >/dev/null 2>&1; then
      need_release_build=0
      log "patched vLLM, deep-gemm, and invariant-kernel already installed in $venv_dir (skipping wheel rebuild)"
    fi
  fi

  if ((need_release_build)); then
    local release_build_args=()
    if [[ -n "$resume_vllm_wheel_sha256" ]]; then
      release_build_args+=(--resume-vllm-wheel-sha256 "$resume_vllm_wheel_sha256")
    fi
    if ((vllm_source_build || vllm_lock_git_source)); then
      log "vLLM source build mode enabled (no precompiled base wheel)"
    elif [[ -n "$vllm_base_wheel" ]]; then
      release_build_args+=(--vllm-base-wheel "$(realpath -m "$vllm_base_wheel")")
    elif ((dry_run)); then
      release_build_args+=(--vllm-base-wheel "$downloaded_wheel")
    else
      if [[ -z "$downloaded_wheel" || ! -f "$downloaded_wheel" ]]; then
        mkdir -p "$effective_artifact_dir/inputs"
        read -r locked_vllm_url locked_vllm_sha locked_vllm_size locked_vllm_filename < <(
          "$env_python" - "$repo_root/uv.lock" "$pinned_vllm" <<'PY'
import platform
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

lock = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
wanted_ver = sys.argv[2]
packages = [p for p in lock["package"] if p["name"] == "vllm"]
if len(packages) != 1 or packages[0].get("version") != wanted_ver:
    raise SystemExit(f"uv.lock must contain exactly vllm {wanted_ver}")
machine = platform.machine().lower()
arch_tag = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}.get(machine)
if arch_tag is None:
    raise SystemExit(f"unsupported architecture: {platform.machine()}")
wheels = [
    w for w in packages[0].get("wheels", ())
    if f"manylinux_2_28_{arch_tag}" in w["url"] and "cp38-abi3" in w["url"]
]
if len(wheels) == 1:
    w = wheels[0]
    print(w["url"], w["hash"].removeprefix("sha256:"), w["size"], Path(urlsplit(w["url"]).path).name)
elif not wheels and "git" in packages[0].get("source", {}):
    print("__GIT_SOURCE__ - 0 -")
else:
    raise SystemExit(f"exact {arch_tag} vLLM base wheel absent from uv.lock")
PY
        )
        if [[ "$locked_vllm_url" == "__GIT_SOURCE__" ]]; then
          vllm_lock_git_source=1
          log "vLLM pinned to git source in uv.lock (source build; no precompiled base wheel)"
        else
          downloaded_wheel="$effective_artifact_dir/inputs/$locked_vllm_filename"
          log "downloading locked official vLLM base wheel ($locked_vllm_filename)"
          curl --fail --location --retry 3 --output "$downloaded_wheel" "$locked_vllm_url"
          [[ "$(sha256_file "$downloaded_wheel")" == "$locked_vllm_sha" ]] || die "vLLM base wheel SHA-256 mismatch"
          [[ "$(stat -c '%s' "$downloaded_wheel")" == "$locked_vllm_size" ]] || die "vLLM base wheel size mismatch"
        fi
      fi
      if ((vllm_lock_git_source == 0)); then
        release_build_args+=(--vllm-base-wheel "$downloaded_wheel")
      fi
    fi

    local build_frontends=(
      cmake==4.4.3
      semantic-version==2.10.0
      setuptools-rust==1.13.0
      setuptools-scm==10.2.1
      vcs-versioning==2.3.1
      wheel==0.48.0
    )
    run_cmd uv pip install --python "$env_python" --no-deps --link-mode copy "${build_frontends[@]}"
    run_cmd "$env_python" "$repo_root/tools/release/prepare_vllm_release.py" \
      --python "$env_python" \
      ${release_build_args[@]+"${release_build_args[@]}"} \
      --work-root "$effective_artifact_dir/release-work" \
      --wheel-dir "$effective_artifact_dir/wheels" \
      --install-python "$env_python" \
      --output-manifest "$effective_artifact_dir/build-manifest.json"
    run_cmd uv pip uninstall --python "$env_python" \
      cmake semantic-version setuptools-rust setuptools-scm vcs-versioning wheel
  fi

  if ((defer_verl)); then
    if ((dry_run)); then
      log "[dry-run] install locked verl==${pinned_verl} wheel from uv.lock (--no-deps)"
    else
      mkdir -p "$effective_artifact_dir/inputs"
      read -r locked_verl_url locked_verl_sha locked_verl_size locked_verl_filename < <(
        "$env_python" - "$repo_root/uv.lock" "$pinned_verl" <<'PY'
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

lock = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
wanted_ver = sys.argv[2]
packages = [p for p in lock["package"] if p["name"] == "verl"]
if len(packages) != 1 or packages[0].get("version") != wanted_ver:
    raise SystemExit(f"uv.lock must contain exactly verl {wanted_ver}")
wheels = list(packages[0].get("wheels", ()))
if len(wheels) != 1:
    raise SystemExit(f"expected exactly one locked verl wheel in uv.lock, found {len(wheels)}")
w = wheels[0]
print(w["url"], w["hash"].removeprefix("sha256:"), w["size"], Path(urlsplit(w["url"]).path).name)
PY
      )
      local verl_wheel="$effective_artifact_dir/inputs/$locked_verl_filename"
      log "installing deferred locked verl wheel ($locked_verl_filename)"
      curl --fail --location --retry 3 --output "$verl_wheel" "$locked_verl_url"
      [[ "$(sha256_file "$verl_wheel")" == "$locked_verl_sha" ]] || die "verl wheel SHA-256 mismatch"
      [[ "$(stat -c '%s' "$verl_wheel")" == "$locked_verl_size" ]] || die "verl wheel size mismatch"
      run_cmd uv pip install --python "$env_python" --no-deps --link-mode copy "$verl_wheel"
    fi
  fi

  local need_fla_install=1
  if ((dry_run == 0 && recreate == 0)) && [[ -x "$env_python" ]]; then
    if "$env_python" -c 'import fla.modules' >/dev/null 2>&1; then
      need_fla_install=0
      log "fla.modules already importable in $venv_dir (pinned checkout: ${recorded_fla_revision:0:12})"
    fi
  fi
  if ((need_fla_install)); then
    run_cmd uv pip install \
      --python "$env_python" \
      --no-deps \
      --no-build-isolation \
      "$fla_source"
  fi

  # Ensure current checkout of invariant-kernel is installed without re-resolving deps.
  run_cmd uv pip install --python "$env_python" --no-deps --no-build-isolation -e "$repo_root"
}

step_env_kernels_only() {
  section "Step 1/1 (env --kernels-only): Frozen Python 3.12 [kernels] + patched DeepGEMM + invariant-kernel"

  if ((dry_run == 0)); then
    if [[ -n "$python_bin" ]]; then
      [[ -x "$python_bin" ]] || die "Python interpreter is not executable: $python_bin"
      local py_ver
      py_ver="$("$python_bin" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
      [[ "$py_ver" == "3.12" ]] || die "--kernels-only requires Python 3.12, found $py_ver"
    fi
    require_command git
    require_command sha256sum
    require_command uv
  fi

  local sync_py="${python_bin:-3.12}"

  if ((recreate)) && [[ -e "$venv_dir" || -L "$venv_dir" ]]; then
    run_cmd mkdir -p "$effective_artifact_dir"
    run_cmd mv -- "$venv_dir" "$effective_artifact_dir/previous-environment"
  fi

  if ((dry_run == 0)); then
    mkdir -p "$effective_uv_cache" "$log_dir"
    export UV_CACHE_DIR="$effective_uv_cache"
    export UV_PROJECT_ENVIRONMENT="$venv_dir"
    export UV_NO_PROGRESS=1
    export UV_SYSTEM_CERTS=true
  else
    log "UV_PROJECT_ENVIRONMENT=$venv_dir"
    log "UV_CACHE_DIR=$effective_uv_cache"
  fi

  local -a uv_sync_cmd=(
    uv sync
    --frozen
    --extra kernels
    --no-install-package deep-gemm
    --link-mode copy
    --python "$sync_py"
  )
  run_cmd "${uv_sync_cmd[@]}"

  local need_kernels_wheels=1
  if ((skip_release_build)); then
    need_kernels_wheels=0
    log "skipping patched DeepGEMM + invariant-kernel wheel build (--skip-release-build)"
  elif ((dry_run == 0 && recreate == 0)) && [[ -x "$env_python" ]]; then
    if verify_kernels_only_packages >/dev/null 2>&1; then
      need_kernels_wheels=0
      log "patched deep-gemm and invariant-kernel already installed in $venv_dir (skipping wheel rebuild)"
    fi
  fi

  if ((need_kernels_wheels)); then
    local -a build_frontends=(
      cmake==4.4.3
      wheel==0.48.0
    )
    run_cmd uv pip install --python "$env_python" --no-deps --link-mode copy "${build_frontends[@]}"
    if ((dry_run)); then
      log "[dry-run] build & install patched DeepGEMM + invariant-kernel wheels -> $effective_artifact_dir/wheels"
    else
      "$env_python" - "$repo_root/tools/release/prepare_vllm_release.py" \
        "$env_python" \
        "$effective_artifact_dir/kernels-work" \
        "$effective_artifact_dir/wheels" \
        "$effective_artifact_dir/kernels-build-manifest.json" <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import sys

rel_script, py_arg, work_arg, wheel_arg, manifest_arg = sys.argv[1:]
spec = importlib.util.spec_from_file_location("prepare_vllm_release", rel_script)
assert spec is not None and spec.loader is not None
rel = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rel
spec.loader.exec_module(rel)

python = Path(os.path.abspath(py_arg))
work_root = rel._new_directory(Path(work_arg), label="--work-root")
rel._COMMAND_LOG_DIR = work_root / "command-logs"
rel._COMMAND_LOG_DIR.mkdir(exist_ok=True)
wheel_dir = rel._new_directory(Path(wheel_arg), label="--wheel-dir")

dg_source = rel._prepare_deep_gemm(work_root, python, wheel_dir)
rel._build_project(python, wheel_dir)
wheels = sorted(wheel_dir.glob("*.whl"))
if len(wheels) != 2:
    raise rel.ReleaseBuildError(f"expected two wheels (deep-gemm + invariant-kernel), found {len(wheels)}")

rel._run(
    [
        "uv",
        "pip",
        "install",
        "--python",
        str(python),
        "--reinstall",
        "--no-deps",
        *(str(path) for path in wheels),
    ]
)

manifest = {
    "schema_version": 1,
    "mode": "kernels_only",
    "sources": {
        "deep_gemm": rel._run(["git", "rev-parse", "HEAD"], cwd=dg_source),
    },
    "artifacts": [
        {
            "filename": path.name,
            "sha256": rel._sha256(path),
            "size": path.stat().st_size,
        }
        for path in wheels
    ],
}
Path(manifest_arg).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
    fi
    run_cmd uv pip uninstall --python "$env_python" cmake wheel
  fi

  run_cmd uv pip install --python "$env_python" --no-deps --no-build-isolation -e "$repo_root"
}

# ---------------------------------------------------------------------------
# Step 2: assets
# ---------------------------------------------------------------------------

_assets_py_cmd=()
resolve_assets_runner() {
  _assets_py_cmd=()
  if ((recreate == 0)) && [[ -x "$env_python" ]]; then
    _assets_py_cmd=("$env_python")
    return 0
  fi
  if [[ -n "$host_probe_python" && -x "$host_probe_python" ]] && \
     "$host_probe_python" -c 'import huggingface_hub, datasets, pyarrow, pandas, PIL' >/dev/null 2>&1; then
    _assets_py_cmd=("$host_probe_python")
    return 0
  fi
  if command -v uv >/dev/null 2>&1; then
    _assets_py_cmd=(
      uv run --no-project --no-progress
      --python "${python_bin:-3.12}"
      --with huggingface-hub
      --with datasets
      --with pyarrow
      --with pandas
      --with pillow
    )
    if ((offline)); then
      _assets_py_cmd+=(--offline)
    fi
    _assets_py_cmd+=(python)
    return 0
  fi
  if ((dry_run)); then
    _assets_py_cmd=("$env_python")
    return 0
  fi
  die "no Python interpreter with huggingface_hub/datasets/pyarrow/pandas/PIL found and uv is unavailable"
}

step_assets() {
  section "Step 2/4 (assets): Model ($model) + Dataset ($dataset) onto local NVMe"

  resolve_assets_runner
  if ((dry_run == 0)); then
    mkdir -p "$effective_uv_cache"
    export UV_CACHE_DIR="$effective_uv_cache"
    export UV_NO_PROGRESS=1
    export UV_SYSTEM_CERTS=true
  fi
  local assets_pythonpath="$repo_root/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"

  # 2a. Model checkpoint download/staging + SHA verification
  if prepare_assets_supports_model "$model"; then
    local model_args=(
      env "PYTHONPATH=$assets_pythonpath"
      "${_assets_py_cmd[@]}" "$repo_root/tools/prepare_rl_assets.py"
      model "$model"
      --root-dir "$models_root"
    )
    if [[ -n "$model_local_source" ]]; then
      model_args+=(--local-source "$model_local_source")
    fi
    if ((model_symlink)); then
      model_args+=(--symlink)
    fi
    if ((offline || model_symlink)); then
      model_args+=(--offline)
    fi
    run_cmd "${model_args[@]}"
  elif [[ -n "$model_local_source" ]]; then
    run_cmd mkdir -p "$models_root"
    if ((model_symlink)); then
      run_cmd ln -sfn "$(realpath -m "$model_local_source")" "$model_dir"
    else
      log "note: tools/prepare_rl_assets.py has no Hub preset for '$model'; copy or pass --model-symlink to stage $model_local_source -> $model_dir"
    fi
  else
    log "note: tools/prepare_rl_assets.py has no Hub preset for '$model'; stage or symlink checkpoint manually into $model_dir"
  fi

  # 2b. Exact repository checkpoint verifier
  local receipt_dir="$cache_root/provenance"
  if [[ "$checkpoint_verifier" == module:* ]]; then
    local mod_spec="${checkpoint_verifier#module:}"
    local mod_name="${mod_spec%%:*}"
    local fn_name="${mod_spec##*:}"
    run_cmd env "PYTHONPATH=$assets_pythonpath" "${_assets_py_cmd[@]}" -c \
      "import json, sys; from ${mod_name} import ${fn_name}; print(json.dumps({'ok': True, 'verified_files': ${fn_name}(sys.argv[1])}, sort_keys=True))" \
      "$model_dir"
  elif [[ -f "$checkpoint_verifier" ]]; then
    local receipt_out="$receipt_dir/${model}_checkpoint_receipt.json"
    if ((offline)); then
      log "offline mode: skipping Hub-backed verifier $checkpoint_verifier (local SHA verification completed by prepare_rl_assets.py)"
    else
      run_cmd mkdir -p "$receipt_dir"
      run_cmd env "PYTHONPATH=$assets_pythonpath" "${_assets_py_cmd[@]}" "$checkpoint_verifier" \
        --checkpoint "$model_dir" \
        --output "$receipt_out"
    fi
  fi

  # 2c. Dataset download/conversion/validation
  local dataset_args=(
    env "PYTHONPATH=$assets_pythonpath"
    "${_assets_py_cmd[@]}" "$repo_root/tools/prepare_rl_assets.py"
    dataset "$dataset"
    --root-dir "$datasets_root"
  )
  if [[ -n "$dataset_local_source" ]]; then
    dataset_args+=(--local-source "$dataset_local_source")
  fi
  run_cmd "${dataset_args[@]}"
}

# ---------------------------------------------------------------------------
# Step 3: precompile
# ---------------------------------------------------------------------------

step_precompile() {
  section "Step 3/4 (precompile): NVMe cache layout + dual-arm kernel precompilation ($model)"

  local py_exec="$env_python"
  if ((dry_run == 0)) && [[ ! -x "$py_exec" ]]; then
    die "virtualenv interpreter not found: $py_exec (run --step env first)"
  fi

  local dirs_to_create=()
  local sub
  for sub in "${cache_subdirs[@]}"; do
    dirs_to_create+=("$cache_root/$sub")
  done
  run_cmd mkdir -p "${dirs_to_create[@]}"

  if ((dry_run == 0)); then
    export_cache_env
  fi

  local -a precompile_env=(
    "XDG_CACHE_HOME=$cache_root"
    "TRITON_CACHE_DIR=$cache_root/triton"
    "TORCHINDUCTOR_CACHE_DIR=$cache_root/inductor"
    "CUTE_DSL_CACHE_DIR=$cache_root/cute_dsl"
    "QUACK_CACHE_ENABLED=1"
    "QUACK_CACHE_DIR=$cache_root/quack"
    "DG_JIT_CACHE_DIR=$cache_root/deepgemm"
    "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1"
    "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=$cache_root/fa4_cute"
    "VLLM_CACHE_ROOT=$cache_root/vllm"
    "CUDA_CACHE_PATH=$cache_root/cuda"
    "WANDB_DIR=$cache_root/wandb"
    "RAY_TMPDIR=$cache_root/ray_tmp"
  )

  if precompile_supports_model "$model"; then
    resolve_gpu_list
    resolve_model_suites
    local num_gpus="${#_resolved_gpus[@]}"
    local num_suites="${#_resolved_suites[@]}"

    if ((num_suites == 0)); then
      local single_gpu="${_resolved_gpus[0]}"
      local summary_out="$cache_root/provenance/precompile_${model}_summary.json"
      local -a single_cmd=(
        env
        "CUDA_VISIBLE_DEVICES=$single_gpu"
        "${precompile_env[@]}"
        "$py_exec" "$repo_root/tools/precompile_kernels.py"
        --model "$model"
        --cache-root "$cache_root"
      )
      if ((dry_run == 0)); then
        mkdir -p "$cache_root/provenance"
        single_cmd+=(--summary-json "$summary_out")
      fi
      run_cmd "${single_cmd[@]}"
    else
      local worker_count=$num_gpus
      if ((num_suites < worker_count)); then
        worker_count=$num_suites
      fi
      local -a shard_suites=()
      local w idx
      for ((w = 0; w < worker_count; w++)); do
        shard_suites+=("")
      done
      for ((idx = 0; idx < num_suites; idx++)); do
        w=$((idx % worker_count))
        if [[ -n "${shard_suites[$w]}" ]]; then
          shard_suites[$w]+=","
        fi
        shard_suites[$w]+="${_resolved_suites[$idx]}"
      done

      log "precompile parallel sharding: model=$model suites=$num_suites gpus=$(IFS=,; echo "${_resolved_gpus[*]:0:worker_count}") workers=$worker_count"

      if ((dry_run)); then
        for ((w = 0; w < worker_count; w++)); do
          local gpu_id="${_resolved_gpus[$w]}"
          local suite_csv="${shard_suites[$w]}"
          run_cmd env \
            "CUDA_VISIBLE_DEVICES=$gpu_id" \
            "${precompile_env[@]}" \
            "$py_exec" "$repo_root/tools/precompile_kernels.py" \
            --model "$model" \
            --cache-root "$cache_root" \
            --suites "$suite_csv"
        done
      elif ((worker_count == 1)); then
        local gpu_id="${_resolved_gpus[0]}"
        local suite_csv="${shard_suites[0]}"
        local summary_out="$cache_root/provenance/precompile_${model}_summary.json"
        mkdir -p "$cache_root/provenance"
        run_cmd env \
          "CUDA_VISIBLE_DEVICES=$gpu_id" \
          "${precompile_env[@]}" \
          "$py_exec" "$repo_root/tools/precompile_kernels.py" \
          --model "$model" \
          --cache-root "$cache_root" \
          --suites "$suite_csv" \
          --summary-json "$summary_out"
      else
        mkdir -p "$log_dir" "$cache_root/provenance"
        local -a worker_specs=()
        local -a worker_summaries=()
        for ((w = 0; w < worker_count; w++)); do
          local gpu_id="${_resolved_gpus[$w]}"
          local suite_csv="${shard_suites[$w]}"
          local worker_log="$log_dir/step3_precompile_gpu${gpu_id}_${run_timestamp}.log"
          local worker_summary="$log_dir/step3_precompile_gpu${gpu_id}_${run_timestamp}.json"
          worker_summaries+=("$worker_summary")
          log "launching precompile worker $((w + 1))/$worker_count on GPU $gpu_id (suites=$suite_csv, log=$worker_log)"
          (
            env \
              "CUDA_VISIBLE_DEVICES=$gpu_id" \
              "${precompile_env[@]}" \
              "$py_exec" "$repo_root/tools/precompile_kernels.py" \
              --model "$model" \
              --cache-root "$cache_root" \
              --suites "$suite_csv" \
              --summary-json "$worker_summary"
          ) >"$worker_log" 2>&1 &
          local pid_w=$!
          _active_bg_pids+=("$pid_w")
          worker_specs+=("${pid_w}|precompile_gpu${gpu_id}(${suite_csv})|${worker_log}")
        done
        wait_parallel_group "Step 3 (precompile)" "${worker_specs[@]}" || return 1

        local merged_summary="$cache_root/provenance/precompile_${model}_summary.json"
        "$py_exec" - "$repo_root/tools/precompile_kernels.py" "$merged_summary" "$model" "${worker_summaries[@]}" <<'PY'
import importlib.util
import json
from pathlib import Path
import sys

pk_path, out_path, model_name, *worker_paths = sys.argv[1:]
spec = importlib.util.spec_from_file_location("precompile_kernels", pk_path)
assert spec is not None and spec.loader is not None
pk = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pk
spec.loader.exec_module(pk)

workers = [json.loads(Path(p).read_text(encoding="utf-8")) for p in worker_paths]
merged_suites = {}
for w in workers:
    merged_suites.update(w.get("suites", {}))
paths = pk.resolve_cache_paths(cache_root=workers[0]["cache_root"] if workers else None)
merged = {
    "dry_run": False,
    "model": model_name,
    "aot_dir": str(paths.aot_dir),
    "cache_root": str(paths.cache_root),
    "worker_count": len(workers),
    "devices": [w.get("device") for w in workers],
    "total_elapsed_s": round(max((w.get("total_elapsed_s", 0.0) for w in workers), default=0.0), 4),
    "aot_after": pk._count_aot_artifacts(paths.aot_dir),
    "cache_file_counts": {
        k: pk._count_files(v)
        for k, v in paths.env_vars.items()
        if k.endswith(("_DIR", "_PATH", "_ROOT"))
    },
    "suites": merged_suites,
}
pk.write_json_atomic(out_path, merged)
print(f"[init-rl-node] wrote merged precompile summary: {out_path}")
PY
      fi
    fi
  else
    log "note: tools/precompile_kernels.py does not yet register a '$model' suite; NVMe cache directories created under $cache_root"
  fi
}

# ---------------------------------------------------------------------------
# Step 4: verify
# ---------------------------------------------------------------------------

step_verify() {
  local emit_launch_cmds="${1:-1}"
  section "Step 4/4 (verify): CPU VeRL config/schema validation + ABI contract smoke"

  local py_exec="$env_python"
  if ((dry_run == 0)) && [[ ! -x "$py_exec" ]]; then
    die "virtualenv interpreter not found: $py_exec (run --step env first)"
  fi

  local validate_cmd=(
    env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
    "$py_exec" -m entry.rl.main validate
    --recipe "$recipe_rel"
    --arm "$recipe_default_arm"
    --diff-against "$diff_against_arm"
    --check-verl-schema
  )
  local -a dataset_override_args=()
  if ((recipe_dataset_override)); then
    log "note: using $recipe_rel with --data-dir $dataset_dir (no dedicated ${model}_${dataset}.yaml recipe)"
    dataset_override_args=(--data-dir "$dataset_dir")
    if [[ "$dataset" == "mmr1_rl" || "$dataset" == "dapo17k" ]]; then
      dataset_override_args+=(--set "data.val_files=$dataset_dir/input-check.parquet")
    fi
    validate_cmd+=("${dataset_override_args[@]}")
  fi
  if ((dry_run == 0)) && [[ -d "$model_dir" && -d "$dataset_dir" ]]; then
    validate_cmd+=(--check-paths --model-path "$model_dir")
    if ((recipe_dataset_override == 0)); then
      validate_cmd+=(--data-dir "$dataset_dir")
    fi
  fi
  run_cmd "${validate_cmd[@]}"

  # Also validate Arm 3 (native_veomni_tis) single-variable Token-TIS isolation.
  local tis_validate_cmd=(
    env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
    "$py_exec" -m entry.rl.main validate
    --recipe "$recipe_rel"
    --arm native_veomni_tis
    --diff-against native_veomni
  )
  if ((recipe_dataset_override)); then
    tis_validate_cmd+=("${dataset_override_args[@]}")
  fi
  run_cmd "${tis_validate_cmd[@]}"

  local smoke_tests=()
  local candidate_test
  for candidate_test in \
    "tests/verl/test_rl_entry_and_configs.py" \
    "tests/contracts/test_upstream_abi_contracts.py" \
    "tests/verl/test_init_rl_node_cli.py"; do
    if [[ -f "$repo_root/$candidate_test" ]]; then
      smoke_tests+=("$candidate_test")
    fi
  done
  if ((${#smoke_tests[@]} > 0)); then
    run_cmd env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
      "$env_pytest" -p no:cacheprovider --contract -q "${smoke_tests[@]}"
  fi

  if ((emit_launch_cmds)); then
    print_launch_commands
  fi
}

# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

log "repo=$repo_root"
log "model=$model ($model_dir) dataset=$dataset ($dataset_dir)"
log "recipe=$recipe_rel step=$step gpus=$gpus_spec"
log "venv=$venv_dir cache_root=$cache_root"
log "fla=${recorded_fla_repo}@${recorded_fla_revision:0:12} -> $fla_source"
if ((dry_run)); then
  log "mode=dry-run (CPU-only preview; no files, environments, or GPUs will be modified)"
fi

if ((kernels_only)); then
  if [[ "$step" == "all" || "$step" == "env" ]]; then
    step_env_kernels_only
  fi
  if [[ "$step" == "all" || "$step" == "precompile" ]]; then
    if [[ "$step" == "all" ]] && ((dry_run == 0)) && ! (command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1); then
      log "no NVIDIA GPUs detected on host; skipping Step 3 (precompile) for --kernels-only --step all"
    else
      step_precompile
    fi
  fi
elif [[ "$step" == "all" ]]; then
  if ((dry_run)); then
    section "Parallel Phase A: Step 1 (env) || Step 2 (assets)"
    step_env
    step_assets
    section "Parallel Phase B (after Phase A barrier): Step 3 (precompile) || Step 4 (verify)"
    step_precompile
    step_verify 1
  else
    mkdir -p "$log_dir"
    section "Parallel Phase A: Step 1 (env) || Step 2 (assets) (logs: $log_dir)"
    step1_log="$log_dir/step1_env_${run_timestamp}.log"
    step2_log="$log_dir/step2_assets_${run_timestamp}.log"
    ( step_env ) >"$step1_log" 2>&1 &
    pid_step1=$!
    _active_bg_pids+=("$pid_step1")
    ( step_assets ) >"$step2_log" 2>&1 &
    pid_step2=$!
    _active_bg_pids+=("$pid_step2")
    wait_parallel_group "Phase A (env || assets)" \
      "${pid_step1}|step1_env|${step1_log}" \
      "${pid_step2}|step2_assets|${step2_log}" || exit 1

    section "Parallel Phase B: Step 3 (precompile) || Step 4 (verify) (logs: $log_dir)"
    step3_log="$log_dir/step3_precompile_${run_timestamp}.log"
    step4_log="$log_dir/step4_verify_${run_timestamp}.log"
    ( step_precompile ) >"$step3_log" 2>&1 &
    pid_step3=$!
    _active_bg_pids+=("$pid_step3")
    ( step_verify 0 ) >"$step4_log" 2>&1 &
    pid_step4=$!
    _active_bg_pids+=("$pid_step4")
    wait_parallel_group "Phase B (precompile || verify)" \
      "${pid_step3}|step3_precompile|${step3_log}" \
      "${pid_step4}|step4_verify|${step4_log}" || exit 1

    print_launch_commands
  fi
else
  if should_run_step env; then
    step_env
  fi
  if should_run_step assets; then
    step_assets
  fi
  if should_run_step precompile; then
    step_precompile
  fi
  if should_run_step verify; then
    step_verify 1
  fi
fi

if ((dry_run)); then
  log "dry-run complete: no files or environments were modified"
else
  log "bootstrap complete (step=$step, model=$model, dataset=$dataset)"
fi
