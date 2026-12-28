#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

# Turnkey 1-command pure-VeOmni RL experiment suite runner (default 4 active arms:
# native_veomni, invariant_veomni, native_veomni_tis, native_veomni_sc; plus opt-in
# FP8 W8A8 arm via --arms):
#   Arm 1:     native_veomni        (stock vLLM 0.35.0 + VeOmni 0.1.15 native kernels)
#   Arm 2:     invariant_veomni     (batch-invariant SM100 vLLM + VeOmni)
#   Arm 2-FP8: invariant_veomni_fp8 (SM100 FP8 W8A8 batch-invariant VeOmni + vLLM)
#   Arm 3:     native_veomni_tis    (native VeOmni + Token-TIS rollout correction)
#   Arm 4:     native_veomni_sc     (native VeOmni + Score Centering, Top-K=128)
#
# Supported models: qwen35 (1x8 B200), qwen4_35b (1x8 B200), qwen38 (4x8 B200 Ray cluster),
# glm5 (8x8 B200 Ray cluster), inkling2 (4x8 B200 Ray cluster), deepseek_v41 (4x8 B200 Ray cluster).
# Gemma 4 is intentionally excluded (VeOmni 0.1.15 does not support gemma4),
# and no HF-backend baseline arm is included.

set -euo pipefail

readonly script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly repo_root="$(cd -- "$script_dir/.." && pwd -P)"

# Defaults
model="qwen35"
dataset="geo3k"
steps="100"
arms_csv="native_veomni,invariant_veomni,native_veomni_tis,native_veomni_sc"
skip_init=0
dry_run=0
venv_dir="${VENV_DIR:-.venv}"
cache_root="${CACHE_ROOT:-$HOME/.cache/invariant_kernel/rl_cache}"
models_root="${MODELS_ROOT:-./models}"
datasets_root="${DATA_ROOT:-./data}"
output_root="${OUTPUT_ROOT:-./outputs}"
suite_dir=""
project_name=""
enable_wandb=0
gpu_mem_threshold_mib=1024
declare -a extra_overrides=()

usage() {
  cat <<'EOF'
Usage: bash tools/run_3arm_rl_suite.sh [options]

Turnkey pure-VeOmni RL experiment runner (default 4 active arms: native_veomni,
invariant_veomni, native_veomni_tis, native_veomni_sc; opt-in: invariant_veomni_fp8).

Required / core options:
  --model <qwen35|qwen38|qwen4_35b|glm5|inkling2|deepseek_v41>
                              Target model (default: qwen35; gemma4 unsupported by VeOmni)
  --dataset <geo3k|dapo|dapo17k|mmr1|mmr1_rl>
                              Target RL dataset (default: geo3k)
  --steps N                   Training steps per arm (default: 100)
  --arms CSV                  Comma-separated pure-VeOmni arms
                              (default: native_veomni,invariant_veomni,native_veomni_tis,native_veomni_sc;
                              also accepts invariant_veomni_fp8)
  --skip-init                 Skip tools/init_rl_node.sh --step all bootstrap
  --dry-run                   Validate arguments and print the execution plan without
                              mutating disk or touching GPUs (alias: --plan-only)
  --extra-override KEY=VAL    Extra VeRL config override passed via --set (repeatable)

Environment & path options:
  --venv PATH                 Python 3.12 virtualenv (default: .venv)
  --cache-root PATH           Node-local NVMe cache root (default: ${CACHE_ROOT:-~/.cache/invariant_kernel/rl_cache})
  --models-root PATH          Model checkpoints root (default: ./models)
  --datasets-root PATH        Dataset parquets root (default: ./data)
  --output-root PATH          Run output/checkpoint root (default: ./outputs)
  --suite-dir PATH            Directory under experiments/ for logs & summary table
  --project-name NAME         Override trainer.project_name
  --wandb                     Enable online Weights & Biases logging
                              (sets trainer.logger to ["console","file","wandb"];
                              default: ["console","file"])
  --gpu-mem-threshold-mib N   Max MiB per GPU considered idle (default: 1024)
  -h, --help                  Show this help message

Examples:
  # Qwen3.5-35B-A3B on Geo3K (1x8 B200, 100 steps, all 4 default VeOmni arms)
  bash tools/run_3arm_rl_suite.sh --model qwen35 --dataset geo3k --steps 100

  # Qwen3.8-Flash-Next on DAPO-17k (4x8 B200 Ray cluster, skip bootstrap)
  bash tools/run_3arm_rl_suite.sh --model qwen38 --dataset dapo --steps 100 --skip-init

  # CPU-only dry-run preview with custom override
  bash tools/run_3arm_rl_suite.sh --model qwen35 --dataset dapo --steps 50 --dry-run \
    --extra-override trainer.project_name=my_3arm_proj
EOF
}

die() {
  printf '[run-3arm-rl] ERROR: %s\n' "$*" >&2
  exit 2
}

log() {
  printf '[run-3arm-rl] %s\n' "$*"
}

section() {
  printf '\n[run-3arm-rl] === %s ===\n' "$*"
}

format_cmd() {
  local out="" arg
  for arg in "$@"; do
    out+="$(printf '%q ' "$arg")"
  done
  printf '%s' "${out% }"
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
    --steps)
      (($# >= 2)) || die "--steps requires a value"
      steps="$2"
      shift 2
      ;;
    --arms)
      (($# >= 2)) || die "--arms requires a value"
      arms_csv="$2"
      shift 2
      ;;
    --skip-init)
      skip_init=1
      shift
      ;;
    --dry-run|--plan-only)
      dry_run=1
      shift
      ;;
    --extra-override)
      (($# >= 2)) || die "--extra-override requires KEY=VAL"
      [[ "$2" == *=* ]] || die "--extra-override expects KEY=VAL, got: $2"
      extra_overrides+=("$2")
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
    --output-root)
      (($# >= 2)) || die "--output-root requires a value"
      output_root="$2"
      shift 2
      ;;
    --suite-dir)
      (($# >= 2)) || die "--suite-dir requires a value"
      suite_dir="$2"
      shift 2
      ;;
    --project-name)
      (($# >= 2)) || die "--project-name requires a value"
      project_name="$2"
      shift 2
      ;;
    --wandb)
      enable_wandb=1
      shift
      ;;
    --gpu-mem-threshold-mib)
      (($# >= 2)) || die "--gpu-mem-threshold-mib requires a value"
      gpu_mem_threshold_mib="$2"
      shift 2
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

# Validate model (pure-VeOmni suite supports qwen35, qwen38, qwen4_35b, glm5, inkling2, and deepseek_v41).
case "$model" in
  qwen35|qwen38|qwen4_35b|glm5|inkling2|deepseek_v41) ;;
  gemma4)
    die "unsupported --model 'gemma4': VeOmni does not support gemma4; pure-VeOmni suite supports only qwen35, qwen38, qwen4_35b, glm5, inkling2, and deepseek_v41"
    ;;
  *)
    die "unsupported --model '$model' (expected: qwen35, qwen38, qwen4_35b, glm5, inkling2, deepseek_v41)"
    ;;
esac

# Validate & normalize dataset.
case "$dataset" in
  geo3k)
    init_dataset="geo3k"
    dataset_tag="geo3k"
    ;;
  dapo|dapo17k)
    init_dataset="dapo17k"
    dataset_tag="dapo"
    ;;
  mmr1|mmr1_rl)
    init_dataset="mmr1_rl"
    dataset_tag="mmr1_rl"
    ;;
  *)
    die "unsupported --dataset '$dataset' (expected: geo3k, dapo, dapo17k, mmr1, mmr1_rl)"
    ;;
esac

# Validate steps & threshold.
[[ "$steps" =~ ^[1-9][0-9]*$ ]] || die "--steps must be a positive integer, got: $steps"
[[ "$gpu_mem_threshold_mib" =~ ^[0-9]+$ ]] || die "--gpu-mem-threshold-mib must be a non-negative integer, got: $gpu_mem_threshold_mib"

# Validate arms (strictly pure-VeOmni active arms; default 4-arm plus opt-in invariant_veomni_fp8).
IFS=',' read -r -a raw_arms <<< "$arms_csv"
declare -a arms=()
for a in "${raw_arms[@]}"; do
  a="${a//[[:space:]]/}"
  [[ -n "$a" ]] || continue
  case "$a" in
    native_veomni|invariant_veomni|invariant_veomni_fp8|native_veomni_tis|native_veomni_sc)
      arms+=("$a")
      ;;
    invariant_hf|native_hf|native_hf_tis)
      die "unsupported non-VeOmni arm '$a': pure-VeOmni suite allows only native_veomni, invariant_veomni, invariant_veomni_fp8, native_veomni_tis, native_veomni_sc"
      ;;
    *)
      die "unsupported arm '$a' (expected subset of: native_veomni,invariant_veomni,invariant_veomni_fp8,native_veomni_tis,native_veomni_sc)"
      ;;
  esac
done
((${#arms[@]} > 0)) || die "--arms must select at least one pure-VeOmni arm"

# Normalize paths cleanly without creating directories.
venv_dir="$(realpath -m "$venv_dir")"
cache_root="$(realpath -m "$cache_root")"
models_root="$(realpath -m "$models_root")"
datasets_root="$(realpath -m "$datasets_root")"
output_root="$(realpath -m "$output_root")"

case "$model" in
  qwen35)       model_dir_name="Qwen3.5-35B-A3B" ;;
  qwen38)       model_dir_name="Qwen3.8-Flash-Next" ;;
  qwen4_35b)    model_dir_name="Qwen4-35B-A3B" ;;
  glm5)         model_dir_name="GLM-5.3-BF16" ;;
  inkling2)     model_dir_name="Inkling-2-Small-MXFP8" ;;
  deepseek_v41) model_dir_name="DeepSeek-V4.1-Flash-1214" ;;
esac
model_dir="$models_root/$model_dir_name"
dataset_dir="$datasets_root/$init_dataset"

# Resolve recipe YAML.
recipe_rel=""
case "${model}:${dataset_tag}" in
  qwen35:geo3k)   recipe_rel="configs/rl/recipes/qwen35_geo3k.yaml" ;;
  qwen35:dapo)    recipe_rel="configs/rl/recipes/qwen35_dapo.yaml" ;;
  qwen35:mmr1_rl) recipe_rel="configs/rl/recipes/qwen35_mmr1_rl.yaml" ;;
  qwen38:geo3k)   recipe_rel="configs/rl/recipes/qwen38_geo3k_8gpu.yaml" ;;
  qwen38:dapo)    recipe_rel="configs/rl/recipes/qwen38_dapo.yaml" ;;
  qwen38:mmr1_rl)
    die "unsupported model/dataset combination 'qwen38:mmr1_rl' (no qwen38_mmr1_rl recipe)"
    ;;
  qwen4_35b:geo3k)   recipe_rel="configs/rl/recipes/qwen4_35b_geo3k.yaml" ;;
  qwen4_35b:dapo)    recipe_rel="configs/rl/recipes/qwen4_35b_dapo.yaml" ;;
  qwen4_35b:mmr1_rl)
    die "unsupported model/dataset combination 'qwen4_35b:mmr1_rl' (no qwen4_35b_mmr1_rl recipe)"
    ;;
  glm5:dapo)
    recipe_rel="configs/rl/recipes/glm5_dapo.yaml"
    ;;
  glm5:geo3k|glm5:mmr1_rl)
    die "unsupported model/dataset combination 'glm5:${dataset_tag}' (GLM-5.3 is text-only; use --dataset dapo or dapo17k)"
    ;;
  inkling2:geo3k)
    recipe_rel="configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml"
    ;;
  inkling2:dapo)
    recipe_rel="configs/rl/recipes/inkling2_small_dapo_fp8_32gpu.yaml"
    ;;
  inkling2:mmr1_rl)
    die "unsupported model/dataset combination 'inkling2:mmr1_rl' (no inkling2_mmr1_rl recipe)"
    ;;
  deepseek_v41:geo3k)
    recipe_rel="configs/rl/recipes/deepseek_v41_geo3k_fp8_32gpu.yaml"
    ;;
  deepseek_v41:dapo)
    recipe_rel="configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml"
    ;;
  deepseek_v41:mmr1_rl)
    die "unsupported model/dataset combination 'deepseek_v41:mmr1_rl' (no deepseek_v41_mmr1_rl recipe)"
    ;;
esac
recipe_path="$repo_root/$recipe_rel"
[[ -f "$recipe_path" ]] || die "recipe YAML not found: $recipe_path"

utc_stamp="$(date -u '+%Y-%m-%dT%H%M%SZ')"
suite_tag="${utc_stamp}_${model}_${dataset_tag}_${steps}step"
if [[ -z "$suite_dir" ]]; then
  suite_dir="$repo_root/experiments/$suite_tag"
else
  suite_dir="$(realpath -m "$suite_dir")"
fi

env_python="$venv_dir/bin/python"

# ---------------------------------------------------------------------------
# Helpers: cache env, GPU idleness check, summary table writer
# ---------------------------------------------------------------------------

export_runtime_env() {
  export PYTHONPATH="$repo_root/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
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
  export VERL_FILE_LOGGER_ROOT="$cache_root/file_logger"
  export RAY_TMPDIR="$cache_root/ray_tmp"
  if [[ "$model" == "qwen35" || "$model" == "qwen4_35b" ]]; then
    if [[ -n "${NCCL_TUNER_CONFIG_PATH+x}" ]]; then
      if [[ ! -f "$NCCL_TUNER_CONFIG_PATH" || "$NCCL_TUNER_CONFIG_PATH" == /usr/local/gib/* ]]; then
        unset NCCL_TUNER_CONFIG_PATH
      fi
    fi
    unset NCCL_DEBUG_SUBSYS
    export NCCL_NET="Socket"
    export NCCL_IB_DISABLE="1"
  fi
}

check_gpus_idle() {
  local phase="$1"
  local wait_secs="${2:-0}"
  if ((dry_run)); then
    printf '  [dry-run] nvidia-smi GPU idleness check (%s, max_mem<=%d MiB)\n' "$phase" "$gpu_mem_threshold_mib"
    return 0
  fi

  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found (cannot verify GPU idleness during $phase)"

  local deadline=$((SECONDS + wait_secs))
  while true; do
    local busy=0
    local procs mem_lines

    procs="$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
    if [[ -n "$procs" ]]; then
      busy=1
    fi

    mem_lines="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null || true)"
    if [[ -z "$mem_lines" ]]; then
      die "nvidia-smi returned no GPUs during $phase"
    fi
    while IFS=',' read -r gpu_idx mem_used; do
      gpu_idx="${gpu_idx//[[:space:]]/}"
      mem_used="${mem_used//[[:space:]]/}"
      [[ -n "$mem_used" ]] || continue
      if ((mem_used > gpu_mem_threshold_mib)); then
        busy=1
      fi
    done <<< "$mem_lines"

    if ((busy == 0)); then
      log "GPU idleness verified ($phase): all GPUs idle (<= ${gpu_mem_threshold_mib} MiB, 0 compute PIDs)"
      return 0
    fi

    if ((SECONDS >= deadline)); then
      printf '[run-3arm-rl] ERROR: GPUs are NOT idle (%s).\n' "$phase" >&2
      if [[ -n "$procs" ]]; then
        printf '[run-3arm-rl] Active GPU compute processes:\n%s\n' "$procs" >&2
      fi
      printf '[run-3arm-rl] Per-GPU memory.used (MiB):\n%s\n' "$mem_lines" >&2
      printf '[run-3arm-rl] Clean up stale Ray/vLLM processes (e.g. `ray stop --force`) and retry.\n' >&2
      return 1
    fi
    sleep 3
  done
}

build_arm_launch_cmd() {
  local arm="$1"
  local arm_out_dir="$output_root/${suite_tag}/${arm}"
  local exp_name="${model}_${dataset_tag}_${arm}_${steps}step"
  local logger_json='["console","file"]'
  if ((enable_wandb)); then
    logger_json='["console","file","wandb"]'
  fi

  arm_cmd=(
    "$env_python" -m entry.rl.main launch
    --recipe "$recipe_rel"
    --arm "$arm"
    --model-path "$model_dir"
    --data-dir "$dataset_dir"
    --cache-root "$cache_root"
    --output-dir "$arm_out_dir"
    --experiment-name "$exp_name"
    --set "trainer.total_training_steps=$steps"
    --set "trainer.logger=json:${logger_json}"
  )
  if [[ -n "$project_name" ]]; then
    arm_cmd+=(--set "trainer.project_name=$project_name")
  fi
  local ov
  for ov in "${extra_overrides[@]}"; do
    arm_cmd+=(--set "$ov")
  done
}

write_summary() {
  local summary_md="$suite_dir/summary.md"
  local summary_tsv="$suite_dir/summary.tsv"
  "$env_python" - "$suite_dir" "$summary_md" "$summary_tsv" "$model" "$dataset_tag" "$recipe_rel" "$steps" "${arms[@]}" <<'PY'
import json
import re
import sys
from pathlib import Path

suite_dir = Path(sys.argv[1])
summary_md = Path(sys.argv[2])
summary_tsv = Path(sys.argv[3])
model, dataset_tag, recipe_rel, steps = sys.argv[4:8]
arms = sys.argv[8:]

metric_keys = (
    "critic/score/mean",
    "rollout_corr/kl",
    "rollout_corr/ppl_ratio",
    "training/rollout_probs_diff_max",
    "timing_s/step",
)

def parse_log(log_path: Path) -> dict[str, str]:
    out = {k: "-" for k in metric_keys}
    out["last_step"] = "-"
    if not log_path.is_file():
        return out
    text = log_path.read_text(encoding="utf-8", errors="replace")
    step_matches = re.findall(r"(?<![/\w])step:(\d+)\b", text)
    if step_matches:
        out["last_step"] = step_matches[-1]
    for key in metric_keys:
        matches = re.findall(
            rf"(?:^|[\s|,])['\"]?{re.escape(key)}['\"]?\s*[:=]\s*([-+0-9.eE]+|nan|inf|-inf)",
            text,
            flags=re.MULTILINE,
        )
        if matches:
            out[key] = matches[-1]
    return out

rows = []
for arm in arms:
    meta_path = suite_dir / f"{arm}.status.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    parsed = parse_log(suite_dir / f"{arm}.log")
    rows.append({
        "arm": arm,
        "status": meta.get("status", "not_run"),
        "exit_code": str(meta.get("exit_code", "-")),
        "duration_s": str(meta.get("duration_s", "-")),
        **parsed,
    })

tsv_cols = ["arm", "status", "exit_code", "duration_s", "last_step", *metric_keys]
tsv_lines = ["\t".join(tsv_cols)]
for r in rows:
    tsv_lines.append("\t".join(r[c] for c in tsv_cols))
summary_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

md_lines = [
    f"# Pure-VeOmni RL Suite Summary ({model} / {dataset_tag})",
    "",
    f"- **Recipe:** `{recipe_rel}`",
    f"- **Target steps/arm:** `{steps}`",
    f"- **Suite directory:** `{suite_dir}`",
    "",
    "| Arm | Status | Exit | Duration (s) | Last Step | `critic/score/mean` | `rollout_corr/kl` | `rollout_corr/ppl_ratio` | `training/rollout_probs_diff_max` | `timing_s/step` |",
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for r in rows:
    md_lines.append(
        f"| `{r['arm']}` | {r['status']} | {r['exit_code']} | {r['duration_s']} | {r['last_step']} | "
        f"`{r['critic/score/mean']}` | `{r['rollout_corr/kl']}` | `{r['rollout_corr/ppl_ratio']}` | "
        f"`{r['training/rollout_probs_diff_max']}` | `{r['timing_s/step']}` |"
    )
summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
print("\n".join(md_lines))
PY
}

# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

log "repo=$repo_root"
log "model=$model ($model_dir) dataset=$dataset_tag ($dataset_dir)"
log "recipe=$recipe_rel steps=$steps arms=${arms[*]}"
log "suite_dir=$suite_dir output_root=$output_root"
if ((dry_run)); then
  log "mode=dry-run (CPU-only preview; no files, caches, or GPUs will be modified)"
fi

if ((skip_init == 0)); then
  section "Step 1: Node Bootstrap (tools/init_rl_node.sh)"
  init_cmd=(
    bash "$repo_root/tools/init_rl_node.sh"
    --model "$model"
    --dataset "$init_dataset"
    --step all
    --venv "$venv_dir"
    --cache-root "$cache_root"
    --models-root "$models_root"
    --datasets-root "$datasets_root"
  )
  if ((dry_run)); then
    printf '  [dry-run] %s\n' "$(format_cmd "${init_cmd[@]}")"
  else
    log "run: $(format_cmd "${init_cmd[@]}")"
    "${init_cmd[@]}"
  fi
else
  log "skipping tools/init_rl_node.sh (--skip-init)"
fi

if ((dry_run == 0)); then
  [[ -x "$env_python" ]] || die "virtualenv python not found: $env_python (run without --skip-init or pass --venv)"
  export_runtime_env
  mkdir -p "$suite_dir"
fi

section "Step 2: Pre-Suite GPU Idleness Check"
check_gpus_idle "pre-suite" 0

section "Step 3: Sequential Pure-VeOmni Arms (${arms[*]})"
overall_rc=0
for idx in "${!arms[@]}"; do
  arm="${arms[$idx]}"
  build_arm_launch_cmd "$arm"
  arm_log="$suite_dir/${arm}.log"
  arm_status_json="$suite_dir/${arm}.status.json"

  if ((dry_run)); then
    printf '  [dry-run] [arm %d/%d: %s] %s\n' "$((idx + 1))" "${#arms[@]}" "$arm" "$(format_cmd "${arm_cmd[@]}")"
    printf '  [dry-run]   log -> %s\n' "$arm_log"
    if ((idx + 1 < ${#arms[@]})); then
      check_gpus_idle "post-${arm}" 30
    fi
    continue
  fi

  log "starting arm $((idx + 1))/${#arms[@]}: $arm (log: $arm_log)"
  t0="$(date +%s)"
  set +e
  "${arm_cmd[@]}" 2>&1 | tee "$arm_log"
  rc=${PIPESTATUS[0]}
  set -e
  t1="$(date +%s)"
  dur=$((t1 - t0))

  status_label="ok"
  if ((rc != 0)); then
    status_label="failed"
    overall_rc="$rc"
  fi
  "$env_python" - "$arm_status_json" "$arm" "$status_label" "$rc" "$dur" <<'PY'
import json
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(
    json.dumps(
        {
            "arm": sys.argv[2],
            "status": sys.argv[3],
            "exit_code": int(sys.argv[4]),
            "duration_s": int(sys.argv[5]),
        },
        indent=2,
        sort_keys=True,
    ) + "\n",
    encoding="utf-8",
)
PY

  if ((rc != 0)); then
    log "arm $arm exited with status $rc after ${dur}s; writing partial summary before aborting"
    write_summary
    exit "$rc"
  fi
  log "completed arm $arm in ${dur}s"

  if ((idx + 1 < ${#arms[@]})); then
    check_gpus_idle "between-arms (after $arm)" 30
  fi
done

if ((dry_run)); then
  section "Step 4: Summary Table"
  printf '  [dry-run] summary -> %s/summary.md and %s/summary.tsv\n' "$suite_dir" "$suite_dir"
  log "dry-run complete: no files or GPUs were touched"
  exit 0
fi

section "Step 4: Suite Summary"
write_summary
log "suite complete (suite_dir=$suite_dir)"
exit "$overall_rc"
