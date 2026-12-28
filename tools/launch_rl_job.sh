#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

# Thin, flexible single-job RL launcher wrapping `python -m entry.rl.main launch`.
#
# Use this script to launch ONE recipe/arm cleanly (e.g. a 5-step GLM-5.3 DAPO
# speed & 0-ULP verification run on 4x8 or 8x8 B200, or a full 100-step run)
# without the multi-arm 3-arm suite scaffolding in tools/run_3arm_rl_suite.sh.
#
# All compiler/JIT cache variables live in configs/rl/base.yaml and are applied
# automatically by entry/rl/main.py. This script handles only:
#   1. Host-level process env (PYTHONPATH, RAY_TMPDIR, single-node Socket vs
#      multi-node IB NCCL/GLOO env passthrough),
#   2. Optional topology scaling (--nnodes auto-scales FSDP size),
#   3. Fast preflight checks (local GPU idleness or Ray cluster GPU count),
#   4. Logging tee + provenance output directory wiring.

set -euo pipefail

readonly script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly repo_root="$(cd -- "$script_dir/.." && pwd -P)"

# Defaults
recipe=""
arm=""
steps=""
nnodes=""
n_gpus_per_node="8"
model_path=""
data_dir=""
output_dir=""
experiment_name=""
venv_dir="${VENV_DIR:-.venv}"
cache_root="${CACHE_ROOT:-$HOME/.cache/invariant_kernel/rl_cache}"
ray_address=""
console_only=0
gate1_artifact=""
gate1_auto=0
skip_gpu_check=0
dry_run=0
gpu_mem_threshold_mib=1024
declare -a extra_sets=()

usage() {
  cat <<'EOF'
Usage: bash tools/launch_rl_job.sh --recipe <PATH> [options]

Thin single-job launcher around `python -m entry.rl.main launch`.

Required:
  --recipe PATH               Recipe YAML (e.g. configs/rl/recipes/glm5_dapo_fp8.yaml
                              or shorthand glm5_dapo_fp8).

Core options:
  --arm NAME                  Optional arm override (defaults to the recipe's own arm,
                              e.g. invariant_veomni_fp8 for glm5_dapo_fp8.yaml).
  --steps N                   Override trainer.total_training_steps=N (e.g. 5 for speed check).
  --nnodes N                  Override trainer.nnodes=N and auto-scale FSDP size to
                              N * --n-gpus-per-node (e.g. --nnodes 4 for 32 GPUs,
                              --nnodes 8 for 64 GPUs).
  --n-gpus-per-node N         GPUs per node (default: 8).
  --console-only              Quick verification preset: console+file logger (no W&B),
                              save_freq=-1, test_freq=-1, val_before_train=false.
  --gate1-artifact [PATH]     Record Step-0 rollout-vs-FSDP 0-ULP Gate 1 artifact
                              (defaults to <output_dir>/gate1_step0.json when PATH omitted).
  --ray-address ADDR          Ray cluster address (e.g. auto, local, or <HEAD_IP>:26379).
                              For multi-node runs, verifies Ray exposes >= nnodes * gpus_per_node
                              GPUs before launch.
  --set KEY=VAL               Repeatable VeRL config override passed to entry.rl.main launch.

Paths & runtime:
  --model-path PATH           Override actor_rollout_ref.model.path (supports NAS symlinks).
  --data-dir PATH             Override train/val dataset directory.
  --output-dir PATH           Run output directory (default: ./outputs/<exp_name>).
  --experiment-name NAME      Override trainer.experiment_name.
  --venv PATH                 Python 3.12 virtualenv (default: .venv).
  --cache-root PATH           Node-local NVMe cache root (default: ${CACHE_ROOT:-~/.cache/invariant_kernel/rl_cache}).
  --skip-gpu-check            Skip pre-launch GPU idleness / Ray GPU count preflight.
  --gpu-mem-threshold-mib N   Max MiB per GPU considered idle on single-node (default: 1024).
  --dry-run                   Print exact command & validate config on CPU without touching
                              files or GPUs (alias: --plan-only).
  -h, --help                  Show this help message.

Examples:
  # 5-step GLM-5.3 FP8 DAPO speed & 0-ULP check on 8x8 B200 (64 GPUs)
  bash tools/launch_rl_job.sh \
    --recipe configs/rl/recipes/glm5_dapo_fp8.yaml \
    --steps 5 --console-only --gate1-artifact \
    --ray-address 10.0.0.1:26379

  # Preview dedicated 4x8 B200 (32-GPU, K=2 / 69632-tok cap) recipe with dry-run (CPU-only)
  bash tools/launch_rl_job.sh \
    --recipe configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml \
    --steps 5 --console-only --dry-run
EOF
}

die() {
  printf '[launch-rl-job] ERROR: %s\n' "$*" >&2
  exit 2
}

log() {
  printf '[launch-rl-job] %s\n' "$*"
}

format_cmd() {
  local out="" arg
  for arg in "$@"; do
    out+="$(printf '%q ' "$arg")"
  done
  printf '%s' "${out% }"
}

while (($#)); do
  case "$1" in
    --recipe)
      (($# >= 2)) || die "--recipe requires a value"
      recipe="$2"
      shift 2
      ;;
    --arm)
      (($# >= 2)) || die "--arm requires a value"
      arm="$2"
      shift 2
      ;;
    --steps)
      (($# >= 2)) || die "--steps requires a value"
      steps="$2"
      shift 2
      ;;
    --nnodes)
      (($# >= 2)) || die "--nnodes requires a value"
      nnodes="$2"
      shift 2
      ;;
    --n-gpus-per-node)
      (($# >= 2)) || die "--n-gpus-per-node requires a value"
      n_gpus_per_node="$2"
      shift 2
      ;;
    --model-path)
      (($# >= 2)) || die "--model-path requires a value"
      model_path="$2"
      shift 2
      ;;
    --data-dir)
      (($# >= 2)) || die "--data-dir requires a value"
      data_dir="$2"
      shift 2
      ;;
    --output-dir)
      (($# >= 2)) || die "--output-dir requires a value"
      output_dir="$2"
      shift 2
      ;;
    --experiment-name)
      (($# >= 2)) || die "--experiment-name requires a value"
      experiment_name="$2"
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
    --ray-address)
      (($# >= 2)) || die "--ray-address requires a value"
      ray_address="$2"
      shift 2
      ;;
    --console-only)
      console_only=1
      shift
      ;;
    --gate1-artifact)
      if (($# >= 2)) && [[ "$2" != --* ]]; then
        gate1_artifact="$2"
        shift 2
      else
        gate1_auto=1
        shift
      fi
      ;;
    --skip-gpu-check)
      skip_gpu_check=1
      shift
      ;;
    --gpu-mem-threshold-mib)
      (($# >= 2)) || die "--gpu-mem-threshold-mib requires a value"
      gpu_mem_threshold_mib="$2"
      shift 2
      ;;
    --set|--extra-override)
      (($# >= 2)) || die "$1 requires KEY=VAL"
      [[ "$2" == *=* ]] || die "$1 expects KEY=VAL, got: $2"
      extra_sets+=("$2")
      shift 2
      ;;
    --dry-run|--plan-only)
      dry_run=1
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

[[ -n "$recipe" ]] || die "--recipe is required (e.g. --recipe configs/rl/recipes/glm5_dapo_fp8.yaml)"
if [[ -n "$steps" ]]; then
  [[ "$steps" =~ ^[1-9][0-9]*$ ]] || die "--steps must be a positive integer, got: $steps"
fi
if [[ -n "$nnodes" ]]; then
  [[ "$nnodes" =~ ^[1-9][0-9]*$ ]] || die "--nnodes must be a positive integer, got: $nnodes"
fi
[[ "$n_gpus_per_node" =~ ^[1-9][0-9]*$ ]] || die "--n-gpus-per-node must be a positive integer, got: $n_gpus_per_node"
[[ "$gpu_mem_threshold_mib" =~ ^[0-9]+$ ]] || die "--gpu-mem-threshold-mib must be a non-negative integer, got: $gpu_mem_threshold_mib"

# Resolve recipe path (allow either explicit path or recipe basename).
recipe_path=""
if [[ -f "$recipe" ]]; then
  recipe_path="$(realpath -m "$recipe")"
elif [[ -f "$repo_root/$recipe" ]]; then
  recipe_path="$repo_root/$recipe"
elif [[ -f "$repo_root/configs/rl/recipes/${recipe%.yaml}.yaml" ]]; then
  recipe_path="$repo_root/configs/rl/recipes/${recipe%.yaml}.yaml"
else
  die "recipe YAML not found: $recipe"
fi

venv_dir="$(realpath -m "$venv_dir")"
cache_root="$(realpath -m "$cache_root")"
env_python="$venv_dir/bin/python"
probe_python="$env_python"
if [[ ! -x "$probe_python" ]]; then
  probe_python="$(command -v python3 || true)"
  [[ -n "$probe_python" ]] || die "neither $env_python nor python3 is available"
fi

# Inspect composed recipe metadata (CPU-only, zero writes) to learn default
# nnodes, model_engine, arm, and experiment_name.
meta_py="$(
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$repo_root/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}" \
  "$probe_python" - "$recipe_path" "$arm" <<'PY'
import sys
from pathlib import Path
from entry.rl.main import compose_recipe

recipe_path = Path(sys.argv[1])
arm_override = sys.argv[2] or None
composed = compose_recipe(recipe_path, arm=arm_override)
cfg = composed.config
trainer = cfg.get("trainer") or {}
print(f"meta_arm={composed.arm}")
print(f"meta_engine={cfg.get('model_engine', 'veomni')}")
print(f"meta_nnodes={int(trainer.get('nnodes', 1))}")
print(f"meta_gpus_per_node={int(trainer.get('n_gpus_per_node', 8))}")
print(f"meta_exp_name={trainer.get('experiment_name', recipe_path.stem)}")
PY
)" || die "failed to compose recipe $recipe_path"

meta_arm=""
meta_engine="veomni"
meta_nnodes="1"
meta_gpus_per_node="8"
meta_exp_name=""
while IFS='=' read -r k v; do
  case "$k" in
    meta_arm) meta_arm="$v" ;;
    meta_engine) meta_engine="$v" ;;
    meta_nnodes) meta_nnodes="$v" ;;
    meta_gpus_per_node) meta_gpus_per_node="$v" ;;
    meta_exp_name) meta_exp_name="$v" ;;
  esac
done <<< "$meta_py"

effective_nnodes="${nnodes:-$meta_nnodes}"
effective_gpus_per_node="$n_gpus_per_node"
if [[ -z "$nnodes" && "$n_gpus_per_node" == "8" && "$meta_gpus_per_node" != "8" ]]; then
  effective_gpus_per_node="$meta_gpus_per_node"
fi
total_gpus=$((effective_nnodes * effective_gpus_per_node))

utc_stamp="$(date -u '+%Y%m%dT%H%M%SZ')"
if [[ -z "$experiment_name" ]]; then
  experiment_name="${meta_exp_name}"
  if [[ -n "$steps" ]]; then
    experiment_name="${experiment_name}_${steps}step"
  fi
fi
if [[ -z "$output_dir" ]]; then
  output_dir="${OUTPUT_ROOT:-./outputs}/${experiment_name}_${utc_stamp}"
fi
output_dir="$(realpath -m "$output_dir")"
if ((gate1_auto)) && [[ -z "$gate1_artifact" ]]; then
  gate1_artifact="$output_dir/gate1_step0.json"
fi

# Detect default network interface cleanly for multi-node IB/GLOO defaults.
detect_default_ifname() {
  local nic=""
  if command -v ip >/dev/null 2>&1; then
    nic="$(ip route show default 2>/dev/null | awk '/default/ {print $5; exit}' || true)"
  fi
  printf '%s' "${nic:-eth0}"
}

# Build entry.rl.main launch command
launch_cmd=(
  "$env_python" -m entry.rl.main launch
  --recipe "$recipe_path"
  --cache-root "$cache_root"
  --output-dir "$output_dir"
  --experiment-name "$experiment_name"
)
if [[ -n "$arm" ]]; then
  launch_cmd+=(--arm "$arm")
fi
if [[ -n "$model_path" ]]; then
  launch_cmd+=(--model-path "$model_path")
fi
if [[ -n "$data_dir" ]]; then
  launch_cmd+=(--data-dir "$data_dir")
fi
if [[ -n "$steps" ]]; then
  launch_cmd+=(--set "trainer.total_training_steps=$steps")
fi
if [[ -n "$nnodes" ]]; then
  launch_cmd+=(
    --set "trainer.nnodes=$effective_nnodes"
    --set "trainer.n_gpus_per_node=$effective_gpus_per_node"
  )
  if [[ "$meta_engine" == "veomni" ]]; then
    launch_cmd+=(
      --set "actor_rollout_ref.actor.veomni.fsdp_size=$total_gpus"
      --set "actor_rollout_ref.ref.veomni.fsdp_size=$total_gpus"
    )
  else
    launch_cmd+=(
      --set "actor_rollout_ref.actor.fsdp_config.fsdp_size=$total_gpus"
      --set "actor_rollout_ref.ref.fsdp_config.fsdp_size=$total_gpus"
    )
  fi
fi
if ((console_only)); then
  launch_cmd+=(
    --set 'trainer.logger=json:["console","file"]'
    --set "trainer.save_freq=-1"
    --set "trainer.test_freq=-1"
    --set "trainer.val_before_train=false"
  )
fi
if [[ -n "$gate1_artifact" ]]; then
  launch_cmd+=(
    --gate1-artifact "$gate1_artifact"
  )
fi

effective_ray_addr="$ray_address"
if [[ -z "$effective_ray_addr" && -n "${RAY_ADDRESS:-}" ]]; then
  effective_ray_addr="$RAY_ADDRESS"
fi
if [[ -n "$effective_ray_addr" ]]; then
  launch_cmd+=(--set "ray_kwargs.ray_init.address=$effective_ray_addr")
fi

# Inject multi-node IB/RDMA & socket env vars into Ray runtime_env unless
# explicitly overridden by --set. Scrubs incompatible host gIB plugin defaults
# and leading '=' prefixes (e.g. '=eth0') that Gloo rejects.
if ((effective_nnodes > 1)); then
  default_ifname="$(detect_default_ifname)"
  nccl_net="${NCCL_NET:-IB}"
  if [[ "$nccl_net" == "gIB" ]]; then
    nccl_net="IB"
  fi
  nccl_ib_disable="${NCCL_IB_DISABLE:-0}"
  nccl_ib_hca="${NCCL_IB_HCA:-mlx5}"
  nccl_net_gdr="${NCCL_NET_GDR_LEVEL:-PIX}"
  nccl_ifname="${NCCL_SOCKET_IFNAME:-$default_ifname}"
  nccl_ifname="${nccl_ifname#=}"
  gloo_ifname="${GLOO_SOCKET_IFNAME:-$nccl_ifname}"
  gloo_ifname="${gloo_ifname#=}"
  launch_cmd+=(
    --set "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NET=$nccl_net"
    --set "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_DISABLE=$nccl_ib_disable"
    --set "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_HCA=$nccl_ib_hca"
    --set "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NET_GDR_LEVEL=$nccl_net_gdr"
    --set "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SOCKET_IFNAME=$nccl_ifname"
    --set "ray_kwargs.ray_init.runtime_env.env_vars.GLOO_SOCKET_IFNAME=$gloo_ifname"
  )
  # Forward optional cluster-specific IB tuning env vars if exported by caller.
  for opt_var in \
    NCCL_IB_GID_INDEX \
    NCCL_IB_TC \
    NCCL_IB_FIFO_TC \
    NCCL_IB_ADAPTIVE_ROUTING \
    NCCL_IB_QPS_PER_CONNECTION; do
    if [[ -n "${!opt_var:-}" ]]; then
      launch_cmd+=(--set "ray_kwargs.ray_init.runtime_env.env_vars.${opt_var}=${!opt_var}")
    fi
  done
else
  # Single-node runs use NVLink/Socket; also inject NCCL_NET=Socket and
  # NCCL_IB_DISABLE=1 into Ray runtime_env so Ray actors and vLLM TP workers
  # never inherit an incompatible host NCCL_NET=gIB plugin from a pre-started
  # Ray head.
  launch_cmd+=(
    --set "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NET=Socket"
    --set "ray_kwargs.ray_init.runtime_env.env_vars.NCCL_IB_DISABLE=1"
  )
fi

for kv in "${extra_sets[@]}"; do
  launch_cmd+=(--set "$kv")
done

export_driver_env() {
  export PYTHONPATH="$repo_root/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONDONTWRITEBYTECODE=1
  export RAY_TMPDIR="$cache_root/ray_tmp"
  export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"
  if [[ -n "${NCCL_TUNER_CONFIG_PATH+x}" ]]; then
    if [[ ! -f "$NCCL_TUNER_CONFIG_PATH" || "$NCCL_TUNER_CONFIG_PATH" == /usr/local/gib/* ]]; then
      unset NCCL_TUNER_CONFIG_PATH
    fi
  fi
  unset NCCL_DEBUG_SUBSYS
  if ((effective_nnodes == 1)); then
    export NCCL_NET="Socket"
    export NCCL_IB_DISABLE="1"
  fi
}

check_single_node_gpus_idle() {
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found (pass --skip-gpu-check to bypass)"
  local procs mem_lines busy=0
  procs="$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
  [[ -z "$procs" ]] || busy=1
  mem_lines="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null || true)"
  [[ -n "$mem_lines" ]] || die "nvidia-smi returned no GPUs"
  while IFS=',' read -r _idx mem_used; do
    mem_used="${mem_used//[[:space:]]/}"
    [[ -n "$mem_used" ]] || continue
    ((mem_used <= gpu_mem_threshold_mib)) || busy=1
  done <<< "$mem_lines"
  if ((busy)); then
    printf '[launch-rl-job] ERROR: local GPUs are NOT idle (> %d MiB or active compute PIDs).\n' "$gpu_mem_threshold_mib" >&2
    [[ -z "$procs" ]] || printf '%s\n' "$procs" >&2
    printf '%s\n' "$mem_lines" >&2
    exit 1
  fi
  log "preflight OK: local GPUs idle (<= ${gpu_mem_threshold_mib} MiB, 0 compute PIDs)"
}

check_ray_cluster_gpus() {
  local addr="${effective_ray_addr:-auto}"
  "$env_python" - "$addr" "$total_gpus" "$effective_nnodes" <<'PY'
import sys
import ray

addr = sys.argv[1]
need_gpus = int(sys.argv[2])
need_nodes = int(sys.argv[3])
ray.init(address=addr, ignore_reinit_error=True, logging_level="ERROR")
try:
    res = ray.cluster_resources()
    avail_gpus = int(res.get("GPU", 0))
    alive_nodes = sum(1 for n in ray.nodes() if n.get("Alive"))
    print(f"[launch-rl-job] preflight Ray ({addr}): alive_nodes={alive_nodes}, total_gpus={avail_gpus} (need {need_nodes} nodes / {need_gpus} GPUs)")
    if avail_gpus < need_gpus or alive_nodes < need_nodes:
        print(
            f"[launch-rl-job] ERROR: Ray cluster has {alive_nodes} nodes / {avail_gpus} GPUs, "
            f"but job requires {need_nodes} nodes / {need_gpus} GPUs.",
            file=sys.stderr,
        )
        sys.exit(1)
finally:
    ray.shutdown()
PY
}

log "recipe=$recipe_path arm=${arm:-$meta_arm} engine=$meta_engine"
log "topology=${effective_nnodes}x${effective_gpus_per_node}=${total_gpus} GPUs"
log "output_dir=$output_dir experiment_name=$experiment_name"
if [[ -n "$gate1_artifact" ]]; then
  log "gate1_artifact=$gate1_artifact"
fi

if ((dry_run)); then
  log "mode=dry-run (CPU-only preview + config validation; zero files or GPUs touched)"
  if ((effective_nnodes == 1)); then
    printf '  [dry-run] driver_env: NCCL_NET=Socket NCCL_IB_DISABLE=1 RAY_TMPDIR=%s\n' "$cache_root/ray_tmp"
  else
    printf '  [dry-run] driver_env: multi-node IB passthrough RAY_TMPDIR=%s ray_address=%s\n' \
      "$cache_root/ray_tmp" "${effective_ray_addr:-auto}"
  fi
  printf '  [dry-run] command: %s\n' "$(format_cmd "${launch_cmd[@]}")"
  # Validate composed config on CPU (replacing `launch` with `validate`).
  val_cmd=("$probe_python" -m entry.rl.main validate)
  for ((i = 4; i < ${#launch_cmd[@]}; i++)); do
    val_cmd+=("${launch_cmd[$i]}")
  done
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="$repo_root/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}" \
    "${val_cmd[@]}" >/dev/null
  log "dry-run validation PASSED (zero files or GPUs touched)"
  exit 0
fi

[[ -x "$env_python" ]] || die "virtualenv python not found: $env_python (run tools/init_rl_node.sh --step env first)"
export_driver_env

if ((skip_gpu_check == 0)); then
  if ((effective_nnodes == 1)); then
    check_single_node_gpus_idle
  else
    check_ray_cluster_gpus
  fi
fi

mkdir -p "$output_dir"
run_log="$output_dir/run.log"
log "launching -> $run_log"
log "cmd: $(format_cmd "${launch_cmd[@]}")"
set +e
"${launch_cmd[@]}" 2>&1 | tee "$run_log"
rc=${PIPESTATUS[0]}
set -e
log "finished with exit_code=$rc (log: $run_log)"
exit "$rc"
