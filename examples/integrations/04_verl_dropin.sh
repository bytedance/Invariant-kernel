#!/usr/bin/env bash
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

# Minimal VeRL 0.10.0 + VeOmni drop-in integration example & recipe validator.
#
# Usage Mode A — Drop into any existing `verl.trainer.main_ppo` launch script (1 flag expansion):
#   python3 -m verl.trainer.main_ppo ... $(invariant-vllm verl-args qwen35)
#   python3 -m verl.trainer.main_ppo ... $(invariant-vllm verl-args qwen35 --fp8)
#
# Usage Mode B — Validate single-variable Hydra diff & launch (or CPU `--dry-run`) via `entry.rl.main`:
#   ./examples/integrations/04_verl_dropin.sh --dry-run
#   ./examples/integrations/04_verl_dropin.sh --model qwen35 --dataset geo3k [--fp8]

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"

model="qwen35"
dataset=""
fp8=0
dry_run=0
print_overrides=0
output_dir=""
extra_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      model="$2"
      shift 2
      ;;
    --dataset)
      dataset="$2"
      shift 2
      ;;
    --fp8)
      fp8=1
      shift
      ;;
    --output-dir)
      output_dir="$2"
      shift 2
      ;;
    --print-overrides)
      print_overrides=1
      shift
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: examples/integrations/04_verl_dropin.sh [options] [-- extra entry.rl.main launch flags]

Existing verl.trainer.main_ppo scripts can also append Hydra overrides directly via:
  python3 -m verl.trainer.main_ppo ... $(invariant-vllm verl-args qwen35 [--fp8])

Options:
  --model <qwen35|gemma4|qwen38|qwen4_35b|glm5|inkling2|deepseek_v41>  Model family (default: qwen35)
  --dataset <geo3k|dapo|mmr1_rl>                                       Dataset recipe suffix (default: geo3k, or dapo for glm5)
  --fp8                                          Switch arm to invariant_veomni_fp8
  --print-overrides                              Print Hydra overrides (via `invariant-vllm verl-args`) and exit
  --output-dir <dir>                             Output directory for resolved receipt & checkpoints
  --dry-run                                      Validate single-variable Hydra diff & emit resolved VeRL YAML on CPU
  -h, --help                                     Show this help message
EOF
      exit 0
      ;;
    --)
      shift
      extra_args+=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

python_bin="python3"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  python_bin="${PYTHON_BIN}"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  python_bin="${VIRTUAL_ENV}/bin/python"
elif [[ -x "${repo_root}/.venv/bin/python" ]]; then
  python_bin="${repo_root}/.venv/bin/python"
elif ! command -v python3 >/dev/null 2>&1; then
  python_bin="python"
fi

if [[ "${model}" == "gemma4" && "${fp8}" -eq 1 ]]; then
  echo "Error: Profile 'gemma4' is qualified for BF16 only (--fp8 is unsupported on Gemma 4)." >&2
  exit 2
fi

verl_args_cmd=("${python_bin}" -m invariant_kernel.vllm verl-args "${model}")
if [[ "${fp8}" -eq 1 ]]; then
  verl_args_cmd+=(--fp8)
fi

raw_overrides="$(
  PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}" "${verl_args_cmd[@]}"
)"
if [[ -z "${raw_overrides}" ]]; then
  echo "Error: 'invariant-vllm verl-args ${model}' returned zero Hydra overrides." >&2
  exit 2
fi
mapfile -t INVARIANT_VERL_OVERRIDES <<< "${raw_overrides}"

if [[ "${print_overrides}" -eq 1 ]]; then
  printf '%s\n' "${INVARIANT_VERL_OVERRIDES[@]}"
  exit 0
fi

if [[ -z "${dataset}" ]]; then
  if [[ "${model}" == "glm5" ]]; then
    dataset="dapo"
  else
    dataset="geo3k"
  fi
fi

arm="invariant_veomni"
if [[ "${fp8}" -eq 1 ]]; then
  arm="invariant_veomni_fp8"
fi
diff_base="native_veomni"
if [[ "${model}" == "gemma4" ]]; then
  arm="invariant_hf"
  diff_base=""
fi

if [[ "${model}" == "qwen38" && -f "${repo_root}/configs/rl/recipes/qwen38_${dataset}_8gpu.yaml" ]]; then
  recipe="configs/rl/recipes/qwen38_${dataset}_8gpu.yaml"
elif [[ "${model}" == "inkling2" && -f "${repo_root}/configs/rl/recipes/inkling2_small_${dataset}_fp8_32gpu.yaml" ]]; then
  recipe="configs/rl/recipes/inkling2_small_${dataset}_fp8_32gpu.yaml"
elif [[ "${model}" == "deepseek_v41" && -f "${repo_root}/configs/rl/recipes/deepseek_v41_${dataset}_fp8_32gpu.yaml" ]]; then
  recipe="configs/rl/recipes/deepseek_v41_${dataset}_fp8_32gpu.yaml"
else
  recipe="configs/rl/recipes/${model}_${dataset}.yaml"
fi
if [[ ! -f "${repo_root}/${recipe}" ]]; then
  echo "Error: recipe not found: ${recipe}" >&2
  exit 2
fi

if [[ -z "${output_dir}" ]]; then
  output_dir="${repo_root}/outputs/verl_dropin_${model}_${dataset}_${arm}"
fi

cd "${repo_root}"

echo "=== [1/2] Validating VeRL 0.10.0 recipe (${recipe}, arm=${arm}) ==="
validate_cmd=("${python_bin}" -m entry.rl.main validate --recipe "${recipe}" --arm "${arm}")
if [[ -n "${diff_base}" ]]; then
  validate_cmd+=(--diff-against "${diff_base}")
fi
CUDA_VISIBLE_DEVICES="" "${validate_cmd[@]}"

if [[ "${dry_run}" -eq 1 ]]; then
  echo "=== [2/2] Dry-running VeRL launch composition & Hydra overrides on CPU (--dry-run) ==="
  CUDA_VISIBLE_DEVICES="" "${python_bin}" - "${INVARIANT_VERL_OVERRIDES[@]}" <<'PY'
from pathlib import Path
import importlib.util
import sys

overrides = sys.argv[1:]
if not overrides:
    raise SystemExit("INVARIANT_VERL_OVERRIDES must not be empty")
for tok in overrides:
    if tok.startswith("+") and not tok.startswith("++"):
        raise SystemExit(f"Non-idempotent single-'+' Hydra override found: {tok}")

if all(importlib.util.find_spec(mod) is not None for mod in ("hydra", "omegaconf", "verl")):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf
    import verl
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    verl_cfg_dir = str(Path(verl.__file__).resolve().parent / "trainer" / "config")
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=verl_cfg_dir, version_base=None):
            cfg = compose(
                config_name="ppo_trainer",
                overrides=[
                    *overrides,
                    "algorithm.adv_estimator=grpo",
                    "actor_rollout_ref.actor.use_dynamic_bsz=true",
                    "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true",
                    "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true",
                ],
            )
    finally:
        GlobalHydra.instance().clear()
    OmegaConf.resolve(cfg)
    validate_config(
        cfg,
        use_reference_policy=need_reference_policy(cfg),
        use_critic=need_critic(cfg),
    )
PY
  CUDA_VISIBLE_DEVICES="" "${python_bin}" -m entry.rl.main launch \
    --recipe "${recipe}" \
    --arm "${arm}" \
    --output-dir "${output_dir}" \
    --dry-run \
    "${extra_args[@]}" >/dev/null
  echo "[PASS config dry-run] 04_verl_dropin.sh: validated ${recipe} (arm=${arm}, ${#INVARIANT_VERL_OVERRIDES[@]} Hydra overrides via 'invariant-vllm verl-args') on CPU (--dry-run)"
  exit 0
fi

echo "=== [2/2] Launching VeRL 0.10.0 + VeOmni (${recipe}, arm=${arm}) ==="
exec "${python_bin}" -m entry.rl.main launch \
  --recipe "${recipe}" \
  --arm "${arm}" \
  --output-dir "${output_dir}" \
  "${extra_args[@]}"
