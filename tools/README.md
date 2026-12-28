<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Repository tools

Keep maintained construction, verification and reproduction tools with the
source repository so a checkout can build the declared runtime and check the
implementation. These scripts are not installed in the runtime wheel:
`pyproject.toml` discovers packages only under `src/`.

One-off parameter searches, intermediate-value captures and closed investigation
programs belong with their ignored working artifact, including the exact script
and command used. They do not need a permanent CLI here. A script that can only
ever emit one verdict, or that proves a point now held by `tests/`, has stopped
being a tool: six were removed on 2026-09-21 for that reason, among them the
stopped-run closure record and the device-0 optimizer-placement and ViT
position-interpolation proofs, whose claims `tests/contracts/test_qwen35_integration_contract.py`
now keeps.

Generated results, traces, wheels and caches also stay outside this directory.
Preserve the paths of retained commands consumed by build scripts, tests and
current runbooks.
Run each tool in the declared installed runtime and read `--help` before use.
A script name containing `gate` does not by itself establish admission.

| Task | Entry points |
| --- | --- |
| One-command RL node bootstrap | `init_rl_node.sh` (idempotent `env -> assets -> precompile -> verify`, `--model-symlink` zero-copy NAS staging, plus `--check` & `--dry-run`) |
| Single-job RL launcher | `launch_rl_job.sh` (flexible 1-job launcher around `entry.rl.main launch` with `--recipe`, `--steps`, `--nnodes` FSDP auto-scaling, `--console-only`, `--gate1-artifact`, Ray GPU preflight & IB/gIB env hygiene) |
| Standalone 3-arm RL suite | `run_3arm_rl_suite.sh` (`native_veomni`, `invariant_veomni`, `invariant_veomni_fp8`, `native_veomni_tis`, `native_veomni_sc` sequential launcher; multi-node Ray setup in [`docs/runbooks/second-machine-rl-quickstart.md`](../docs/runbooks/second-machine-rl-quickstart.md)) |
| Standalone vLLM bench | `bench_vllm_standalone.py` (decoupled fixed-length `0-ULP` & steady/ragged timing across `qwen35`, `gemma4`, `qwen38`, `qwen4_35b`, `glm5`, `inkling2`, and `deepseek_v41` incl. `invariant_fp8` & `TP=EP` rollout) |
| Standalone VeOmni SFT bench | `bench_veomni_train_standalone.py` (multi-GPU VeOmni FSDP2 × EP pure-text SFT `tokens/GPU` sweep across `qwen35`, `gemma4`, `qwen38`, `qwen4_35b`, `glm5`, `inkling2`, and `deepseek_v41` incl. `invariant_veomni_fp8`, `--fsdp-cpu-offload`, `--dataset-path` real-data loss, exact `6N`/`8N` MFU incl. MLA+DSA/CSA2 roofline FLOPs, and comm-hiding knee detection) |
| Release & build (`release/`) | `release/prepare_vllm_release.py`, `release/check_patch_series.py`, `release/eval_checkpoint.py` (offline multi-GPU checkpoint evaluation & multi-arm comparison) |
| Pre-release impact & qualification | `impact_test_selector.py` (diff-driven AST reverse-import GPU regression rung selector across Layers 1–4), `run_release_qualification.py` (4-wave 7-model SM100 release qualification planner, single-node `--execute` runner, automatic `Prev Best` history differ, `--append-history` recorder, and `--render-docs`/`--check-docs` single-source `AUTO-HISTORY` table generator against per-model append-only `docs/benchmarks/history/<model>.jsonl` [`IMPROVED`/`FLAT`/`REGRESSION`/`WORKLOAD_MISMATCH`], and JSON/Markdown scorecard aggregator enforcing `0-ULP`, `degradations=[]`, `allocator_oom_retries == 0`, dual-side `jitter_ratio <= 1.25x`, `HBM_HEADROOM_WARN`/`ENGINE_INIT_WARN` alerts, SFT `>= 18.0%` 6N MFU `@2250` [allowlist: `qwen38 >= 10.0%`, `qwen4_35b >= 14.5%`], and zero unacknowledged regressions) |
| RL asset preparation & precompile | `prepare_rl_assets.py` (checkpoints & VeRL parquets), `precompile_kernels.py` (CuTe AOT across all 7 models incl. FP8, MLA/DSA, Inkling-2 Wave-2 OTF, DeepSeek-V4.1 CSA2/Indexer/mHC, and EP runners + Triton/QuACK/DeepGEMM/FA4/VeOmni warm cache) |
| Exact checkpoint receipts & tiny builder (`checkpoints/`) | `checkpoints/build_tiny_checkpoint.py` (model-agnostic Tier-A/Tier-B shallow checkpoint builder), `checkpoints/dequant_inkling2_mxfp8.py` (offline MXFP8 dequantization for Inkling-2-Small), `checkpoints/qwen35_verify_checkpoint.py`, `checkpoints/qwen38_verify_checkpoint.py`; Gemma's verifier lives in its model package |
| Kernel-level OSS benchmark harness (`kernel_benchmark/`) | `kernel_benchmark/` (`campaign.py`, `runner.py`, `_metrics.py`, `fp8_linear.py`, `fp8_moe.py`, `glm5_head.py`, `deepseek_v41_{attention,head,leaves,moe}.py`, `campaigns/{gemma4,glm5,qwen35,qwen38,qwen4_35b,inkling2,deepseek_v41}.toml`); protocol in the [benchmark runbook](../docs/runbooks/kernel-benchmark-campaign.md) |
| Closed-form Roofline planner (`proofline/`) | `proofline/fsdp_offload_roofline.py` (zero-dependency CPU closed-form Roofline & 2-tier pre-flight planner: `--plan` screens `FSDP × EP × TP × CP` + offload + `t_mb_cap` by capacity OOM & FSDP/PCIe hiding knees without MFU hard-pruning, `--calibrate-from-sft-json` bridges shallow -> full SFT, `--plan-inference` screens vLLM `TP` weight/KV headroom & SymmP2P floor, plus `--validate` & `--sweep`; see [SM100 Roofline runbook](../docs/runbooks/sm100-roofline-stopping-criteria.md)) |
| Shared tool helpers | `_common.py` (repo-root resolution, atomic JSON I/O, streaming SHA-256, lazy CUDA/SM100 checks) |

The FA4 kernel checks (`tests/kernels/test_qwen35_fa4_virtual_split.py` and
`tools/kernel_benchmark/attention.py`) compare the retained provider with native
attention; they no longer import the retired global Triton implementation as an
additional contender.

See [implementation and evidence](../docs/README.md), the
[composable RL configs](../configs/rl/README.md), and the
[second-machine RL quickstart](../docs/runbooks/second-machine-rl-quickstart.md).
Do not downgrade the native default's compiler/Graph/custom-op policy to match an invariant candidate.

## One-Command New-Node RL Bootstrap

On a fresh SM100/B200 host, `tools/init_rl_node.sh` runs the full idempotent
`env -> assets -> precompile -> verify` pipeline with zero private packages:

```bash
# Full end-to-end bootstrap (default: --model qwen35 --dataset geo3k)
bash tools/init_rl_node.sh --model qwen35 --dataset geo3k

# Read-only readiness check (env, model/dataset assets, precompiled cache)
bash tools/init_rl_node.sh --model qwen35 --dataset geo3k --check

# Preview exact commands on CPU without mutating disk or touching GPUs
bash tools/init_rl_node.sh --model gemma4 --dataset dapo17k --dry-run

# Run a single stage only (--step env|assets|precompile|verify|all)
bash tools/init_rl_node.sh --model qwen35 --step precompile --gpu 0
```

Supported flags: `--model <qwen35|gemma4|qwen38|qwen4_35b|glm5|inkling2|deepseek_v41>`, `--dataset <geo3k|dapo17k|mmr1_rl>`,
`--step <env|assets|precompile|verify|all>`, `--venv <path>` (default
`.venv`), `--models-root <path>` (override default `./models`),
`--datasets-root <path>` (override default `./data`), `--cache-root <path>`
(override default `~/.cache/invariant_kernel/rl_cache`), `--dry-run`, and `--check`.

## License headers

`apply_license_headers.py` checks Git-tracked source files in every directory,
plus new non-ignored sources. It retains the existing documentation/configuration
checks in `src/`, `tools/`, `tests/`, `docs/` and `experiments/`.
New original files get the ByteDance MIT notice. Known third-party files use
their recorded upstream license; vendor names alone do not determine it.
Conflicting SPDX declarations, missing license texts and unknown sources are
reported and left untouched, including files that already have our copyright.

Run `python tools/apply_license_headers.py --check` before a commit. To add a
missing third-party notice, supply `--modified-date YYYY-MM-DD` using the actual
modification date. Existing incorrect notices need a reviewed manual correction;
`--strip` is only for deliberately removing the tool's own headers, and cannot
be combined with `--check`. `tests/contracts/test_license_headers.py` covers the prior
cuDNN/CUTLASS misclassification, conflicting declarations and omitted directories.
The corrected sources and license-text digests are recorded in
[`provenance/license_headers.toml`](../provenance/license_headers.toml).
