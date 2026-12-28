<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# New Model Onboarding Runbook (Five-Stage Gated Pipeline & Roofline Pre-Flight)

End-to-end engineering and qualification workflow for onboarding and optimizing any new model
family `<model>` without burning multi-node (`32–64+`-GPU) cluster time on unscreened
parallelism/batch settings, under-optimized SFT MFU, wrapper ABI mismatches, or broken RL configs.
Methodology owners live in [`$integrate-invariant-model`](../../.agents/skills/integrate-invariant-model/SKILL.md),
[`$integrate-invariant-operators`](../../.agents/skills/integrate-invariant-operators/SKILL.md), and
[`$optimize-invariant-kernels`](../../.agents/skills/optimize-invariant-kernels/SKILL.md);
verification ladders live in [`docs/testing.md`](../testing.md), and multi-node RL launch mechanics
live in [`docs/runbooks/second-machine-rl-quickstart.md`](second-machine-rl-quickstart.md).

## Closed-Loop Optimization Workflow & Stage Transitions

**This workflow is a feedback loop, NOT a one-way waterfall.** Higher stages uncover real
bottlenecks that belong to lower layers; after fixing the root cause, return to verify the stage
that discovered it, run an **Inter-Stage Hygiene & Reuse Review**, and keep looping until every
stage gate passes and no actionable `>= 2%` hotspot remains.

```mermaid
flowchart LR
    S0["Stage 0: Audit &<br/>Roofline Pre-Flight (CPU)"] --> S1["Stage 1: Kernel<br/>(1-GPU 0-ULP + Roofline)"]
    S1 --> R1{"Inter-Stage<br/>Review & Commit"}
    R1 --> S2["Stage 2: Inference<br/>(vLLM TP/EP + Audit)"]
    S2 -- "vLLM/Graph/P2P >=2%" --> S2
    S2 -- "Kernel hotspot >=2%" --> R_LB["Review &<br/>Loop-Back"]
    S2 -- "Pass & <2% open" --> R2{"Inter-Stage<br/>Review & Commit"}
    R2 --> S3A["Stage 3A: 8-GPU Shallow SFT<br/>(Target ~30% 6N MFU + Calibrate)"]
    S3A -- "FSDP/EP/VeOmni >=2%" --> S3A
    S3A -- "Kernel hotspot >=2%" --> R_LB
    S3A -- "Pass & <2% open" --> R3["Inter-Stage<br/>Review & Commit"]
    R3 --> S3B["Stage 3B: Multi-Node Full SFT<br/>(HARD GATE >=18% 6N MFU)"]
    S3B -- "Offload/Comm/SFT >=2%" --> S3B
    S3B -- "Kernel hotspot >=2%" --> R_LB
    S3B -- "MFU >=18% & <2% open" --> R4{"Inter-Stage<br/>Review & Commit"}
    R4 --> S4["Stage 4: End-to-End RL<br/>(8G Smoke -> Multi-Node Full)"]
    S4 -- "Sync/Sched >=2%" --> S4
    S4 -- "Gen/Actor/Kernel >=2%" --> R_LB
    R_LB --> S1
    S4 -- "All Gates Pass & Converged" --> S5["Stage 5: Final Review,<br/>Archive & Push"]
```

### Stage Transition & Loop-Back Criteria

Weigh each round's profiler breakdown, Roofline tables, and gate outcomes before transitioning:

| Observed Gate & Profiler Signal | Engineering Action |
| --- | --- |
| Hard gate **unmet** (`0-ULP` fail, Inference lags native, `SFT-3B < 18.0%` MFU [or `< allowlist` floor]) and profiler shows root cause in an earlier layer | Loop back to the owning layer (e.g. Stage 1 Kernel), fix and verify, then return to re-test the stage that uncovered it |
| Hard gate **unmet** and bottleneck lives in the current stage | Stay in the current stage and iterate (parallelizing independent hotspots on disjoint devices when available) |
| Hard gate **passed**, yet traces show an actionable hotspot (`>= 2%` step share) with real Roofline headroom | Weigh end-to-end ROI: loop back or refine in place if worthwhile, otherwise document the headroom and advance |
| Hard gate **passed** AND remaining buckets are `< 2%`, at the `0-ULP` physics ceiling, or diminishing returns | Run the Inter-Stage Hygiene & Reuse Review, commit a clean checkpoint, and advance to the next stage |
| Stage 4 (`RL`) passed AND end-to-end loop converged | Run Stage 5 Final Independent Review, archive receipts under `experiments/`, and update docs |

*(Models that fit full-depth on a single `8×B200` node—e.g. Gemma 4 26B or Qwen3.5 35B—collapse
Stage 3A and Stage 3B into a single full-model 8-GPU SFT stage.)*

## Inter-Stage Hygiene & Reuse Review Gate (Between Every Stage Transition)

Every transition (`Kernel <-> Inference <-> SFT-3A <-> SFT-3B <-> RL`) **must** clear a 3–5 min
CPU-only review (see [Inter-Stage Review mode](../../.agents/skills/review-invariant-repo/SKILL.md#inter-stage-lightweight-hygiene--reuse-review-between-stages)):

1. **Dead & redundant code removal:** delete superseded kernel variants, unused helpers, and
   temporary probe scripts immediately (recording negative results + pre-deletion SHAs in `docs/optimizations/`).
2. **Cross-model & cross-stack reuse check:** verify new kernels/adapters do not duplicate
   `kernels/common/` or sibling models; factor genuine `0-ULP` differences as typed parameters.
3. **Contract check & clean checkpoint commit:** run `python tools/apply_license_headers.py --check`
   and `pytest -p no:cacheprovider --contract -n 8 --dist loadfile -q`, and create a clean `git commit`
   checkpoint before moving to the next stage.

## Two-Tier Tiny Strategy (Why Both Exist)

| Tier | How It Shrinks | Hardware & Speed | What It Catches |
| --- | --- | --- | --- |
| **Tier A: 1-GPU Tiny** (`tests/_abi/tiny_models.py:REGISTERED_SPECS`) | Shrinks depth (and expert count only when one MoE layer exceeds single-GPU AdamW HBM) | **1 GPU (~30–60s)**; runs in parallel with kernel tuning | Permanent CI/upgrade ABI gate across all 6 RL lifecycle stages (`forward/bwd -> offload/reload -> vLLM dual load_weights -> 0-ULP generate -> sleep/wake`) |
| **Tier B: 8-GPU Full-Width-Shallow Tiny** (`tools/checkpoints/build_tiny_checkpoint.py`) | Keeps **100% production width, heads, and expert count**; shrinks only `num_hidden_layers` to `4..8` | **Single-node 8×B200** | Real `TP` / `EP=8`, `VLLM_COMPILE` + CUDA Graphs, **Stage 3A SFT MFU optimization (`~30%` target)** & Roofline calibration, and 8-GPU RL lifecycle smoke before `32–64+` GPU scale-out |

---

## Stage 0 — Arithmetic Audit, Reuse Plan & Initial Roofline Budget (CPU)

1. Inspect `veomni/models/transformers/` and `vllm/model_executor/models/` to verify upstream support and exact layer/weight layout.
2. Separate reusable operators (`kernels/common/{fa4,linear,moe,rms_norm,logprob,dist_p2p,fp8}`) from genuinely new arithmetic families; keep shared cores under `kernels/common/` cleanly parameterized.
3. Run CPU-only Roofline pre-screening from the official `config.json` (`tools/proofline/fsdp_offload_roofline.py --plan` and `--plan-inference`) to map out legal `TP / EP / FSDP / CP` topologies, HBM/Host-RAM envelopes, and communication/PCIe hiding knees before allocating GPUs.
4. Record scope, arithmetic contract (`P == D == F` reduction order), and deferred items in `docs/implementation/<model>.md` and [`docs/limitations.md`](../limitations.md).

## Stage 1 — Device Arithmetic & Kernel Benchmarks (1 GPU)

1. Implement new forward (`P`/`D`/`F`) and backward (`B`) kernels under `src/invariant_kernel/kernels/` with unified SM dispatch (`kernels/common/arch.py`, zero non-I/O env knobs), `int64` addressing through `512K`, causal-only text masking, and `+1` eligibility (`tests/contracts/test_plus1_eligibility_contracts.py`).
2. Wire any new CuTe AOT helper into `tools/precompile_kernels.py` and benchmark adapter into `tools/kernel_benchmark/` (`campaigns/<model>.toml`).
3. Run fast kernel qualification on 1 GPU (`$optimize-invariant-kernels` + [campaign runbook](kernel-benchmark-campaign.md) + [SM100 Roofline stopping criteria](sm100-roofline-stopping-criteria.md)):
   ```bash
   python -m tools.kernel_benchmark campaign --config tools/kernel_benchmark/campaigns/<model>.toml --tier fast
   python -m tools.kernel_benchmark campaign --config tools/kernel_benchmark/campaigns/<model>.toml --canary-plus1
   pytest -m full tests/contracts/test_kernel_realism_contracts.py -q
   ```

## Stage 2 — Engine Integration, 1-GPU Tiny ABI & Standalone vLLM Inference

1. Wire engine frontends cleanly along the four-upstream boundary (`integrations/{transformers,vllm,verl,veomni}/`) defaulting vLLM rollout to `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` CUDA Graphs.
2. Register `<model>` across all mandatory onboarding contracts (enforced by `tests/contracts/test_model_onboarding_contracts.py`):
   - `configs/rl/models/<model>.yaml` and `configs/rl/recipes/<model>_*.yaml`
   - `tests/_abi/tiny_models.py` (`REGISTERED_SPECS`)
   - `tests/contracts/test_dynamic_batching_contracts.py` (`DYNAMIC_BATCHING_MODEL_SPECS`)
   - `tools/precompile_kernels.py` (`MODEL_SUITES`) and `tools/kernel_benchmark/campaigns/<model>.toml`
3. Verify CPU contracts and 1-GPU 6-stage ABI lifecycle:
   ```bash
   pytest -p no:cacheprovider --contract -n 8 --dist loadfile -q
   pytest -m "gpu and full" tests/verl/test_e2e_tiny_model_lifecycle.py -k "<model>" -q
   ```
4. **Inference Roofline Pre-Flight & Standalone vLLM Verification:**
   ```bash
   # CPU Roofline pre-flight for TP weight/KV headroom & SymmP2P floor:
   CUDA_VISIBLE_DEVICES="" python tools/proofline/fsdp_offload_roofline.py \
     --config-json /path/to/official_model/config.json --seq-len 4096 \
     --plan-inference --infer-weight-bytes 1 --infer-kv-bytes 2 --infer-batch-size 64
   ```
   Run `tools/bench_vllm_standalone.py --arm both --suite quick --check-zero-ulp` (on Tier-B shallow first for huge checkpoints, then full checkpoint at target `TP/EP`) verifying `B=1 == B=N` `0-ULP` parity, competitive throughput vs native, and a **Fine-Grained Bottleneck Audit** (see section below).

## Stage 3A — SFT Phase 1: Single-Node Reduced-Layer Adaptation (`8×B200`, Target `~30%` 6N MFU)

Generate a full-width shallow checkpoint directly from the official `config.json` (keeping 100% production width, heads, and expert count while shrinking depth to `4..8` layers so the model fits on 1 node without CPU offload):

```bash
# Dry-run footprint estimate (CPU):
python tools/checkpoints/build_tiny_checkpoint.py \
  --from-config /path/to/official_model --num-layers 6 --dry-run

# Materialize 8-GPU full-width-shallow checkpoint:
python tools/checkpoints/build_tiny_checkpoint.py \
  --from-config /path/to/official_model --num-layers 6 \
  --output-dir /path/to/local_nvme/<model>_shallow6
```

1. **Roofline Pre-Flight (CPU):** Screen `(FSDP, EP, t_mb_cap)` on 8 GPUs (`tools/proofline/fsdp_offload_roofline.py --plan --n-gpus 8 ...`) to eliminate blatant HBM OOMs and spot `FSDP` / `EP` communication-hiding knees before touching GPUs.
2. **Iterative Single-Node SFT Optimization (Real DAPO-Math-17k):** Stage DAPO-Math-17k once (`python tools/prepare_rl_assets.py dataset dapo17k`) and run `tools/bench_veomni_train_standalone.py --arm both --suite quick --dataset-path ./data/dapo17k --profile-breakdown --json /tmp/<model>_stage3a.json` (DAPO-Math-17k is the CLI default; never use `--dataset-path synthetic` for reported MFU).
   - Iterate on kernel fusions, `Elementwise/Copy` overhead, `EP` `SymmP2P`, and sequence packing until **`6N` MFU approaches `~30%` (`@2,250 TFLOPS`)** (or reaches the verified hardware roofline ceiling with `0` profiler anomalies).
   - Complete a **Fine-Grained Bottleneck Audit** after every optimization round.
3. **Calibrate Full-Model Roofline:** Save `/tmp/<model>_stage3a.json` to calibrate `eff_gpu_mfu_floor` and per-layer activation slope `hbm_gib_per_1k_tok` for Stage 3B.

## Stage 3B — SFT Phase 2: Full-Model Multi-Node SFT Gate (`32+` GPUs, Hard Gate `>= 18.0%` 6N MFU)

**Do NOT launch multi-node full-model RL before clearing Stage 3B.**

1. **Roofline Pre-Flight Screening (CPU, 2-Tier Policy):**
   ```bash
   CUDA_VISIBLE_DEVICES="" python tools/proofline/fsdp_offload_roofline.py \
     --config-json /path/to/official_model/config.json \
     --n-gpus 32 --t-gpu 131072 --m-mini 1 --seq-len 8192 \
     --calibrate-from-sft-json /tmp/<model>_stage3a.json --shallow-layers 6 \
     --plan --plan-fsdp-sizes 32,16 --plan-ep-sizes 1,2,4,8,16 \
     --plan-t-mb-caps 16384,32768,65536
   ```
   - **Hard filter** removes only illegal divisibility and blatant physical OOM (`> 1.15×` HBM / Host RAM). **Never** hard-prune by predicted MFU.
   - **Soft ranking & knee tags** (`FSDP-COMM-BOUND`, `PCIE-BOUND`, `CROSS-NODE-EP`, `EP-A2A-HEAVY`, `OPT-HEAVY`, `TIGHT-HBM`, `TIGHT-RAM`) surface the cleanest Top-K `(FSDP, EP, TP/CP, offload, t_mb_cap)` candidates to test on real GPUs.
2. **Full-Model Standalone SFT Measurement (Real Weights + DAPO-Math-17k):** Verify exact official checkpoint bytes (`tools/checkpoints/`), stage DAPO-Math-17k (`./data/dapo17k`) on all nodes, and run `tools/bench_veomni_train_standalone.py --_worker --dataset-path ./data/dapo17k` across the target cluster (e.g. `4×8×B200 = 32 GPUs`, using `--fsdp-cpu-offload` when HBM requires it; never report synthetic random-token MFU as Stage 3B qualification evidence).
3. **Hard Exit Gate:**
   - Achieved steady-state **`6N` MFU `>= 18.0%` (`@2,250 TFLOPS`)** on the full-depth official model with real DAPO-Math-17k text (`--dataset-path ./data/dapo17k`), with realistic SFT loss, safe HBM & Host-RAM headroom, and `0` unaddressed offload/comm/host stalls (explicit allowlist floors: `qwen38 >= 10.0%`, `qwen4_35b >= 14.5%`).
   - Complete a **Fine-Grained Bottleneck Audit** documenting the top-3 wall-time buckets and `#1` next optimization target.
   - If achieved MFU is `< 18.0%` (or below an allowlisted model's explicit floor), optimize (batch/micro-batch sizing past FSDP/PCIe knees, parallelism, offload/kernel bottlenecks, or GPU count) and re-measure Stage 3B before touching RL. Any unavoidable hardware-bound exception requires an explicit documented waiver in [`docs/limitations.md`](../limitations.md).

## Stage 4 — End-to-End RL (8-GPU Shallow Lifecycle -> Multi-Node Full Model)

1. **8-GPU Shallow RL Smoke (Tier-B):** Run `python -m entry.rl.main validate ... --diff-against native_veomni` and a short 8-GPU `tools/run_3arm_rl_suite.sh` run on the Tier-B shallow checkpoint verifying `training/rollout_probs_diff_max == 0.0`, live weight publication, and `sleep`/`wake_up`.
2. **Multi-Node Full-Model RL (`32–64+` GPUs):** Carry over the verified Stage 2 vLLM `TP/EP` settings and Stage 3B training `(FSDP, EP, offload, t_mb_cap)` settings. Re-verify RL `(m_mini, ppo_max_token_len_per_gpu, offload)` knees with `fsdp_offload_roofline.py`, run `--tier full` kernel certification ([campaign runbook](kernel-benchmark-campaign.md)), and launch target multi-node RL ([second-machine RL quickstart](second-machine-rl-quickstart.md)) with full-trajectory `0-ULP` and step-breakdown auditing.

## Mandatory Per-Stage Fine-Grained Bottleneck Audit (Stages 2, 3A, 3B & 4)

Every Inference, SFT, and RL benchmark iteration **must** emit a structured bottleneck audit rather than only a headline wall time or MFU:

1. **Wall-Time Decomposition & GPU Duty Cycle:**
   - **SFT:** `fwd` / `bwd` / `grad_acc` / `clip_grad_norm` / `opt_step` / `host_or_gc_bubble`, plus `GPU duty cycle = active_gpu_time / wall_time`.
   - **RL:** `gen` / `old_log_prob` / `update_actor` / `update_weights` / `sleep_wake`.
2. **Pure-GPU Kernel Category Share (`--profile-breakdown` / profiler / GPM):**
   - Exact ms & `%` for `GEMM`, `MoE`, `Attention (FA4/MLA/QSA/SWA/GDN)`, `EP All2All`, `FSDP Comm`, `Norm/RoPE/Elementwise/Copy`, and `Memcpy/Offload`.
3. **Top-3 Hotspot Roofline Attribution → `#1` Next Target:**
   - Compare each top-3 bucket against its B200 physical bound (`T_meas` vs `T_roofline`) and Amdahl step share (`step_share_%`), and explicitly name the **`#1 Next Highest-Leverage Optimization Target`** (kernel, fusion, comm hiding, or CPU/host stall).

## Stage 5 — Documentation, Archive & Independent Review

1. Create `docs/benchmarks/<model>/{kernel,inference,sft,rl}.md`, update [`docs/benchmarks/README.md`](../benchmarks/README.md), update [`docs/limitations.md`](../limitations.md), and archive completed SFT/RL reports under `experiments/<YYYY-MM-DD>_<model>_<scope>/`.
2. Run `python tools/apply_license_headers.py --check`, full `pytest -p no:cacheprovider --contract -n 8 --dist loadfile`, and an independent read-only [`$review-invariant-repo`](../../.agents/skills/review-invariant-repo/SKILL.md) review before pushing.
