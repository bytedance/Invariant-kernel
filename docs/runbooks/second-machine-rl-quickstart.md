<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Second-Machine Pure-VeOmni 3-Arm RL Quickstart Runbook

Copy-pasteable setup and launch guide for running the **pure-VeOmni 3-arm** RL comparison on a second SM100/B200 host (`1x8 B200` for Qwen3.5-35B-A3B or Qwen4-35B-A3B `TP=1`, `4x8 B200` Ray cluster for Qwen3.8-Flash-Next, 32-GPU GLM-5.3, or Inkling-2-Small `594B`, or `8x8 B200` Ray cluster for 64-GPU GLM-5.3).

- **Included arms (strictly single-variable on VeOmni 0.1.15 + VeRL 0.10.0 V1):**
  1. `native_veomni` — stock vLLM 0.35.0 + VeOmni 0.1.15 native kernels
  2. `invariant_veomni` — batch-invariant SM100 vLLM 0.35.0 + invariant VeOmni kernels (`0-ULP`)
  3. `native_veomni_tis` — `native_veomni` + VeRL Token-level Truncated Importance Sampling (`rollout_is=token`, `rollout_is_threshold=2.0`)
- **Excluded by design:** No HF-backend baseline arm, and no Gemma 4 VeRL pure-VeOmni RL arm (`gemma4` uses the HF-backend RL recipes in [`configs/rl/README.md`](../../configs/rl/README.md); standalone 8×B200 FSDP2/VeOmni SFT benchmarking for `gemma4` lives separately in [`standalone-sft-and-inference-benchmarks.md`](standalone-sft-and-inference-benchmarks.md)).

---

## 1. Sync Repository & Verify Clean Checkout

Run on the second machine inside your repo checkout (keep virtualenvs, checkpoints, datasets, and compiler caches on fast local NVMe, not on NAS):

```bash
git fetch origin
git pull --ff-only
git status -sb
```

Make sure your local NVMe mount has enough free space before downloading checkpoints and precompiling caches:

```bash
df -h .
```

Recommended free space on local NVMe:
- **Qwen3.5-35B-A3B (1x8 B200):** >= 250 GB free (72 GB weights + venv + NVMe caches + logs)
- **Qwen4-35B-A3B (1x8 B200):** >= 250 GB free (BF16/PLE weights + venv + NVMe caches + logs)
- **Qwen3.8-Flash-Next (4x8 B200):** >= 550 GB free per node storing weights/caches (360 GB weights + venv + NVMe caches + logs)
- **GLM-5.3 (8x8 B200):** >= 1.8 TB free per node to pre-copy the `1506.7 GB` BF16 checkpoint from NAS onto local NVMe (`./models/GLM-5.3-BF16`) for fast multi-node loading (or >= 200 GB free when falling back to `--model-symlink`)
- **Inkling-2-Small (4x8 B200):** >= 800 GB free per node for MXFP8 weights + NVMe caches + logs (or >= 200 GB free when using `--model-symlink`)

---

## 2. Export W&B Key (Optional for Online Logging)

Before launching, export your Weights & Biases API key (or rely on the local `console` + `file` logs written to `experiments/`):

```bash
export WANDB_API_KEY="<your-wandb-api-key>"
```

If the node has no internet access or you want offline W&B logs only:

```bash
export WANDB_MODE=offline
```

---

## 3. One-Command Node Bootstrap (`tools/init_rl_node.sh`)

[`tools/init_rl_node.sh`](../../tools/init_rl_node.sh) idempotently sets up:
1. `env`: frozen Python 3.12 virtualenv (`VENV_DIR`, override via `--venv`; unified `PyTorch 2.14.0 / Triton 3.8.0 / Transformers 5.27.1 / CUTLASS 4.8.0`), patched DeepGEMM `2.6.1+local` + vLLM `0.35.0+batchinvariant1` + `invariant-kernel` wheels, and pinned `flash-linear-attention` (`fla.modules`)
2. `assets`: official model checkpoint (`./models/`) + VeRL parquet dataset (`./data/`) + SHA verification
3. `precompile`: node-local NVMe cache layout (`~/.cache/invariant_kernel/rl_cache/`) + dual-arm kernel precompilation (`$XDG_CACHE_HOME/invariant_kernel/cute_aot`, Triton, Inductor, QuACK, DeepGEMM, FA4, vLLM)
4. `verify`: CPU VeRL `0.10.0` schema + arm-isolation checks + ABI smoke

### Qwen3.5-35B-A3B (1x8 B200) Bootstrap

```bash
# Geo3K
bash tools/init_rl_node.sh --model qwen35 --dataset geo3k

# DAPO-17k
bash tools/init_rl_node.sh --model qwen35 --dataset dapo17k
```

### Qwen4-35B-A3B (1x8 B200) Bootstrap

```bash
# Geo3K
bash tools/init_rl_node.sh --model qwen4_35b --dataset geo3k

# DAPO-17k
bash tools/init_rl_node.sh --model qwen4_35b --dataset dapo17k
```

### Qwen3.8-Flash-Next (4x8 B200) Bootstrap

Run step `env` + `precompile` on **every** node in the 4-node cluster (and `assets` onto each node's local NVMe or shared fast mount):

```bash
# Geo3K
bash tools/init_rl_node.sh --model qwen38 --dataset geo3k

# DAPO-17k
bash tools/init_rl_node.sh --model qwen38 --dataset dapo17k
```

### GLM-5.3 (8x8 B200) Bootstrap

Run `env` + `assets` + `precompile` on **every** node in the 8-node cluster. Because streaming `1.51 TB` (`GLM-5.3-BF16`, 282 shards) over NAS concurrently across 64 ranks is slow, pre-copy the shared NAS mirror onto each node's local NVMe (`./models/GLM-5.3-BF16`) once using `--model-local-source <NAS_DIR> --offline` (idempotent atomic copy; verifies pinned metadata SHA-256 + 282 shards + per-file byte sizes without redundantly re-hashing 1.51 TB):

```bash
# Recommended: copy NAS mirror to local NVMe once per node (fast multi-node loading)
bash tools/init_rl_node.sh \
  --model glm5 --dataset dapo17k \
  --model-local-source /shared/models/GLM-5.3-BF16 \
  --offline

# Fallback only when local NVMe has < 1.8 TB free (zero-copy NAS symlinks)
bash tools/init_rl_node.sh \
  --model glm5 --dataset dapo17k \
  --model-local-source /shared/models/GLM-5.3-BF16 \
  --model-symlink
```

### Inkling-2-Small (4x8 B200) Bootstrap

Run `env` + `assets` + `precompile` on **every** node in the 4-node cluster:

```bash
# Geo3K (use --model-local-source <SHARED_DIR> --offline for pre-staged MXFP8 checkpoints)
bash tools/init_rl_node.sh --model inkling2 --dataset geo3k
```

Check readiness without mutating anything:

```bash
bash tools/init_rl_node.sh --model qwen35 --dataset geo3k --check
```

---

## 4. Launch the Pure-VeOmni 3-Arm RL Suite (`tools/run_3arm_rl_suite.sh`)

[`tools/run_3arm_rl_suite.sh`](../../tools/run_3arm_rl_suite.sh) verifies GPU idleness before and between arms, runs `native_veomni` -> `invariant_veomni` -> `native_veomni_tis` sequentially with `trainer.save_freq=-1` and `trainer.logger='json:["console","file","wandb"]'`, and saves per-arm logs plus `summary.md` / `summary.tsv` under `experiments/`.

### 4A. Qwen3.5-35B-A3B on 1x8 B200

```bash
# Preview the exact commands first (CPU-only, writes nothing)
bash tools/run_3arm_rl_suite.sh --model qwen35 --dataset geo3k --steps 100 --dry-run

# Run full 100-step 3-arm Geo3K suite (includes init_rl_node.sh check/bootstrap)
bash tools/run_3arm_rl_suite.sh --model qwen35 --dataset geo3k --steps 100

# Run full 100-step 3-arm DAPO-17k suite (skip init if already bootstrapped)
bash tools/run_3arm_rl_suite.sh --model qwen35 --dataset dapo --steps 100 --skip-init
```

### 4B. Qwen3.8-Flash-Next on 4x8 B200 (Ray Cluster)

First start the 4-node Ray cluster using your bootstrapped unified virtualenv (`export VENV_DIR=/path/to/venv`) and node-local `RAY_TMPDIR`:

```bash
# On Head Node (Node 0)
RAY_TMPDIR=~/.cache/invariant_kernel/rl_cache/ray_tmp \
  "${VENV_DIR}/bin/ray" start --head --port=6379 --num-gpus=8

# On Worker Nodes (Nodes 1, 2, 3)
RAY_TMPDIR=~/.cache/invariant_kernel/rl_cache/ray_tmp \
  "${VENV_DIR}/bin/ray" start --address="<HEAD_IP>:6379" --num-gpus=8

# Verify 32 GPUs are visible from the Head Node
"${VENV_DIR}/bin/ray" status
```

Then launch the 3-arm suite from the Head Node:

```bash
# Preview first
bash tools/run_3arm_rl_suite.sh --model qwen38 --dataset geo3k --steps 100 --skip-init --dry-run

# Geo3K (4x8 B200, 100 steps x 3 arms)
RAY_ADDRESS="auto" bash tools/run_3arm_rl_suite.sh --model qwen38 --dataset geo3k --steps 100 --skip-init

# DAPO-17k (4x8 B200, 100 steps x 3 arms)
RAY_ADDRESS="auto" bash tools/run_3arm_rl_suite.sh --model qwen38 --dataset dapo --steps 100 --skip-init
```

### 4C. GLM-5.3 on 4x8 or 8x8 B200 (Ray Cluster)

Start a 4-node (`32` GPUs, using `glm5_dapo_32gpu.yaml` / `glm5_dapo_fp8_32gpu.yaml`) or 8-node (`64` GPUs, using `glm5_dapo.yaml` / `glm5_dapo_fp8.yaml`) Ray cluster using `"${VENV_DIR}/bin/ray"`, verify `ray status` reports `32.0 GPU` or `64.0 GPU`, and launch from the Head Node.

For a **single-job** speed or `0-ULP` verification run (without the multi-arm 3-arm suite scaffolding), use [`tools/launch_rl_job.sh`](../../tools/launch_rl_job.sh):

```bash
# Preview 5-step 32-GPU GLM-5.3 FP8 DAPO verification run on CPU (zero files/GPUs touched)
bash tools/launch_rl_job.sh \
  --recipe configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml \
  --steps 5 --console-only --gate1-artifact \
  --ray-address "<HEAD_IP>:26379" --dry-run

# Launch 5-step speed + Step-0 0-ULP verification on 4x8 B200 (32 GPUs; use glm5_dapo_32gpu.yaml for BF16)
bash tools/launch_rl_job.sh \
  --recipe configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml \
  --steps 5 --console-only --gate1-artifact \
  --ray-address "<HEAD_IP>:26379"

# Launch 5-step speed + Step-0 0-ULP verification on 8x8 B200 (64 GPUs)
bash tools/launch_rl_job.sh \
  --recipe configs/rl/recipes/glm5_dapo_fp8.yaml \
  --steps 5 --console-only --gate1-artifact \
  --ray-address "<HEAD_IP>:26379"

# Launch full 100-step run on 8x8 B200 (uses recipe's W&B + console logger; add --console-only to disable W&B)
bash tools/launch_rl_job.sh \
  --recipe configs/rl/recipes/glm5_dapo_fp8.yaml \
  --steps 100 --gate1-artifact \
  --ray-address "<HEAD_IP>:26379"
```

Or run through the multi-arm suite runner:

```bash
# Preview first (FP8 W8A8 primary 0-ULP arm)
bash tools/run_3arm_rl_suite.sh --model glm5 --dataset dapo --arms invariant_veomni_fp8 --steps 100 --skip-init --dry-run

# Launch GLM-5.3 FP8 W8A8 0-ULP on DAPO-17k (8x8 B200)
RAY_ADDRESS="auto" bash tools/run_3arm_rl_suite.sh --model glm5 --dataset dapo --arms invariant_veomni_fp8 --steps 100 --skip-init
```

To run a single arm or custom W&B project name:

```bash
bash tools/run_3arm_rl_suite.sh \
  --model qwen35 --dataset geo3k --steps 100 --skip-init \
  --arms invariant_veomni \
  --extra-override trainer.project_name=second_machine_repro
```

### 4D. Qwen4-35B-A3B (`TP=1`) on 1x8 B200

Uses the same single-node `1x8 B200` launcher (`FSDP=8, EP=1`, `load_format=auto`, `cpu_offload_gb=48`); add `--arms native_veomni,invariant_veomni,invariant_veomni_fp8,native_veomni_tis` (or select `configs/rl/recipes/qwen4_35b_{geo3k,dapo}{,_fp8}.yaml` via `tools/launch_rl_job.sh`):

```bash
# Preview commands first (CPU-only)
bash tools/run_3arm_rl_suite.sh --model qwen4_35b --dataset geo3k --steps 100 --skip-init --dry-run

# Launch 100-step Geo3K suite on 1x8 B200
bash tools/run_3arm_rl_suite.sh --model qwen4_35b --dataset geo3k --steps 100 --skip-init
```

---

## 5. Troubleshooting

### Disk Space (`Errno 122` / Full Local NVMe)
- Never point `RAY_TMPDIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, or `WANDB_DIR` at a quota-limited NAS home directory. Keep all caches under `~/.cache/invariant_kernel/rl_cache`.
- Check and prune stale checkpoints or failed output directories before a 100-step suite:
  ```bash
  du -sh ./outputs/* ~/.cache/invariant_kernel/rl_cache/* 2>/dev/null
  rm -rf ./outputs/old_smoke_run
  ```

### W&B Authentication & Offline Runs
- If `wandb` fails with an auth error, export `WANDB_API_KEY` or run `"${VENV_DIR}/bin/wandb" login` before starting `run_3arm_rl_suite.sh`.
- To log locally without W&B cloud access:
  ```bash
  WANDB_MODE=offline bash tools/run_3arm_rl_suite.sh --model qwen35 --dataset geo3k --steps 100 --skip-init
  ```

### Stale Ray / GPU Processes (`GPUs are NOT idle`)
- `tools/run_3arm_rl_suite.sh` refuses to start an arm if `nvidia-smi` reports active compute PIDs or `memory.used > 1024 MiB`.
- **PGID-safe teardown (required on shared multi-node Ray clusters):** **Never** run global `ray stop` or broad `pkill` sweeps on a shared outer Ray control plane — they tear down the outer cluster and sibling jobs. Follow the PGID-only teardown protocol in `docs/README.md` (or `multinode_3arm_rl.py abort` for dispatched runs) to signal only your detached arm's process group and remove only its inner session directory:
  ```bash
  # Signal ONLY your detached arm's recorded PGID (never global ray stop or wildcard pkill):
  kill -TERM -- -"<ARM_PGID>"
  sleep 5
  kill -KILL -- -"<ARM_PGID>" 2>/dev/null || true
  rm -rf ~/.cache/invariant_kernel/rl_cache/ray_tmp/ray/session_* ~/.cache/invariant_kernel/rl_cache/ray_tmp/session_*
  nvidia-smi
  ```
- For single-node `qwen35`, keep `NCCL_NET=Socket` and `NCCL_IB_DISABLE=1` (handled automatically by `tools/run_3arm_rl_suite.sh`) so PyTorch 2.14.0 uses intra-node NVLink cleanly without host `gIB` tuner conflicts.
