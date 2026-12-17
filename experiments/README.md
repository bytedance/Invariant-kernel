<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Experiments

Self-contained RL and system experiment records tracked in git (compact Markdown + JSON only; raw logs and checkpoints stay off-repo).

> Revision labels (`v0.1.0a0-rc`, `pre-release <date>`) are explained in the [Benchmarks Overview](../docs/benchmarks/README.md).

## Standard Record Layout

Each experiment directory `<YYYY-MM-DD>_<model>_<dataset>_<tag>/` holds lightweight, sanitized artifacts only (never commit checkpoints, trainer logs, or `raw/` captures):

- **RL runs (`report.md`, `metrics.json`, `receipts.json`):**
  1. `report.md` — human-readable summary, hardware/software pin, side-by-side metrics table, WandB links, diagnosis, and exact launch commands.
  2. `metrics.json` — structured per-step trajectories and validation metrics extracted from run logs.
  3. `receipts.json` — verbatim `RL_LAUNCH_RECEIPT` payloads (layer SHA-256 digests, `resolved_sha256`, and runtime package versions) for exact lineage.
- **Standalone SFT / inference / survey runs (`summary.md` or `report.md`, plus `summary.json` when applicable):**
  - Store compact summary tables, scaling fits, and structured metrics JSON while excluding `raw/` dumps in [`.gitignore`](../.gitignore).

### Mandatory Closeout Checklist

Whenever an experiment completes, archive and push its results in the same closeout:
1. Write sanitized lightweight Markdown + structured JSON under `experiments/<YYYY-MM-DD>_<model>_<scope>/` (with MIT license header, zero internal hostnames, private RFC1918 cluster IPs, or tokens/credentials).
2. Whitelist the directory (and ignore `raw/`) in [`.gitignore`](../.gitignore), and add its summary row to **Active Index** below.
3. Verify `python tools/apply_license_headers.py --check` and `tests/contracts/test_docs_and_reuse_contract.py`, then fast-forward push to the remote branch (`<remote>/<branch>`).

## Active Index

| Experiment | Hardware | Summary |
| --- | --- | --- |
| [`2026-11-21_qwen35_35b_geo3k_100step`](2026-11-21_qwen35_35b_geo3k_100step/report.md) | 8×B200 (180 GB) | Qwen3.5-35B-A3B on Geo3K, 100-step 3-arm A/B/C: `native_veomni` (collapses to `0.341`), `native_veomni_tis` (Token-TIS peaks `0.920`, drifts to `0.874` / `kl=1.99`), `invariant_veomni` (**0-ULP 100/100 steps**, reaches **`0.939`**). |
| [`2026-11-23_qwen35_35b_dapo32k_100step`](2026-11-23_qwen35_35b_dapo32k_100step/report.md) | 3× 8×B200 (180 GB) | Qwen3.5-35B-A3B on DAPO-Math-17k (`32K` thinking), 100-step 3-arm: `native_veomni` (entropy blows up to `3.580`, `last10=0.5612`), `native_veomni_tis` (`last10=0.7524`, `s100=0.9090`), `invariant_veomni` (**100/100 `0-ULP`**, `last10=0.9405`, `s100=0.9980`, `112.33 GiB`). |
| [`2026-11-24_qwen35_35b_mmr1_rl_100step`](2026-11-24_qwen35_35b_mmr1_rl_100step/report.md) | 4× 8×B200 (180 GB) | Qwen3.5-35B-A3B on MMR1-RL (`32K` thinking, 2.5 epochs / `2,560` rows, unfrozen `visual.merger`, `1%` decimal tol + v1 ablation), 100-step 4-arm: `invariant_veomni` (**100/100 `0-ULP`**, climbs `0.6751 -> 0.6959 -> 0.7172`, `last10=0.7188`, fastest `342.5s/step`, `112.43 GiB`) vs `native_veomni_tis` (`0.5833`), `native_veomni_sc` (`0.5742`), `native_veomni` (collapses to `0.4516`). |
| [`2026-12-08_five_model_release_closeout`](2026-12-08_five_model_release_closeout/report.md) | 1× / 4× / 8× / 32×B200 (180 GB) | Unified 5-model × 4-stage closeout (`v0.1.0a0-rc`, `v0.1.0a0` release baseline; Gemma 4 zero-arithmetic RL compat fixes landed at `pre-release`; structured metrics & sanitized Gate-1 SHA-256 receipts in [`summary.json`](2026-12-08_five_model_release_closeout/summary.json)): **Stage 1 Kernel (`--tier fast` + `--canary-plus1`)** `39/39` enabled families (`5,558` done, `93.31%` `lat_ok`, `87.59%` strict `<=1.00`, `96.02%` `mem_ok`, `89.51%` dual-gate; `12/12` `+1` canaries `87/87` PASS; `48/50` fails localized to upstream `quack 0.6.5` OOB-warp NaN on `V=154880`); **Stage 2 vLLM** `22` runs, **`37/37` `0-ULP` PASS (`0/1,210,368` bit diffs)** (Qwen3.5 FP8 beats stock across `bs96..32K` incl. `-15.54%` @32K; Qwen3.8 FP8 beats stock through `16K`; Qwen4-35B FP8 `-27.7%/-22.2%`; first standalone full-744B GLM-5.3 `TP=8+EP=8` receipt); **Stage 3 SFT** `28` runs (`53` ok, `10` oom: GLM-5.3 `32×B200` real DAPO-17k **`45.55s`** / **`17.90%` 6N** `-10.1%`; Qwen3.5 FP8 beats BF16 across `4K..256K` up to `29.45%` 6N; Qwen3.8 `4K@32K` `13.42%` 6N; Gemma 4 `4.17×` & `-108.55 GiB` vs native); **Stage 4 RL** `14` completed runs across all `5/5` models (**`203/203` invariant steps `0-ULP`**, **`10/10` Step-0 Gate-1 SHA-256 PASS = `21,284,251` tokens**: Gemma 4 `10/10` `66.33s`, Qwen3.5 50-step 3-arm `74.00s` FP8 / `79.58s` BF16 vs native collapse, Qwen3.8 30-step FP8 `61.18s`, Qwen4-35B post-fix `10/10` BF16 & FP8 `2.21–2.28×` vs native, GLM-5.3 32K-response `32×B200` `3/3` `13.91%` Actor MFU). |
