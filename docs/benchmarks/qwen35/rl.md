<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.5-35B-A3B — Stage 4: End-to-End Multi-Arm RL (`8xB200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | [SFT](sft.md) | **RL**.
Full per-step trajectories (`metrics.json`), launch receipts (`receipts.json`), and
reproduction commands live under [`experiments/README.md`](../../../experiments/README.md).

All 100-step BF16 and opt-in FP8 W8A8 (`EP=1`) multi-arm comparisons ran pure-VeOmni `0.1.12` + VeRL `0.9.1` V1 +
patched vLLM `0.32.0` (`FULL_AND_PIECEWISE` CUDA Graphs) on `8x NVIDIA B200` (180 GB HBM3e)
per arm with single-variable arm isolation (`configs/rl/`).

---

## 1. Latest `v0.1.0a0-rc` 3-Arm Geo3K RL (`50`-Step + `10`-Step, `8×B200`, `2026-12-07/08`)

Executed on `8x NVIDIA B200` per arm (`bs=256, n=8, mb=128`, Causal-WY `C=64`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`; 4 completed Step-0 Gate 1 binary SHA-256 receipts archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json)):

| Run & Arm (`v0.1.0a0-rc`) | Steps (`0-ULP`) | Step-0 Gate 1 Tokens (`SHA-256`) | Max `dmax` / Max `kl` | Steady `s2..N` `step_s` (`gen / old / act / w`) | Steady Actor MFU | Peak HBM (`Alloc / Resv` GiB) | Reward (`s1 -> s_end` \| `Last-10` \| Peak) |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- |
| 50-step `native_veomni` | `50` (`0/50`) | n/a | `1.000` / **`24.0209`** *(ppl `1.92e28`)* | `89.01s` (`38.27 / 9.18 / 22.54 / 7.74`) | `12.39%` | `118.96 / 141.05` | `0.5704 -> 0.6679` \| `0.7095` \| `0.8180@s19` *(collapsed)* |
| **50-step `invariant_veomni`** | **`50` (`50/50`)** | **`2,190,302`** (`6018194f...`, PASS) | **`0.0` / `0.0`** | **`79.58s`** (`38.84 / 7.51 / 16.49 / 7.27`, `-10.6%`) | **`19.14%`** | **`106.89 / 122.70`** | **`0.6083 -> 0.9110`** \| **`0.9037`** \| **`0.9502@s47`** |
| **50-step `invariant_veomni_fp8`** | **`50` (`50/50`)** | **`2,187,290`** (`b45ff38d...`, PASS) | **`0.0` / `0.0`** | **`74.00s`** (`31.87 / 7.47 / 16.13 / 8.96`, **`-16.9%`**) | **`19.14%`** | **`106.30 / 122.47`** | **`0.6015 -> 0.9072`** \| **`0.9046`** \| **`0.9419@s47`** |
| 10-step `native_veomni` | `10` (`0/10`) | n/a | `1.000` / `4.633e-2` | `111.62s` (`51.66 / 10.73 / 28.56 / 7.81`) | `12.86%` | `118.37 / 138.47` | `0.5701 -> 0.7080` \| — \| `0.7507@s9` |
| **10-step `invariant_veomni`** | **`10` (`10/10`)** | **`2,190,926`** (`8e09fd31...`, PASS) | **`0.0` / `0.0`** | **`91.55s`** (`47.38 / 7.90 / 18.90 / 7.32`, `-18.0%`) | **`20.32%`** | **`105.61 / 119.53`** | `0.6090 -> 0.7699` \| — \| `0.7950@s7` |
| **10-step `invariant_veomni_fp8`** | **`10` (`10/10`)** | **`2,193,477`** (`81d26ba2...`, PASS) | **`0.0` / `0.0`** | **`87.59s`** (`41.22 / 8.16 / 18.85 / 8.94`, **`-21.5%`**) | **`20.70%`** | `107.10 / 121.30` | `0.6003 -> 0.7567` \| — \| `0.7700@s8` |

- **Simultaneous `0-ULP` stability, speed, and HBM wins:** Both `invariant_veomni` and `invariant_veomni_fp8` hold **`50/50` exact `0-ULP`** with virtually identical learning curves (`last10` `0.9037` vs `0.9046`, peak `0.9502` vs `0.9419` at `s47`), beating `native_veomni` by **`1.12×` (BF16)** and **`1.20×` (FP8)** in step time (`1.37×` on `update_actor`, `+6.75 pp` Actor MFU, `-12.07 to -12.66 GiB` peak alloc HBM) while `native_veomni` suffers mismatch collapse after `s19` (`kl` surges `0.021 -> 24.02`, reward drops `0.8180 -> 0.6679`). *(A Wave-1 partial `19/50` BF16 run also logged `19/19` `0-ULP` and `2,196,271` Gate-1 tokens before being superseded by the complete 50-step run above.)*

---

## 2. Historical 100-Step Multi-Arm RL Summary Across Benchmarks (`2026-11-21..12-02`)

| Benchmark & Report | Topology / Context | Arm | Steps | `0-ULP` Exact (`probs_diff_max=0`) | `rollout_corr/kl` (`s100` / max) | Reward (`s100` / `Last-10` / Peak) | `avg timing_s/step` | Peak GPU Alloc |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: |
| **[Geo3K (100-step, 3-arm)](../../../experiments/2026-11-21_qwen35_35b_geo3k_100step/report.md)** | `1x 8xB200`, multimodal geometry (`bs=256, n=8`) | `native_veomni` | 100 | `0/100` (`~1.0`) | `4.03` (peak `49.7`) | **`0.341`** (collapsed) / — / `0.746` | `103.7s` | — |
| | | `native_veomni_tis` | 100 | `0/100` (`1.0`) | `1.986` (`ppl 2.4e8`) | `0.874` / — / `0.920` (s75) | `102.7s` | — |
| | | **`invariant_veomni`** | 100 | **`100/100` (`0.0`)** | **`0.0` / `0.0`** | **`0.939`** / — / `0.944` (s75) | `105.6s` *(CPR)* | — |
| **Geo3K Causal-WY (100-step)** | `1x 8xB200`, Causal-WY `C=64` + FA4 PDL | **`invariant_veomni`** | 100 | **`100/100` (`0.0`)** | **`0.0` / `0.0`** | `0.926` / **`0.9347`** / **`0.9609`** (s95) | **`94.8s`** (`-8.6%` vs nat) | `105.82 GiB` |
| **Geo3K FP8 (100-step)** | `1x 8xB200`, opt-in FP8 W8A8 (`EP=1`) | **`invariant_veomni_fp8`** | 99 *(s100 ckpt OOD)* | **`99/99` (`0.0`)** | **`0.0` / `0.0`** | `0.953` (s99) / **`0.9355`** / **`0.9647`** (s95) | **`94.03s`** (`-10.4%` vs BF16) | `108.52 GiB` |
| **[DAPO-Math-17k 32K (100-step, 3-arm)](../../../experiments/2026-11-23_qwen35_35b_dapo32k_100step/report.md)** | `3x 8xB200`, `32K` thinking (`bs=64, max_len=36864`) | `native_veomni` | 100 | `0/100` (`~1.0`) | `0.0030` / `0.0039` (`ent 3.580`) | `0.699` / `0.5612` / `0.9609` (s14) | `376.9s` (`10.47h`) | `122.80 GiB` |
| | | `native_veomni_tis` | 100 | `0/100` (`~1.0`) | `0.0031` / `0.0031` (`ent 0.097`) | `0.909` / `0.7524` / `0.9660` (s14) | `415.8s` (`11.55h`) | `122.91 GiB` |
| | | **`invariant_veomni`** | 100 | **`100/100` (`0.0`)** | **`0.0` / `0.0`** (`ent 0.291`) | **`0.998`** / **`0.9405`** / **`1.0000`** (s99) | `459.1s` (`12.75h`) | **`112.33 GiB`** (`-10.5`) |
| **DAPO-Math-17k 32K FP8 (100-step)** | `1x 8xB200`, opt-in FP8 W8A8 (`EP=1`) | **`invariant_veomni_fp8`** | 100 | **`100/100` (`0.0`)** | **`0.0` / `0.0`** (`ent 0.151`) | **`0.9965`** / `0.9006` / **`0.9965`** (s100) | **`355.77s` (`9.88h`, `-22.5%` vs BF16)** | `114.07 GiB` |
| **[MMR1-RL 32K v2 (100-step, 4-arm)](../../../experiments/2026-11-24_qwen35_35b_mmr1_rl_100step/report.md)** | `4x 8xB200`, multimodal `32K` thinking (`2.5` ep, unfrozen `visual.merger`) | `native_veomni` | 100 | `0/100` (`1.0`) | `1.3254` / `8.2630` | `0.4344` / `0.4516` / `0.6557` (s36) | `465.4s` (`12.93h`) | `123.11 GiB` |
| | | `native_veomni_sc` | 100 | bypass (`sc_abs 0.1333`) | `0.0162` / `0.0327` (SC) | `0.5488` / `0.5742` / `0.6676` (s89) | `373.6s` (`10.38h`) | `123.24 GiB` |
| | | `native_veomni_tis` | 100 | `0/100` (`1.0`) | `0.0072` / `0.0186` | `0.5883` / `0.5833` / `0.6816` (s98) | `377.0s` (`10.47h`) | `123.09 GiB` |
| | | **`invariant_veomni`** | 100 | **`100/100` (`0.0`)** | **`0.0` / `0.0`** | **`0.7477`** / **`0.7188`** / **`0.7953`** (s98) | **`342.5s` (`9.51h`)** | **`112.43 GiB`** (`-10.7`) |
| **MMR1-RL 32K FP8 (100-step)** | `1x 8xB200`, opt-in FP8 W8A8 (`EP=1`) | **`invariant_veomni_fp8`** | 100 | **`100/100` (`0.0`)** | **`0.0` / `0.0`** | `0.7207` / `0.7002` / `0.7834` (s98) | **`320.99s` (`8.92h`, `-6.3%` vs BF16)** | `114.35 GiB` |

---

## 3. Fresh 6-Step DAPO-Math Side-by-Side Speed & `0-ULP` Comparison (`2026-11-27`)

Executed via the historical Stage-3 6-step DAPO comparison CLI (`bench_rl_dapo_comparison.py`, superseded by [`tools/run_3arm_rl_suite.sh`](../../../tools/run_3arm_rl_suite.sh); `--model qwen35 --arms native_veomni,invariant_veomni --steps 6`, recipe [`configs/rl/recipes/qwen35_dapo.yaml`](../../../configs/rl/recipes/qwen35_dapo.yaml), `8xB200`, `val_before_train=false`, `test_freq=-1`, `save_freq=-1`, raw artifacts `/tmp/rl_dapo_20261127_q35.{json,md}`, logs `/tmp/bench_rl_dapo_20261127/qwen35/{native_veomni,invariant_veomni}.log`):

| Metric (Steady-State Steps `2..6`, excl. Step-1 Warmup) | Unit | `native_veomni` | `invariant_veomni` | Delta | Overhead % |
| --- | --- | ---: | ---: | ---: | ---: |
| **`step`** | `s` | `581.69` | **`545.58`** | **`-36.11`** | **`-6.21%`** |
| `gen` | `s` | `385.42` | `390.88` | `+5.46` | `+1.42%` |
| `old_log_prob` | `s` | `34.97` | `36.85` | `+1.88` | `+5.37%` |
| **`update_actor`** | `s` | `119.34` | **`85.28`** | **`-34.06`** | **`-28.54%`** |
| **`update_weights`** | `s` | `6.07` | **`5.01`** | **`-1.06`** | **`-17.50%`** |
| **`tok/s/GPU`** | `tok/s/GPU` | `2,398.8` | **`2,497.7`** | **`+98.9`** | **`+4.12%`** |
| **`peak_mem` (Alloc / Res)** | `GiB` | `122.72 / 127.24` | **`110.25 / 115.37`** | **`-12.47`** | **`-10.16%`** |
| **`0-ULP` Exactness (`1..6`)** | `probs_diff_max / kl / ppl_ratio` | `FAIL` (`0/6`, max `0.999996`, kl `0.00212`) | **`PASS` (`6/6`: `0.0 / 0.0 / 1.0`, pearson `1.000000`)** | Exact | — |
| Total 6-step Wall (`1..6`) | `s` | `3,953.1` | **`3,752.7`** | **`-200.4`** | **`-5.07%`** |

- **`invariant_veomni` is simultaneously faster, leaner, and bit-exact:** After Waves 1–7 compression and SM100 SFT/FA4/conv1d/glue optimizations, `invariant_veomni` runs **`-6.21%` faster per steady-state step** (`-28.54%` faster `update_actor`, `-17.50%` faster `update_weights`, `+4.12%` higher throughput), saves **`12.47 GiB` peak allocated HBM (`-10.16%`)**, and achieves **`6/6` exact `0-ULP` parity** (`steady critic/score/mean` `0.7175` vs `0.7131`).
- **Causal-WY (`C=64`) + FA4 PDL refresh (`pre-release 2026-11-30`, `report.md`):** Steady-state DAPO-Math 32K advantage widens to **`-10.22%` step time** (`507.58s` vs `565.36s`), beating `native_veomni` in **every sub-stage** (`gen` `-1.09%`, `old_log_prob` `-5.74%`, `update_actor` `-33.79%`, `update_weights` `-14.82%`, `+11.32%` `tok/s/GPU`, `-12.13 GiB` HBM, `6/6` `0-ULP PASS`, Step 6 reward `0.8723` vs `0.8699`).
- **Opt-in FP8 W8A8 6-step DAPO-Math (`pre-release 2026-11-30`, `README.md`):** `invariant_veomni_fp8` passed **`6/6` `0-ULP`** (`diff=0, kl=0`), running steady `step = 510.41s` (**`-9.78%`** vs `native_veomni` `565.72s`: `gen 366.66s` `-2.22%`, `old_log_prob 32.99s` `-3.37%`, `update_actor 82.04s` `-28.85%`, `update_weights 5.42s` `-12.31%`), **`2,800.7 tok/s/GPU`** (**`+17.69%`** vs native, `+6.9%` vs BF16), and `112.21 GiB` peak actor HBM (`-8.66%`).

---

## 4. Key Cross-Benchmark Findings

1. **Zero drift across `300/300` BF16 + `299/299` logged FP8 steps:** `invariant_veomni` (`300/300`) and `invariant_veomni_fp8` (`99/99` Geo3K, `100/100` DAPO-32K, `100/100` MMR1-RL) maintained `training/rollout_probs_diff_max == 0.0`, `rollout_corr/kl == 0.0`, and `rollout_corr/ppl_ratio == 1.0` across all three workloads (including unfrozen `30.68M`-param `visual.merger` on MMR1-RL v2).
2. **Decisive reward advantage over both unmitigated native and rollout-IS/SC mitigations:**
   - **Geo3K:** `+6.5 pts` over `native_veomni_tis` (`0.939` vs `0.874`), while unmitigated `native_veomni` collapsed to `0.341`.
   - **DAPO-32K:** `+18.81 pts` on `Last-10` over `native_veomni_tis` (`0.9405` vs `0.7524`) and `+37.93 pts` over `native_veomni` (`0.5612`, entropy blew up to `3.580`), sustaining `16,367.7` avg response tokens at Step 100 vs `7,927.7` / `4,101.6`.
   - **MMR1-RL 32K (v2):** Monotonic multi-epoch climb (`Ep1 0.6751 -> Ep2 0.6959 -> Ep2.5 0.7172`), beating `native_veomni_tis` by `+13.55 pts`, `native_veomni_sc` by `+14.46 pts`, and `native_veomni` by `+26.72 pts` on `Last-10` — while running **fastest (`342.5s/step`)** and using **`10.66–10.81 GiB` less peak HBM** (`112.43 GiB`). The v1 frozen-`visual.merger` ablation (`9,497` rows) likewise led all arms (`Last-10` `0.6541` vs `0.5637` SC, `0.5087` TIS, `0.0021` native).
3. **Reproducible recipes & launch guide:** See [`configs/rl/README.md`](../../../configs/rl/README.md) (`qwen35_geo3k.yaml`, `qwen35_dapo.yaml`, `qwen35_mmr1_rl.yaml`) and [`docs/runbooks/second-machine-rl-quickstart.md`](../../runbooks/second-machine-rl-quickstart.md).
