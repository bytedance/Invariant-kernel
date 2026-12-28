<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# NVIDIA B200 (SM100) 逐位确定性（0-ULP）算子与系统优化全景技术指南

> **适用范围与数据溯源声明**：本指南作为 **SM100 底层原理与设计快照教程**，系统性总结了 `invariant-kernel` 仓库在 **Gemma 4 (26B-A4B)**、**Qwen3.5 (35B-A3B)** 与 **Qwen3.8 (Flash-Next)** 三代模型上构建的 **SM100 (NVIDIA B200)** 算子、反向传播（VJP）与系统优化思路。文中指标取自编写快照时已验证的实验记录与 Campaign 收据；**最新全矩阵实测数字请以 [`docs/benchmarks/README.md`](benchmarks/README.md) 为唯一真源**（算子合成基准结论仅代表 Kernel `Gate 3` 诊断边界，不自动外推替代整模型 FSDP 或端到端 RL 准入）。

---

## 全景总览表（Executive Master Table）

下表汇总了 `invariant-kernel` 九大算子与基础设施家族的核心硬件/算法突破、对标开源基线（OSS Baselines）、实测延迟加速比与峰值显存下降幅度，以及主仓源码定位：

| 算子家族 (Operator Family) | 核心 B200 硬件与算法技巧 (Core B200 / Algorithmic Trick) | 对标开源基线 (OSS Baseline) | 实测延迟加速比 & 峰值显存收益 (Latency Ratio & Peak Mem Delta) | 核心源码链接 (Source File Links) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Dense BF16 Linear & Cross-Rank O-Proj** | 固定 `UMMA_K=16` 单链 FP32 TMEM 顺序累加（消除 Split-K 原子加）；小 `M` `_LeanSpec` (`swap_ab` + `early_pdl_tail` + TMA L2 `EVICT_FIRST/LAST` + Graph 预分配 `out_buf`)；大 `M` QuACK `2-CTA tcgen05` CLC 持久化 + L2 Swizzle / DeepGEMM 分桶；Qwen3.8 TP4 `BLOCK_K=128` `lm_head` 与 `VirtualGemmSm100` 4-leaf `O-proj` (`K=6144=4×1536`) | `cuBLAS` (`torch 2.13.0` `F.linear`) | **Gemma 4 Full**: `361/374 (96.52%) <= 1.015` (`0.6400x–1.1428x`, med `0.9831x`，Decode `0.879x–0.923x`)；**Qwen3.5 L0**: `103/113 (91.2%)` 达标 (`0.5865x–1.2350x`, med `0.9950x`, Mem `100%`)；**Qwen3.8 L0**: `110/120 (91.7%)` 达标 (`0.6618x–1.1920x`, med `0.9877x`)；**Q38 O-Proj**: `16K` `2.06x -> 0.9889x` (`322.2 vs 325.8 us`), `262K` `2.03x -> 1.0038x` (`23/28` 达标) | [common/linear/sm100_core.py](../src/invariant_kernel/kernels/common/linear/sm100_core.py), [qwen35/linear_sm100.py](../src/invariant_kernel/kernels/qwen35/linear_sm100.py), [qwen38/linear_sm100.py](../src/invariant_kernel/kernels/qwen38/linear_sm100.py), [qwen38/_o_projection_kernel.py](../src/invariant_kernel/kernels/qwen38/_o_projection_kernel.py) |
| **2. MoE 路由与有状态前反向 (`F+B`)** | 双区间 `0-ULP` 前向（小 `M` Triton PTX `ex2/rcp.approx.ftz` 精确对齐大 `M` QuACK `gemm_act(swiglu)` + 2-Pass 位矩阵计数排序）；Qwen3.8 `512E/top-10` 单趟 Grouped GEMM + 融合 EP4 四叶 BF16 归约树；有状态 `with_state` + `backward_from_state(release_state=True)` + 闭式最优反向 GEMM 序 (`dW2->dx->dW13` vs `dx->dW2->dW13`) + `ColVecLoad/Reduce` 融合 `dSwiGLU` Epilogue + 2-CTA Pingpong `dW13` | `SonicMoE` (`7396f3e6`), `FlashInfer` `cutlass_fused_moe` (`0.6.16.post3`), PyTorch Router | **Qwen3.5 MoE**: **`60/60 (100%)` 双门禁全过**，延迟 `0.4124x–1.0132x` (`98K B` `13.32 -> 8.72 ms`, `-3.5 ms`)，`98K F+B` 峰值显存 **`0.7503x` (`-3.46 GiB`)**；**Qwen3.8 MoE**: `76/76 (100%)` 显存全过，`65K F+B` 显存 **`0.7502x` (`-6.72 GiB`)**，`16K W13` 快 `1.70x`；**Gemma 4 MoE**: `156/156 (100%) <= 1.015` vs SonicMoE (`0.3688x–1.0120x`)，`36/36 (100%)` vs FlashInfer (`0.5180x–0.9974x`)；**Q35 Route**: `18/18` (`0.1183x–0.4561x`) | [common/moe/sm100_swiglu.py](../src/invariant_kernel/kernels/common/moe/sm100_swiglu.py), [common/moe/sm100_swiglu_backward.py](../src/invariant_kernel/kernels/common/moe/sm100_swiglu_backward.py), [qwen38/moe_complete.py](../src/invariant_kernel/kernels/qwen38/moe_complete.py), [common/moe/gather_combine.py](../src/invariant_kernel/kernels/common/moe/gather_combine.py) |
| **3. Full & Sliding-Window Attention** | 固定 `R=512` (Global) / `R=128` (SWA) 起点区域 + CTA 驻留 **Virtual Split** (`P/F` 零全局 Partial 缓冲) vs **Real Split + Ordered Merge** (`D`) 实现 `0-ULP` `P==D==F`；Gemma 4 `D=512` 双 `PV256` 切片 + 2-CTA `tcgen05` TMEM 时分复用反向 (`504.9 TF/s`)；SWA `V3f_g48_kb16` 2-CTA 7-stage `sKV` 与 `QK(t+2)` 交错流水；Qwen3.5 `decode_sm100` + 动态 HBM 工作区 + 单趟 Triton Sigmoid 门控反向 (`D09`) | `FlashInfer` `trtllm-gen` (`0.6.16.post3`), `Stock FA4` (`4.0.0b19`), PyTorch `SDPA` / `torch.compile(flex_attention)` | **Gemma 4 Global (`D=512`)**: `77/85 (90.59%) <= 1.015`，Train `30/30` (`0.1009x–0.3710x`, 达 `D=512` 硬件上限 `92.4%–94.1%`)；**Gemma 4 SWA (`D=256`)**: 非豁免 `70/73 (95.89%) <= 1.015` (Train `30/30 <= 1.00` `0.3199x–0.4780x` `704.7/517.3 TF/s`，Decode `40/43 <= 1.015`)；**Qwen3.5 Attn**: L0 `18/20 (90%)` 延迟 (`0.4605x–1.1251x`, Decode `0.576x–1.008x`)，`262K` 显存 `F_train` **`0.428x`**、`F+B` **`0.765x` (`-4.1 GiB`)** | [gemma4/attention/fa4/producer.py](../src/invariant_kernel/kernels/gemma4/attention/fa4/producer.py), [gemma4/attention/bwd_sm100.py](../src/invariant_kernel/kernels/gemma4/attention/bwd_sm100.py), [gemma4/swa/fa4.py](../src/invariant_kernel/kernels/gemma4/swa/fa4.py), [qwen35/fa4/decode_sm100.py](../src/invariant_kernel/kernels/qwen35/fa4/decode_sm100.py), [attention_backward.py](../src/invariant_kernel/integrations/transformers/qwen3_5/attention_backward.py) |
| **4. GDN 线性注意力 (`kernels/gdn/`)** | 64-Token **CPR** 边界量化递推 (`Q(E_i)=BF16(E_i)`) 统一 `P==D==F`；单次启动 SM100 CuTe 融合 Decode + CPR 尾环追加 (`cute_decode_fused`)；`bf16_entry_state` 统一 CuTe Prefill + `Int64` 寻址；单趟 Triton `L2Norm`；**SM100 原生 Triton 融合反向 `sm100_backward`**（对角共轭无门控 KKT 求逆 + 148-SM 波次对齐卡内并行 `plan_intra_cp_bwd` + 片上逆向融合 `_fused_gdr_bwd_kernel` 消除 `dh/w/u` HBM 往返，零 `tilelang` 依赖） | `FLA` (`@ebf3a0cf`), `vLLM` Triton Decode, `QwenLM/FlashQLA` (`@a14dbf34`, `TileLang 0.1.15`) | **Decode `c=8`**: **`8.27 us`** vs FLA `17.86 us` (**`0.4577x`**) / vLLM `20.18 us` (**`0.4179x`**)，峰值显存 **`0.06 vs 16.19 MiB` (`0.0039x`, `-99.6%`)**；**1-Pass L2Norm**: `4,715 -> 474 us` (**快 `10.0x`**，省 `2.0 GiB`)；**SM100 `auto_cp` 融合反向 (`1K..262K` `B`)**: 对 `fla_gdn` **`10/10` 全面胜出**（Q35 **`0.5413x–0.9550x`**, `262K` `43.20 vs 57.38 ms` **`0.7529x`**, 显存 **`0.5208x` [`-47.9%` / `-15.93 GiB`]**；Q38 **`0.6021x–0.9498x`**, `262K` `64.79 vs 84.15 ms` **`0.7699x`**, 显存 **`0.4804x` [`-52.0%` / `-25.92 GiB`]**）；对 `flash_qla_gdn` 在 `1K` `B/F+B` 胜出 (**`0.5849x–0.7662x`**)、全长 `F+B` 显存 **`10/10` 更省 (`0.6802x–0.9568x`)**、`16K..262K` `B` 收窄至 `2.31x–3.16x`；**Forward (`0-ULP`)**: `1K` vs FLA **`0.7062x–0.8996x`**，`16K..262K` 因严守 64 步 CUDA-Core CPR 较 FLA 慢 `1.48x–2.99x`（显存省至 **`0.4598x–0.6739x`**）、较 FlashQLA 慢 `2.30x–6.80x` | [gdn/cute_decode_fused.py](../src/invariant_kernel/kernels/gdn/cute_decode_fused.py), [gdn/cute_prefill.py](../src/invariant_kernel/kernels/gdn/cute_prefill.py), [gdn/matched_prep_gate.py](../src/invariant_kernel/kernels/gdn/matched_prep_gate.py), [gdn/sm100_backward.py](../src/invariant_kernel/kernels/gdn/sm100_backward.py), [gdn/fla_backward.py](../src/invariant_kernel/kernels/gdn/fla_backward.py) |
| **5. Qwen3.8 `QSA` 稀疏注意力** | 逻辑块 ID 确定性平局修复 (`cutoff repair`) + `ROW_BLOCK=16` (`num_warps=2` 锁死 `0-ULP`) 打分；SM100 `QsaForwardSm100D256` (`split_mode` 8-split + PDL merge & 21-warp `cp.async` + `tcgen05` 零溢出前向)；**零 Carrier 原生 `D=256` SM100 稀疏反向** (`QsaBackwardSm100D256`, `320/512` TMEM 列, $O(L \cdot K_{\text{sel}})$ 直通 `262K`) | 稠密 $O(L^2)$ Mask Attention, `flex_attention`, `FlashInfer`, 旧 `D=576` Carrier | **Selector/Leaves (`12/12`)**: `0.039x–0.222x` (`65K` 打分快 `4.87x`)；**`P/F` 前向 (`262K`)**: 自身提速 **`4.36x–4.41x`** (`66.49->15.09 ms` `P`, `256.7->58.92 ms` `F`, 显存 **`0.668x`**)；**零 Carrier 稀疏反向 (`8/8 = 100%`)**: 对比旧 $O(L^2)$ 稠密掩码在 `16K` 从 `414.3 ms / 101.3 GiB` 降至 **`27.3 ms / 1.03 GiB`（快 `15.2x`，省 `98.6x` 显存，`32K` 旧版 OOM）**；对比 `flex` 在 `262K` 达 **`B: 0.889x` (`390.1 vs 438.8 ms`，较 Carrier 省 `-51.5 GiB`)**、**`F+B: 0.906x` 延迟 / `0.891x` 显存 (`16.44 vs 18.46 GiB`)** | [qwen38/qsa/qsa.py](../src/invariant_kernel/kernels/qwen38/qsa/qsa.py), [qwen38/qsa/contiguous.py](../src/invariant_kernel/kernels/qwen38/qsa/contiguous.py), [qwen38/qsa/topk.py](../src/invariant_kernel/kernels/qwen38/qsa/topk.py), [qwen38/qsa/backward](../src/invariant_kernel/kernels/qwen38/qsa/backward/__init__.py) |
| **6. 超连接四流门控残差 (`Hyper-Connections GR`)** | `K=10240` 长归约 `VirtualGemmSm100`（小 `M` 显式 Split-10 PDL + 大 `M` 2-CTA CLC 10 区域虚拟折叠）+ `gr_up (10240, 320)` 接入 `common/linear/sm100_core` + `combine_norm` / `gr_gate_pdl` 融合；**100 处 `hc_norm [M,4,2560]` 单趟 SM100 Triton 分组反向**（消除 7 张量 FP32 Autograd 展开） | `cuBLAS` / PyTorch Eager / `Liger` 分组基线 | **`hc_norm` (`36/36 = 100%` 双门禁全过)**: `262K B` 从 `72.66 ms` 降至 **`3.94 ms` (`0.3278x` vs 基线 `12.02 ms`，提速 `18.4x`)**，端到端 `262K F+B` 从 `23.5 ms / 61.6 GiB` 降至 **`5.98 ms / 15.0 GiB`（`0.61x` 延迟，单测净省 `-46.6 GiB`，全模型 100 位点消除 `40–70 GiB` 瞬态洪峰）**！**`gr_up/down/inject/merged`**: `61/72 (84.7%)` 达标 (`gr_up` `0/20->16/20` `0.9936x` @ `262K`, `gr_down` `0.8836x` @ `262K`)；`combine_norm` & `gate_pdl` **`24/24 (100%)`** (`0.62x` / `0.26x`) | [qwen38/gr/gated_residual.py](../src/invariant_kernel/kernels/qwen38/gr/gated_residual.py), [qwen38/gr/virtual/sm100.py](../src/invariant_kernel/kernels/qwen38/gr/virtual/sm100.py), [qwen38/gr/gate_pdl.py](../src/invariant_kernel/kernels/qwen38/gr/gate_pdl.py), [qwen38/gr/glue.py](../src/invariant_kernel/kernels/qwen38/gr/glue.py) |
| **7. RMSNorm / AddNorm / RoPE** | 自适应 1D 驻留行 (`B==H` 无掩码 + `evict_last`) 与 2D 多行块调度、零拷贝 3D `HEADS` 跨步视图、无原子加两阶段 `PARTIAL->dW` 归约、动态 `int32/int64` 越界守卫；精确参数化 `fma.rn` 单次舍入 vs 两次舍入、`rsqrt` vs `1/sqrt`；直接 BF16 RoPE 与紧凑 Q+K 分组 RoPE VJP | `Liger-Kernel 0.8.5` (`liger_rms`, `liger_add_norm`, `liger_rope`), `FLA` `fused_norm_gate` | **Gemma 4 Full**: `rms_norm` `385/408 (94.36%) <= 1.015` (`262K B` **`0.689x`**)，`fused_add_norm` **`42/42 (100%)`** (`0.2165x–0.4304x`)，`rope` **`102/102 (100%)`** (`0.1635x–0.9791x`, `262K` `0.206x`)；**Qwen3.5/3.8**: `rms_norm` L0 **`30/30 (100%)`** (`0.323x–1.078x`)，`fused_add_norm` **`12/12 (100%)`** (`0.405x–0.663x`, 显存 `0.71x–0.82x` 并修复 `1-ULP` 漂移)，`gdn_gated_norm` Rollout **`0.40x–0.85x`** / 显存 **`0.496x`**，`F_train` 提速 `-36.9%` | [common/rms_norm.py](../src/invariant_kernel/kernels/common/rms_norm.py), [qwen35/norm_rope.py](../src/invariant_kernel/kernels/qwen35/norm_rope.py), [gemma4/rope/rope.py](../src/invariant_kernel/kernels/gemma4/rope/rope.py), [qwen35/rope_backward.py](../src/invariant_kernel/kernels/qwen35/rope_backward.py) |
| **8. Chunked LM-Head & Selected-Logprob** | 仅收集有效非 Padding 行 + `1024`-row 分块重算避免 `[262K, V]` `121–128 GiB` OOM；4-GEMM `ControlledLinear` 保 `0-ULP` 前向 vs Liger 3-GEMM 原位梯度覆盖；共享 `common/logprob/sm100_selected` 小 `M` 81-CTA 2D 分片顺序折叠 + `max_contiguous(4)` 消除 `970 MiB` FP32 预拷贝；Gluon `1024`-thread 精确对齐 Softmax VJP (`div.rn` + `add.ftz`) | `Liger-Kernel 0.8.5` (`liger_fused_ce` / `FusedLinearCrossEntropy`) | **Gemma 4 `selected_head`**: **`51/51 (100%) <= 1.00`** (`0.0161x–0.9973x`, Decode 高达 **`62x` 加速** `0.0161x`，`1K B` `0.0585x`)；**Qwen `log_softmax` (`V=248320`)**: `M=1` 从 `165.2 -> 7.41 us` (**快 `22.3x`**，对 Liger `19.20 us` 达 **`0.386x`**)，省去 `970 MiB`/chunk 预拷贝；**Qwen3.8 `selected_head`**: 消除 `~3.4 GiB` FP32 Softmax 瞬态，在 `262K B/F+B` 实测节省 **`4.36 GiB`** (`10.08 vs 14.45 GiB`, **`0.637x`**) | [fused_head.py](../src/invariant_kernel/integrations/transformers/gemma4/fused_head.py), [chunked_output.py](../src/invariant_kernel/integrations/transformers/qwen3_5/chunked_output.py), [gemma4/head/selected.py](../src/invariant_kernel/kernels/gemma4/head/selected.py), [common/logprob/sm100_selected.py](../src/invariant_kernel/kernels/common/logprob/sm100_selected.py), [qwen35/log_softmax.py](../src/invariant_kernel/kernels/qwen35/log_softmax.py), [qwen38/log_softmax.py](../src/invariant_kernel/kernels/qwen38/log_softmax.py), [common/logprob/softmax_backward.py](../src/invariant_kernel/kernels/common/logprob/softmax_backward.py) |
| **9. 系统级 AOT 缓存与基准治理设施** | TVM-FFI C-ABI NVMe 持久化对象缓存 (`load_or_compile_cute_aot`) 绕过 `cute.compile(no_cache=True)`；缓存前置打破 `@cute.jit` 闭包引用环 HBM 泄漏；NVMe `mmap=True` 输入缓存 + `set_num_threads(1)` 后置；统一硬件能力派发 (`common/arch.py`, 退役 `78+` 环境变量)；删除 `110` 个死代码脚本 (`-23,670` 行) | 裸 `cute.compile`、单核 Host RNG、环境变量散落切换 | 消除子进程每次 `15–45 s` CuTe 冷编译；修复 GDN **`+30.13 GiB/call` (`F_inf`) / `+11.05 GiB/call` (`F_train/B`)** 闭包显存泄漏（避免 `178 GiB` OOM）；消除大矩阵单元平均 `266.3 s`（累计 `63,917` GPU 秒）的 CPU 单线程数据生成阻塞；Gemma 4 全量 `1,470/1,470` 单元零失败收官 (`96.51% <= 1.015`) | [common/cute_aot_cache.py](../src/invariant_kernel/kernels/common/cute_aot_cache.py), [common/arch.py](../src/invariant_kernel/kernels/common/arch.py), [measurement.py](../tools/kernel_benchmark/measurement.py), [campaign.py](../tools/kernel_benchmark/campaign.py) |

---

## 第 0 章 — 核心矛盾与 B200 硬件武器库速览

### 0.1 为什么强化学习（RL）必须追求逐位 `0-ULP` 批次不变性（`P == D == F`）？

在大规模推理与多模态强化学习（如 VeRL + vLLM Rollout + Hugging Face / FSDP2 Actor/Ref Training，上下文长达 `262,144` tokens）中，同一条轨迹（Trajectory）会先后流经三个截然不同的物理执行引擎：

1. **Rollout Prefill (`P`)**：vLLM 连续批处理（Continuous Batching）与 Paged KV Cache 下的提示词预填充；
2. **Rollout Decode (`D`)**：vLLM 动态并发度（`B = 1..128`）与 CUDA Graph 分段捕获下的逐 Token 自回归采样，产出行为策略对数概率 $\log \pi_{\text{rollout}}(a_t \mid s_t)$；
3. **Training Forward (`F`)**：Hugging Face / VeRL / FSDP2 在不同打包批次、右填充（Right-Padding）或去填充序列拼接（Sequence Packing，`use_remove_padding=True`）下重算旧策略概率 $\log \pi_{\text{old}}(a_t \mid s_t)$。

**底层物理根源：IEEE-754 浮点加法不满足结合律**，即：
$$(a \oplus b) \oplus c \neq a \oplus (b \oplus c)$$

在常规推理与训练框架中，算子库（cuBLAS、FlashInfer、FlashAttention、SonicMoE、FLA）会根据当时的 Batch Size `M`、SM 波次（Wave Quantization）和并发请求位置，动态切换 GEMM 分块大小、Split-K 原子累加顺序或在线 Softmax 归约树。在普通监督微调中，`1e-3` 量级的 BF16 舍入差异通常无伤大雅；但在长程 RL 中，哪怕第 0 层出现 **`1-ULP`（单个尾数位）** 的浮点分歧，都会引发灾难性的链式蝴蝶效应：

- **离散路由雪崩**：在混合专家模型（如 Qwen3.5 `256E/top-8`、Qwen3.8 `512E/top-10`）或稀疏注意力选择器（Qwen3.8 `QSA` Top-512 块选择）中，当两个候选块的打分处于临界平局（Cutoff Tie）时（我们在真实 DAPO-17K Rollout 数据上实测捕获过原生 Top-K 在完全相同输入下交替选中不同块的首发分歧，见 [`docs/implementation/qwen38.md`](implementation/qwen38.md#L33-L36)），`1-ULP` 误差会直接翻转后续所有层的激活专家与注意力视野！
- **重要性采样比率失真**：PPO/GRPO 依赖比率 $r_t(\theta) = \exp(\log \pi_\theta - \log \pi_{\text{rollout}})$。当 $\theta = \theta_{\text{rollout}}$（第 0 步更新前）时，若 `F != D`，在 `131K–262K` 长序列与极端低温/掩码词表下，$\log \pi_{\text{old}} - \log \pi_{\text{rollout}} \neq 0$ 会注入系统性伪梯度噪声，甚至触发 PPO Clip 误截断或 KL 散度爆炸。

### 0.2 传统“固定归约序”的性能诅咒 vs `invariant-kernel` 的第一性破局法则

为什么工业界普遍认为“开启 Batch Invariance 必然导致显著变慢”？因为朴素的确定性方案往往采用一刀切的降级手段：
- 在小 Batch (`M=1..16`) Decode GEMM 中禁用 Split-K，退化为单 CTA 串行扫完 `K=8192/10240`，导致全卡 148 个 SM 中超过 90% 处于饥饿闲置；
- 在长序列 Prefill Attention 中为了对齐 Decode 的 Split-KV 归约树，强行把所有中间 Partial Output 落盘写回 HBM 再启动第二个 Merge Kernel，白白烧掉数 GiB 显存与双倍 HBM 带宽；
- 在线性注意力（GDN）中为了对齐逐 Token 递推，退回 $O(L)$ Python 循环或放弃块间并行准备。

`invariant-kernel` 的核心架构哲学（见 [`ARCHITECTURE.md`](../ARCHITECTURE.md)）是将 **“算术契约（Mathematical DAG）”** 与 **“物理调度（Physical Schedule）”** 彻底解耦：

> **第一性法则：先唯一冻结浮点归约有向无环图（分段起点、段内累加顺序、段间合并树、每一次 FP32↔BF16 舍入位置），再针对 Prefill (`P`)、Decode (`D`) 与 Training (`F`) 各自的并行度，定制完全不同但位级等价（`0-ULP`）的 B200 物理流水线！**

最经典的范式是 **“CTA 内虚拟分裂（Virtual Split） vs 跨 CTA 真实分裂（Real Split）”**：
- 在 **Decode (`D`)**（Query 极少、KV 极长）中，启动多个 Producer CTA 并行计算固定原点区域（如每 `R=512` 个 KV Token 为一区），写出正规化 Partial 与 LSE，再由紧随其后的 PDL Merge Kernel 按升序递推合并，吃满全卡 SM 与 HBM3e 带宽；
- 在 **Prefill (`P`) / Training (`F`)**（Query 充足，足以铺满所有 SM）中，单个 CTA 独占一组 Query Tile，在片上 TMEM/寄存器内按完全相同的 `R=512` 边界分段计算区域 Partial，并**当场在寄存器内用一模一样的合并递推公式折叠进前缀累加器**——既实现了与 `D` 逐比特 `0-ULP` 全等，又实现了**零全局 Partial 显存分配、零额外 Merge Kernel 启动**！

```mermaid
flowchart LR
    subgraph MathDAG["唯一冻结的 0-ULP 算术契约 (Frozen Floating-Point DAG)"]
        R0["固定原点分段 Region 0 (0..R-1)"] --> M1["固定顺序合并算子 Merge(P0, P1)"]
        R1["固定原点分段 Region 1 (R..2R-1)"] --> M1
        M1 --> M2["顺序递推折叠 Merge(..., Pk)"]
        Rk["固定原点分段 Region k (kR..L-1)"] --> M2
        M2 --> Cast["唯一最终 FP32 -> BF16 舍入边界"]
    end

    subgraph PhysD["Decode 物理实现: 跨 CTA Real Split + PDL Merge"]
        D_CTA0["CTA 0: 算 Region 0"] --> GMEM["紧凑 HBM Partial 缓冲"]
        D_CTA1["CTA 1: 算 Region 1"] --> GMEM
        D_CTAk["CTA k: 算 Region k"] --> GMEM
        GMEM --> PDL_Merge["PDL 重叠启动 Ordered Merge Kernel"]
    end

    subgraph PhysPF["Prefill / Train 物理实现: 单 CTA 片上 Virtual Split"]
        PF_Loop["单 CTA 遍历 Region 0..k"] --> TMEM_Fold["TMEM + RMEM 驻留前缀当场折叠 (零 HBM 落盘)"]
        TMEM_Fold --> DirectOut["直接写出最终 BF16 输出与精确 LSE"]
    end

    Cast -. "位级全等 (0-ULP)" .-> PDL_Merge
    Cast -. "位级全等 (0-ULP)" .-> DirectOut
```

### 0.3 NVIDIA B200 (`SM100`) 七大硬件武器库速览

为什么在固定归约序的严苛枷锁下，我们的算子不仅没有变慢，反而在绝大多数矩阵单元上击败了不保序的开源基线（Gemma 4 全量 `1,470` 单元 `95.85% <= 1.015`，Qwen3.5 MoE `60/60 = 100%` 双门禁胜出）？答案在于将 Blackwell B200（148 SMs、8.0 TB/s HBM3e、~132.6 MB L2 Cache）的硬件特性压榨到了物理极限：

1. **`tcgen05` 第五代异步 UMMA 与独立 `256 KB TMEM`（Tensor Memory）**：
   - SM90 (Hopper) 的 `wgmma` 必须把庞大的 FP32 累加器塞进线程块的通用寄存器堆（RMEM，每 SM 仅 `65,536` 个 32-bit 寄存器 = `256 KB`），极易触发寄存器溢出（Register Spill to Local Memory）或限制驻留波次。
   - SM100 引入了每 SM 专用的 **`256 KB TMEM`（`128 行 × 512 列 × 4B FP32`）**。`tcgen05.mma` 由 **单个 MMA Warp（甚至单线程选举 `elect_one`）** 异步发射，操作数直接从 SMEM（或 TMEM）流向 TMEM 累加，**彻底解放了 Compute/Load Warps 的通用寄存器预算**！
2. **`2-CTA Cluster MMA` (`CtaGroup.TWO`) 与跨 CTA 分布式共享内存（DSMEM）**：
   - 两个相邻 CTA 组成一个 `2×1` Cluster 协同执行单条 `256×256`（或 `256×128`）`tcgen05` 指令：CTA 0 与 CTA 1 各自只加载一半的 A Tile，同时**分片共享同一份 B Tile（通过硬件多播/DSMEM 交换）**，使权重/KV 在 HBM→SMEM 上的传输流量立减 **50%**，同时将有效计算分块扩大一倍！
   - **硬件拓扑红线（74 个 2-SM TPC 集群对）**：B200 的 `148` 个 SM 物理上成对组织为 **`74` 个 2-SM TPC（Cluster）对**，2-CTA `DeepGEMM` / `QuACK` 启动一个集群必须占用**同一 TPC 对中全部 2 个空闲 SM**。因此任何在并发高优先级流（如 `comm_stream(priority=-1)`）上运行的辅助/通信内核都必须打包为 **`cluster=(2, 1, 1)`** 偶数网格，严禁以 `cluster=(1, 1, 1)` 散落污染 TPC 对（详见第 8.3 节）。
3. **非对称 Warp 专职化（Warp Specialization）与动态寄存器重配（`setmaxnreg`）**：
   - 摒弃所有线程同质执行的旧模式，将 CTA 内不同 Warpgroup 划分为：**TMA/cp.async 异步搬运组**（仅需 `24–40` regs/thread，把省下的寄存器让渡出去）、**单 Warp `tcgen05` 发射组**（`24–40` regs）、以及 **Softmax/SFU 修正与 Epilogue 组**（扩容至 `128–200` regs/thread 容纳片上前缀与在线重缩放状态）。三组通过硬件 `mbarrier` 环形流水线全速重叠！
4. **TMA 异步块搬运 + 细粒度 L2 驱逐策略提示（Cache Eviction Policy Hints）+ L2 Swizzle**：
   - 在 Decode 与分组 GEMM 中，流式扫过一次就不再复用的百兆级专家/投影权重使用 `EVICT_FIRST` (`0x12F0000000000000`)，避免冲刷 L2；高频复用的激活张量 `X` 或 RMSNorm 缩放向量 `W` 标记为 `EVICT_LAST` (`0x14F0000000000000`) 锁死在 132.6 MB L2 中；配合 `AlongM` / `AlongN` 光栅化与 `swizzle = 4/8/16/32` 最大化跨 CTA L2 命中率。
5. **CLC（Cluster Launch Control）动态持久化工作窃取**：
   - 在大矩阵与长序列中，固定启动 `148` 个驻留 CTA（或 `74` 个 2-CTA Cluster），通过硬件 CLC 队列动态领取下一个 Tile，消除尾部波次量化（Wave Tail Quantization）空泡，且由于每个 `(m_tile, n_tile)` 内部沿 `K` 维仍是单链顺序累加，动态领活**完全不改变任何输出比特（0-ULP）**！
6. **PDL（Programmatic Dependent Launch，编程式依赖启动）**：
   - 前序 Kernel 在主循环结束、刚进入尾部 Epilogue 写回前（或剩余 `early_pdl_tail` 步时）提前触发 `cudaTriggerProgrammaticLaunchCompletion`，允许硬件调度器**立即在空闲 SM 上并发启动下一个依赖 Kernel 的序言（Prologue）与 TMA 预取**，在下游真正读取前序输出时才执行 `cudaGridDependencySynchronize`。这直接把微秒级串联小算子（如 Split-Decode -> Merge、GR Down -> Norm -> Gate -> Up）的内核切换气泡压至接近零！
7. **PTX 级精确舍入与符号位锁定**：
   - 当编译器默认 FMA 收缩（Contraction）或快速数学优化会破坏跨栈 `0-ULP` 时，直接使用内联 PTX（`add.rn.f32`、`mul.rn.f32`、`fma.rn.f32`、`div.rn.f32`、`ex2.approx.f32` vs `ex2.approx.ftz.f32`、`add.ftz.f32`）与 `enable_fp_fusion=False` 将底层 SASS 指令一对一钉死。

```mermaid
sequenceDiagram
    participant TMA as "Load Warps (24-40 Regs: TMA / LDGSTS)"
    participant SMEM as "SMEM 环形缓冲 (227 KB/SM + DSMEM)"
    participant MMA as "MMA Warp (tcgen05 2-CTA Issue)"
    participant TMEM as "TMEM 专用累加器 (128x512 FP32 = 256 KB)"
    participant SFU as "Compute/Epi Warps (128-200 Regs: SFU/Fold)"
    participant NextK as "下游 Kernel (PDL 重叠启动)"

    TMA->>SMEM: "Stage t+2: 异步预取 A/B 或 Q/KV (EVICT_FIRST/LAST)"
    SMEM->>MMA: "mbarrier 就绪通知 (零寄存器搬运)"
    MMA->>TMEM: "发射 2-CTA tcgen05 UMMA (顺序沿 K 累加 FP32)"
    Note over MMA,SFU: "MMA 算 Tile t+1 的同时, SFU 并行处理 Tile t!"
    TMEM->>SFU: "tcgen05.ld (LDTM) 读出 Tile t 累加结果"
    SFU->>SFU: "片上 Online Softmax / Virtual-Split 顺序折叠 / SwiGLU"
    SFU-->>NextK: "early_pdl_tail 提前触发 PDL 完成信号 (预热下游 Prologue)"
    SFU->>NextK: "TMA / 128-bit 向量化写回 HBM, 下游 Grid 同步消费"
```

---

## 第 1 章 — Dense BF16 Linear（`kernels/common/linear/sm100_core.py`）

核心源码：
- 共享 SM100 线性核心：[`src/invariant_kernel/kernels/common/linear/sm100_core.py`](../src/invariant_kernel/kernels/common/linear/sm100_core.py#L1-L200)
- 三模型分桶与入口：[`gemma4/linear_sm100.py`](../src/invariant_kernel/kernels/gemma4/linear_sm100.py)、[`qwen35/linear_sm100.py`](../src/invariant_kernel/kernels/qwen35/linear_sm100.py)、[`qwen38/linear_sm100.py`](../src/invariant_kernel/kernels/qwen38/linear_sm100.py)、[`qwen35/linear.py`](../src/invariant_kernel/kernels/qwen35/linear.py)、[`qwen38/linear.py`](../src/invariant_kernel/kernels/qwen38/linear.py)、[`common/linear/fixed_matmul.py`](../src/invariant_kernel/kernels/common/linear/fixed_matmul.py)
- Qwen3.8 4-Leaf O-Projection：[`qwen38/_o_projection_kernel.py`](../src/invariant_kernel/kernels/qwen38/_o_projection_kernel.py#L27-L91)、[`qwen38/o_projection_cute.py`](../src/invariant_kernel/kernels/qwen38/o_projection_cute.py)

### 1.1 为什么 `cuBLAS` 会破坏 `0-ULP`？我们如何锁定单链 `UMMA_K=16` 算术契约？

在 PyTorch 默认 `F.linear`（底层调用 `cuBLASLt`）中，当输入行数从 Decode `M=1` 变化到 `M=8`、`M=128` 再到 Prefill `M=16384` 时，cuBLAS 的启发式搜索器会自动在以下维度切换内核：
1. **Split-K 因子变化**：`M` 很小时，cuBLAS 启动 Split-K（如分 4 或 8 段并行算部分和，最后在全局显存做树状归约或原子加），改变了沿 `K` 维的浮点分组；
2. **MMA 原子步长与 Tile K 变化**：不同 SASS 内核在 `K=32` 或 `K=64` 边界上的寄存器累加树与尾块掩码方式不同。

**我们的 `0-ULP` 算术铁律**：
在 `common/linear/sm100_core.py` 中，无论 `M = 1` 还是 `M = 262,144`，每一个输出元素 $C_{m,n}$ 都严格执行**同一条从 $k=0$ 到 $K-1$、以 `UMMA_K = 16`（BF16 Tensor Core 硬件最小内积步长）为单位的单一 FP32 TMEM 顺序累加链**，且全程只在 `K` 循环彻底结束后执行**唯一一次** `FP32 -> BF16` 奇偶最近舍入（Round-to-Nearest-Even）。
这意味着：**只要不启用跨 CTA Split-K，我们在 `(M, N)` 平面上无论如何改变 Tile 大小（`64×8`、`128×64`、`256×256`）、是否交换 A/B 操作数（`swap_ab`）、是否开启 2-CTA 集群（`cluster_m=2`）或 CLC 动态窃取，所有内核产生的输出与 `deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")` 在每一个比特上都是 `0-ULP` 严格全等的！**

### 1.2 访存受限 Decode (`M=1..128`) vs 算力受限 Prefill (`M >= 1024`) 的三级自适应引擎

一旦解锁了 `(M, N)` 平面的自由度，`common/linear/sm100_core.py` 针对不同算术强度区间构建了三级零开销派发体系：

1. **小 `M` 访存受限区（Decode `M=1..128`）：轻量级 CuTe `_LeanSpec` (`L_*`) + `swap_ab` + PDL + Graph `out_buf` 预分配**
   - **痛点**：当 `M=1..16` 时，若按常规矩阵乘以激活 $X [M, K]$ 为左操作数 A（要求 `M_mma >= 64` 或 `128`），高达 $87\%\text{–}98\%$ 的 MMA 行都是无效零填充；同时庞大框架（如 DeepGEMM / 重型持久化调度器）的序言初始化开销在 `4–5 us` 的极短内核中占比高达 $15\%\text{–}25\%$。
   - **破局技巧**：
     - **`swap_ab=True` 转置映射**：利用 $C = X W^T \iff C^T = W X^T$，将权重 $W [N, K]$ 映射为 `M_mma = 64 / 128` 的满载左操作数 A，而将极窄的激活 $X [M, K]$ 映射为精细步长的右操作数 B（支持 `N_mma = 8, 16, 32, 48, 64` 等窄分块，如 `L_64x8_s8_t2_wFirst_xLast`、`L_sw_128x32_c21_wFirst_xLast`），硬件有效算力利用率瞬间翻数倍，同时因为内积维度 `K` 顺序未变，结果保持 `0-ULP`！
     - **非对称 L2 缓存提示**：对数十 MiB 的权重矩阵施加 `evict_a="first"` (`0x12F0...`) 流式穿透，对仅几 KiB 的激活张量施加 `evict_b="last"` (`0x14F0...`) 常驻 L2，消除权重重复刷爆 L2 缓存。
     - **`early_pdl_tail` 提前唤醒下游**：在最后 `1..8` 个 K-Tile 时提前发出 PDL 完成信号，隐藏相邻算子启动延迟。
     - **CUDA Graph 捕获期 `out_buf` 预分配守卫**：在 `qwen38_bf16_linear_forward` 中强制要求流捕获（`is_current_stream_capturing()`）前预分配绑定 `output=out_buf`，杜绝捕获期动态分配或图私有内存池指针串扰。
2. **中大 `M` 算力受限区（Prefill / Train `M >= 512..262144`）：QuACK `2-CTA tcgen05` CLC (`Q_*`) 与 DeepGEMM 精确分桶**
   - 针对每个真实模型形状 `(N, K)` 与行数区间，离线校准选择最优的 **QuACK 2-CTA CLC 持久化内核**（如 `Q_256x256_c21_clc_s6e2_wLast`：2-CTA `256×256×64` Tile，6 级 AB TMA 流水 + 2 级 Epilogue 流水 + 精细校准的 L2 Swizzle `1/4/8/16/32` 与 `AlongM`/`AlongN` 光栅方向）或 **DeepGEMM `bf16_gemm_nt`**。
   - **训练反向复用（Contract `reuse`）**：由于 RL 仅要求前向逐位确定性，所有受控线性层（`ControlledLinear`）在反向传播时直接调用两条原生 cuBLAS `torch.mm`（`dX = dY @ W` 与 `dW = dY^T @ X`），以零妥协吃满 B200 峰值反向算力。
3. **极端标量门控列形状（`N == 1`，如 Qwen3.5 Attention Gate / GDN 单列投影）**：
   - Tensor Core 处理 `N=1` 时列填充浪费达 `93.75%`。我们在 `common/linear/fixed_matmul.py` 中定制了 `0-ULP` `_qwen35_fixed_matmul_kernel` Triton 向量化归约调度：在 `M=16,384` 上从 `15.63 us` 压降至 **`13.42 us` (`1.015x` 追平 cuBLAS)**，在 `M=262,144` 上跑出 **`152.6 us` vs cuBLAS `160.3 us` (`0.952x` 反超)**。

### 1.3 Qwen3.8 跨卡张量并行（TP4）对齐：`BLOCK_K=128` `lm_head` 与 4-Leaf `O-Proj` 归约树

Qwen3.8 在 vLLM Rollout 端以 **TP4** 运行，而在 HF/FSDP 训练端以 **单卡完整权重（FSDP Gather 后）** 运行。这带来了两个极具代表性的跨拓扑 `0-ULP` 挑战：

1. **列切分（Column-Parallel）`lm_head` 的 `BLOCK_K=128` 陷阱**：
   - Qwen3.8 Rollout TP4 将 `[248320, 2560]` 的词表头按行切分为每卡 `[62080, 2560]`，并调用 vLLM 的 `linear_batch_invariant`（固定使用 Triton `matmul_persistent(..., block_k=128)`）。
   - 注意：`block_k=128` 下的 Triton `tl.dot` 每 `128` 个 K 元素向累加器折叠一次，这与 `common/linear/sm100_core` 的 `UMMA_K=16` 逐 16 元素链相差极微小的浮点结合序（足以改变 `1-ULP` Logits）！因此，训练侧 `transformers/qwen3_8/chunked_output.py:_head_linear` **严禁盲目切到 `UMMA_K=16`**，必须锁定完全一致的 `matmul_persistent(..., block_k=128)`，从而在单卡上 `0-ULP` 复现 4 卡拼接后的全部 `248,320` 维 Logits。
2. **行切分（Row-Parallel）Attention `O-Proj` (`[M, 6144] × [2560, 6144]^T`) 的四叶二叉树融合**：
   - 在 Rollout TP4 中，每张卡持有 `6144 / 4 = 1536` 列的局部权重，各自算出 FP32 累加和并**先舍入为 BF16 叶子 $L_0, L_1, L_2, L_3$**，随后通过 `SymmetricMemory` P2P（`dist_p2p` / `symm_p2p`）按固定二叉树计算：
     $$Y = \text{BF16}\Big(\text{BF16}(L_0 + L_1) + \text{BF16}(L_2 + L_3)\Big)$$
   - 若训练侧单卡直接算一个 `K=6144` 的普通 GEMM，中间少了 4 次叶子 BF16 舍入与两层二叉树加法，`P == F` 立即破裂；而旧版实现用单 CTA 小分块 `(128, 128)` 慢速模拟，导致全部 `0/28` 个单元大幅落后于 cuBLAS（`2.00x–2.15x` 慢）！
   - **终极武器 `Qwen38OProjectionKernel`**（[`qwen38/_o_projection_kernel.py`](../src/invariant_kernel/kernels/qwen38/_o_projection_kernel.py#L27-L91)）：继承自 `VirtualGemmSm100`，采用 **2-CTA `256×256` CLC 持久化调度**，将 `K=6144` 划分为 4 个 `LEAF_K=1536` 的虚拟区域。每算完 `1536` 列，Epilogue 从 TMEM 读出当前叶子并转为 BF16，利用寄存器辅助缓冲 `aux_buf` 原位完成 `pair01 = BF16(L0 + L1)` 与 `pair23 = BF16(L2 + L3)`，最后一步直接写出 `BF16(pair01 + pair23)`——**单次内核启动、零全局中间张量、100% 2-CTA Tensor Core 满载**！

### 1.4 实测硬核收益汇总（Dense Linear & O-Projection）

- **Gemma 4 `tier="full"` 全矩阵（374 个可运行单元 vs cuBLAS，见 [`docs/benchmarks/gemma4/kernel.md`](benchmarks/gemma4/kernel.md)）**：
  - **`361 / 374 (96.52%) <= 1.015`**（严格 `<= 1.00` 达 `345 / 374 = 92.25%`），全矩阵比值区间 **`0.6400x – 1.1428x`**（中位数 **`0.9831x`**），全部 `L >= 8192` Prefill 与训练单元 100% 达标；例如 `n1024k2816` Decode `M=1..128` 全线跑出 **`0.8793x – 0.9231x`**（`M=8`: `4.45 us` vs cuBLAS `5.06 us`）。
- **Qwen3.5 & Qwen3.8 单进程 L0 全形状实测（`qwen35_linear` L0 ABBA 记录, `qwen38_linear` L0 ABBA 记录）**：
  - **Qwen3.5 Linear (`113` 单元)**：**`103 / 113 (91.2%)`** 延迟达标，**`113 / 113 (100.0%)`** 峰值显存达标，比值 **`0.5865x / 0.9950x / 1.2350x`**，100% 通过 `0-ULP` Eager/Graph 校验。
  - **Qwen3.8 Linear (`120` 单元)**：**`110 / 120 (91.7%)`** 延迟达标，**`120 / 120 (100.0%)`** 峰值显存达标，比值 **`0.6618x / 0.9877x / 1.1920x`**。
- **Qwen3.8 4-Leaf `O-Projection` 优化前后实测对比（`tools/kernel_benchmark` 单进程 L0 ABBA 前后对照）**：
  - 达标率从优化前的 **`0 / 28 (0%)`** 跃升至 **`23 / 28 (82.1%) <= 1.015`**（严格 `<= 1.00` 为 `21 / 28`），显存 `28 / 28` 零额外开销：
    - Decode `M=1`：`15.29 us (2.0029x)` $\rightarrow$ **`8.13 us` (`1.1166x` vs 单次无树 cuBLAS `7.28 us`，耗时腰斩)**；
    - Prefill `L=16,384`：`670.96 us (2.0607x)` $\rightarrow$ **`322.18 us` (`0.9889x` 反超单趟 cuBLAS `325.81 us`！)**；
    - Prefill `L=262,144`：`11,899.07 us (2.0282x)` $\rightarrow$ **`5,021.62 us` (`1.0038x` 追平 cuBLAS `5,002.78 us`，单层净省 `6.88 ms`)**！

---

## 第 2 章 — MoE 专家路由与有状态前反向（`common/moe/sm100_swiglu.py`, `common/moe/sm100_swiglu_backward.py`）

核心源码：
- 共享 SM100 SwiGLU MoE 前向与反向：[`common/moe/sm100_swiglu.py`](../src/invariant_kernel/kernels/common/moe/sm100_swiglu.py#L45-L180)、[`common/moe/sm100_swiglu_backward.py`](../src/invariant_kernel/kernels/common/moe/sm100_swiglu_backward.py#L60-L180)
- Qwen3.8 单趟 512 专家完整算子：[`qwen38/moe_complete.py`](../src/invariant_kernel/kernels/qwen38/moe_complete.py)、[`moe_native_backward.py`](../src/invariant_kernel/integrations/transformers/moe_native_backward.py)
- Gemma 4 GeGLU MoE 与逆路由合并：[`gemma4/moe/triton.py`](../src/invariant_kernel/kernels/gemma4/moe/triton.py)、[`common/moe/gather_combine.py`](../src/invariant_kernel/kernels/common/moe/gather_combine.py)、[`common/moe/triton_sort.py`](../src/invariant_kernel/kernels/common/moe/triton_sort.py)

### 2.1 跨越小 `M` Triton 与大 `M` QuACK SM100 Grouped GEMM 的 `0-ULP` 桥梁

在 MoE 前向（Qwen3.5 `E=256, top_k=8, H=2048, I=512`；Qwen3.8 `E=512, top_k=10, H=2560, I=640`）中，Decode 小批次（`M=1..128`）每个专家平均仅分到 `< 4` 个 Token，若强行启动重型 2-CTA Grouped GEMM，Tile 空置与元数据准备开销极高；而在大 `M` Prefill/Train（`M >= quack_cutoff`：Q35 为 `2048`，Q38 128E Local 为 `384`，Q38 Complete 为 `2048`）中，QuACK SM100 Grouped GEMM (`gemm_act(activation="swiglu")`) 拥有统治级的 Tensor Core 吞吐。

**核心难点：如何让小 `M` 的 Triton 内核与大 `M` 的 QuACK CuTe SM100 内核输出逐比特 `0-ULP` 全等（从而保证 `Decode == Prefill == Train`）？**
1. **指令级复刻 QuACK SwiGLU 激活舍入（`_swiglu_quack_exact_bf16`，[`common/moe/sm100_swiglu.py#L121-L142`](../src/invariant_kernel/kernels/common/moe/sm100_swiglu.py#L121-L142)）**：
   - 标准 `tl.sigmoid(x)` 使用精确除法 `1.0 / (1.0 + exp(-x))`，而 QuACK SM100 CuTe Epilogue 使用硬件快速近似指令链！我们在小 `M` Triton 中通过内联汇编精确复刻了：
     `neg_x = acc_gate * (-1.4426950408889634)` $\rightarrow$ `ex2.approx.ftz.f32` $\rightarrow$ `rcp.approx.ftz.f32(exp_neg_x + 1.0)` $\rightarrow$ `((acc_gate * sig) * acc_up).to(bf16)`，并关闭编译器浮点融合（`enable_fp_fusion=False`），实现了小 `M` Triton 与大 `M` QuACK 在全部输入上的 **`0-ULP` 零比特误差**！
2. **2-Pass 确定性位矩阵计数排序（`sm100_sort_v2_hist_kernel` + `scatter`）与固定槽位序合并**：
   - 摒弃非确定性的原子队列分配，采用 2-Pass 位矩阵直方图扫描生成确定性的按专家聚类置换表（自动跳过 `expert_id == -1` 的 Padding 路由且无需额外掩码 Kernel，移除无用的 `order [TK]` 存储 `STORE_ORDER=False`，并将 `sorted_scores` 直接存为 FP32）。
   - 专家输出合并时，严格按照每个 Token 的原始 Top-$K$ 槽位下标 `k = 0..K-1` 在 FP32 中顺序累加后一次性转为 BF16。
3. **自动免疫 `sonicmoe` 导入污染（`_patch_quack_sm100`）**：
   - 我们在实测中发现（见第 8 章踩坑榜），导入开源 `sonicmoe` 时其 `__init__.py` 会静默覆写 `quack.gemm_config._get_sm100_configs`，重新放开在 SM100 上数值损坏的 `GemmConfig(tile_m=128, cluster_m=2)`（导致 `~0.235` MAE 灾难）！`_patch_quack_sm100()` 直接在函数对象自身挂载 `_sm100_moe_filtered` 标记并同步清洗运行时 `_MOD_TUNERS`，彻底根除跨库污染。

### 2.2 Qwen3.8 `512E/top-10` 单趟虚拟 EP4 归约树（消除 `4×` 循环与中间栈）

Qwen3.8 在 Rollout 时采用 **EP4**（4 张卡各管 `128` 个专家：`0..127`, `128..255`, `256..383`, `384..511`，外加共享专家的 `K=160` 切片），每张卡将自身局部专家和共享专家贡献相加并转为 BF16 叶子 $L_r$，再通过跨卡二叉树 `BF16(BF16(L0 + L1) + BF16(L2 + L3))` 归约。

- **旧版瓶颈（`D04`）**：训练侧单卡持有全部 512 个专家，旧代码用 Python 循环 `for owner in range(4):` 串行调用 **4 次** `128` 专家的 Grouped GEMM + **12 次** 共享专家 DeepGEMM，再 `torch.stack` 出两个庞大的 `[4, T, 2560]` 中间张量做树加，且树加内核把动态 `m` 标为 `tl.constexpr`（每次变长都触发重编译，且在 `L >= 209,716` 时发生 `4 * m * 2560 > 2^31 - 1` 的 32 位整数溢出）！
- **单趟融合突破（`qwen38/moe_complete.py` + `common/moe/sm100_swiglu.py`）**：
  - 将 `512` 个专家合并为 **单次 `QWEN38_COMPLETE_SM100_MOE` (`local_experts=512, top_k=10, quack_cutoff=2048`) Grouped GEMM 启动**！针对 `8192 < M <= 16384`（平均每专家仅 `<= 320` 行）校准采用 `(128, 256, cluster_m=1)` 分块，仅 `W13` 一步在 `M=16384` 上就从 `3.176 ms` 降至 **`1.873 ms`（提速 `1.70x`，净省 `1.303 ms`）**。
  - 在合并内核 `_wcomb_k10_ep4_tree_1d_kernel`（`BLOCK_H=512`，整除 `2560 = 5 × 512`）中，单线程块一次读入该 Token 的 10 个专家结果与 `shared_leaves`，按 `expert_id // 128` 分入 4 个 FP32 桶并**逐对即时退役释放寄存器（零寄存器溢出）**，在寄存器内直接完成四叶 BF16 舍入与 `BF16(BF16(L0+L1) + BF16(L2+L3))` 树归约，以 **1 次启动、零 `[4, T, 2560]` 显存开销** 实现与 4 卡 EP4 的 `0-ULP` 绝对等价！

### 2.3 深度剖析：有状态前反向（`with_state`）+ 闭式显存最优 GEMM 排序 + 融合 `dSwiGLU` Epilogue

在早期 Qwen3.5 B200 基准测试中，MoE 前向已经击败了 SonicMoE（`0.9579x`），但在 `T = 98,304` 的训练反向 `B` 上却出现了 `12.25–13.32 ms` vs SonicMoE `8.89–9.54 ms`（**慢 `1.38x–1.40x`，多花 `+3.5 ms`**）且单次调用显存增量高达 `8,849 MiB` vs `6,531 MiB`（**`1.35x`**）的严重异常！

通过拆解 `round-000` 内核剖析收据，我们定位并连根拔除了两大类病灶：

#### （一）打破无状态重算陷阱：`forward_with_state` + `backward_from_state(release_state=True)`
在未开启梯度检查点（Checkpointing Off）的标准算子契约下，SonicMoE 在前向直接保存了路由排序索引与 `FC1` 激活；而旧版无状态包装器（`D05`）在前向丢弃了所有中间状态，导致反向 `B` 被迫重复执行三件昂贵的无用功：
1. **重复将 FP32 Master 权重转为 BF16**：每次 `B` 重新转换 `w13 + w2`（Qwen3.5 达 `4.83 GB` HBM 流量，耗时 `+0.64..0.71 ms`；Qwen3.8 `512E` 高达 `14.4 GB`，耗时 `+2.15 ms` 且多占 `+4.8 GiB` 显存），在 `F+B` 中更是转换了**两次**！
2. **重复执行路由位矩阵排序**（`+0.11 ms`）。
3. **完整重算一遍 `W13` Grouped GEMM**（`fc1 [TK, 2I]`：在 Q35 `98K` 上白白多算 **`+3.299 TFLOPs`（+33.3% 额外矩阵乘算力）** 并多写 `1.61 GB` HBM，净亏 **`+2.45..2.65 ms`**）！

切换到 `sm100_swiglu_moe_forward_with_state` 与 `sm100_swiglu_moe_backward_from_state` 后，前向产出的 `(fc1, cu, rows, inverse, sorted_scores)` 与转换好的 BF16 线权重直接移交反向，**实现零 `W13` 重算、零重复排序、零二次权重转换**！

#### （二）闭式显存最优反向 GEMM 调度序 + 即时状态释放（Mid-Backward Release）
MoE 反向包含 4 个核心重计算步：
- **Step 1 (`W2 dgrad` + 融合 `dSwiGLU` Epilogue)**：输入保存的 `fc1 [TK, 2I]`、梯度 `dy` 与 `w2_b`，一次性在 QuACK Epilogue（`_epi_dswiglu_full`，采用 `packed_cd_b16x2` 双半精度打包、`ColVecLoad("score")` 加载路由权重、`ColVecReduce("dscore", scaled=True)` 归约路由梯度 `droute`）中同时产出 **`dFC1 [TK, 2I]`**、加权激活 **`postact [TK, I]`** 与 **`droute [TK]`**！
  - **关键点**：Step 1 一结束，前向保存的庞大张量 **`fc1` 和 `w2_b` 生命期立即终结**！当传入 `release_state=True` 时，当场清空引用，让 PyTorch 缓存分配器在下一步立刻原地复用这块数 GiB 的显存池！
- **Step 2 & Step 3 的闭式峰值博弈（先算 `dW2` 还是先算 `dx`？）**：
  - 算 `dW2`（`postact^T @ dy_gathered`）需要分配 `dw2` 输出缓冲，但算完即可**立即释放 `postact [TK, I]`**；
  - 算 `dx`（`dFC1 @ w13_b` + `sm100_gather_combine`）需要分配 `dx_sorted / dx`，算完即可**立即释放 `w13_b`**；
  - 最后算 `dW13`（`dFC1^T @ x_gathered`，采用 `A_idx` 索引收集避免物化 `[TK, H]` 展开输入，算完释放 `dFC1`）。
  - 我们在 `common/moe/sm100_swiglu_backward.py` 中推导出**闭式显存最优判据**：
    $$\text{若 } \text{bytes}(\text{postact}) \ge \text{bytes}(\text{dW2}) \implies \text{执行 } \mathbf{dW2 \rightarrow dx \rightarrow dW13}\text{；否则执行 } \mathbf{dx \rightarrow dW2 \rightarrow dW13}$$
  - 在长序列（如 `T=98,304` Q35 或 `T=65,536` Q38）下，`postact [TK, I]` 体积远超专家权重梯度 `dW2`，优先执行 `dW2` 并立即释放 `postact`，使得 `postact` 绝不会与 `dx` 缓冲同时存活！

```mermaid
flowchart TD
    S0["前向保存状态 State: fc1 [TK, 2I] + w13_b + w2_b + (cu, rows, inverse, scores)"] --> Step1["Step 1: QuACK W2 dgrad + 融合 dSwiGLU Epilogue (ColVecLoad/Reduce)"]
    Step1 --> Free1["立即释放 fc1 与 w2_b (release_state=True, 回收数 GiB 显存池)"]
    Free1 --> Cond{"闭式显存判据: bytes(postact) >= bytes(dW2) ?"}
    Cond -- "是 (大 T 序列常态)" --> BranchA["先算 A_idx dW2 -> 立即释放 postact [TK, I] -> 再算 dx (释放 w13_b)"]
    Cond -- "否 (极小 T 权重主导)" --> BranchB["先算 dx -> 立即释放 w13_b -> 再算 A_idx dW2 (释放 postact)"]
    BranchA --> Step4["Step 4: Warp-Specialized 2-CTA Pingpong A_idx dW13 -> 释放 dFC1"]
    BranchB --> Step4
```

配合针对大 `T` `A_idx` 权重梯度校准的 **2-CTA Warp-Specialized Pingpong 调度**（`dw13` 在 `T > 8192` 使用 `(256, 256, pingpong=True, cluster_m=2)` 净省 `-0.55 ms`；Q38 `dSwiGLU` Epilogue 在 `8K` 使用 `(256, 256, cluster_m=2)` 从 `1.104 ms` 压至 `0.745 ms`，快 `1.48x`），性能与显存双双实现逆转！

### 2.4 实测硬核收益汇总（MoE 家族）

- **Qwen3.5 MoE (`256E/top-8`, `60` 单元 vs SonicMoE `sonic` & `sonicpub`, `qwen35_moe` L0 ABBA 记录)**：
  - **双门禁通过率：`60 / 60 (100.0%)` 延迟 + 显存 + Graph 精确性大满贯！**
  - **Decode (`B=1, 8, 128`)**：延迟比 **`0.4124x – 0.73x`**（快 `1.37x – 2.42x`）；
  - **`T = 98,304` 反向 `B`**：从优化前的 `12.25–13.32 ms` 骤降至 **`8.72 – 9.36 ms`** vs SonicMoE `9.04 – 9.51 ms`（比值 **`0.8258x – 0.9843x`**，单层净省 **`~3.5 ms`**）；
  - **`T = 98,304` 前反向 `F+B` 峰值显存**：从高于基线逆转为 **`11,151 MiB` vs SonicMoE `14,610 MiB`（比值 `0.7503x – 0.7632x`，单层净省 `-3,459 MiB` / `-3.46 GiB`）**！
- **Qwen3.8 MoE (`512E/top-10` 单趟 EP4 树, `76` 单元 vs SonicMoE, `qwen38_moe` L0 ABBA 记录)**：
  - **峰值显存 `76 / 76 (100.0%)` 全过**：在 `T = 65,536` `F+B` 下峰值显存仅 **`20,972 MiB` vs SonicMoE `27,695 MiB`（比值 `0.7502x`，单层净省 `-6,723 MiB` / `-6.72 GiB`）**；`B` 峰值显存净省 `-2,400 MiB`（`15/16 = 93.8%` 延迟达标，`0.8629x–1.0314x`）；Decode `12/12` 达 **`0.42x – 0.77x`**（剩余 `8K/65K` `F` 的 `+0.13..1.0 ms` 来自 SonicMoE 未做的 4 叶 EP4 确定性树归约物理保底成本）。
- **Gemma 4 `tier="full"` 全矩阵（见 [`docs/benchmarks/gemma4/kernel.md`](benchmarks/gemma4/kernel.md)）**：
  - `gemma4_moe` vs SonicMoE：**`156 / 156 (100.00%) <= 1.00`**（比值 `0.3688x / 0.9716x / 1.0120x`，Decode `M=1` 达 `0.3775x`）；
  - `gemma4_moe_infer` vs FlashInfer `cutlass_fused_moe`：**`36 / 36 (100.00%) <= 1.00`**（比值 `0.5180x / 0.8077x / 0.9974x`）。

---

## 第 3 章 — Full & Sliding-Window Attention（`gemma4/attention/fa4/`, `qwen35/fa4/`, `decode_sm100.py`）

核心源码：
- Gemma 4 Global (`D=512`) 前向、Decode 与 2-CTA 反向：[`gemma4/attention/fa4/producer.py`](../src/invariant_kernel/kernels/gemma4/attention/fa4/producer.py)、[`gemma4/attention/fa4/decode_sm100.py`](../src/invariant_kernel/kernels/gemma4/attention/fa4/decode_sm100.py)、[`gemma4/attention/bwd_sm100.py`](../src/invariant_kernel/kernels/gemma4/attention/bwd_sm100.py)
- Gemma 4 Sliding-Window (`D=256, W=1024`) 前反向与 Decode：[`gemma4/swa/fa4.py`](../src/invariant_kernel/kernels/gemma4/swa/fa4.py)、[`gemma4/swa/backward_cute.py`](../src/invariant_kernel/kernels/gemma4/swa/backward_cute.py)、[`gemma4/swa/decode_sm100.py`](../src/invariant_kernel/kernels/gemma4/swa/decode_sm100.py)、[`gemma4/swa/triton.py`](../src/invariant_kernel/kernels/gemma4/swa/triton.py)
- Qwen3.5 (`D=256`) SM100 Decode、Runtime 与门控反向：[`qwen35/fa4/decode_sm100.py`](../src/invariant_kernel/kernels/qwen35/fa4/decode_sm100.py#L44-L120)、[`qwen35/fa4/runtime.py`](../src/invariant_kernel/kernels/qwen35/fa4/runtime.py)、[`transformers/qwen3_5/attention_backward.py`](../src/invariant_kernel/integrations/transformers/qwen3_5/attention_backward.py)

### 3.1 固定区域 `R=512 / R=128` + `ordered_merge`：如何用 Virtual Split 实现零开销 `P == D == F`？

在线 Softmax（Online Softmax）对分块边界极其敏感：如果 Decode 按 KV 长度动态均分 Split-KV（例如 1000 个 Token 分 4 块各 250，1001 个 Token 分 4 块变为 251），每次重缩放因子 $\exp(m_{\text{old}} - m_{\text{new}})$ 的产生位置都会漂移，导致 Prefill（不分块单链递推）与 Decode 输出无法逐位对齐。

我们的注意力算术契约（[`docs/implementation/attention.md`](implementation/attention.md#L31-L58)）固定如下：
1. **原点锁定的逻辑区域（Origin-Zero Logical Regions）**：从逻辑位置 `0` 起，Global Attention 固定以 **`R = 512`** 切分 KV 区域（Gemma 4 段内 `KV_tile = 32`、Qwen3.5 段内 `KV_tile = 64`），Gemma 4 SWA (`W=1024`) 固定以 **`R = 128`**（`KV_tile = 32`）切分区域。
2. **段内降序、段间升序合并**：每个区域内部按固定 Tile 步长产生正规化的 FP32 部分输出 $O^{(r)}$ 与自然对数 $\text{LSE}^{(r)}$；跨区域按 $r = 0, 1, \dots$ 升序执行固定 `ordered_merge` 递推。
3. **Prefill/Train 的 Virtual Split vs Decode 的 Real Split**：
   - 在 `P` 与 `F` 中，单个 Producer CTA 在每算完一个逻辑区域（例如 16 个 `KV=32` Tile 凑满 `R=512`）时，直接在 TMEM/寄存器中将该区域正规化，并调用与 `ordered_merge` **逐条指令一致**的递推式折叠进片上前缀 `G_tmem` / 寄存器缓冲——**彻底砍掉了旧版 Split-Prefill 的数 GiB 全局 Partial 缓冲与独立 Merge Kernel**！
   - 在 `D` (`Q=1`) 中，若有效 KV 仅跨单个区域（或小前缀 `fold_prefix` 块），`Sm100Decode` 直接在单内核内折叠输出；多区域时由各 Producer CTA 并行写出 Partial（通过波次均衡 `select_decode_nc` 消除质数分片 `nc->1` 塌缩），再通过开启 PDL (`--fmad=false`) 的 `launch_phase_merge_fast` 顺序归约。两者加上 PTX 内联汇编（`_add_rn`, `_sub_rn`, `_mul_rn`, `_fma_rn`, `_ex2_noftz`）锁死舍入，达成跨 Paged Rollout、Decode 与 Contiguous Training 的 **`0-ULP` 全等**（包括纯因果掩码、Ragged `seqused_k` 尾块与含 `NaN` 的未用页槽位，详见 [`docs/implementation/attention.md`](implementation/attention.md)）。

### 3.2 Gemma 4 Global Attention (`D=512`) 的 SM100 512 列 TMEM 物理极限与破局

Stock FlashAttention-4 (`4.0.0b19`) 在 B200 上遇到 `head_dim = 512` 会直接触发内部 **TMEM 列容量断言失败（AssertionError）** 而拒绝运行；PyTorch SDPA 被迫回退到极慢的 `EFFICIENT_ATTENTION`（在 `L=262K` 上单次 `F+B` 耗时高达 `60.01 s`！）。

为什么 `D=512` 在 SM100 上如此棘手？**做一道精确的 B200 片上资源算术题**（详见 `global-attn` 硬件屋脊线审计）：
- **前向 `2× PV256` 切片必然性**：SM100 每个 SM 的 TMEM 物理宽度严格只有 **`512` 个 FP32 列（`256 KB`）**。如果要单趟做完 `PV512`，仅输出累加器 `O` 就要占满全部 `512` 列，根本放不下双缓冲的注意力分数 `S/P` (`2 × 64 = 128` 列) 和虚拟分裂前缀 `G_tmem` (`256` 列)，总需求高达 **`896 > 512` 列**！
  - **解法**：前向拆为两个 `PV256` Producer 切片：TMEM 精确分配为 `2×64 (S/P, qk_n_factor=2) + 256 (O_slice) + 128 (G_tmem 前半；后 128 列驻留在 200-reg 修正 Warpgroup 寄存器中) = 512 / 512 列（100% 满载零溢出）`！虽然双切片物理上需执行 `2× QK512 + 2× PV256 = 3.0 HLLD` UMMA FLOPs（对应逻辑 `2.0 HLLD`，理论上限为 `D=256` 的 $2/3 = 66.7\%$），但配合 `Persistent2CtaLPTScheduler`（最长处理时间优先调度消除因果三角负载不均），实测冷 L2 前向算力高达 **`779.4 – 795.2 TFLOP/s`（达到 `D=512` SM100 硬件物理上限的 `90.1% – 98.7%`）**！而在 Decode 中，`Sm100Decode` 仅计算**一次** `QK512` 即同时写回两个 `PV256` 切片，避免重复读取 K Cache。
- **反向 `gemma4/attention/bwd_sm100.py` 的 TMEM 时分复用与 `sStream` 环（[`gemma4/attention/bwd_sm100.py`](../src/invariant_kernel/kernels/gemma4/attention/bwd_sm100.py)）**：
  - 在 `D=256` 时，Stock FA4 的 `dKdV` 内核可以把 `dK(128) + dV(128) + S(64) + dP(64) = 384 <= 512` TMEM 列与全部 6 个操作数 Tile (`224 <= 227 KB` SMEM) 全部常驻片上。
  - 到了 `D=512`（2-CTA 分片后每 CTA 仍需 `dV(256) + dK(256) + S(64) + dP(64) = 640 > 512` TMEM 列，超出 **128 列**；全操作数驻留需 `416 > 227 KB` SMEM，超出 **189 KB**）！
  - **解法**：`Sm100D512BackwardDKDVFastKernel`（`226 KB` SMEM，`512/512` TMEM 列）采用两项精妙的硬件复用：
    1. **TMEM `[384, 512)` 区间时分复用（Time-Multiplexing）**：每步 Q 循环先用 `[384, 512)` 存放 `(S[64], dP[64])`，算完 `dS` 后通过 `Ld32x32b(32)×2` 将 `dK_lo[128]` 排空累加至通用寄存器 `r_acc_dK0/1`（64 条 `FADD`），无缝复用于下一轮 UMMA；
    2. **单 `64 KB sStream` 四级环形流**：由于 2-CTA UMMA 在算 `KQ/VdO` 时沿 `N=Q` 分片 B 操作数，而在算 `PdO/dSQ` 时沿 `N=D` 分片 B 操作数，我们通过单一 `64 KB` 动态流环分阶段流式泵入 `(Q, dO, dOT, QT)`。
  - **实测战果**：在 `L=32,768` 冷 L2 下，`dQ` 达 `926.1` 物理 UMMA TF/s，`dKdV` 达 `600.3` 物理 UMMA TF/s，端到端反向 `B` 达到 **`504.9 – 508.0 TFLOP/s`（达 `D=512` 硬件理论天花板 `~535 TF/s` 的 `93.6% – 94.1%`）**！在 `L=262,144` 上，`F+B` 从 PyTorch SDPA 的 `60.01 s` 暴降至 **`7.65 s`（`0.1276x`，提速 `7.84x`）**！

### 3.3 Gemma 4 SWA `V3f_g48_kb16`：2-CTA 跨步交错流水与 TMEM Permit 早期释放

在 Gemma 4 25 层滑动窗口注意力（`D=256, W=1024, KV=32, R=128`）中：
- **前向 `gemma4/swa/fa4.py` (`V3f_g48_kb16`)**：采用 **2-CTA Warp-Specialized 持久化架构**，配置 **7 级统一 `sKV` 环形缓冲（`112 KB/CTA`）**，将 `PV` 沿 `D=256` 拆分为 `PV_lo(128)` 与 `PV_hi(128)` 交给两个独立的修正 Warpgroup 并行处理；在时间轴上将 **`QK(t+2)` 精确插空调度在 `PV_hi(0)` 与 `PV_lo(1)` 之间**，并在 `LDTM` 读出注意力分数后立即释放 `pipeline_s`。锁死 `kb_split=16` 与 `g_reg_len=48`（其余 16 个 float 放入 `sO_epilog`），实现热点循环零寄存器溢出（`STACK:32 STL=16 LDL=16`），训练前向冷 L2 冲上 **`704.7 TFLOP/s`**，配合 `gemma4/swa/backward_cute.py`（`517.3 TFLOP/s`），`30/30` 个训练单元相对 `torch.compile(flex_attention)` 取得 **`100% <= 1.00`（`0.3199x – 0.4780x`）**！
- **Decode `gemma4/swa/decode_sm100.py` 的 TMEM Permit 并发翻倍技巧**：在 `_DecodeSwaSm100` 中，每个 CTA 仅需分配 `32` 列 TMEM；但若不在 `tm.allocate(32)` 后**立即调用 `tm.relinquish_alloc_permit()`**，硬件会串行阻塞同一 SM 上第二个 CTA 的 TMEM 分配许可，导致驻留度掉回 1 CTA/SM！修复后稳态达成 **2 CTAs/SM**，叠加 `B=72..160` 的 `q_stages=2` 持久化预取，Decode 相对 FlashInfer `0.6.16.post3` 达成 **`40 / 43 (93.02%) <= 1.015`**。
- **Decision 0009 端到端 ROI 止损纪律**：在 SWA Rollout Prefill 上，`KV=32 / R=128` 确定性契约相比非确定性 `KV>=64` 的 FlashInfer `trtllm-gen` 存在 `1.0274x–1.2644x` 的固有重缩放密度差，但折算到全部 25 层 SWA 在 `L=16K` 仅慢 **`+1.18 ms`**、`L=64K` 仅慢 **`+3.35 ms`**，占数秒级 RL 迭代总耗时的 **`< 0.006%`**！团队据此果断锁定 `V3f_g48_kb16`（见 [`docs/optimizations/attention.md`](optimizations/attention.md)），拒绝为 `< 0.006%` 的收益破坏 `0-ULP` 契约。

### 3.4 Qwen3.5 SM100 Decode、动态工作区与单趟门控反向（`262K` 净省 `4.1 GiB`）

Qwen3.5 全局注意力（`Hq=16, Hkv=2, D=256, KV=64, R=512`）在输出端带有 **BF16 Sigmoid 门控**（$\text{out} = \text{BF16}(\text{attn}_{\text{bf16}} \times \text{BF16}(\sigma(\text{gate})))$）：
1. **SM100 `tcgen05` Paged Decode（`qwen35/fa4/decode_sm100.py`）**：将 8 个 GQA Query Head 紧密打包进 UMMA Tile，热 L2 + KV 轮转实测 `8/8` 全胜 FlashInfer `0.6.16.post3`（如 `B=1, KV=8192`: `10.87 us` vs `18.88 us` = **`0.5760x`**；`B=8, KV=8192`: `25.00 us` vs `39.12 us` = **`0.6390x`**；`B=128, KV=8192`: **`0.9529x`**），并按设备真实 HBM 与 `(batch, kv_capacity, region_size)` 动态推导工作区上限。
2. **消除 `16 GiB` Eager 门控反向与 LSE 双重转置拷贝（`D09` + `D10`）**：
   - 旧版 `transformers/qwen3_5/attention_backward.py` 用 5 个未融合的 PyTorch FP32 逐元素算子计算 Sigmoid 门控反向（`(grad * ungated, sigmoid, 1 - sigmoid, ...)`），在 `L=262,144` (`[262144, 16, 256]`) 下瞬间爆出 **`~16 GiB` 瞬态 FP32 显存**，并且每次前反向还做冗余的 `lse.transpose(0, 1).contiguous()` 拷贝！
   - 我们将其替换为单趟 Triton 内核 `_gated_attention_bwd_prep_kernel`（使用 `tl.div_rn(1.0, 1.0 + libdevice.exp(-g))`、`enable_fp_fusion=False`、`tl.int64` 寻址，在全部 `65,536` 个可能 BF16 输入值上验证 **`0-ULP` 精确匹配**）+ 零拷贝 `state[0].mT` 视图绑定。
   - **实测显存与延迟（`qwen35_attention` L0 ABBA 记录）**：在 `L=262,144` 上，`F+B` 峰值显存从优化前的 **`> 29 GiB`** 直接砍至 **`13,360 MiB`**，不仅消除了自身膨胀，还比 Stock FA4 基线（`17,456 MiB`）**反省 `-4,096 MiB`（`-4.1 GiB`，显存比 `0.765x`）**；`F_training` `262K` 显存比更是低至 **`0.428x`**！

---

## 第 4 章 — GDN 线性注意力（`kernels/gdn/`）

核心源码：
- 算术与状态机契约：[`docs/implementation/gdn.md`](implementation/gdn.md#L8-L54)
- 单次启动融合 Decode：[`gdn/cute_decode_fused.py`](../src/invariant_kernel/kernels/gdn/cute_decode_fused.py#L1-L130)
- Virtual-16 原位 BF16 状态统一 Prefill：[`gdn/cute_prefill.py`](../src/invariant_kernel/kernels/gdn/cute_prefill.py)、[`gdn/cute_recurrent.py`](../src/invariant_kernel/kernels/gdn/cute_recurrent.py)
- 单趟 `0-ULP` L2Norm 与 SM100 融合反向：[`gdn/matched_prep_gate.py`](../src/invariant_kernel/kernels/gdn/matched_prep_gate.py)、[`gdn/sm100_backward.py`](../src/invariant_kernel/kernels/gdn/sm100_backward.py#L1-L115)、[`gdn/fla_backward.py`](../src/invariant_kernel/kernels/gdn/fla_backward.py#L1-L120)

### 4.1 64-Token CPR（Chunk-Boundary Quantized Recurrent Program）数学原理与硬件边界

Gated DeltaNet（GDN，在 Qwen3.5 中占 **30/40 层** `Hk=16, Hv=32, D=128`；在 Qwen3.8 中占 **36/48 层** `Hk=16, Hv=48` / TP4 `Hk=4, Hv=12`）存在一个天然的跨阶段矛盾：
- **训练/Prefill 的分块算法（Chunked WY Representation）**：利用 $64 \times 64$ 下三角求逆（KKT Solve）与块矩阵乘并行算出跨块状态与块内输出；
- **Decode 的逐 Token 递推算法（Recurrent Step）**：每步按秩一更新 $S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^T$ 并读出 $o_t = S_t q_t$。
两者在实数域严格相等，但在有限精度浮点下，矩阵乘分块树与逐 Token 秩一累加树的舍入误差随步数不断分叉，天然无法满足 `P == D == F`！

**CPR（固定块长 $C = 64$）如何用“第三种程序”完美破局？**
设第 $i$ 个 64-Token 块的 WY 跨块状态转移算子为 $g_i$，单步可见递推算子为 $F_n$，定义：
$$E_{i+1} = g_i(E_i), \qquad R_{i,0} = Q(E_i) = \text{FP32}\big(\text{BF16}(E_i)\big)$$
$$(R_{i,j+1},\; o_{iC+j}) = F_{iC+j}(R_{i,j}), \qquad 0 \le j < 64$$

1. **跨块并行不断链**：在 Prefill 和 Training (`P`/`F`) 中，先用并行 WY 链算出所有块边界状态 $E_i$ 并快照量化为 $Q(E_i) = \text{BF16}(E_i)$，随后**每个 64-Token 块独立、完全并行地在寄存器内从 $Q(E_i)$ 出发走 64 步 $F$** 产出可见输出 $o_n$！
2. **Decode 每 64 步精确重同步（Resync）**：在 Decode (`D`) 中，每生成一个普通 Token 直接从当前 `running_state` $R_{i,j}$ 运行单步 $F$（热循环零额外开销）；仅当某个请求刚好填满第 64 个尾槽时，在产出第 64 个输出后，在 CUDA Graph 之外按至多 32 个请求、跨 30/36 层批量执行一次 $g_i(E_i) \to E_{i+1}$，并将 `running_state` 重置为 $\text{FP32}(\text{BF16}(E_{i+1}))$（均摊至每步仅 $1/64$ 次调用）。

```mermaid
flowchart LR
    subgraph ChunkChain["跨块并行 WY 边界链 (每 C=64 Tokens)"]
        E0["FP32 初始态 E_0"] -->|"WY 块转移 g_0"| E1["FP32 边界态 E_1"]
        E1 -->|"WY 块转移 g_1"| E2["FP32 边界态 E_2"]
    end

    E0 --> Q0["规范快照 Q(E_0) = FP32(BF16(E_0))"]
    E1 --> Q1["规范快照 Q(E_1) = FP32(BF16(E_1))"]
    E2 --> Q2["规范快照 Q(E_2) = FP32(BF16(E_2))"]

    subgraph Rec0["Chunk 0 并行片上递推 (CTA 0)"]
        Q0 --> F0["64 步寄存器递推 F_0..F_63 -> 产出 o_0..o_63 (丢弃自然末态 R_0,64)"]
    end

    subgraph Rec1["Chunk 1 并行片上递推 (CTA 1)"]
        Q1 --> F1["64 步寄存器递推 F_64..F_127 -> 产出 o_64..o_127 (Decode 在第 64 步触发 Resync 对齐 Q1)"]
    end
```

### 4.2 前向、Decode 与第一代原生 GQA 反向（从 Decode 显存省 `99.6%` 到 `16K` 双基线 ABBA 对照）

1. **单次启动融合 SM100 CuTe Decode + CPR 尾环追加（[`gdn/cute_decode_fused.py`](../src/invariant_kernel/kernels/gdn/cute_decode_fused.py#L40-L130)）**：
   - **旧版瓶颈**：Decode 每步先启动 Triton `split_append` 将打包的 `y [N, 2*H*128 + HV*128]` 切分物化出 **5 个独立中间张量 `q, k, v, ao, bo`** 并追加进 CPR 64-Token 尾环，再启动第二个 CuTe 递推内核。
   - **融合机制**：单个 CuTe 内核（128 线程，纯寄存器算术、**零 SMEM 算术交换、零 CTA Barrier**，`BV=64` 时仅占 **72 寄存器/线程**；动态按 `N*HV <= 256` 切换 `BV=32/64`）直接以跨步视图读取 `y`；仅由每个请求的 `i_nh_tile == 0` 首块通过 128-bit 向量拷贝无竞争地将 `k, v, g, b` 追加进 CPR 尾环，所有 CTA 同时执行 16-lane 子组寄存器状态更新！
   - **实测战果**：中间张量分配降至 **`0.00 MiB`**！在标准隔离子进程 ABBA 基准（`conc=8`）中，仅需 **`0.06 MiB` vs 基线 `16.19 MiB`（峰值显存比 `0.0039x`，立省 `99.6%` / 256 倍；在 `N=128` 上为 `1.00 vs 259.00 MiB`）**，延迟达 **`8.27 us` vs FLA `17.86 us`（`0.4577x`）** 与 **`8.26 us` vs vLLM `20.18 us`（`0.4179x`）**，在 Q38 `N=8,128` 达 **`0.314x – 0.742x`**！
2. **Virtual-16 原位 BF16 状态统一 Prefill + Qwen3.8 `HV=48` `262K` 64 位寻址修复（[`gdn/cute_prefill.py`](../src/invariant_kernel/kernels/gdn/cute_prefill.py)）**：
   - 将原 FP32 与 BF16 两套重复的 CuTe Prefill 内核收敛至统一的 `bf16_entry_state: Constexpr[bool]` 参数化内核（旧 `gdn_cute_prefill_bf16_state.py` 兼容垫片已在预发布历史中退役），采用每 8-lane 组 4 行指令级并行（ILP=4）与 128-bit 合并 SMEM `s_v` 向量读写 + `unroll=2`；通过原位读取 BF16 边界快照（消除了 `8.00 GiB` 的 FP32 `build_pool` 分配）并在 `chunk_gated_delta_rule_fwd_h` 中设置 `save_new_value=False`，将 `262K` `F_inference` 显存压至 **`0.6656x – 0.739x`**，将 `262K` `F_training` 显存压至 **Q35 `0.4756x` (`10,288 vs 21,632 MiB`)** 与 **Q38 `0.4598x` (`14,920 vs 32,448 MiB`，单算子净省 `-17.12 GiB`！)**。
   - **关键 `262K` 崩溃修复**：在 Qwen3.8 训练态（`HV=48`，`4096` 个块）下，状态偏移 `4095 × 48 × 16384 = 3.22 × 10^9 > 2^31 - 1` 触发有符号 `Int32` 溢出（`cudaErrorIllegalAddress`），通过显式 `(state_t.iterator + cutlass.Int64(h_off64)).align(16)` 彻底根治。
3. **单趟 `0-ULP` Triton L2-Norm（`gdn/matched_prep_gate.py`）与激活无关 `rstd` 重算（`D08`）**：
   - 将原本 3 次启动、带 `2.00 GiB` FP32 平方工作区的 L2 归一化替换为单趟 `_l2_norm_d128_1pass_kernel`（`tl.int64` 偏移，`0.00 MiB` 瞬态显存）：在 `262K` 上耗时从 `4,715 us` 暴降至 **`474 us`（提速 `10.0x`）**！
   - 在 Qwen3.8 GDN Sigmoid Gated-Norm 反向（`transformers/qwen3_8/native_backward.py`）中接入 `native_gated_rms_rstd`，省去 `3.00 GiB` 的无用前向 `y` 写回与 `3.00 GiB` 的 `gate` 读取，`262K` 反向耗时从 `4.81 ms` 降至 **`3.70 ms` (`0.769x`)**。
4. **第一代零 `repeat_interleave` 原生 GQA FLA 反向（`gdn/fla_backward.py`）与升级前 `16K` 双基线 ABBA 对照**：
   - 第一代升级首先移除了 PyTorch Autograd 的 `repeat_interleave` 2×/3× 头复制与 `106 GiB` Eager FP32 回退（在 Q35 `262K B` 将峰值显存从 `46.37 GiB` 压至 `35.04 GiB` [`-11.06 GiB`]，耗时从 `93.54 ms` 降至 `60.58 ms`）。随后我们将开源 SOTA **`QwenLM/FlashQLA 0.1.3` (`@a14dbf34`, `tilelang==0.1.15`, 原生 GVA + `auto_cp=True`)** 接入独立虚拟环境 `[env.flashqla]`，在 `L=16,384` 与 `Decode c=8` 上对第一代候选进行了严苛的隔离子进程 ABBA 实测（`q35_gdn/report.md`、`q38_gdn/report.md`，`14/14` 单元完成）：

| 模型 / 实例 | 模式与阶段 | 对标基线 | 升级前候选 (us) | 基线 (us) | 延迟比 `[95% CI]` | 峰值显存 候选 / 基线 (MiB) | 保真度 (`cos` min) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`qwen35 / scan`** | `F_inference` **Decode `c=8`** | `fla_gdn` / `vllm_gdn` | **`8.27` / `8.26`** | `17.86 / 20.18` | **`0.4577` / `0.4179`** | **`0.06 / 16.19` (`0.0039x`)** | `1.000000` |
| **`qwen35 / scan`** | `F_inference` Prefill `16K` | `fla_gdn` | `3039.58` | `1299.60` | `2.3401 [2.3329, 2.3474]` | **`907.0 / 1224.0` (`0.7410x`)** | `0.999988` |
| **`qwen35 / scan`** | `F_inference` Prefill `16K` | `flash_qla_gdn` | `3037.75` | `712.37` | `4.2643 [4.2612, 4.2675]` | `907.0 / 596.0` (`1.5218x`) | `0.999988` |
| **`qwen35 / scan`** | `B` Prefill `16K` *(旧 FLA 链)* | `fla_gdn` / `flash_qla_gdn` | `3754.3 / 3759.1` | `3603.9 / 1094.5` | `1.0424` / `3.4351` | `2060 / 2126` (`0.969x`) \| `/ 1084` (`1.900x`) | `0.999952` |
| **`qwen35 / scan`** | `F+B` Prefill `16K` *(旧 FLA 链)* | `fla_gdn` / `flash_qla_gdn` | `6937.2 / 6937.6` | `5232.1 / 1798.6` | `1.3259` / `3.8550` | `2188 / 2254` (`0.971x`) \| `/ 1212` (`1.805x`) | `0.999952` |
| **`qwen38 / scan_rollout_tp4`** | `F_inference` Prefill `16K` | `fla_gdn` / `flash_qla_gdn` | `1419.0 / 1419.0` | `756.56 / 375.09` | `1.8757` / `3.7812` | **`316.1 / 426.8` (`0.741x`)** \| `/ 197.2` (`1.603x`) | `0.999987` |
| **`qwen38 / scan_train`** | `B` Prefill `16K` *(旧 FLA 链)* | `fla_gdn` / `flash_qla_gdn` | `5290.2 / 5295.9` | `5197.1 / 1463.9` | `1.0180` / `3.6179` | `2865 / 3189` (`0.898x`) \| `/ 1484` (`1.931x`) | `0.999978` |
| **`qwen38 / scan_train`** | `F+B` Prefill `16K` *(旧 FLA 链)* | `fla_gdn` / `flash_qla_gdn` | `9854.2 / 9859.1` | `7402.6 / 2378.8` | `1.3311` / `4.1445` | `3057 / 3381` (`0.904x`) \| `/ 1676` (`1.824x`) | `0.999978` |

### 4.3 第二代突破：SM100 原生 `auto_cp` 融合反向（`gdn/sm100_backward.py`，`1K..262K` 全线击败 FLA 且显存砍半）

上表暴露了第一代 `gdn/fla_backward.py` 的两大瓶颈：(1) 在单条长序列 `B=1` 下，串行跨块扫描仅启动 `B × HV`（`32` 或 `48`）个线程块，使 **B200 的 148 个 SM 有 $68\%\text{–}78\%$ 闲置**；(2) 16 次串联启动（`kkt` + `solve_tril` + `recompute_w_u` + `bwd_dhu` + `bwd_dv_local` + `bwd_dkwg`）反复在 HBM 上物化 `dh, w, u, v_new, dw, dk2`。为此我们构建了纯自包含、**零 `tilelang` 外部依赖**的 [`gdn/sm100_backward.py`](../src/invariant_kernel/kernels/gdn/sm100_backward.py#L4-L115)：

1. **对角共轭无门控 KKT 求逆（Diagonal-Conjugation Ungated KKT Inverse）**：将含衰减的下三角求逆分解为前后对角标量缩放，直接求无门控矩阵 $A_r = \big(I + \text{StrictLower}(\text{diag}(\beta) K K^T)\big)^{-1}$，并在 GQA 头组（`REP = HV // Hg`）内共享一次 $K K^T$，每 64-Token 块直接省去 **`4,096` 次 SFU `exp` 指令**并消除 `1.5 GiB` 的 `torch.zeros` 清零！
2. **波次对齐的 148-SM 卡内分块并行（`plan_intra_cp_bwd`，仅限反向）**：当序列块数 `max_c >= 32` 且解析波次收益模型预测加速 `>= 7%` 时，按 B200 **148 个 SM** 的整数波次将单条长序列切分为多个卡内子段并发扫描：快衰减头利用门控阈值（`_WARMUP_THRESHOLD = -10.0`）双向热身快速收敛，慢衰减头通过精确仿射转移对 $(M_p, h_p)$ 跨段补偿（计划表通过 CPU 元组键 `_CP_PLAN_CACHE` 缓存，100% 兼容变输入 CUDA Graph 重放）。
3. **片上单核逆向融合扫描（`_fused_gdr_bwd_kernel`）+ 零原子加确定性归约**：将 `dSt [128, 128]` FP32 全程锁在寄存器中，由 BF16 块状态 `h [NT, HV, 128, 128]` 与 $A_r$ 当场片上重算 $U, W, V'$，**彻底从 HBM 抹除 `dh`（`8–12 GiB`）、`w`、`u`、`v_new`、`dw`、`dk2` 六大中间张量**，并以零 `atomicAdd` 分块逆向前缀和完成 GQA 与门控梯度归约！

**B200 Cold-L2（`256 MiB` 冲刷）`1K .. 262K` 全包络实测战果**（双基线同机 ABBA 对照）：
- **对标 `fla_gdn`**：**`B`（纯反向）在 Qwen3.5 与 Qwen3.8 全部 `10/10` 个长度单元上 `100%` 反超基线（`0.5413x – 0.9550x`），同时峰值显存直接腰斩（省 `-45% ~ -52%`）**！在 `262K` 上，Q35 `B` 从 `57.38 ms / 34,048 MiB` 降至 **`43.20 ms / 17,732 MiB`（`0.7529x` 延迟，`0.5208x` 显存，单算子净省 `-15.93 GiB`！）**；Q38 `B` 从 `84.15 ms / 51,072 MiB` 降至 **`64.79 ms / 24,534 MiB`（`0.7699x` 延迟，`0.4804x` 显存，净省 `-25.92 GiB`！）**。
- **对标 `flash_qla_gdn`（`TileLang` SM100 融合核）**：在 `1K` 短序列上 `B` 与 `F+B` **全面快于 FlashQLA**（Q35 `B: 0.5849x`, `F+B: 0.6599x`；Q38 `B: 0.6289x`, `F+B: 0.7662x`）；在 **`1K..262K` 全部 `10/10` 个 `F+B` 单元上峰值显存均低于 FlashQLA（`0.6802x – 0.9568x`，`262K` 省 `~1.0 GiB`）**；且 `16K..262K` `B` 延迟比从升级前的 `3.44x–3.62x` 大幅收窄至 **`2.3051x – 3.1627x`**！

| 模型 (`Hg/Hv`) | 长度 `T` | 模式 | 候选耗时 (ms) | vs `fla_gdn` 延迟比 (基线 ms) | vs `fla_gdn` 显存比 (候选/基线 MiB) | vs `flash_qla` 延迟比 (基线 ms) | vs `flash_qla` 显存比 (候选/基线 MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen35` (`16/32`)** | `1K` | `F_inf` / `B` / `F+B` | `0.54` / `0.59` / `1.27` | **`0.7985x`** / **`0.5413x`** (`1.09`) / **`0.7032x`** | **`0.126x`** / **`0.516x`** / **`0.456x`** (`61/133`) | **`0.9855x`** / **`0.5849x`** (`1.01`) / **`0.6599x`** | `1.645x` / **`0.950x`** / **`0.680x`** (`61/89`) |
| **`qwen35` (`16/32`)** | `16K` | `F_inf` / `B` / `F+B` | `3.01` / `3.06` / `6.10` | `2.3004x` / **`0.8271x`** (`3.70`) / `1.2027x` | **`0.664x`** / **`0.533x`** (`1135/2128`) / **`0.473x`** | `3.4311x` / `2.3051x` (`1.34`) / `2.6345x` | `1.897x` / `1.152x` / **`0.922x`** (`1005/1091`) |
| **`qwen35` (`16/32`)** | `64K` | `F_inf` / `B` / `F+B` | `11.42` / `10.95` / `22.41` | `2.7213x` / **`0.7569x`** (`14.47`) / `1.1351x` | **`0.665x`** / **`0.521x`** (`4432/8512`) / **`0.460x`** | `4.7220x` / `2.7676x` (`3.97`) / `3.5243x` | `1.934x` / `1.142x` / **`0.929x`** (`3912/4212`) |
| **`qwen35` (`16/32`)** | **`262K`** | `F_train` / `B` / `F+B` | `45.57` / **`43.20`** / `88.72` | `2.1407x` / **`0.7529x`** (`57.38`) / `1.1290x` | **`0.476x`** / **`0.521x`** (`17732/34048`) / **`0.460x`** | `5.2239x` / `2.9764x` (`14.50`) / `3.8634x` | `1.954x` / `1.147x` / **`0.937x`** (`15652/16698`) |
| **`qwen38_tp4` (`4/12`)** | `1K / 16K / 262K` | `F_inference` | `0.48` / `1.53` / `20.75` | **`0.7062x`** / `1.4843x` / `1.8622x` (`11.14`) | **`0.054x`** / **`0.673x`** / **`0.674x`** (`3731/5537`) | **`0.9122x`** / `2.2999x` / `6.7974x` (`3.06`) | `1.851x` / `1.995x` / `2.179x` |
| **`qwen38_tp1` (`16/48`)** | `1K` | `F_train` / `B` / `F+B` | `0.67` / `0.64` / `1.28` | **`0.9938x`** / **`0.6021x`** (`1.06`) / **`0.7254x`** | **`0.152x`** / **`0.476x`** / **`0.435x`** (`87/199`) | `1.1445x` / **`0.6289x`** (`1.03`) / **`0.7662x`** | `1.788x` / `1.098x` / **`0.928x`** (`87/93`) |
| **`qwen38_tp1` (`16/48`)** | `16K` | `F_train` / `B` / `F+B` | `4.35` / `4.17` / `8.52` | `2.3133x` / **`0.7888x`** (`5.28`) / `1.1986x` | **`0.460x`** / **`0.482x`** (`1538/3192`) / **`0.441x`** | `4.1402x` / `2.4553x` (`1.72`) / `3.2522x` | `2.086x` / `1.128x` / **`0.941x`** (`1407/1494`) |
| **`qwen38_tp1` (`16/48`)** | **`262K`** | `F_train` / `B` / `F+B` | `67.22` / **`64.79`** / `131.56` | `2.2825x` / **`0.7699x`** (`84.15`) / `1.1594x` | **`0.460x`** / **`0.480x`** (`24534/51072`) / **`0.440x`** | `5.8653x` / `3.1627x` (`20.50`) / `4.0891x` | `2.185x` / `1.134x` / **`0.957x`** (`22438/23450`) |

### 4.4 深度剖析：为什么 GDN（尤其是 Forward）没有追上 FLA 与 FlashQLA 基线？

细读 4.3 节的成绩单会发现一个极其鲜明的现象：**我们在 Decode (`c=8`) 上比 FLA 快 2.2 倍（`0.4577x`）、显存省 256 倍（`0.0039x`），在 Backward (`B`) 上全线击败 FLA（`0.5413x – 0.9550x`，`262K` 峰值显存省 `-48% ~ -52%`），唯独在长序列 Prefill / Training Forward (`16K..262K`) 上比 FLA 慢 `1.48x–2.99x`、比 FlashQLA 慢 `2.30x–6.80x`。** 这并非代码未调优，而是由 **B200 硬件算力层级、非线性量化代数以及有状态递推物理拓扑** 共同决定的三重硬性物理机制：

```mermaid
flowchart TD
    subgraph SoftmaxAttn["第 3 章: 无状态 Softmax Attention (0-ULP 与 Tensor Core 兼得)"]
        SA1["任意 R=512 KV 区域独立走 tcgen05 Tensor Core (~2,250 TF/s)"] --> SA2["段间无 [D,D] 状态矩阵! 仅靠标量 (max, sum_exp) 结合律重缩放"]
        SA2 --> SA3["Virtual Split 零落盘合并 -> 既保 P==D==F 0-ULP, 又吃满 Tensor Core!"]
    end

    subgraph GDNForward["第 4 章: GDN Forward (严守 P==D==F 0-ULP 的三重物理枷锁)"]
        GF1["机制 a: Decode 单步 M=1 无法凑块 -> P/F 块内被迫锁死在 CUDA Core FP32 (~75 TF/s) 64 步串行递推"] --> GF2["机制 b: 每 64 步强制非线性截断 R_i,0 = BF16(E_i) -> 破坏 BF16(A+B)!=BF16(A)+BF16(B) 线性叠加, 禁绝前向 auto_cp"]
        GF2 --> GF3["机制 c: 有状态 128x128 矩阵 H_t 跨步传递 + CPR 双遍扫描 (Stage-1 WY 边界态 + Stage-2 64 步可见输出)"]
    end

    subgraph GDNBackward["第 4 章: GDN Backward (无前向 0-ULP 枷锁 -> 释放分段线性 auto_cp)"]
        GB1["给定前向轨迹后, 反向对上游梯度 (dO, dH) 呈分段线性!"] --> GB2["合法切分长序列铺满 148 个 B200 SM + 仿射 (M_p, h_p) 精确修正 -> 全面击败 FLA (0.54x-0.95x, 省 ~50% 显存)!"]
    end
```

1. **机制 (a) — Tensor Core（BF16/FP16 `~2,250 TFLOP/s`）vs CUDA Core（FP32 `~75 TFLOP/s`）的 30 倍算力鸿沟 + 逐 Token 串行依赖**：
   - **基线怎么跑**：FLA 与 FlashQLA 不承担跨引擎逐位相等义务，它们利用 WY 分块恒等式将 64-Token 块内输出转化为块级矩阵乘 `chunk_o`（$O_c = \text{diag}(\gamma) Q_c H_c + (Q_c K_c^T \odot M) U_c$），直接卸载到 B200 第五代 Tensor Core 上并行吞吐（BF16/FP16 稠密峰值高达 **`~2,250 TFLOP/s`**）。
   - **我们为什么不能这么做**：在 Rollout **Decode (`D`)** 阶段，自回归每次仅到达 **1 个 Token（`M=1`）**，物理上不可能拼出 `64` 行的矩阵喂给 Tensor Core，只能在 CUDA Core FP32 寄存器上按秩一更新 $R_{i,j+1} = \alpha_t R_{i,j} + \beta_t (v_t - R_{i,j} k_t) k_t^T$ 步进。为了严守 **`P == D == F` 逐比特 `0-ULP` 全等**，Prefill (`P`) 与 Training (`F`) 的块内阶段必须放弃 Tensor Core `chunk_o`，退回 **CUDA Core FP32 ALU（全卡理论峰值仅 `~75 TFLOP/s`，算力天花板相差约 30 倍！）**，且块内 `64` 个时间步存在严格的数据后向依赖，无法在块内沿时间轴并行展开！反之，一旦进入大家都无法用 `chunk_o` 凑块的 **Decode (`c=8`)** 战场，我们的纯寄存器融合核立刻以 **`8.27 us` vs FLA `17.86 us` (`0.4577x`)、`0.06 MiB` vs `16.19 MiB` (`0.0039x`)** 大幅胜出。

2. **机制 (b) — 前向非线性 `BF16(E_i)` 块边界重量化破坏 `auto_cp` 线性叠加 vs 反向分段线性性释放 `auto_cp`**：
   - **为什么反向可以开 `auto_cp` 反超 FLA？** 当固定了前向产出的状态检查点与门控序列后，**反向 VJP 关于上游梯度 $(\mathrm{d}O, \mathrm{d}H_{\text{next}})$ 是严格分段线性的仿射映射**（仅在重算边界附近有局部耦合）。因此 `gdn/sm100_backward.py` 可以放心将单条 `64K..262K` 长序列拆成数十个分区铺满 **148 个 SM**，快衰减头靠指数衰减热身自然收敛，慢衰减头靠精确仿射转移算子 $(M_p, h_p)$ 线性叠加还原真实梯度，从而实现 **`0.5413x–0.9550x` vs FLA**（注：对比使用 `TileLang` 生成底层 Warp-Specialized `tcgen05`/WGMMA C++ 模板的 `FlashQLA`，纯 Triton 实现因 `[128, 128]` FP32 寄存器占用限制了单 SM 驻留度，在 `16K..262K` `B` 上仍有 `2.31x–3.16x` 差距，但保住了 `golden` 环境零 `tilelang` 编译依赖且 `F+B` 峰值显存更低）。
   - **为什么前向绝不能开 `auto_cp`？** CPR 前向在每个 64-Token 块入口处强制执行了**非线性向偶舍入量化算子** $R_{i,0} = Q(E_i) = \text{FP32}(\text{BF16}(E_i))$！在有限精度下：
     $$\text{BF16}(A + B) \neq \text{BF16}(A) + \text{BF16}(B)$$
     这一非线性阶梯截断彻底击碎了跨子段状态的线性叠加原理！若在前向强行切分子段做 `auto_cp` 近似热身或线性补偿，只要任意一个块入口态 $E_i$ 出现 `1-ULP` 差异跨越了 `0.5` BF16 晶格边界，就会改变输出并使结果随序列长度/分区数漂移，直接违反 `0-ULP` `P == D == F` 铁律！

3. **机制 (c) — 两阶段 CPR 双遍扫描开销 vs 无状态 Softmax Attention 与有状态 RNN 递推的本质差异**：
   - **CPR 的双遍扫描税（Two-Pass Cost）**：FLA / FlashQLA 前向只需走单遍“跨块状态传递 + 块内 `chunk_o`”；而 CPR 必须执行 **Stage-1（跨块 WY 端点传递算出所有 $E_i$ 并量化为 `BF16`）+ Stage-2（启动 CuTe 核从每个 $Q(E_i)$ 重新走满 64 步串行递推发射可见 $o_t$，并丢弃块末自然态 $R_{i,64}$）**，相当于在跨块 WY 链之外多付出了一整遍 64 步递推扫描！
   - **对比第 3 章 FlashAttention 为何没有此困局**：Softmax Attention 是**无隐藏状态矩阵**的算子——不同 KV 分块内的 $QK^T$ 与 $PV$ 互不依赖历史状态，段与段之间仅通过两个标量 $(\max, \sum \exp)$ 的精确结合律在线重缩放即可合并，因此固定 `R=512` 区域后块内依然 100% 跑满 Tensor Core；而 GDN 是**有状态矩阵递推**（$H_t = \alpha_t H_{t-1} + \beta_t (v_t - H_{t-1} k_t) k_t^T$），每一步的纠错项 $-H_{t-1} k_t$ 都必须读取前一步刚更新完的 **`128 × 128` 状态矩阵 $H$**（在寄存器、SMEM 与 HBM 间实打实传递），没有任何标量重缩放捷径能抹平“Tensor Core 分块矩阵树”与“单步秩一递推树”之间的浮点非结合律鸿沟！

---

## 第 5 章 — Qwen3.8 稀疏注意力 `QSA` 与超连接 `Gated Residual`（`qwen38/qsa/`, `qwen38/gr/`）

核心源码：
- QSA 选择器、平局修复与连续前向：[`qwen38/qsa/qsa.py`](../src/invariant_kernel/kernels/qwen38/qsa/qsa.py)、[`qwen38/qsa/topk.py`](../src/invariant_kernel/kernels/qwen38/qsa/topk.py)、[`qwen38/qsa/contiguous.py`](../src/invariant_kernel/kernels/qwen38/qsa/contiguous.py)
- SM100 `tcgen05` QSA 前向与零 Carrier `D=256` 稀疏反向：[`qwen38/qsa/cute_fwd.py`](../src/invariant_kernel/kernels/qwen38/qsa/cute_fwd.py#L107-L160)、[`qwen38/qsa/backward/_qsa_d256.py`](../src/invariant_kernel/kernels/qwen38/qsa/backward/_qsa_d256.py#L26-L150)
- 超连接四流门控残差（`GR`）与 `VirtualGemmSm100`：[`qwen38/gr/gated_residual.py`](../src/invariant_kernel/kernels/qwen38/gr/gated_residual.py#L51-L246)、[`common/linear/virtual_sm100.py`](../src/invariant_kernel/kernels/common/linear/virtual_sm100.py#L94-L120)、[`qwen38/gr/gate_pdl.py`](../src/invariant_kernel/kernels/qwen38/gr/gate_pdl.py)、[`qwen38/gr/glue.py`](../src/invariant_kernel/kernels/qwen38/gr/glue.py)

Qwen3.8 (48 层：`36` 层 GDN + `12` 层 QSA) 引入了两个全新架构组件：**Top-2048 块稀疏注意力（Query-Selected Sparse Attention，`QSA`）** 与 **贯穿全网 100 个位点的四流超连接门控残差（4-Stream Hyper-Connections `Gated Residual`）**。

### 5.1 Qwen3.8 `QSA`：确定性平局修复、Split+PDL 前向与零 Carrier `D=256` SM100 稀疏反向

每个 QSA 层拥有 4 个 `D=128` 的 Indexer 头，对历史完整的 4-Token 块打分并选出至多 **512 个块（2048 个历史 Token）+ 当前未闭合的 `0..3` 个尾 Token（总计 `<= 2051` 个可见键）**，随后在 `24` 个 Query 头、`2` 个 KV 头（`12Q/1KV` GQA 组，TP4 下为 `6Q/1KV`）、`D=256` 上计算稀疏注意力。

#### 1. 路由先于算术：`cutoff repair` 与 `ROW_BLOCK=16` (`num_warps=2`) 打分加速
- **确定性平局修复（`qwen38/qsa/topk.py`）**：原生并行 Top-K 在遇到第 512 名边界出现精确相等的 BF16/FP32 分数时，会根据线程调度竞争随机挑选子集（真实 DAPO Rollout 复现过同输入结果跳变）。我们设计了 `BLOCK_CHUNK=2048` 的两遍扫描修复：严格保留所有 `score > cutoff` 的块，对 `score == cutoff` 的边界槽位按**升序逻辑块 ID** 确定性填满，随后再展开为升序 Token 索引。向量化优化后，在 `L=65,536, r=2048` 上仅耗时 **`55.21 us` vs 旧版 `470.89 us`（`0.1172x`，提速 `8.53x`）**！
- **锁死 `num_warps=2` 的 `ROW_BLOCK=16` TensorCore 打包（`qwen38/qsa/contiguous.py`）**：直接把 Triton `num_warps` 从 2 改到 4/8 会改变 `tl.dot`/`tl.sum` 的 Warp 归约树，产生高达 `3-ULP` 的打分漂移（见第 8 章）！我们保持 `num_warps=2` 不变，改为将同一请求的 **16 个相邻 Query 行打包进 TensorCore 的 N 维（`ROW_BLOCK=16`）** 复用历史块 K：在 `diff_bits == 0` (`0-ULP`) 下，`L=65,536` 全序列打分耗时从 `10,673.71 us` 骤降至 **`2,193.73 us`（提速 `4.87x`）**，连续稀疏前向整体耗时从 `84.37 ms` 降至 **`42.65 ms`（提速 `1.98x`）**！

#### 2. SM100 `QsaForwardSm100D256`：双模式 `tcgen05` + 512 线程 `LDGSTS` 零溢出流水线
在 [`qwen38/qsa/cute_fwd.py`](../src/invariant_kernel/kernels/qwen38/qsa/cute_fwd.py#L107-L160) 中，所有 `<= 2051` 个选中键被划分为固定的 `33` 个 `N_MMA = 64` 逻辑块，按行数分两档物理调度执行完全相同的逐行浮点 DAG：
- **`split_mode = True`（Decode / `rows <= 128`）**：采用 **9 Warps（4 Load + 4 Compute + 1 MMA，无需 `setmaxnreg`）**，沿 33 个稀疏块并发启动 **8-Split CTAs**，写出紧凑的 L2 驻留分片累加器，紧接着通过 **单波次 PDL Merge** 顺序归约。
- **`split_mode = False`（Prefill / Train `F`）**：将 `R_Q=16`（Rollout `6Q/1KV`）或 `R_Q=8`（Train `12Q/1KV`）个同请求相邻查询打包进 `M_MMA = 128`（`96` 个有效行），启动 **21 个工作 Warp（`REG <= 96, STACK: 0` 零本地内存溢出）**：
  - **16 个 KV-Gather Warps（512 线程）**：每步并发发出 `512 × LDGSTS.E.CG.128` 异步离散收集全部 64 个稀疏 KV 行，写入列宽填充为 `PHYS_COLS = 68`（`+4` 消除 64-way SMEM Bank 冲突）的共享内存缓冲，并用 `cp_async_wait_group(1)` 实现双缓冲隐藏 HBM 延迟；
  - **4 个 Compute Warps + 1 个 `tcgen05` MMA Warp**：在 Softmax 前提前释放 `S[2]` TMEM 槽位，将双缓冲 `O[2]` 64 列四分之一分片重缩放与 `tcgen05` QK/PV UMMA 深度重叠。

#### 3. 零 Carrier 原生 `D=256` SM100 稀疏反向（`QsaBackwardSm100D256`，彻底攻克 `262K` OOM）
QSA 训练反向曾经历过两代“内存墙”危机：
- **第一代灾难（`'replay'` 稠密掩码反向，`D02`）**：在 HF 训练中构造稠密的 `[B, 1, S, S]` 布尔选择掩码并调用稠密 `[B, 24, S, S]` 注意力反向。在 `S = 8,192` 时耗时高达 `109.89 ms`；一旦到了 `S >= 16K..32K`，试图在 178 GiB B200 上额外申请 **`+96.00 GiB`** 显存直接触发 **CUDA OOM**！
- **第二代瓶颈（`QsaDsaBridge` `D=576` Carrier 桥接）**：早期为了借用 DeepSeek DSA 风格的 `16Q / D=576` CuTe 反向内核，每次调用都将 `[S, 24, 256]` 拆成两半并零填充进新鲜分配的 **`[2*S, 16, 576]` Carrier 缓冲**——每 Token 额外消耗 `165,528 Bytes`（在 `S=32K` 白白吃掉 `~5.1 GiB`，`S=64K` 吃掉 **`~10.3 GiB`**，使反向峰值显存膨胀至基线的 **`3.67x`**），且因为 `2 * S * 9216 > 2^31 - 1`，在 **`S > 65,536` 时直接触发 32 位整数越界锁死**！

**终极解法 [`QsaBackwardSm100D256`](../src/invariant_kernel/kernels/qwen38/qsa/backward/_qsa_d256.py#L26-L150)**：
- **原生 `D=256, Dv=256` 零拷贝直通**：直接在 `[S, 24, 256]` 与 `[S, 2, 256]` 原生张量上按每个 GQA 组（`12` 个有效 Query 头，仅在 TMA 描述符与 TMEM 内虚拟补齐至 `H_TILE = 16`）运算，**Carrier 显存分配彻底归零**！
- **32-Warp 五角色专职化 + `320 / 512` 列紧凑 TMEM 映射**：
  - Warp 角色：`16 KV-Gather (40 regs)` + `4 Compute (128 regs)` + `8 dKV-Reduce (88 regs)` + `1 tcgen05 MMA (40 regs)` + `1 QdO-TMA (40 regs)` + `2 Idle`；
  - TMEM 列精确排布：`S [0:16)` + `dP [16:32)` + `dKV0 [128:256)` + `dKV1 [256:384)` + `dQ0 [384:400)` + `dQ1 [400:416)`，总占用仅 **`320 <= 512` 列**，全路径 64 位 `Int64` 指针寻址，使计算量与显存严格按 **$O(L \cdot K_{\text{sel}})$** 线性扩展直至 **`262,144` tokens**！
- **全包络 L0 B200 实测战果（单进程 L0 ABBA 实测记录）**：
  - **对比旧 $O(L^2)$ 稠密掩码（`F+B`）**：在 `S = 16,384` 上从 `414.3 ms / 101.3 GiB` 暴降至 **`27.3 ms / 1.03 GiB`（提速 `15.2x`，显存减少 `98.6x`）**；在 `S = 32,768` 上旧稠密实现直接 OOM，而新稀疏反向仅耗时 **`54.9 ms`、显存 `2.05 GiB`**！
  - **对比编译版 `flex_attention`（`1K .. 262K` 全量 8 个长度）**：
    - **`qsa_train_B` (`8/8 = 100%` 延迟全胜)**：`262K` 反向从 Carrier 版的 `516.8 ms / 71,569 MiB` 压至 **`390.1 ms / 20,024 MiB`（相对 `flex` `438.8 ms` 达 `0.889x` 反超 `11.1%`，峰值显存净砍 `-51.5 GiB`！）**；
    - **`qsa_train_F+B` (`8/8 = 100%` 延迟 + 显存双全胜)**：`262K` 从 `782.0 ms` 降至 **`449.3 ms`（相对 `flex` `495.9 ms` 达 `0.906x`）**，峰值显存 **`16.44 GiB` vs `18.46 GiB`（`0.891x`）**；
    - **`qsa_rollout_prefill` & `qsa_train_F_training` (`262K`)**：前向自身分别提速 **`4.41x`**（`66.49 -> 15.09 ms`）与 **`4.36x`**（`256.7 -> 58.92 ms`，训练前向显存 **`6,168 vs 9,240 MiB = 0.668x`**）！

### 5.2 超连接四流门控残差 `Gated Residual`：虚拟视图 `S10` 与 100 位点融合反向（`262K` 省 `40–70 GiB`）

Qwen3.8 用宽度为 `4 × 2560 = 10,240` 的四流超连接（Hyper-Connections）取代了传统单流残差，全模型共有 **97 个 `GatedResidual` 模块 + 3 个 `PLE` 分组归一化 = 100 个 `hc_norm` 位点**！每经过一个 Attention 或 MoE 子层，都要依次执行：`combine_norm [M, 4, 2560]` $\rightarrow$ 低秩下投影 `gr_down (320, 10240)` & 注入权重 `gr_inject (4, 10240)` $\rightarrow$ 上投影 `gr_up (10240, 320)` $\rightarrow$ `gr_gate_pdl` 门控混合。

1. **前向 `K=10240` 固定 10 区域（`S10`）CuTe 虚拟分裂与 `common/linear/sm100_core` 接管**：
   - **长 `K=10240` 投影（`gr_down`、`gr_inject` 及 Rollout 合并形状 `(336, 10240)`）**：固定以 `K_region = 1024` 切分为 10 个顺序累加段。小/中 `M` 下走显式 Split-10 + PDL Reduce（吃满全卡 SM）；大 `M` 下无缝切入 2-CTA CLC [`VirtualGemmSm100`](../src/invariant_kernel/kernels/common/linear/virtual_sm100.py#L94-L120)，每 `K=1024` 从 TMEM 吐出部分和并在线程寄存器 FP32 前缀中当场累加——无全局 Split-K 工作区、无二次启动！优化后 `gr_down` 从 `4/20` 跃升至 **`16/20 <= 1.015`**（`262K` 跑出 **`0.8836x`**：`1,347.2 us` vs cuBLAS `1,524.6 us`），`gr_inject` 达 **`19/20 <= 1.015`**。
   - **短 `K=320` 宽输出 `gr_up (10240, 320)`**：旧版采用前 SM100 时代的持久化 Triton 内核，导致 **`0/20` 通过（慢 `1.42x–2.52x`）**；由于 `K=320` 极短，直接路由至校准后的 `common/linear/sm100_core`（保持与 `BLOCK_K=64` 顺序累加 `0-ULP` 全等），达标率瞬间从 `0/20` 飙升至 **`16/20 <= 1.015`**（`16K`: `156.87 -> 96.44 us` = **`0.9715x`**；`262K`: `2,703.00 -> 1,696.98 us` = **`0.9936x`**）！配合 `combine_norm`（`12/12` 全过）与 `gr_gate_pdl`（`12/12` 全过），前向全链路打通。
2. **100 个位点的 `hc_norm` 单趟分组反向：消除 `40–70 GiB` 显存灾难，提速 `18.4x`！**
   - **旧版病灶（`D03`）**：`_Qwen38GroupedRmsNorm.backward` 原本直接用未融合的 Eager PyTorch FP32 公式计算四流分组 RMSNorm 反向，单次反向展开多达 **7 个 `[M, 4, 2560]` 的 FP32 中间张量**（在 `M = 262,144` 下，单个 `[262144, 10240]` FP32 张量就是 **`10.0 GiB`**！叠加 HF 未融合的 GR Glue 与 100 个位点的重算/驻留峰值，在 `262K` 下造成 **`40–70 GiB` 级别的瞬态/Autograd 显存洪峰**，且单算子耗时比基线慢 **`6.05x`**）！同时旧前向 `row * 10240` 用 32 位 `int32` 计算，在 `M >= 209,716` 时直接整数溢出崩溃。
   - **融合破局（[`qwen38/gr/gated_residual.py#L92-L246`](../src/invariant_kernel/kernels/qwen38/gr/gated_residual.py#L92-L246)）**：构建 2D 网格 `(groups <= 148, 4)` 的单趟持久化 Triton 反向内核 `_qwen38_gr_grouped_rms_norm_bwd_wide` + 无原子加 `_reduce_dw`：每个 CTA 沿行步进，在寄存器内即时重算 `rsqrt`、直接写出 BF16 `dx` 并在片上累加 FP32 `dw` 分片（`PARTIAL` 仅占 `4 × 148 × 2560 × 4B = 5.78 MiB`！），全链路 `tl.int64` 寻址。
   - **实测前后蜕变（`tools/kernel_benchmark` 单进程 L0 ABBA 前后对照）**：
     - `hc_norm` 家族双门禁通过率从 `20/36` 跃升至 **`36 / 36 (100.0%)` 全满贯**！
     - **`L = 16,384` 反向 `B`**：`4,588.59 us (5.8518x)` $\rightarrow$ **`260.93 us`（相对基线 `786.02 us` 达 `0.3320x`，自身提速 `17.6x`）**，峰值显存比从 `3.5950x` 压至 **`0.5818x`**！
     - **`L = 262,144` 反向 `B`**：`72,656.45 us (6.0501x)` $\rightarrow$ **`3,939.74 us`（相对基线 `12,017.94 us` 达 `0.3278x`，自身提速 `18.4x`，单算子省 `68.7 ms`！）**，峰值显存比从 `3.9291x` 压至 **`0.6534x`**！
     - **`L = 262,144` 前反向 `F+B`**：`74,233.31 us (3.7521x)` $\rightarrow$ **`5,513.34 us`（`0.2786x`）**，峰值显存比从 `2.9613x` 压至 **`0.4925x`**！

---

## 第 6 章 — RMSNorm / AddNorm / RoPE（`common/rms_norm.py`, `gemma4/rope/`, `qwen35/rope_backward.py`）

核心源码：
- 三模型统一 SM100 RMSNorm / Fused AddNorm 前反向：[`common/rms_norm.py`](../src/invariant_kernel/kernels/common/rms_norm.py#L28-L180)、[`qwen35/norm_rope.py`](../src/invariant_kernel/kernels/qwen35/norm_rope.py)
- Gemma 4 与 Qwen3.5 RoPE 前反向：[`gemma4/rope/rope.py`](../src/invariant_kernel/kernels/gemma4/rope/rope.py#L13-L104)、[`gemma4/rope/direct.py`](../src/invariant_kernel/kernels/gemma4/rope/direct.py)、[`common/rope_backward.py`](../src/invariant_kernel/kernels/common/rope_backward.py)

### 6.1 自适应行调度、零拷贝跨步 `HEADS` 视图与无原子加 Split-`dW` 归约

RMSNorm 与 RoPE 虽然单次耗时短，但在每个 Transformer 层出现 4–6 次，若发生隐式 `.contiguous()` 拷贝、L2 污染或全局原子加争用，累计开销极为可观。`common/rms_norm.py` 集成了四大底层设计：

1. **自适应 1D 驻留行 vs 2D 多行块调度 + `B == H` 无掩码快速路径**：
   - 当宽度 $H$ 恰好为 2 的幂（如 `256`、`512`、`2048`）且令 `B == H` 时，编译期静态走无谓词掩码（Unmasked）128-bit 向量加载分支，并对权重向量 `W` 施加 `eviction_policy="evict_last"` 常驻 L2；对于窄头归一化（`q_norm` / `k_norm`，宽度 `256` 或 `512`，在 `262K` 下总行数高达 `4.19M – 8.39M` 行），自动切换为 2D 多行分块（`_sm100_rms_norm_block_2d_direct`，单 CTA 批量处理多行并共享寄存器内的 `W`），克服了 Liger 在 `>= 32K` 行切入低效分块内核导致的 `2.1x–3.5x` 退化。
2. **零拷贝 3D `HEADS` 跨步视图 `[T, HEADS, D]`**：
   - 在 Rollout 打包 QKV（如 `[T, 9216]` 或 `[T, 10240]` 切片出的 Q/K 子视图）与训练分离张量上，直接通过 `(r // HEADS) * token_stride + (r % HEADS) * row_stride` 原位寻址，彻底消除 `.contiguous()` 内存重排内核。
3. **无原子加两阶段 Split-`dW` 反向归约**：
   - 若数百万行并发对长度为 `2048/2816` 的 `dW` 执行 `atomicAdd`，L2 原子队列会严重串行化（且破坏确定性）。反向内核固定启动与 SM 数量匹配的工作组（`groups <= 148/296`），每个持久化 CTA 在寄存器内跨行累加局部的 FP32 `dw` 并写入极小的 `PARTIAL [groups, H]` 缓冲，最后由超轻量的 `_reduce_dw` 一次性归约。
4. **修复 `fused_add_norm` 的 `1-ULP` 跨栈漂移与 GDN Gated-Norm 多 Warp 扩容**：
   - **真实排障案例**：早期 Qwen3.5 训练侧 `rms_norm` 已切到 `num_warps=4` 的 `_sm100_rms_norm_resident_fast`，而 Rollout 侧 `fused_add_norm` 仍留在旧版 `num_warps=8` 内核——在相同 `(4096, 2048)` 随机输入上当场测出 **15–24 个 BF16 元素的 `1-ULP` 漂移**，且 Decode 慢于 Liger `1.11x–1.13x`！我们将两者统一收敛至 `sm100_fused_add_rms_norm_forward`（支持三路 MoE 输出先舍入 `((x + extra).to(bf16) + residual).to(bf16)`），实现 **`diff_bits == 0` (`0-ULP`)** 且 L0 **`12/12 (100%)` 完胜 Liger（`0.4054x – 0.6627x`，显存 `0.71x – 0.82x`）**！
   - **GDN Gated-Norm 多 Warp 零误差扩容**：旧版 `_qwen35_gdn_gated_norm_kernel` 硬编码 `(rows_per_program=2, num_warps=1)`，在 `262K` (`8.39M` 行) 下发射 `419 万` 个单 Warp 微小 CTA！通过保持**每个 Warp 恰好独立负责 2 行**的逻辑拓扑不变，将其纵向扩展为 `(RPP=16, num_warps=8, num_stages=2)`，在保持 **`diff_bits == 0` (`0-ULP`)** 的前提下，将 Rollout Prefill 压至 FLA 的 **`0.400x – 0.415x`**，训练 `F_train` 耗时立减 **`-36.9%`（`-803 us`）**！控制变量消融实验证实：剩余相对 FLA 的 `~15%` 差距 **100% 来自为对齐 ATen 次正规数（Subnormal）语义而锁定的精确 IEEE 除法 `_qwen35_div_rn_nonftz(gate, 1 + exp(-gate))`**（若换成 FLA 的近似 `gate * tl.sigmoid(gate)`，比值立即变为 `0.9996x`）。

### 6.2 动态 `USE_INT32` vs `tl.int64` 寻址边界与 `0-ULP` 舍入物理定律

#### 1. 动态 `int32 / int64` 寻址守卫
64 位整数乘法与指针偏移在极短内核中会多消耗寄存器与 AGU 指令，因此 `common/rms_norm.py` 仅在编译期/启动期严格证明最大字节/元素偏移不越界时才启用 `USE_INT32=True`，否则自动回退 `tl.int64`。例如在 Qwen3.5 GDN Gated-Norm `T = 262,144` 时，连续输出偏移 `8,388,608 × 128 = 1.07 × 10^9 < 2^31 - 1` 看似安全，但 Rollout 跨步 `gate` 切片来自宽度 `10,240` 的 `qkvzba`，其最大偏移为 **`262,143 × 10,240 + 4,096 = 2,684,348,416 > 2^31 - 1`**——一旦漏检直接触发有符号 32 位回绕崩溃！

#### 2. 三条必须显式参数化、绝不可混用的 `0-ULP` 归一化物理边界
为什么三款模型的 RMSNorm 看似都在算 $y = \frac{x}{\sqrt{\frac{1}{H}\sum x_i^2 + \epsilon}} \cdot s$，却绝对不能盲目合并成同一套硬编码表达式？

1. **`fma.rn` 单次舍入 vs `mul + add` 两次舍入（Zero-Centered 权重偏移）**：
   - Qwen3.5 标准零中心 RMSNorm 计算 `y * (1.0 + w)`：先算 `w_plus = add.rn.f32(1.0, w)`（**第一次 FP32 舍入**），再算 `mul.rn.f32(y, w_plus)`（**第二次 FP32 舍入**）；
   - 而 Qwen3.8 四流 `hc_norm` 与 vLLM 原生 `GemmaRMSNorm` 写为 `y += y * w`，编译器生成单条融合乘加 **`fma.rn.f32(y, w, y)`**（$y \cdot w + y$ 中间无限精度，**仅一次 FP32 舍入**）！两者在边界尾数上稳定相差 `1-ULP`。
2. **`rsqrt` 硬件超越函数近似 vs `1.0 / sqrt` IEEE 精确两步链**：
   - Qwen3.5 / Qwen3.8 使用 `tl.rsqrt(var + eps)`，底层映射为 SFU 快速近似指令 `MUFU.RSQ`；
   - Gemma 4 前向则使用 `1.0 / tl.sqrt(var + eps)`（`USE_RSQRT=False`），映射为 `sqrt.rn.f32` + `div.rn.f32`！
3. **非 2 次幂宽度的分片顺序归约（`_norm_sum` `use_gemma_sum`）**：
   - 当 $H = 2560$ 或 $2816$ 放入 `B = 4096` 的块时，普通的 `tl.sum(v, 0)` 会做 4096 路蝴蝶树折半相加（混合了有效列与尾部补零列）；而 `use_gemma_sum=True` 先重塑为 `(4, 1024)` 算出每 1024 列的局部和，再用 `tl.gather` 严格按 **`((0 + p_0) + p_1) + p_2`** 顺序相加，确保跨块切分与单块驻留位级一致！（注：若只在 FSDP 单侧开启 `use_gemma_sum=True` 而未同步裸 HF 与 vLLM Rollout，就会造成审计捕获的 `P0-4` `model.norm` `1-ULP` 漂移——再次印证三端必须严格同源！）

### 6.3 RoPE 与 Qwen3.5 Partial-NeoX RoPE VJP 的符号零（Signed Zero）奥秘

- **Gemma 4 RoPE（`gemma4/rope/rope.py` / `gemma4/rope/direct.py`）**：将 Q 与 K 头合并进统一的 `(token, Q_heads + KV_heads)` 2D 网格，支持 `D=256/512` 比例旋转，在 `tier="full"` 全量 **102 个单元上取得 `102 / 102 (100.00%) <= 1.00`**（比值 **`0.1635x – 0.9791x`**；`262K` Global Prefill `1.42 ms` vs Liger `6.88 ms` = **`0.2058x`，快 `4.86x`**；Decode 高达 **`6.1x` 加速**）！
- **Qwen3.5 直接 BF16 RoPE 反向（[`common/rope_backward.py`](../src/invariant_kernel/kernels/common/rope_backward.py)）**：
  - **消除半空 K 块**：Q 有 16 个头而 K 只有 2 个头；若按 Token 分块（每块 4 或 8 头），K 块有一半以上线程闲置。我们将 `TOKENS × 16` 个 Q 头与 `TOKENS × 2` 个 K 头展平为连续线性网格，使每个线程块 100% 满载，且前向只需保存极小的 `cos/sin` (`64` 维)。
  - **字节级对齐 PyTorch Autograd 的两个微妙细节**：
    1. 原生 Autograd 对 `q * cos + rotate_half(q) * sin` 求导时，两个乘法分支各自先转回 BF16 再相加！因此内核显式设置 `enable_fp_fusion=False`，分别执行 `own = (dy * c).to(bf16).to(fp32)` 与 `cross = (cross_dy * s).to(bf16).to(fp32)` 后再相加；
    2. 原生实现将前 `64` 维旋转切片梯度与后 `192` 维直通切片梯度通过零填充相加合并——在 IEEE-754 中，**`-0.0 + (+0.0) = +0.0`**！因此当直通区或旋转区输入恰好为 `-0.0`（符号位 `0x8000`）时，直接透传会保留 `-0.0`，而原生 Autograd 输出 `+0.0`（`0x0000`）。内核第 58 行通过一行精妙的 `result = tl.where(result == 0.0, 0.0, result)` 将 `-0.0` 规范化为 `+0.0`，达成 **100% 字节级（Bitwise Byte-Equal）反向对齐**！

---

## 第 7 章 — Chunked LM-Head & Selected-Logprob（`fused_head.py`, `chunked_output.py`, `log_softmax.py`）

核心源码：
- 分块输出打分与 FSDP2 边界契约：[`transformers/gemma4/fused_head.py`](../src/invariant_kernel/integrations/transformers/gemma4/fused_head.py#L139-L233)、[`transformers/qwen3_5/chunked_output.py`](../src/invariant_kernel/integrations/transformers/qwen3_5/chunked_output.py)、[`transformers/qwen3_8/chunked_output.py`](../src/invariant_kernel/integrations/transformers/qwen3_8/chunked_output.py)
- 词表归约前向（统一收敛至共享核心 [`common/logprob/sm100_selected.py`](../src/invariant_kernel/kernels/common/logprob/sm100_selected.py) 与共享派发 [`common/logprob/dispatch.py`](../src/invariant_kernel/kernels/common/logprob/dispatch.py)）：[`gemma4/head/selected.py`](../src/invariant_kernel/kernels/gemma4/head/selected.py#L20-L120)、[`qwen35/log_softmax.py`](../src/invariant_kernel/kernels/qwen35/log_softmax.py#L21-L40)、[`qwen38/log_softmax.py`](../src/invariant_kernel/kernels/qwen38/log_softmax.py#L27-L61)
- Gluon / Triton 融合 Selected-Logprob 反向：[`common/logprob/softmax_backward.py`](../src/invariant_kernel/kernels/common/logprob/softmax_backward.py#L21-L141)、[`common/logprob/selected_backward.py`](../src/invariant_kernel/kernels/common/logprob/selected_backward.py)

### 7.1 为什么不分块的 `[262K, Vocab]` 会瞬间引爆 `121 – 256 GiB` OOM？

现代多语种/多模态大模型的词表宽度极其庞大：Qwen3.5 / Qwen3.8 为 **`V = 248,320`**，Gemma 4 为 **`V = 262,144`**。在 `L = 262,144` 长上下文训练中，若直接调用原生 `lm_head(hidden_states)`：
- **Qwen (`[262144, 248320]`)**：仅单份 BF16 Logits 张量就高达 **$262,144 \times 248,320 \times 2\text{ B} = 121.25\text{ GiB}$**！若再转为 FP32 做温度缩放或 `log_softmax`，单张量直接飙至 **`242.50 GiB`**，瞬间击穿 B200 的 `178.35 GiB` HBM 物理上限！
- **Gemma 4 (`[262144, 262144]`)**：单份 BF16 Logits 为 **`128.00 GiB`**，FP32 副本高达 **`256.00 GiB`**（这正是 `gemma4_linear` 基准报告中 `n262144k2816` 在 `>= 65536` 被声明为 `not_applicable` 由分块头接管的根本原因）。

**两级流式削峰方案**：
1. **有效行聚集（Valid-Row Gathering）**：先通过 `request.indices` 仅抽取出非 Padding 的有效预测行，彻底跳过无效填充位置的词表投影与 Softmax；
2. **原生 FSDP 边界内的 `1024`-Row 分块流式打分（`chunk_size = 1024`）**：直接穿过 `model.lm_head` 的原生 FSDP2 Hook（确保解绑的 `lm_head` 或 Gemma 4 绑定的根权重正确触发一次 All-Gather），每次仅物化 **`[1024, 248320]`（仅 `485 MiB` BF16）** 的微块 Logits，算完当前块的 `selected_logprobs`（及可选 `entropy` / `sum_pi_squared`）后立即丢弃微块 Logits！
   - **FSDP2 温度精度防截断巧思（`fp32_bits`）**：FSDP2 的 `cast_forward_inputs` 会把传入模块 kwargs 的所有浮点张量自动强转为 BF16，这会把采样温度 `T = 0.7` 截断成 `0.69921875`，导致全词表温度除法全部偏离 `0-ULP`！我们在 `ScoringRequest` 中将 FP32 温度按比特重解释为 `int32` 整数张量跨过 FSDP2 边界，进入内核前再无损还原为精确 FP32！
   - **Gemma 4 多模态占位符掩码对齐**：Gemma 4 词表中的 `258880 (<|image|>)` 与 `258884 (<|video|>)` 在 vLLM Rollout 采样分布中概率质量为零；若训练端不将其置为 `-inf`，分母 `logsumexp` 变重会产生系统性 `1-ULP` 偏差。`gemma4/head/selected.py` 在归约寄存器内联完成了这两个 ID 的屏蔽。

### 7.2 深度对比：4-GEMM 分块重算（`ControlledLinear`）vs Liger 3-GEMM `FusedLinearPPOLoss`

读者常问：**“开源 Liger-Kernel 的 `FusedLinearCrossEntropy` / `FusedLinearPPOLoss` 号称只需 3 次 GEMM，为什么我们的分块头（以及公平对齐后的 `reduction='none'` 基准）采用 4 次 GEMM？”**

这背后是 **“在线前向原位求导”** 与 **“RL 延迟优势加权 + `0-ULP` 受控前向”** 的本质架构差异：

```mermaid
flowchart TD
    subgraph Liger3["Liger 3-GEMM 模式 (仅限标量 Loss 立即可知且不保 0-ULP 场景)"]
        L1["前向 GEMM 1: Z_c = X_c @ W^T (cuBLAS, 随块高变算术)"] --> L2["当场在 Forward 内算 Loss 并原位覆写 Z_c <- dZ_c"]
        L2 --> L3["当场算 GEMM 2 (dX_c = dZ_c @ W) 与 GEMM 3 (dW += dZ_c^T @ X_c)"]
    end

    subgraph Inv4["invariant-kernel 4-GEMM 分块重算模式 (RL 延迟梯度 + 严格 0-ULP P==D==F)"]
        I1["前向 GEMM 1: Z_c = ControlledLinear(X_c, W) (严格 0-ULP 对齐 Rollout)"] --> I2["算 selected_logprobs (保存极小 max/lse 或隐藏态, 立即释放 Z_c)"]
        I2 --> RL["离开 LM-Head: 计算 PPO 比率 r_t, KL 惩罚, 优势裁剪 -> 得到每 Token 上游梯度 dlp"]
        RL --> I3["反向重算 GEMM 2: Z_c = ControlledLinear(X_c, W) (单块仅 485 MiB)"]
        I3 --> I4["融合 Selected-Logprob VJP (乘入每 Token dlp) -> GEMM 3 (dX_c) + GEMM 4 (dW)"]
    end
```

1. **为什么 RL Actor 不能在 `lm_head.forward` 里原位把梯度算完？**
   - 在监督微调（SFT）中，交叉熵损失对每个有效 Token 的上游权重是常数 $1/N$，前向刚算出 $Z_c$ 就能立刻算出最终 $\partial \mathcal{L} / \partial Z_c$；但在 VeRL PPO/GRPO 训练中，模型必须**先把整条序列所有 Token 的 `log_probs`（和 `entropy`）返回给策略损失函数**，与旧策略 `old_log_probs`、参考模型 `ref_log_probs` 及序列级奖励优势 $A_t$ 结合并判断是否触发 PPO Clip 后，才能得到每个 Token 独特的上游标量梯度 `dlp`（即 `reduction="none"`）！
2. **为什么即便在 4-GEMM 架构下，我们依然全面击败或大幅省显存于 Liger？**
   - **Gemma 4 `gemma4_selected_head` (`V=262144`, Softcap `30.0`)**：通过多 Tile 合并内核 `_max_inplace_mt`（内联 PTX `tanh.approx.f32` 精确匹配 BF16 Softcap 并在单趟中融合温度除法与分块最大值）+ B001 共享正规化分支（当同时请求 `entropy` 与 `sum_pi_squared` 时共享一次 FP32 转换与 `head_logsumexp`，前向再省 `1.0 GiB` 峰值），在 `tier="full"` 全量 **51 个单元上达成 `51 / 51 (100.00%) <= 1.00`**（比值 **`0.0161x – 0.9973x`**，Decode `M=64` 快达 **`62 倍`**，`M=1024 B` 快达 **`17.1 倍` `0.0585x`**）！
   - **Qwen3.5 / Qwen3.8 小 `M` 81-CTA 2D 分片前向 + 消除 `970 MiB` FP32 预拷贝（`D06`）**：
     - 旧版 `qwen35/log_softmax.py` 先调 `.float()` 物化整个 `[1024, 248320]` FP32 副本（白占 **`970 MiB`/chunk**），且每行只派 1 个 CTA 串行扫 `243` 个 `1024` 列分块（`M=1` 高达 `165.2 us`）！
     - 升级后：直接读取 BF16 输入消除 `970 MiB` 副本；在 `rows <= 128` 时启用 **2D Split-Tile 调度**（每行并发启动 `81` 个 CTA，每个 CTA 算 3 个独立的 `1024` 列分块，最后由 Fold 内核严格按 `tile = 0..242` 顺序累加——**`0-ULP` 绝对等价**），使 `M=1` 从 `165.2 us` 暴降至 **`7.41 us`（自身提速 `22.3x`，相对 Liger CE `19.20 us` 达 `0.386x`）**！
   - **Gluon `1024`-Thread 融合 Selected-Logprob 反向（[`common/logprob/softmax_backward.py`](../src/invariant_kernel/kernels/common/logprob/softmax_backward.py#L50-L141)，修复 `D07`）**：
     - 旧版 Qwen3.8 `_InvariantSelectedLogprobs.backward` 调用原生 `torch.softmax(logits.float())` + `scatter_add_`，每个 `1024` 块瞬间物化 `~3.4 GiB` 的 FP32 概率与梯度张量！
     - 我们使用 **Triton Gluon 底层布局语言** 编写了 `_selected_logits_vjp`（`rows <= 64` 时拆分为每逻辑 Warp 一 CTA 并行，大行数每行一 CTA，`num_warps=32, maxnreg=32`）：直接流式读取 BF16/FP32 Logits，通过 `_consume_four` 左结合顺序折叠复现 ATen 指针 16 字节对齐偏移 `shift`，并用内联 PTX `div.rn.f32`、符号位异或 `^ 0x80000000`（保证零概率项保留 `-0.0 * grad` 符号！）以及 **`add.ftz.f32`**（精确复现原生 CUDA 全局原子 `scatter_add_` 的 Flush-to-Zero 硬件行为！），实现**零概率矩阵分配 + 与原生 PyTorch 反向逐字节全等**！在 Qwen3.8 `selected_head` `262K B/F+B` 上实测峰值显存从 Liger 的 `14.45 GiB` 降至 **`10.08 GiB`（比值 `0.637x`，净省 `-4.36 GiB`）**！

### 7.3 经典 `1–3 ULP` 破案实录：vLLM V1 (`FP32` 4 元素加载) vs V2 (`BF16` 8 元素加载) 的 Lane 折叠分歧

这是一个极具教学价值的底层硬件案例（对比 [`qwen35/log_softmax.py#L31-L40`](../src/invariant_kernel/kernels/qwen35/log_softmax.py#L31-L40) 与 [`qwen38/log_softmax.py#L35-L47`](../src/invariant_kernel/kernels/qwen38/log_softmax.py#L35-L47) 及共享核 [`common/logprob/sm100_selected.py#L45-L84`](../src/invariant_kernel/kernels/common/logprob/sm100_selected.py#L45-L84)）：

**现象**：在词表宽度 `V = 248,320`、`BLOCK_SIZE = 1024` 的同一个 Triton 代码模板 `_selected_logprob_kernel` 中，内核一上来就把加载的 `logits` 转为 `tl.float32` 再算 `se += tl.sum(tl.exp(logits - max_val))`。按直觉：既然输入本就是精确的 BF16 数值（转为 FP32 尾数补零完全无损），那么**在进入内核前先在外部 `.to(torch.float32)`，与直接把 `torch.bfloat16` 指针传进内核在寄存器里 `.to(tl.float32)`，算出的 `log_softmax` 应该一模一样才对——为什么实测会出现 `1–3 FP32 ULPs` 的系统性分歧？！**

**硬件级根因（128-bit 向量化加载改变 Warp 内线程到列的映射拓扑！）**：
Triton 编译器为了最大化 HBM 带宽，会根据指针元素位宽自动选择 **128-bit（16 字节）向量化加载指令 `LDG.E.128`**（假设 `num_warps=4`，即 128 个线程处理 `BLOCK_SIZE = 1024` 列，每线程持有 8 个元素）：
- **当传入 `FP32` 张量时（vLLM V1 Sampler 路径，每元素 4 字节）**：一条 `LDG.E.128` 恰好加载 **4 个连续 FP32 元素**！因此 Thread `t` 分两次加载，持有的列下标是 **`[4t, 4t+1, 4t+2, 4t+3]` 与 `[512+4t .. 512+4t+3]`**。`tl.sum(e)` 会**先在每个线程内部把这 8 个特定元素串行相加**，再跨 32 个 Lane 做蝴蝶树 `shfl.sync.bfly` 归约！
- **当直接传入 `BF16` 张量时（vLLM V2 `T == 1` 路径，每元素 2 字节）**：一条 `LDG.E.128` 一次性加载 **8 个连续 BF16 元素**！此时 Thread `t` 持有的列下标变成了 **`[8t, 8t+1, ..., 8t+7]`**！虽然转为 FP32 后的单个数值完全相同，但**线程内预求和的元素配对组合彻底变了**（`e_0+..+e_3+e_512+..` 变成了 `e_0+..+e_7`），浮点加法非结合律立即导致最终 `exp_sum` 偏离 `1–3 ULPs`！

**双模型精准对策**：
1. **Qwen3.5（对齐 vLLM V1 `FP32` 采样器，同时拒绝 `970 MiB` FP32 预拷贝）**：我们在 [`common/logprob/sm100_selected.py#L45-L49,L80-L84`](../src/invariant_kernel/kernels/common/logprob/sm100_selected.py#L45-L84)（由 [`qwen35/log_softmax.py#L36`](../src/invariant_kernel/kernels/qwen35/log_softmax.py#L36) 设置 `max_contiguous_4=True`）中直接传入 **BF16 指针**，但显式加上编译器布局约束 **`columns = tl.max_contiguous(start + tl.arange(0, BLOCK_SIZE), 4)`**！这强制 Triton 对 BF16 指针也按 **每段最多 4 个连续元素（`LDG.E.64`）** 分配线程布局，从而在不分配一字节 FP32 中间张量的前提下，**100% 复刻了 FP32 `LDG.E.128` 的线程内归约树，达成 `0-ULP` 全等**！
2. **Qwen3.8（对齐 vLLM V2 原生双态采样器）**：vLLM V2 在 `T == 1` 时直接喂给内核聚合后的 BF16 Logits（8 元素/线程树），而在 `T != 1` 处理温度时喂给 FP32 Logits（4 元素/线程树）。因此 `qwen38/log_softmax.py` 严禁预转换 dtype（`precast_fp32=False`），原样透传 BF16 或 FP32 触发对应的 Triton 特化，完美守住全温度 `0-ULP`！

---

## 第 8 章 — 系统级加速与“踩坑负优化榜”（Negative Results & Pitfalls）

核心源码与记录：
- TVM-FFI C-ABI 持久化缓存与硬件能力派发：[`common/cute_aot_cache.py`](../src/invariant_kernel/kernels/common/cute_aot_cache.py#L102-L231)、[`common/arch.py`](../src/invariant_kernel/kernels/common/arch.py)
- 负结果与全栈优化记录：[`docs/optimizations/`](optimizations/README.md)、[`docs/implementation/knobs.md`](implementation/knobs.md)

### 8.1 系统级加速三板斧：NVMe CuTe AOT 缓存、输入 `mmap` 与统一硬件派发

1. **攻克 `cute.compile` 硬编码 `no_cache=True`：TVM-FFI NVMe AOT 二进制缓存（[`common/cute_aot_cache.py`](../src/invariant_kernel/kernels/common/cute_aot_cache.py#L102-L231)）**：
   - **症状**：在多进程基准测试（每个单元启动 14–34 个隔离子进程以消除进程放置模态偏差）或多 Worker 启动时，即便设置了 `CUTE_DSL_CACHE_DIR`，目录依然是空的，每个新进程都要重新花费 **`15 – 45 秒`** 编译每个 SM100 CuTe 特化内核！
   - **根因**：审查 `nvidia-cutlass-dsl` 源码发现，`CompileCallable._compile` 内部无条件写死了 `kwargs["no_cache"] = True`！且 `@cute.jit` 自带缓存仅存 `.mlir` 字节码而非编译好的 SASS cubin。
   - **解法**：`load_or_compile_cute_aot` 对 `(cutlass_version, cuda_arch, compile_options, enable_tvm_ffi, 源文件 SHA-256, key_parts)` 计算内容寻址摘要，在本地 NVMe 盘（`$XDG_CACHE_HOME/invariant_kernel/cute_aot` 或通过 `set_default_cute_aot_dir(...)` 指定的本地 NVMe 缓存目录）下通过 `fcntl.flock` 文件锁调用 `compiled.export_to_c(...)` 导出编译好的 `.o` 目标文件（自动兼容 `TVMFFIJitCompiledFunctionBase` 两参数签名与普通三参数签名），后续任意进程通过 `cutlass.cute.runtime.load_module(obj_path, enable_tvm_ffi=...)` 毫秒级直载 C-ABI 机器码！
2. **修复 `torch.set_num_threads(1)` 位置错位 + NVMe `mmap=True` 确定性输入缓存**：
   - 早期 `worker.py` 在调用 `prepare()` **之前**执行了 `torch.set_num_threads(1)`，导致数 GiB 的 CPU `torch.randn` 生成与 SHA-256 摘要计算被锁死在单核 CPU 上重复执行 34 轮——一个 GPU 执行仅需 `1–3.6 ms` 的 `n262144k2816` 线性层单元竟然耗费了 **`994 秒`（240 个单元平均 `266.3 秒`，白白烧掉 `63,917` GPU 秒）**！将 `set_num_threads(1)` 移至 `prepare()` 之后、`measure()` 之前，并引入带 SHA-256 校验与 `fcntl.flock` 的本地 NVMe `torch.load(..., mmap=True)` 零拷贝输入缓存（以及 `round == 0` 才开 CUPTI `torch.profiler`、多家族共享 LPT GPU 池），使全矩阵战役吞吐提升一个数量级。
3. **Decision 0011 统一 SM 硬件能力派发与大规模死代码清理**：
   - 早期代码库散落了多达 **89 个 `BATCH_INVARIANT_*` 环境变量**，其中大量默认关闭（如脱离编排器运行时 `GDN_FLA_BACKWARD=0`、`QWEN38_GR_FUSED=0`、`QWEN38_QSA_BACKWARD=replay`），极易导致独立测试或新入口静默掉回慢速/爆显存的旧路径。我们通过 [`common/arch.py`](../src/invariant_kernel/kernels/common/arch.py)（`sm_capability`, `is_sm100`, `is_sm90`）将所有硬件最优路径在 `(10, 0)` B200 上设为**无条件默认开启**，仅保留纯文件系统 I/O 路径变量，并一次性清理了 **110 个零调用历史探测脚本（净删 `-23,670` 行代码）**。

### 8.2 致命内存陷阱：`@cute.jit` 闭包引用环泄漏与 `262K` `int64` 越界阈值表

1. **在检查缓存前定义 `@cute.jit` / `@cute.kernel` 嵌套闭包导致每次调用泄漏 `+30.13 GiB` HBM！**
   - **惊悚现场**：在 `qwen35-gdn-scan-*-262144` 无 GC 校准循环中，`F_inference` **每调用一次就净泄漏 `+30.13 GiB` 显存**，`F_training`/`B` **每调用一次泄漏 `+11.05 GiB`**，短短几步直接撑爆 `178 GiB` B200 HBM 并在 `cuGraphLaunch` 时段错误崩溃！
   - **根因**：`gdn/cute_prefill.py` 与 `gdn/cute_recurrent.py` 在每次函数调用时，先定义了局部嵌套的 `@cute.kernel` / `@cute.jit` 函数，然后才去查 `cache.get("compiled")`。`nvidia_cutlass_dsl` 的装饰器在包装函数时会构造包含当前栈帧的闭包引用环（Reference Cycle），把栈帧里数十 GiB 的调用方张量（`q, k, v, output, ssm_state`）死死拽住，直到 Python 周期性垃圾回收器介入才释放！同理，在 `gemma4/swa/fa4.py` 中若直接拿数 GiB 的真实 KV Cache 张量传给 `cute.compile` 并存入模块全局字典，也会通过 `__globals__` 造成永久驻留。
   - **铁律修复**：**必须在任何 `@cute.jit` / `@cute.kernel` 定义之前先走 `if compiled := cache.get("compiled"): return ...` 快速返回路径**；冷编译统一使用 **2 行微型 Dummy 张量或 `fake_tensor`**，且编译完立即执行 `gc.collect()`；全局 Scratch 缓存写入前必须加 `if not torch.cuda.is_current_stream_capturing():` 守卫，防止把 CUDA Graph 私有内存池指针泄漏到全局字典！
2. **`max_seq_len = 262,144` 下的 32 位有符号整数（`2^31 - 1 = 2,147,483,647`）越界精确阈值表**：
   在 Triton/CUDA 中，`tl.program_id(0)` 默认是 **32 位有符号 `int32`**！只要行跨度 `stride >= 8,192`，在到达 `262K` 之前就会发生有符号整数回绕为负数（触发非法地址崩溃或静默写坏相邻显存）：

| 算子 / 内核位置 | 32 位危险表达式 (`int32`) | 精确溢出崩溃阈值 (`L` 或 `T`) | 修复准则 |
| :--- | :--- | :--- | :--- |
| **QSA 8-Split 顺序合并** (`qwen38/qsa/contiguous.py:763`) | `s * stride_po_split + row * 6144` (`8 * L * 6144`) | **`L >= 43,691`**（不到 `64K` 即崩！） | `row = tl.program_id(0).to(tl.int64)` 且 `s`, `num_rows` 全转 `int64` |
| **Gemma 4 MoE 路由反向** (`gemma4/moe/backward.py:33`) | `row * H`（`row` 索引展开槽位 `[0, 8T)`，`H=2816`） | **`T >= 95,326`**（不到 `98K/131K` 即崩！） | 展开路由下标与置换表加载值 `slot` 必须在乘 `H` 前 `.to(tl.int64)` |
| **QSA `qk_gate` & 分片合并** (`qwen38/qsa/contiguous.py:301`) | `row * stride_q_gate_row` (`row * 12288`) | **`L >= 174,763`**（不到 `196K/262K`！） | 所有 `stride >= 8192` 的行号必须在第一行 `.to(tl.int64)` |
| **四流超连接 `GR` / 打包投影** (`qwen38/gr/gated_residual.py` 等) | `row * 10240` (`4 × 2560` 或打包 QKVZBA) | **`L >= 209,716`** | 统一使用 `int64` 行跨步乘法，禁止动态行数标 `tl.constexpr` |
| **Gemma 4 Global RoPE** (`gemma4/rope/rope.py:27,69`) | `token * 8192` (`16 heads × 512`) | **`L == 262,144`**（`262144 × 8192 == 2^31` 刚好踩线变负！） | `token = tl.program_id(0).to(tl.int64)` |
| **Qwen3.8 GDN 训练态 Prefill** (`gdn/cute_prefill.py`) | `chunk_idx * HV * 16384` (`4095 × 48 × 16384 = 3.22e9`) | **`L >= 209,728`** (`chunk >= 3277`) | CuTe 侧显式转 `cutlass.Int64(h_off64)` 再偏移迭代器 |

---

### 8.3 SM100 2-SM TPC 集群对污染（Cluster-Pair Poisoning）与并发通信流调度铁律

在 B200（SM100）上将 EP NVLink 通信（[`common/moe/ep_all2all.py`](../src/invariant_kernel/kernels/common/moe/ep_all2all.py) 中的 `_Sm100EpStreamP2pKernel`，运行于高优先级 `comm_stream(priority=-1)`）与主计算流上的 **2-CTA Tensor Core GEMM**（`DeepGEMM` FP8 `1d1d`、`QuACK` `CtaGroup.TWO`）重叠时，团队发现并根治了一类 SM100 特有的**硬件拓扑级隐蔽杀手——2-SM TPC 集群对污染（Cluster-Pair Poisoning）**：

1. **物理根因：`148` SM = `74` 个 2-SM TPC 对，散落的 `cluster=(1,1,1)` 造成 2× 级联饥饿**
   - B200 的 `148` 个 SM 按相邻对组织为 **`74` 个 2-SM TPC 集群对**；2-CTA Tensor Core GEMM 启动每一个 `2×1` 集群都要求**该 TPC 对内的两个 SM 同时空闲**。
   - 若并发高优先级通信核以默认的 **`cluster=(1, 1, 1)`** 启动 `47–60` 个独立 CTA（例如旧版 `EP=8` 重叠流 `47` CTA 或 `droute` `60` CTA），硬件块调度器会将其**分散**派发到 `47–60` 个**不同的** TPC 对上。
   - **反直觉后果**：虽然 `47 / 148` 名义上仅占 `~32%` 的 SM，但散落的单 SM CTA 实际上污染了 **`47 / 74 = 63.5%`（最高 `60 / 74 = 81.1%`）的全部 TPC 对**！被占去一半 SM 的“残缺 TPC 对”无法调度任何 2-CTA GEMM，导致并发的 `DeepGEMM` / `QuACK` 被活活饿死至仅剩 **`14–27` 个完整 TPC 对（仅全卡 `18%–36%` 的 2-CTA 吞吐）**！

```mermaid
flowchart LR
    subgraph Bad["cluster=(1,1,1) 散落调度: 47 CTA 污染 47/74 (64%) TPC 对!"]
        B1["47 个残缺 TPC 对 (1 SM 跑 P2P + 1 SM 无法启 2-CTA GEMM)"] --> B2["仅剩 27/74 (36%) 完整 TPC 对 -> 2-CTA DeepGEMM/QuACK 严重饥饿"]
    end

    subgraph Good["cluster=(2,1,1) 偶数打包: 46 CTA 紧致占 23/74 (31%) TPC 对!"]
        G1["23 个满载 P2P TPC 对 (每对同驻 2 个 P2P CTA)"] --> G2["完整保留 51/74 (69%, 102 SM) 干净 TPC 对 + 作用域 deep_gemm.set_num_sms(102)"]
    end
```

2. **SM100 并发通信流四项工程铁律（已在 [`common/moe/ep_all2all.py`](../src/invariant_kernel/kernels/common/moe/ep_all2all.py) 落地并由 L1-AST 锁死）**
   - **铁律 1 — 并发多 CTA 通信核强制 `cluster=(2, 1, 1)` + 严格偶数网格**：`_Sm100EpStreamP2pKernel` 显式配置 `cluster=(2, 1, 1)`，`_compute_stream_cta_layout` 强制 `active_local` 为偶数（确保 `grid_ctas = 2 * (ep_size - 1) * active_k + active_local` 恒为 2 的倍数），使 `N` 个通信 CTA 紧致占用 **`N / 2`** 个 TPC 对（`EP=8` 重叠态为 `46` CTA = `23` TPC 对，释放 `51` 个完整 TPC 对 = `102` SM；`<= 16 B` 小元数据通信从 `60` CTA 压缩至 `k=1, local=2` = `16` CTA / `8` TPC 对）。
   - **铁律 2 — 互补偶数 `deep_gemm.set_num_sms` 严格作用域还原**：在重叠 FP8 窗口内通过 `_compute_overlap_dg_sms` 计算互补偶数 SM 预算（`((sm_count - grid_comm) // 2) * 2`，B200 `EP=8` 为 **`102` SM**），通过 `try ... finally` 严格恢复原 SM 数，杜绝将限缩预算泄漏至后续单跑 GEMM。
   - **铁律 3 — 消除 `droute` 60-CTA 锁死**：移除在 `epi -> dw2` 窗口内与 148-CTA QuACK `dw2` 竞争的 `_launch_comm_stream_droute`；将极小的 `droute`（`~0.5 MB/wave`）延后至 `P2P_dx[last]` 各卡锁步退出后借 `dw13[last]` 窗口在 `comm_stream` 上顺带冲刷（零尾部栅栏开销）。
   - **铁律 4 — 有界无死锁 `C->M` GPU 准入守卫（`_Sm100EpWaitAdmitKernel`）**：在 `comm_stream` 发射重叠 `P2P_dy` / `P2P_dx` 后、主计算流发射 148-CTA QuACK `fc1` / `dw13` 前，插入 `grid=(1, 1, 1)` 的有界 GPU acquire 轮询（最多 `1024` 次迭代、正常 `~5 us` 返回且永不死锁），杜绝 148-CTA 计算核抢先填满调度器把并发 P2P CTA 锁死在队列外引发多毫秒跨卡自旋级联。
   - **实测 8×B200 `EP=8` ABBA 收益 & 自动化守卫**：独立 `W13 || P2P` 重叠微基准中，`cluster=(2,1,1)` + 互补 DeepGEMM SM 预算将并发墙钟压降 **`-26.0%`**（`4.77 -> 3.53 ms`）、`W13` 压降 **`-20.3%`**（`4.39 -> 3.50 ms`）；端到端 8×B200 `EP=8` ABBA 在 `glm5_M65536_uniform` 上将 `dg_mean_ms` 从 `57.71 -> 50.40 ms`（**`-12.7%`**）、整层 `wall_max_ms` 从 `186.42 -> 178.90 ms`（**`-7.53 ms / -4.04%`**）；在 `glm5_M65536_skew1p4x` 上将 `p2p_mean_ms` 压降 **`-11.8%`**（`202.19 -> 178.28 ms`）、`dg_mean_ms` **`-11.8%`**、`quack_mean_ms` **`-6.85%`**、`wall_max_ms` **`-8.67 ms`**；`glm5_M65536_layerB` 前向 **`-9.28%`**、`glm5_M32768_uniform` 整层 **`-3.96%`**、`qwen38_bf16_M16384` P2P **`-6.30%`**，零显存增加且保持 `0-ULP` 全等。上述全部约束已固化为 `L1-AST` 契约门禁 `tests/contracts/test_sm100_kernel_hygiene_contracts.py`（`TestSm100TpcClusterPackingContract`）并记录于 [`docs/optimizations/moe_and_ep.md`](optimizations/moe_and_ep.md)。

---

### 8.4 “踩坑负优化榜”（Documented Negative Results, Regressions & Deadlocks）

以下每一条都是我们在 B200 实战中真金白银测出、最终**拒绝合入或紧急回滚**的负优化与硬件深坑，完整保留其失效物理机制供后来者避坑：

| 编号 | 尝试的“优化”方案 | 实测负向结果 / 故障表现 | 底层硬件与数学失效根因 |
| :--- | :--- | :--- | :--- |
| **#1** | **SM100 2-CTA Warpgroup 寄存器超配**（SWA `FastS2Rep32_2Cta`: `block=448`, `reg=(112, 192, 24)`） | **硬件级 100% SM 死锁挂起**（无报错卡死超 30 分钟） | `448` 线程含 14 个 Warp，分配 `4×112 + 8×192 + 2×24 = 2032` Warp-Regs，叠加对齐粒度直接超出每 SM `65,536` 寄存器物理总量，导致 `setmaxnreg.inc` 永远等不到配额死锁！同理 QSA `v7b` 在 `cp_async_wait_group(1)` 与 PDL Barrier 交错不当也在单卡触发 24 分钟死锁。**铁律：验证期所有新 CuTe 内核必须套 `timeout 120` 并严算 `sum(warps_i * regs_i * 32) <= 65536`！** |
| **#2** | **Gemma 4 SWA 减小 `kb_split`（从 `16` 缩至 `10`）或拉高 Global `dQ` Warp 数（`4 -> 8`）** | SWA 产生严重 Local Memory 溢出变慢；Global `dQ` 退化至 **`0.948x – 0.954x`**（更慢，见 [`optimizations/attention.md`](optimizations/attention.md)） | SWA `kb_split=10` 增大了修正组单步存活寄存器切片，击穿寄存器上限触发 `STL/LDL` 栈溢出（而 `kb_split=16` 实现热循环 `0` 溢出）；Global `dQ` 单块已占 `255 regs/thread` 与 `201.7 KB` SMEM（`6.25%` 驻留度），强扩 Warp 只会加剧片上指令依赖与竞争。 |
| **#3** | **Global Attention 反向拆分 `dK / dV` 独立内核，或将 `KV` 分块从 `32` 缩至 `16`** | 拆分 `dK/dV` 跌至 **`0.675x – 0.697x`**；`KV 32->16` 跌至 **`0.697x – 0.711x`**（慢 ~45%，未采用） | NCU 显示 `dKV` 的 DRAM 带宽并未跑满（L1/TEX `77–80%`，Tensor `29%`）。拆开 `dK/dV` 被迫重复计算一遍完整的 $S = QK^T$ 与 $P$；缩至 `KV=16` 则使 UMMA K/N 效率腰斩且循环控制翻倍。 |
| **#4** | **统一对所有 MoE Grouped GEMM 开启 `use_tma_gather=True, max_swizzle_size=16`** | Qwen3.8 `M=98,304` `dW13` **倒退 `+0.6 – 0.8 ms`**，`M=1024 W13` 倒退 `+0.03 ms`；仅在 `skewed` 上调参导致 `uniform` 退化（见 [`optimizations/moe_and_ep.md`](optimizations/moe_and_ep.md)） | 大规模反向权重梯度 `dW13 / dW2` 使用离散的 `A_idx` 收集 Token，开启 TMA Gather 在跨度极大的随机离散行上引发严重的 TMA 地址生成流水线停顿！实测大 `A_idx` wgrad 在 `use_tma_gather=False, max_swizzle_size=8, tile_m=256, cluster_m=2` 下反而快得多，必须对 `(op, M, uniform+skewed)` 双分布联合校准。 |
| **#5** | **用编译版原生 `FlexAttention` 替换 Gemma 4 早期多模态滑动窗口反向** | 梯度正确，但在全矩阵实测中**显著慢于仓库定制算子**（[`optimizations/attention.md`](optimizations/attention.md)，未采用） | 早期多模态双向复合掩码下通用 `FlexAttention` BlockMask 代码生成在 `D=256/512` 大头维下寄存器与掩码谓词开销过高；随后纯因果架构收敛（[`implementation/attention.md`](implementation/attention.md)）将 Gemma 4 文本注意力全面收敛至纯因果掩码（SWA `N>=16` 走 `517.3 TF/s` 的 `_Gemma4LocalBackward256`，Global `D=512` 任意长度走零填充 `bwd_sm100`）。 |
| **#6** | **通过调大/调小 Triton `num_warps` 加速 QSA 打分与 `qk_gate`** | QSA Indexer `num_warps: 2 -> 4/8` 产生 **`3-ULP` 误差**；`qk_gate` `num_warps: 4 -> 2` 在 `65K` 产生 **1,306 个比特错误** | Triton 编译器会根据 `num_warps` 自动改变 `tl.dot` 和 `tl.sum` 在 CTA 内的 Warp 切分拓扑，重排了浮点加法树！**铁律：保 `0-ULP` 内核严禁随意改动归约方向上的 `num_warps`，应通过正交的 `ROW_BLOCK=16` Query 维打包挖掘算力。** |
| **#7** | **试图提高单个中间量的精度（注入 FP64 导出的精确 `LSE`）来降低 BF16 参数梯度 MAE** | SWA `k_norm.weight` 的 MAE 不仅没降，反而从 `0.00293` **暴涨 5.3 倍恶化至 `0.015625`**！ | **有限精度非单调性定律**：最终可见的 BF16 参数梯度经过了 `P -> dS -> dK -> RMSNorm` 非线性舍入链，之前的误差原本存在局部正负抵消；单方面把中间 `LSE` 换成 FP64 精确值打破了原有配对，把两个临界元素推过了相邻的 `0.5` BF16 晶格边界！ |
| **#8** | **SM100 Decode Softmax 后对 `wg0_bar` 加条件谓词或提前释放 `ppv`** | 偶发性跨步长输出比特跳变，破坏 `0-ULP` | 省略无条件 `wg0_bar.arrive_and_wait()` 会让 `t_rev=1` 上的 Warps 2–3 与 `is_first=True` 上的 Warps 0–1 在共享内存 `sS` 仍存活时发生覆写竞争；在 `cute.copy(thr_ld_o)` 完成前调用 `ppv.consumer_release` 会让 TMA 提前踩坏 O 暂存区。 |
| **#9** | **Python Decode 快速路径中未缓存 `ModuleNotFoundError` 异常回退** | Qwen3.8 `rows=1` Paged Decode 耗时从 `~90 us` **暴涨至 `220.8 us`（白白多花 `+130.1 us/call`！）** | GPU 内核本身仅跑 `60–90 us`，但外层 Python 每次在 `if _NATIVE_PARTIAL_KERNEL is None:` 分支里执行失败的 `import` 并捕获 `ModuleNotFoundError`，单次 Python 异常栈开销高达 `~100+ us`！首次异常后立即缓存本地 Triton 内核引用即恢复 `90.7 us`。 |
| **#10** | **对 `< 5 us` 的极小 Decode 内核照搬 `265 MB` 冷 L2 冲刷，或在 Graph 内逐次打 Event** | `known_2x` 二倍速自检控制项测出 `0.5605x`（严重偏离 `0.50x`），`A/A` 同算子对比出现假阳性偏差（见 [`runbooks/kernel-benchmark-campaign.md`](runbooks/kernel-benchmark-campaign.md)） | `265 MB` FP32 L2 冲刷耗时约 `49 us`，其尾部写回与微秒级内核耦合会产生固定偏置，将比值向 `1.0` 拉偏；而 Graph 内部逐次 `cudaEventRecord` 本身有约 `3 us` 的双峰抖动！因此 Decode 统一采用符合真实服务驻留特征的**热 L2 + 多副本 KV/权重轮转（`>= 4× L2` 复用距离）+ 整图差值计时（Graph Difference）**，`known_2x` 立即精准收敛至 `0.5001x`、`A/A` 收敛至 `0.9999x`。 |
| **#11** | **高优先级 `comm_stream` 并发多 CTA P2P 使用 `cluster=(1,1,1)`、`epi -> dw2` 并发 60-CTA `droute` 及无准入守卫的 `C->M` 发射** | `EP=8` 重叠窗口内 2-CTA `DeepGEMM` 暴慢 **`+12.7%`**（`57.71 vs 50.40 ms`），偏斜负载下 P2P 膨胀 **`+11.8%`**、整层慢 **`+7.5–8.7 ms`**（见 [`optimizations/moe_and_ep.md`](optimizations/moe_and_ep.md)） | B200 将 `148` SM 配对为 `74` 个 2-SM TPC 对；`47–60` 个 `cluster=(1,1,1)` CTA 散落污染 **`64%–81%`** 的 TPC 对，直接饿死需要整对空闲 TPC 的 2-CTA `DeepGEMM`/`QuACK`；同时 148-CTA QuACK `dw2`/`fc1` 抢占 SM 引发跨卡锁死。改为 **`cluster=(2,1,1)`** 偶数网格 + 作用域 `deep_gemm.set_num_sms(102)` + 延后 `droute` + 有界 `_Sm100EpWaitAdmitKernel` 后彻底根治并由 `TestSm100TpcClusterPackingContract` 锁死。 |

---

## 结语：SM100 逐位确定性系统工程的三大黄金准则

回顾从 Gemma 4 全量 `1,470/1,470` 单元通关到 Qwen3.5 / Qwen3.8 跨栈共享 SM100 核心的完整历程，所有成功的优化最终都归结为三条简单却极其硬核的工程信条：

1. **先钉死唯一浮点归约图，再极致异构物理流水线**：用 `UMMA_K=16` 单链、固定 `R=512/128` Virtual Split、64-Token CPR 边界快照与固定 EP4/TP4 归约树锁死 `P == D == F` 的每一个比特；随后大胆动用 B200 的 `256 KB TMEM`、`2-CTA Cluster`、非对称 Warp 专职化与 `PDL` 重叠，把固定归约序跑得比动态启发式基线更快。
2. **把峰值显存（Peak Memory）当作与延迟同等重要的一等公民**：在 `262K` 超长上下文 RL 中，省下几十 GiB 的瞬态/状态显存（MoE `with_state` + 闭式反向排序省 `3.46–6.72 GiB`、GDN Decode 融合省 `99.6%` / SM100 `auto_cp` 融合反向省 `15.93–25.92 GiB`、QSA 零 Carrier 稀疏反向根除 `+96 GiB` OOM、100 位点 `hc_norm` 省 `40–70 GiB`、`1024`-row 分块头消除 `121–256 GiB` Logits OOM）直接决定了训练能否在单节点跑通以及能开多大的并发批次。
3. **用自动化契约门禁锁死架构演进**：拒绝散落的环境变量开关（统一走 `common/arch.py` 硬件能力派发），拒绝跨模型复制粘贴垂直克隆（统一收敛至无环 `kernels/common/` 参数化共享核心并在 `tests/contracts/test_no_legacy_qwen_traps.py` 与 `tests/contracts/test_docs_and_reuse_contract.py` 中用 AST 静态守卫 `int64` 寻址、零非 I/O 环境变量、子包无环依赖与基准对称性），让每一次底层算子突破都能安全、可复现地转化为端到端强化学习的确定性收益。
