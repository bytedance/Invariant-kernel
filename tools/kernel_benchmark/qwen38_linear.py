# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Flash-Next dense BF16 linear family: Wave 3 SM100 CuTe/DeepGEMM & configured Triton vs cuBLAS.

Family boundary: one bias-free linear ``y = x @ W^T``, ``x [M, K]`` BF16, ``W [N, K]`` BF16, ``y [M, N]`` BF16
(every per-call ``torch.empty`` stays inside the timed body in both arms).
* The 10 attention/GDN/router shapes in ``QWEN38_ATTENTION_BF16_LINEAR_SHAPES`` dispatch through
  ``qwen38_linear.qwen38_bf16_linear_forward`` -> ``_qwen38_linear_sm100`` -> ``_sm100_linear_core``.
* The 3 MoE shared-expert / scalar-gate shapes (``(160, 2560)``, ``(2560, 160)``, ``(1, 2560)``) dispatch through
  ``qwen38_moe_complete.qwen38_moe_linear`` (DeepGEMM ``bf16_gemm_nt`` for ``N > 1``, fixed Triton matmul for ``N == 1``).
* PLE ``value_proj`` (``(2560, 2560)``) and TP4 rollout ``lm_head`` shard (``(62080, 2560)``) run
  ``linear_sm100.run_qwen38_ple_value_sm100_linear_into`` and ``linear_sm100.run_qwen38_tp4_head_sm100_linear_into``
  on SM100 (falling back off-SM100 to ``qwen38_linear_configs.qwen38_linear_config`` +
  ``training_vision.matmul_kernel_persistent``); full untied ``lm_head`` (``(248320, 2560)``) runs
  ``linear_sm100.run_qwen38_head_sm100_linear_into`` on SM100 (falling back to ``training_vision.matmul_persistent(..., block_k=128)`` off-SM100), matching ``transformers/qwen3_8/chunked_output.py:404-444``.
* Full-width ``(2560, 6144)`` QSA/GDN output projection is declared ``not_a_candidate_site`` here because HF/FSDP
  executes the 4-leaf ``K=1536`` SM100 CuTe kernel in the dedicated ``o_projection`` family while rollout TP4
  executes 4 rank-local ``n2560k1536`` leaves + ``symm_p2p`` binary-tree all-reduce.

Training modes drive ``transformers/controlled_linear.ControlledLinear``: ``B`` is a ``reuse`` declaration (two identical
cuBLAS ``torch.mm`` in both arms), and ``F+B`` measures the forward-kernel delta diluted by that shared backward.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from ._bases import (
    LinearFamilyBase,
    Unsupported,
    bind_controlled_linear,
    patch_quack_sm100,
    prepare_rotated_host_inputs,
    randn_bf16,
)

CANDIDATE = "qwen38_linear"
BASELINE = "cublas_linear"
PROVIDERS = (CANDIDATE, CANDIDATE + "_twice", BASELINE)
DECODE_INPUT_COPIES = 16
ROTATION_BYTES = 8 << 30
OUTPUT_CAP_BYTES = 16 << 30
CHUNK_ROWS = 1 << 24

_QL = "src/invariant_kernel/kernels/qwen38/linear.py"
_QS = "src/invariant_kernel/kernels/qwen38/linear_sm100.py"
_QC = "src/invariant_kernel/kernels/qwen38/linear_configs.py"
_QM = "src/invariant_kernel/kernels/qwen38/moe_complete.py"
_QO = "src/invariant_kernel/kernels/qwen38/o_projection_cute.py"
_VT = "src/invariant_kernel/integrations/vllm/qwen3_8/tp.py"
_VP = "src/invariant_kernel/integrations/vllm/qwen3_8/ple.py"
_HA = "src/invariant_kernel/integrations/transformers/qwen3_8/attention.py"
_HP = "src/invariant_kernel/integrations/transformers/qwen3_8/ple.py"
_HC = "src/invariant_kernel/integrations/transformers/qwen3_8/chunked_output.py"

QWEN38_LINEAR_SHAPES = {
    "n3584k2560": {
        "n": 3584, "k": 2560, "count": 12, "phases": "rollout P D (TP4 QSA packed qkv_proj)",
        "training": False, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "rollout TP4 QSA packed qkv_proj (q+gate 3072 + k 256 + v 256)",
        "training_reason": "HF training calls split q_proj/k_proj/v_proj (`n12288k2560`, `n512k2560`); packed TP4 3584x2560 is rollout-only",
        "sources": [f"{_QL}:62 ((3584, 2560): qsa_qkv_tp4)", f"{_QS}:47", f"{_QC}:110", f"{_VT}:55"],
    },
    "n640k2560": {
        "n": 640, "k": 2560, "count": 12, "phases": "rollout P D, HF F (replicated QSA indexer.index_qk_proj)",
        "training": False, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "QSA replicated indexer.index_qk_proj (4Q*128 + 1K*128)",
        "training_reason": "indexer.index_qk_proj runs inside torch.no_grad() in HF training (transformers/qwen3_8/attention.py:216-218); forward-only",
        "sources": [f"{_QL}:63 ((640, 2560): qsa_indexer_qk)", f"{_QS}:56", f"{_HA}:216-218"],
    },
    "n4096k2560": {
        "n": 4096, "k": 2560, "count": 36, "phases": "rollout P D (TP4 GDN packed in_proj_qkvz)",
        "training": False, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "rollout TP4 GDN packed in_proj_qkvz (q 512 + k 512 + v 1536 + z 1536)",
        "training_reason": "HF training splits GDN input projections into in_proj_qkv/z (`n10240k2560`, `n6144k2560`); TP4 4096x2560 is rollout-only",
        "sources": [f"{_QL}:64 ((4096, 2560): gdn_qkvz_tp4)", f"{_QS}:65", f"{_QC}:92", f"{_VT}:55"],
    },
    "n24k2560": {
        "n": 24, "k": 2560, "count": 36, "phases": "rollout P D (TP4 GDN packed in_proj_ba)",
        "training": False, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "rollout TP4 GDN packed in_proj_ba (b 12 + a 12)",
        "training_reason": "HF training calls split in_proj_b and in_proj_a (`n48k2560`, count=72); TP4 24x2560 is rollout-only",
        "sources": [f"{_QL}:65 ((24, 2560): gdn_ba_tp4)", f"{_QS}:74", f"{_QC}:101", f"{_VT}:55"],
    },
    "n2560k1536": {
        "n": 2560, "k": 1536, "count": 48, "phases": "rollout P D (TP4 QSA o_proj 12 + GDN out_proj 36)",
        "training": False, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "rollout TP4 rank-local QSA o_proj (12) + GDN out_proj (36) leaf before symm_p2p tree reduce",
        "training_reason": "HF/FSDP training executes the fused 4-leaf K=6144 -> 2560 CuTe O-projection (`o_projection` family)",
        "sources": [f"{_QL}:66 ((2560, 1536): attn_o_tp4)", f"{_QS}:83", f"{_QC}:131", f"{_VT}:55"],
    },
    "n12288k2560": {
        "n": 12288, "k": 2560, "count": 12, "phases": "HF F/training (QSA q_proj: 24*(256 Q + 256 gate))",
        "training": True, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "HF/FSDP QSA q_proj (q 6144 + output gate 6144)",
        "sources": [f"{_QL}:68 ((12288, 2560): qsa_q_hf)", f"{_QS}:92", f"{_HA}:36,195"],
    },
    "n512k2560": {
        "n": 512, "k": 2560, "count": 72, "phases": "rollout P D (MoE router 48), HF F/training (QSA k_proj/v_proj 24 + MoE router 48)",
        "training": True, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "HF QSA k_proj/v_proj (24) and MoE router gate projection (48)",
        "sources": [f"{_QL}:69 ((512, 2560): qsa_kv_or_router)", f"{_QS}:101", f"{_HA}:37-38", f"{_QM}:40"],
    },
    "n10240k2560": {
        "n": 10240, "k": 2560, "count": 37, "phases": "HF F/training (GDN in_proj_qkv 36 + PLE key_proj 1)",
        "training": True, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "HF/FSDP GDN in_proj_qkv (36; PLE key_proj shares 10240x2560)",
        "sources": [f"{_QL}:70 ((10240, 2560): gdn_qkv_hf)", f"{_QS}:110", f"{_HA}:40,450", f"{_QC}:165"],
    },
    "n6144k2560": {
        "n": 6144, "k": 2560, "count": 36, "phases": "HF F/training (GDN in_proj_z)",
        "training": True, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "HF/FSDP GDN in_proj_z (48*128)",
        "sources": [f"{_QL}:71 ((6144, 2560): gdn_z_hf)", f"{_QS}:119", f"{_HA}:41,451"],
    },
    "n48k2560": {
        "n": 48, "k": 2560, "count": 72, "phases": "HF F/training (GDN in_proj_b 36 + in_proj_a 36)",
        "training": True, "candidate_site": True, "dispatch": "attention_sm100",
        "role": "HF/FSDP GDN in_proj_b and in_proj_a",
        "sources": [f"{_QL}:72 ((48, 2560): gdn_ba_hf)", f"{_QS}:128", f"{_HA}:42-43,452-453"],
    },
    "n160k2560": {
        "n": 160, "k": 2560, "count": 96, "phases": "rollout P D (EP4 shared gate/up 96), HF F (4x virtual EP4 slices)",
        "training": False, "candidate_site": True, "dispatch": "moe_linear",
        "role": "MoE EP4-local shared-expert gate_proj and up_proj (DeepGEMM bf16_gemm_nt)",
        "training_reason": "shared-expert linears run inside the complete-MoE autograd function (transformers/qwen3_8/modeling.py:29-62)",
        "sources": [f"{_QM}:27-43 (qwen38_moe_linear)", f"{_QM}:64-65 (shared_gate_weight, shared_up_weight)"],
    },
    "n2560k160": {
        "n": 2560, "k": 160, "count": 48, "phases": "rollout P D (EP4 shared down 48), HF F (4x virtual EP4 slices)",
        "training": False, "candidate_site": True, "dispatch": "moe_linear",
        "role": "MoE EP4-local shared-expert down_proj (DeepGEMM bf16_gemm_nt)",
        "training_reason": "shared-expert down_proj runs inside the complete-MoE autograd function (transformers/qwen3_8/modeling.py:29-62)",
        "sources": [f"{_QM}:27-43 (qwen38_moe_linear)", f"{_QM}:66 (shared_down_weight)"],
    },
    "n1k2560": {
        "n": 1, "k": 2560, "count": 48, "phases": "rollout P D, HF F (MoE shared-expert scalar gate)",
        "training": False, "candidate_site": True, "dispatch": "moe_scalar",
        "role": "MoE shared-expert scalar gate projection (N=1 fixed Triton matmul)",
        "training_reason": "scalar gate runs inside the complete-MoE autograd function (transformers/qwen3_8/modeling.py:29-62)",
        "sources": [f"{_QM}:30-31 (_fixed_matmul)", f"{_QM}:67 (shared_gate_scalar_weight)"],
    },
    "n2560k2560": {
        "n": 2560, "k": 2560, "count": 1, "phases": "rollout P D, HF F/training (PLE value_proj on layer 1)",
        "training": True, "candidate_site": True, "dispatch": "ple_value_proj",
        "role": "PLE value_proj (2560 -> 2560, SM100 0-ULP Lean/QuACK/DeepGEMM; Triton BLOCK_K=256 fallback)",
        "sources": [f"{_QS}:380 (QWEN38_PLE_VALUE_SM100_DISPATCH)", f"{_VP}:41", f"{_HP}:114", f"{_QC}:153"],
    },
    "n62080k2560": {
        "n": 62080, "k": 2560, "count": 1, "phases": "rollout P D (TP4 lm_head shard 248320/4)",
        "training": False, "candidate_site": True, "dispatch": "tp4_lm_head",
        "role": "rollout TP4 lm_head shard (62080 x 2560, SM100 0-ULP Lean/QuACK/DeepGEMM; Triton BLOCK_K=128 fallback)",
        "training_reason": "HF/FSDP training scores the full untied 248320x2560 lm_head in 1024-row chunks (`n248320k2560` and `selected_head`)",
        "sources": [f"{_QS}:398 (QWEN38_TP4_HEAD_SM100_DISPATCH)", f"{_QC}:165 (lm_head TP4 shard)", f"{_HC}:204-244"],
    },
    "n248320k2560": {
        "n": 248320, "k": 2560, "count": 1, "phases": "HF F/training (untied lm_head, chunked 1024-row blocks in production)",
        "training": True, "candidate_site": True, "dispatch": "full_lm_head",
        "role": "full untied lm_head (vocab 248320, SM100 0-ULP Lean/QuACK/DeepGEMM; Triton BLOCK_K=128 fallback)",
        "sources": [f"{_HC}:204-244 (_head_linear -> run_qwen38_head_sm100_linear_into / matmul_persistent block_k=128)", f"{_QS}:566-592", f"{_QC}:167"],
    },
    "n2560k6144": {
        "n": 2560, "k": 6144, "count": 48, "phases": "HF/FSDP uses 4-leaf CuTe O-projection; rollout uses 4x n2560k1536 + symm_p2p",
        "training": False, "candidate_site": False, "dispatch": "none",
        "role": "full-width QSA o_proj (12) + GDN out_proj (36)",
        "reason": (
            "Qwen3.8 never executes a single-leaf 2560x6144 GEMM: HF/FSDP runs the 4-leaf K=1536 SM100 CuTe "
            "O-projection kernel (kernels/qwen38/o_projection_cute.py, benchmarked in the `o_projection` family) "
            "and rollout TP4 runs 4 rank-local `n2560k1536` leaves + `symm_p2p` binary-tree all-reduce."
        ),
        "training_reason": "benchmarked in the `o_projection` family (`qwen38_o_projection_cute`)",
        "sources": [f"{_QL}:408-434 (qwen38_fsdp_attention_output_projection)", f"{_QO}:151", f"{_HA}:151-168"],
    },
}

REUSE_REASON = (
    "reuse: backward is two cuBLAS torch.mm (dX = dY W, dW = dY^T X) in BOTH arms "
    "(transformers/controlled_linear.py:61-72 ControlledLinear.backward); the programs are identical, "
    "so a ratio would be 1 by construction. Covered by declaration; F+B measures the forward-kernel delta."
)

_CAND_ATTN = (
    "invariant_kernel.kernels.qwen38.linear",
    "invariant_kernel.kernels.qwen38.linear_sm100",
    "invariant_kernel.kernels.common.linear.sm100_core",
    "deep_gemm",
    "quack.gemm_interface",
)
_CAND_MOE_DG = (
    "invariant_kernel.kernels.qwen38.moe_complete",
    "invariant_kernel.kernels.common.linear.fixed_matmul",
    "deep_gemm",
)
_CAND_MOE_SCALAR = (
    "invariant_kernel.kernels.qwen38.moe_complete",
    "invariant_kernel.kernels.common.linear.fixed_matmul",
)
_CAND_CFG = (
    "invariant_kernel.kernels.qwen38.linear_sm100",
    "invariant_kernel.kernels.common.linear.sm100_core",
    "invariant_kernel.kernels.common.arch",
    "invariant_kernel.kernels.qwen38.linear_configs",
    "invariant_kernel.kernels.common.training_vision",
    "deep_gemm",
    "quack.gemm_interface",
)
_CAND_FULL_HEAD = (
    "invariant_kernel.kernels.qwen38.linear_sm100",
    "invariant_kernel.kernels.common.arch",
    "invariant_kernel.kernels.common.training_vision",
    "deep_gemm",
    "quack.gemm_interface",
)
_WRAPPER = "invariant_kernel.integrations.transformers.controlled_linear"


_BASE = LinearFamilyBase(
    model="qwen38",
    candidate=CANDIDATE,
    shapes=QWEN38_LINEAR_SHAPES,
    default_instance="n10240k2560",
    reuse_reason=REUSE_REASON,
    baseline=BASELINE,
    output_cap_bytes=OUTPUT_CAP_BYTES,
    output_cap_note=(
        "single-call cap (round-0 outputs are saved and cloned); "
        "production scores lm_head in 1024-row chunks (transformers/qwen3_8/chunked_output.py:126-150)"
    ),
    decode_input_copies=DECODE_INPUT_COPIES,
    rotation_bytes=ROTATION_BYTES,
    shape_label="QWEN38_LINEAR_SHAPES",
    use_protocol_min_for_na=True,
)

instance_n_k = _BASE.instance_n_k
output_bytes = _BASE.output_bytes
linear_fidelity = _BASE.fidelity
linear_cell_id = _BASE.cell_id
applicability = _BASE.applicability
qwen38_linear_cells = _BASE.cells
candidate_of = _BASE.candidate_of
validate_case = _BASE.validate_case
resource_parts = _BASE.resource_parts
expected_outputs_linear = _BASE.expected_outputs


def provider_modules(provider, case):
    training = case.get("mode", "F_inference") != "F_inference"
    wrapper = (_WRAPPER,) if training else ()
    if provider.removesuffix("_twice") == BASELINE:
        return ("torch.nn.functional", *wrapper)
    instance = case.get("instance")
    if instance is None:
        return tuple(dict.fromkeys((*_CAND_ATTN, *_CAND_MOE_DG, *_CAND_CFG, *_CAND_FULL_HEAD, *wrapper)))
    dispatch = QWEN38_LINEAR_SHAPES[instance]["dispatch"]
    if dispatch == "attention_sm100":
        return (*_CAND_ATTN, *wrapper)
    if dispatch == "moe_linear":
        return (*_CAND_MOE_DG, *wrapper)
    if dispatch == "moe_scalar":
        return (*_CAND_MOE_SCALAR, *wrapper)
    if dispatch == "full_lm_head":
        return (*_CAND_FULL_HEAD, *wrapper)
    return (*_CAND_CFG, *wrapper)


def _randn_bf16(shape, std, generator):
    return randn_bf16(shape, std, generator, chunk_rows=CHUNK_ROWS)


def _generate_linear_base_tensors(m, n, k, seed):
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "x": _randn_bf16((m, k), 1.0, g),
        "w_bf16": _randn_bf16((n, k), k ** -0.5, g),
        "dy": _randn_bf16((m, n), 1.0, g),
    }


def make_linear_inputs(case, seed):
    import torch
    from ._input_cache import load_or_build_cached_dict

    n, k = instance_n_k(case["instance"])
    m, mode = case["length"] * case["concurrency"], case["mode"]
    stem = f"qwen38_linear_inputs_v1_{case['instance']}_M{m}_N{n}_K{k}_s{seed}"
    base = load_or_build_cached_dict(torch, stem, lambda: _generate_linear_base_tensors(m, n, k, seed), mmap=True)
    inputs = {"x": base["x"], "weight": base["w_bf16"].float() if mode != "F_inference" else base["w_bf16"]}
    if mode == "F+B":
        inputs["dy"] = base["dy"]
    return inputs


def _run_configured_matmul(a, w, *, cfg, kernel, num_sms):
    import torch

    b = w.t()
    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(b.shape[1])
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    bm, bn = cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"]
    grid = (min(num_sms, ((m + bm - 1) // bm) * ((n + bn - 1) // bn)),)
    kernel[grid](
        a,
        b,
        c,
        None,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        NUM_SMS=num_sms,
        A_LARGE=a.numel() >= 2**31,
        B_LARGE=b.numel() >= 2**31,
        C_LARGE=c.numel() >= 2**31,
        HAS_BIAS=False,
        **cfg,
    )
    return c


def _run_head_sm100(fn, a, w, out_buf):
    import torch

    a_c = a if a.is_contiguous() else a.contiguous()
    w_c = w if w.is_contiguous() else w.contiguous()
    expected = (int(a_c.shape[0]), int(w_c.shape[0]))
    if (
        out_buf is not None
        and tuple(out_buf.shape) == expected
        and out_buf.device == a_c.device
        and out_buf.dtype is torch.bfloat16
        and out_buf.is_contiguous()
    ):
        out = out_buf
    else:
        out = torch.empty(expected, dtype=torch.bfloat16, device=a_c.device)
    fn(a_c, w_c, out)
    return out


def bind_linear(provider, case, modules, inputs, route):
    import torch
    mode, x, weight, dy = case["mode"], inputs["x"], inputs["weight"], inputs.get("dy")
    if mode == "B":
        raise Unsupported("B is a reuse declaration (identical cuBLAS backward in both arms); no adapter exists")
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
    instance = case["instance"]
    shape = QWEN38_LINEAR_SHAPES[instance]
    dispatch = shape["dispatch"]
    out_buf = None
    if provider == BASELINE:
        forward_kernel, call, kernel_desc = (
            torch.nn.functional.linear,
            "torch.nn.functional.linear (cuBLAS)",
            "cuBLAS (torch.nn.functional.linear)",
        )
    elif dispatch == "attention_sm100":
        fn = named["linear"].qwen38_bf16_linear_forward
        out_buf = torch.empty((x.shape[0], shape["n"]), dtype=torch.bfloat16, device=x.device)
        forward_kernel = lambda a, w, _o=out_buf: fn(a, w, output=_o)
        call = "qwen38_bf16_linear_forward"
        kernel_desc = "Wave 3 _qwen38_linear_sm100 (Lean/QuACK/DeepGEMM UMMA_K=16)"
    elif dispatch in ("moe_linear", "moe_scalar"):
        forward_kernel = named["moe_complete"].qwen38_moe_linear
        call = "qwen38_moe_linear"
        kernel_desc = "fixed Triton matmul (N == 1)" if shape["n"] == 1 else "DeepGEMM bf16_gemm_nt compiled_dims=nk"
    elif dispatch in ("ple_value_proj", "tp4_lm_head"):
        arch_mod = named.get("arch")
        sm100_mod = named.get("linear_sm100")
        use_sm100 = (
            x.is_cuda
            and arch_mod is not None
            and sm100_mod is not None
            and arch_mod.is_sm100(x.device)
        )
        if use_sm100:
            if dispatch == "ple_value_proj":
                fn = sm100_mod.run_qwen38_ple_value_sm100_linear_into
                call = "run_qwen38_ple_value_sm100_linear_into"
                kernel_desc = "SM100 0-ULP PLE value_proj (Lean/QuACK/DeepGEMM UMMA_K=16)"
            else:
                fn = sm100_mod.run_qwen38_tp4_head_sm100_linear_into
                call = "run_qwen38_tp4_head_sm100_linear_into"
                kernel_desc = "SM100 0-ULP TP4 lm_head shard (Lean/QuACK/DeepGEMM UMMA_K=16)"
            out_buf = torch.empty((x.shape[0], shape["n"]), dtype=torch.bfloat16, device=x.device)
            forward_kernel = lambda a, w, _fn=fn, _o=out_buf: _run_head_sm100(_fn, a, w, _o)
        else:
            cfg_fn = named["linear_configs"].qwen38_linear_config
            kernel = named["training_vision"].matmul_kernel_persistent
            cfg = cfg_fn(int(x.shape[0]), shape["n"], shape["k"])
            num_sms = (
                int(torch.cuda.get_device_properties(x.device).multi_processor_count)
                if x.is_cuda
                else 1
            )
            forward_kernel = lambda a, w, _c=cfg, _k=kernel, _s=num_sms: _run_configured_matmul(
                a, w, cfg=_c, kernel=_k, num_sms=_s,
            )
            site = "ple_value_proj" if dispatch == "ple_value_proj" else "lm_head"
            call = f"matmul_kernel_persistent(qwen38_linear_config, site='{site}')"
            kernel_desc = f"persistent Triton matmul (BLOCK_K={cfg['BLOCK_SIZE_K']}, qwen38_linear_config)"
    else:
        arch_mod = named.get("arch")
        head_mod = named.get("linear_sm100")
        use_sm100_head = (
            x.is_cuda
            and arch_mod is not None
            and head_mod is not None
            and arch_mod.is_sm100(x.device)
        )
        if use_sm100_head:
            fn = head_mod.run_qwen38_head_sm100_linear_into
            out_buf = torch.empty((x.shape[0], shape["n"]), dtype=torch.bfloat16, device=x.device)
            forward_kernel = lambda a, w, _fn=fn, _o=out_buf: _run_head_sm100(_fn, a, w, _o)
            call = "run_qwen38_head_sm100_linear_into"
            kernel_desc = "SM100 0-ULP LM-head (Lean/QuACK/DeepGEMM, chunked_output._head_linear)"
        else:
            mp = named["training_vision"].matmul_persistent
            forward_kernel = lambda a, w: mp(a, w.t(), block_k=128)
            call = "training_vision.matmul_persistent(block_k=128)"
            kernel_desc = "persistent Triton matmul (BLOCK_K=128, chunked_output._head_linear)"

    if getattr(named.get("deep_gemm"), "__version__", None) is not None and provider != BASELINE:
        route["deep_gemm_version"] = named["deep_gemm"].__version__
    n, k = instance_n_k(instance)
    route.update(
        call=call, workspace_bytes=None,
        configuration={
            "n": n, "k": k, "m": x.shape[0], "dispatch": dispatch,
            "x_dtype": str(x.dtype), "output_dtype": "torch.bfloat16", "kernel": kernel_desc,
            "master_weight": "FP32 (BF16-representable)" if mode != "F_inference" else None,
            "wire_cast": "inside the timed body (ControlledLinear.forward weight.to(bf16))" if mode != "F_inference" else None,
        },
    )
    run = bind_controlled_linear(
        mode, named, x, weight, dy, forward_kernel, route,
        backward_desc="ControlledLinear.backward: torch.mm(dY, W), torch.mm(dY^T, X).to(FP32) (cuBLAS, both arms)",
    )
    if out_buf is not None:
        run._prepared_buffers = (out_buf,)
    return run


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    patch_quack_sm100()
    base = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=make_linear_inputs,
        bind_fn=lambda _idx, d, route: bind_linear(base, c, modules, d, route), tag="qwen38_linear",
    )


LINEAR_CONTROLS = tuple(
    {"tag": tag, "control": control, "mode": mode, "instance": instance, "n": n, "phase": phase}
    for tag, control, mode, instance, n, phase in (
        ("aa", "aa", "F_inference", "n10240k2560", 16384, "prefill"),
        ("aa", "aa", "F+B", "n10240k2560", 16384, "prefill"),
        ("2x", "known_2x", "F_inference", "n10240k2560", 16384, "prefill"),
        ("2x", "known_2x", "F+B", "n10240k2560", 16384, "prefill"),
        ("aa", "aa", "F_inference", "n4096k2560", 1, "decode"),
        ("2x", "known_2x", "F_inference", "n4096k2560", 1, "decode"),
    )
)

template = _BASE.template
measurement = _BASE.measurement
manifest_fidelity = _BASE.manifest_fidelity
report_describe = _BASE.report_describe


def report_info(*, fam, instance, mode, phase, baseline="", version="", extra="", **_):
    del phase, baseline
    describe = report_describe(instance)
    blurb = (
        f"Baseline: {fam['baseline_name']} (`{fam['baseline']}`, `torch.nn.functional.linear`) "
        f"torch {version}" + (f"; {extra}" if extra else "") + "."
    )
    reuse = None
    if mode == "F+B":
        reuse = (
            "F+B: both arms run `ControlledLinear` (candidate/cuBLAS forward, then shared `torch.mm` "
            "backward), so the ratio isolates forward arithmetic diluted by shared backward; B is declared reuse."
        )
    return {"describe": describe, "blurb": blurb, "reuse": reuse}
