# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract & 2-GPU SM100 FSDP2 tests for GLM-5.3 FP8 AllGather & BF16 D2H offload."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import threading
import time
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy
from torch.distributed.tensor import DTensor, Shard
from torch.utils.checkpoint import checkpoint

from _shared.dist import has_sm100_multi_gpu, require_sm100_multi_gpu, run_nccl_mp
from _shared.numerics import diff_bits
from invariant_kernel.integrations.veomni import fp8_all_gather as fp8_ag
from invariant_kernel.integrations.veomni import fsdp2_cpu_offload_opt as offload_opt
from invariant_kernel.integrations.veomni.fp8_all_gather import (
    Glm5Fp8Weight,
    _AsyncBf16GradOffloader,
    _cpu_bf16_to_fp32_copy_or_add,
    bf16_grad_d2h_stats,
    configure_glm5_fsdp2_comm_overlap,
    drain_bf16_grad_d2h,
    expand_tile_words_to_packed_scale,
    extract_fp8_weight_for_deepgemm,
    extract_packed_tile_words,
    glm5_fp8_cache_stats,
    hook_optimizer_fp8_cache_invalidation,
    install_fsdp2_bf16_grad_d2h_patch,
    invalidate_glm5_fp8_weight_cache,
    register_glm5_fp8_all_gather,
    release_bf16_grad_d2h_buffers,
    release_glm5_fp8_weight_cache,
    unpack_tile_words_to_fp32,
)
from invariant_kernel.kernels.common.fp8.linear import (
    sm100_fp8_linear_forward,
)
from invariant_kernel.kernels.common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_forward,
)
from invariant_kernel.kernels.common.fp8.quant import (
    dequant_fp8_weight_blocks,
    fp8_quantize_weight_128x128,
    unpack_fp8_weight_ue8m0_scales,
)


# ---------------------------------------------------------------------------
# Pure-CPU Contract & Unit Tests (run under default `pytest --contract`)
# ---------------------------------------------------------------------------


@pytest.mark.trainer
@pytest.mark.contract
def test_fp8_all_gather_zero_env_knobs_and_public_api_contract() -> None:
    """Verify Decision 0011 zero non-I/O env switches and required public API exports."""
    src_path = Path(inspect.getsourcefile(fp8_ag) or "")
    assert src_path.is_file()
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            raise AssertionError(
                f"Decision 0011 violation: unexpected os.{node.attr} access in {src_path}"
            )
    for sym in (
        "Glm5Fp8Weight",
        "collect_fp32_optimizer_state_param_ids",
        "register_glm5_fp8_all_gather",
        "prefill_glm5_cpu_fp8_weight_cache",
        "invalidate_glm5_fp8_weight_cache",
        "release_glm5_fp8_weight_cache",
        "hook_optimizer_fp8_cache_invalidation",
        "install_fsdp2_bf16_grad_d2h_patch",
        "drain_bf16_grad_d2h",
        "configure_glm5_fsdp2_comm_overlap",
    ):
        assert hasattr(fp8_ag, sym), f"Missing exported symbol {sym}"

    # Verify fsdp2_cpu_offload_opt also obeys Decision 0011 (only pure cache path XDG_CACHE_HOME allowed).
    off_path = Path(inspect.getsourcefile(offload_opt) or "")
    assert off_path.is_file()
    off_tree = ast.parse(off_path.read_text(encoding="utf-8"))
    allowed_io_cache_env = frozenset({"XDG_CACHE_HOME"})
    parents = {child: parent for parent in ast.walk(off_tree) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(off_tree):
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            parent = parents.get(node)
            call_node: ast.Call | None = None
            if node.attr == "getenv" and isinstance(parent, ast.Call) and parent.func is node:
                call_node = parent
            elif (
                node.attr == "environ"
                and isinstance(parent, ast.Attribute)
                and parent.attr == "get"
                and isinstance(parents.get(parent), ast.Call)
                and parents[parent].func is parent  # type: ignore[union-attr]
            ):
                call_node = parents[parent]  # type: ignore[assignment]
            if (
                call_node is not None
                and call_node.args
                and isinstance(call_node.args[0], ast.Constant)
                and call_node.args[0].value in allowed_io_cache_env
            ):
                continue
            raise AssertionError(
                f"Decision 0011 violation: unexpected os.{node.attr} access in {off_path}"
            )

    for sym in (
        "enable_backward_overlapped_cpu_adamw",
        "backward_overlapped_cpu_adamw_step",
    ):
        assert hasattr(offload_opt, sym), f"Missing exported symbol {sym} on fsdp2_cpu_offload_opt"
    assert inspect.signature(offload_opt.enable_backward_overlapped_cpu_adamw).parameters["enabled"].default is True
    assert inspect.signature(offload_opt.backward_overlapped_cpu_adamw_step).parameters["enabled"].default is True

    # Verify precision-hardened defaults (routed experts only, shared NCCL comm, BF16 RS on BF16 groups
    # while preserving FP32 RS on FP32 router/indexer/norm groups, small FP32 groups kept unsharded
    # after forward, Step-0 CPU FP8 pre-fill, BF16 optimizer states).
    reg_sig = inspect.signature(register_glm5_fp8_all_gather)
    assert reg_sig.parameters["include_dense_linears"].default is False
    assert reg_sig.parameters["gpu_l2_cache"].default is True
    assert reg_sig.parameters["bf16_optimizer_states"].default is True
    assert reg_sig.parameters["prefill_cpu_cache"].default is True
    comm_sig = inspect.signature(configure_glm5_fsdp2_comm_overlap)
    assert comm_sig.parameters["separate_reduce_scatter_group"].default is False
    assert comm_sig.parameters["reduce_scatter_max_input_buffers"].default == 3
    assert comm_sig.parameters["bf16_reduce_scatter"].default is True
    assert comm_sig.parameters["bf16_reduce_scatter_fp32_groups"].default is False
    assert comm_sig.parameters["keep_small_fp32_groups_unsharded_after_forward"].default is True
    assert comm_sig.parameters["coalesce_small_fp32_groups"].default is False
    assert comm_sig.parameters["forward_prefetch_blocks"].default == 1
    hook_sig = inspect.signature(hook_optimizer_fp8_cache_invalidation)
    assert hook_sig.parameters["bf16_optimizer_states"].default is True
    rel_sig = inspect.signature(release_glm5_fp8_weight_cache)
    assert rel_sig.parameters["gpu_only"].default is False
    assert fp8_ag._DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES == 8 * 1024 * 1024 * 1024
    assert fp8_ag._OFFLOAD_GPU_L2_MIN_DEVICE_BYTES == 140 * 1024 * 1024 * 1024
    assert fp8_ag._DEFAULT_OFFLOAD_GPU_L2_FP8_CACHE_MAX_BYTES == 24 * 1024 * 1024 * 1024


@pytest.mark.trainer
@pytest.mark.contract
def test_glm5_fp8_weight_wrapper_cpu_contracts() -> None:
    """Verify Glm5Fp8Weight metadata, scale properties, FSDP2 views, and fail-closed ops."""
    torch.manual_seed(0)
    w_raw = torch.randn((2, 256, 512), dtype=torch.bfloat16)
    q_ref, s_fp32_ref = fp8_quantize_weight_128x128(
        w_raw, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=False
    )
    # Build packed int32 UE8M0 tile words on CPU matching SM100 layout.
    exp = (s_fp32_ref.view(torch.int32) >> 23) & 0xFF  # [2, 2, 4]
    tw = (
        exp[..., 0] | (exp[..., 1] << 8) | (exp[..., 2] << 16) | (exp[..., 3] << 24)
    ).unsqueeze(-1).to(torch.int32).contiguous()  # [2, 2, 1]
    s_packed = expand_tile_words_to_packed_scale(tw)
    assert s_packed.shape == (2, 256, 1)
    assert s_packed.stride() == (256, 1, 256)

    wrapper = Glm5Fp8Weight(q_ref, s_packed, tile_words=tw)
    assert isinstance(wrapper, torch.Tensor)
    assert wrapper.dtype is torch.bfloat16
    assert tuple(wrapper.shape) == (2, 256, 512)
    assert wrapper.is_contiguous()
    assert wrapper.to_local() is wrapper
    assert wrapper.scale_req is wrapper.scale_packed
    assert torch.equal(wrapper.scale_fp32, s_fp32_ref)
    assert torch.equal(wrapper.scale, s_fp32_ref)

    # FSDP2 metadata-preserving views & sentinels.
    for view_t in (
        wrapper.detach(),
        torch.ops.aten.alias.default(wrapper),
        torch.as_strided(wrapper, wrapper.shape, wrapper.stride(), 0),
        wrapper.view(wrapper.shape),
    ):
        assert isinstance(view_t, Glm5Fp8Weight)
        assert view_t.qdata.data_ptr() == wrapper.qdata.data_ptr()
        assert view_t.scale_packed.data_ptr() == wrapper.scale_packed.data_ptr()

    empty_sentinel = wrapper.new_empty((0, 512))
    assert type(empty_sentinel) is torch.Tensor
    assert empty_sentinel.dtype is torch.bfloat16
    assert tuple(empty_sentinel.shape) == (0, 512)

    zeros_t = torch.zeros_like(wrapper)
    assert type(zeros_t) is torch.Tensor
    assert zeros_t.dtype is torch.bfloat16
    assert tuple(zeros_t.shape) == (2, 256, 512)

    # Dequantize parity.
    deq = wrapper.dequantize(dtype=torch.bfloat16)
    deq_ref = dequant_fp8_weight_blocks(q_ref, s_fp32_ref, dtype=torch.bfloat16)
    assert torch.equal(deq, deq_ref)

    # extract_fp8_weight_for_deepgemm returns (qdata, scale_packed) zero-copy.
    q_ex, sp_ex = extract_fp8_weight_for_deepgemm(wrapper)
    assert q_ex is wrapper.qdata and sp_ex is wrapper.scale_packed

    # Unsupported arithmetic fails closed.
    with pytest.raises(NotImplementedError):
        _ = wrapper + 1.0


@pytest.mark.trainer
@pytest.mark.contract
@pytest.mark.parametrize(
    "shape",
    [
        (4, 256, 256),    # K=256 (non-512 multiple, 2 k_tiles in 1 int32 word)
        (2, 512, 384),    # K=384 (3 k_tiles in 1 int32 word)
        (2, 256, 2048),   # GLM-5.3 down_proj K
        (256, 6144),      # 2D dense linear
        (512, 256),       # 2D non-512-multiple K
        (128, 512),       # 1-tile (1, 1) stride(-1)==1 anti-regression for uint8 view
    ],
)
def test_tile_word_pack_expand_unpack_roundtrip_cpu(shape: tuple[int, ...]) -> None:
    """Verify compact tile-word extraction, in-place/out-of-place MN-major expand, and FP32 unpack."""
    torch.manual_seed(17)
    w = torch.randn(shape, dtype=torch.bfloat16)
    _, s_fp32 = fp8_quantize_weight_128x128(
        w, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=False
    )
    k = shape[-1]
    k_tiles = s_fp32.shape[-1]
    k_packed = (k + 511) >> 9
    exp = (s_fp32.view(torch.int32) >> 23) & 0xFF
    pad = k_packed * 4 - k_tiles
    if pad:
        exp = torch.nn.functional.pad(exp, (0, pad), value=0)
    exp4 = exp.view(*s_fp32.shape[:-1], k_packed, 4)
    tw = (
        exp4[..., 0] | (exp4[..., 1] << 8) | (exp4[..., 2] << 16) | (exp4[..., 3] << 24)
    ).to(torch.int32).contiguous()

    packed = expand_tile_words_to_packed_scale(tw)
    extracted = extract_packed_tile_words(packed)
    assert torch.equal(extracted, tw)
    assert extracted.stride(-1) == 1
    assert extracted.view(-1).view(torch.uint8).numel() == extracted.numel() * 4

    packed_inplace = torch.empty_strided(packed.shape, packed.stride(), dtype=torch.int32)
    packed_inplace.fill_(-1)
    expand_tile_words_to_packed_scale(tw, out=packed_inplace)
    assert torch.equal(packed_inplace, packed)

    unpacked_from_tw = unpack_tile_words_to_fp32(tw, k=k)
    unpacked_from_packed = unpack_fp8_weight_ue8m0_scales(packed, n=shape[-2], k=k)
    assert torch.equal(unpacked_from_tw, s_fp32)
    assert torch.equal(unpacked_from_packed, s_fp32)


@pytest.mark.trainer
@pytest.mark.contract
@pytest.mark.parametrize("numel", [17, 1024, 1024 * 1024, 2 * 1024 * 1024 + 37])
def test_cpu_bf16_to_fp32_copy_and_chunked_add_0ulp(numel: int) -> None:
    """Verify chunked L2-hot BF16->FP32 copy & add match reference bit-for-bit (0-ULP)."""
    torch.manual_seed(numel)
    src = torch.randn((numel,), dtype=torch.bfloat16)
    dst_init = torch.randn((numel,), dtype=torch.float32)
    scratch: list[torch.Tensor | None] = [None]

    dst_copy = torch.empty_like(dst_init)
    _cpu_bf16_to_fp32_copy_or_add(dst_copy, src, accumulate=False, scratch_holder=scratch)
    assert torch.equal(dst_copy, src.to(torch.float32))

    dst_add = dst_init.clone()
    _cpu_bf16_to_fp32_copy_or_add(dst_add, src, accumulate=True, scratch_holder=scratch)
    ref_add = dst_init.clone()
    ref_add.add_(src.to(torch.float32))
    assert torch.equal(dst_add, ref_add)


@pytest.mark.trainer
@pytest.mark.contract
def test_async_bf16_grad_offloader_fifo_and_error_propagation_cpu() -> None:
    """Verify _AsyncBf16GradOffloader MB1 copy + MB2+ FIFO add exactness and error surfacing."""
    off = _AsyncBf16GradOffloader(pool_size=2, queue_maxsize=2, pin_memory=False, num_threads=2)
    torch.manual_seed(42)
    g1 = torch.randn((4096,), dtype=torch.bfloat16)
    g2 = torch.randn((4096,), dtype=torch.bfloat16)
    g3 = torch.randn((4096,), dtype=torch.bfloat16)

    dst_a = torch.empty((2048,), dtype=torch.float32)
    dst_b = torch.empty((2048,), dtype=torch.float32)
    off.enqueue(g1, [(dst_a, 0, (2048,), (1,), False), (dst_b, 2048, (2048,), (1,), False)])
    off.enqueue(g2, [(dst_a, 0, (2048,), (1,), True), (dst_b, 2048, (2048,), (1,), True)])
    off.enqueue(g3, [(dst_a, 0, (2048,), (1,), True), (dst_b, 2048, (2048,), (1,), True)])
    off.drain()

    ref_a = g1[:2048].float() + g2[:2048].float() + g3[:2048].float()
    ref_b = g1[2048:].float() + g2[2048:].float() + g3[2048:].float()
    assert torch.equal(dst_a, ref_a)
    assert torch.equal(dst_b, ref_b)
    assert off.completed_jobs == 3

    # Error injection surfaces on drain().
    class _FailingEvent:
        def synchronize(self) -> None:
            raise RuntimeError("injected D2H failure")

    off.enqueue(
        g1,
        [(dst_a, 0, (2048,), (1,), False)],
        record_event_fn=_FailingEvent,
    )
    with pytest.raises(RuntimeError, match="injected D2H failure"):
        off.drain()

    # Verify 6-tuple MB1 direct BF16 -> MB2 exact 0-ULP FP32 promotion -> MB3 FP32 add FIFO!
    mb1_bf16 = torch.empty((2048,), dtype=torch.bfloat16)
    mb2_f32 = torch.empty((2048,), dtype=torch.float32)
    off.enqueue(g1, [(mb1_bf16, 0, (2048,), (1,), False, None)])
    off.enqueue(g2, [(mb2_f32, 0, (2048,), (1,), True, mb1_bf16)])
    off.enqueue(g3, [(mb2_f32, 0, (2048,), (1,), True, None)])
    off.drain()
    assert torch.equal(mb1_bf16, g1[:2048])
    assert torch.equal(mb2_f32, ref_a)
    off.release_idle_buffers()


@pytest.mark.trainer
@pytest.mark.contract
@pytest.mark.parametrize("numel", [1, 15, 17, 63, 64, 65, 1024, 131073])
def test_avx512_bf16_grad_copy_promote_accumulate_and_norm_0ulp_cpu(numel: int) -> None:
    """Verify MB1 direct BF16 NT copy, MB2 BF16->FP32 promotion, MB3+ add, and BF16 L2 norm."""
    torch.manual_seed(numel + 7)
    g1 = torch.randn((numel,), dtype=torch.bfloat16)
    g2 = torch.randn((numel,), dtype=torch.bfloat16)
    g3 = torch.randn((numel,), dtype=torch.bfloat16)
    scratch: list[torch.Tensor | None] = [None]

    # MB1 direct BF16 copy (tests aligned & unaligned slices too).
    dst_bf16 = torch.empty((numel,), dtype=torch.bfloat16)
    _cpu_bf16_to_fp32_copy_or_add(dst_bf16, g1, accumulate=False, scratch_holder=scratch)
    assert torch.equal(dst_bf16, g1)

    # MB2 exact 0-ULP promotion: dst_f32 = f32(prev_bf16) + f32(g2).
    dst_f32 = torch.empty((numel,), dtype=torch.float32)
    _cpu_bf16_to_fp32_copy_or_add(
        dst_f32, g2, accumulate=True, scratch_holder=scratch, prev_bf16=dst_bf16
    )
    ref_mb2 = g1.float() + g2.float()
    assert torch.equal(dst_f32, ref_mb2)

    # MB3+ exact 0-ULP FP32 += f32(g3).
    _cpu_bf16_to_fp32_copy_or_add(dst_f32, g3, accumulate=True, scratch_holder=scratch)
    ref_mb3 = ref_mb2 + g3.float()
    assert torch.equal(dst_f32, ref_mb3)

    # AVX-512 BF16 sum of squares parity vs FP64 reference.
    avx_lib = offload_opt._get_avx512_cpu_offload_lib()
    if avx_lib is not None:
        ss = float(avx_lib.bf16_sum_sq(g1.data_ptr(), numel, 4))
        ref_ss = float((g1.double() * g1.double()).sum().item())
        assert abs(ss - ref_ss) <= max(1e-5, 1e-5 * ref_ss)


@pytest.mark.trainer
@pytest.mark.contract
def test_avx512_mixed_precision_cpu_adamw_determinism_clip_and_loss_parity_cpu() -> None:
    """Verify single-pass AVX-512 BF16-grad / BF16-state SR CPU AdamW accuracy, determinism & clip."""
    offload_opt.install_fast_cpu_clip_grad_norm_patch()

    # 1. Exact parity on prime/tail lengths for (FP32 p, BF16 g, FP32 m/v), maximize & deferred clip.
    for maximize in (False, True):
        for n in (1, 15, 17, 65537):
            torch.manual_seed(1000 + n + int(maximize))
            p_ref = nn.Parameter(torch.randn((n,), dtype=torch.float32))
            p_cand = nn.Parameter(p_ref.detach().clone())
            g_bf16 = torch.randn((n,), dtype=torch.bfloat16)

            opt_ref = torch.optim.AdamW([p_ref], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.05, maximize=maximize)
            opt_cand = torch.optim.AdamW([p_cand], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.05, maximize=maximize)
            offload_opt.configure_cpu_offload_adamw(opt_cand, forward_pipelined_step=False)

            p_cand.grad_dtype = None
            for _step in range(3):
                p_ref.grad = g_bf16.float()
                p_cand.grad = g_bf16.clone()
                torch.nn.utils.clip_grad_norm_([p_ref], max_norm=0.5)
                with offload_opt.deferred_cpu_grad_clip(opt_cand):
                    # Apply exact same scalar clip_coef as ref (computed from FP32 grad).
                    norm_ref = torch.linalg.vector_norm(g_bf16.float(), ord=2)
                    torch.nn.utils.clip_grads_with_norm_([p_cand], 0.5, norm_ref)
                    opt_cand.step()
                opt_ref.step()

            assert torch.allclose(p_cand.detach(), p_ref.detach(), atol=2e-6, rtol=1e-5), (
                f"FP32-state BF16-grad mismatch (n={n}, maximize={maximize}, "
                f"max_diff={(p_cand - p_ref).abs().max().item()})"
            )

    # 2. BF16-state SR: 0-ULP thread-count invariance + deferred clip 0-ULP + excluded FP32 param.
    torch.manual_seed(2026)
    p_init = torch.randn((65551,), dtype=torch.float32)
    g_init_bf16 = torch.randn((65551,), dtype=torch.bfloat16)
    p_small_init = torch.randn((64,), dtype=torch.float32)
    g_small_init = torch.randn((64,), dtype=torch.float32)

    results_by_threads: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for n_threads in (1, 4, 8):
        p_big = nn.Parameter(p_init.clone())
        p_small = nn.Parameter(p_small_init.clone())
        opt = torch.optim.AdamW([p_big, p_small], lr=5e-3, betas=(0.9, 0.999), weight_decay=0.01)
        offload_opt.configure_cpu_offload_adamw(
            opt,
            forward_pipelined_step=False,
            state_dtype=torch.bfloat16,
            fp32_state_param_ids={id(p_small)},
        )
        p_big.grad_dtype = None
        with offload_opt._scoped_cpu_threads(n_threads):
            for s in range(4):
                p_big.grad = g_init_bf16.clone() if (s % 2 == 0) else g_init_bf16.float()
                p_small.grad = g_small_init.clone()
                with offload_opt.deferred_cpu_grad_clip(opt):
                    torch.nn.utils.clip_grads_with_norm_(
                        [p_big, p_small], 1.0, torch.tensor(4.0, dtype=torch.float32)
                    )
                    opt.step()
        assert opt.state[p_big]["exp_avg"].dtype is torch.bfloat16
        assert opt.state[p_big]["exp_avg_sq"].dtype is torch.bfloat16
        assert opt.state[p_small]["exp_avg"].dtype is torch.float32
        assert opt.state[p_small]["exp_avg_sq"].dtype is torch.float32
        results_by_threads[n_threads] = (
            p_big.detach().clone(),
            opt.state[p_big]["exp_avg"].clone(),
            opt.state[p_big]["exp_avg_sq"].clone(),
        )

    for nt in (4, 8):
        assert torch.equal(results_by_threads[1][0], results_by_threads[nt][0])
        assert torch.equal(results_by_threads[1][1], results_by_threads[nt][1])
        assert torch.equal(results_by_threads[1][2], results_by_threads[nt][2])

    # 3. 20-step MLP loss parity vs FP32 reference for BOTH beta2=0.95 and beta2=0.999!
    for betas in ((0.9, 0.95), (0.9, 0.999)):
        torch.manual_seed(99)
        x = torch.randn((32, 128), dtype=torch.float32)
        target = torch.randn((32, 128), dtype=torch.float32)

        def _make_mlp() -> nn.Sequential:
            torch.manual_seed(1234)
            return nn.Sequential(nn.Linear(128, 256, bias=False), nn.GELU(), nn.Linear(256, 128, bias=False))

        m_ref = _make_mlp()
        m_bf16 = _make_mlp()
        o_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3, betas=betas, weight_decay=0.01)
        o_bf16 = torch.optim.AdamW(m_bf16.parameters(), lr=1e-3, betas=betas, weight_decay=0.01)
        offload_opt.configure_cpu_offload_adamw(
            o_bf16, forward_pipelined_step=False, state_dtype=torch.bfloat16
        )
        for p in m_bf16.parameters():
            p.grad_dtype = None

        loss_ref_val = 0.0
        loss_bf16_val = 0.0
        for _ in range(20):
            o_ref.zero_grad(set_to_none=True)
            o_bf16.zero_grad(set_to_none=True)
            l_ref = torch.nn.functional.mse_loss(m_ref(x), target)
            l_ref.backward()
            l_bf16 = torch.nn.functional.mse_loss(m_bf16(x), target)
            l_bf16.backward()
            for p in m_bf16.parameters():
                p.grad = p.grad.to(torch.bfloat16)
            o_ref.step()
            o_bf16.step()
            loss_ref_val = float(l_ref.item())
            loss_bf16_val = float(l_bf16.item())

        assert abs(loss_bf16_val - loss_ref_val) < 5e-4, (
            f"BF16-state SR MLP loss drifted for betas={betas}: "
            f"ref={loss_ref_val:.6f} vs bf16={loss_bf16_val:.6f}"
        )


@pytest.mark.trainer
@pytest.mark.contract
def test_hook_optimizer_invalidation_preserves_zero_step_hooks_contract() -> None:
    """Verify optimizer cache-invalidation wrapper never sets _optimizer_step_post_hooks."""
    model = nn.Linear(128, 128, bias=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    assert not offload_opt._has_optimizer_step_hooks(opt)

    assert hook_optimizer_fp8_cache_invalidation(opt, model)
    # Must remain False so fsdp2_cpu_offload_opt forward-pipelined CPU AdamW stays active!
    assert not offload_opt._has_optimizer_step_hooks(opt)

    # Calling step() triggers invalidation callback cleanly.
    invalidated = []
    orig_inv = fp8_ag.invalidate_glm5_fp8_weight_cache

    class _DummyHook:
        def invalidate_cache(self) -> None:
            invalidated.append(1)

    model._glm5_fp8_ag_hooks = [_DummyHook()]  # type: ignore[assignment]
    try:
        x = torch.randn((4, 128))
        model(x).sum().backward()
        opt.step()
        assert len(invalidated) == 1
    finally:
        assert fp8_ag.invalidate_glm5_fp8_weight_cache is orig_inv


@pytest.mark.trainer
@pytest.mark.contract
def test_fp8_all_gather_multi_param_group_fsdp_state_contract_cpu() -> None:
    """Verify multi-group FSDP2 states (e.g. BF16 + native_fp32_param_groups) never hit singular _fsdp_param_group."""
    from torch.distributed.fsdp import FSDPModule

    class _FakeParam:
        def __init__(self, mp_policy: MixedPrecisionPolicy) -> None:
            self.mp_policy = mp_policy
            self.dtype_inits: list[MixedPrecisionPolicy] = []

        def init_dtype_attrs(self, mp: MixedPrecisionPolicy) -> None:
            self.dtype_inits.append(mp)

    class _FakeGroup:
        def __init__(self, mp_policy: MixedPrecisionPolicy) -> None:
            self.mp_policy = mp_policy
            self._reset_sharded_params = False
            self.fsdp_params = [_FakeParam(mp_policy)]
            self.sep_rs_calls = 0

        def _set_separate_reduce_scatter_group(self, enable: bool, _cache: dict[Any, Any]) -> None:
            if enable:
                self.sep_rs_calls += 1

    class _MultiGroupState:
        def __init__(self, groups: list[_FakeGroup]) -> None:
            self._fsdp_param_groups = groups

        @property
        def _fsdp_param_group(self) -> Any:
            raise AssertionError("Must iterate _fsdp_param_groups (plural), never _fsdp_param_group")

    class _FakeFsdpLayer(nn.Module, FSDPModule):
        def __new__(cls, *_args: Any, **_kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, state: _MultiGroupState) -> None:
            super().__init__()
            self._state = state
            self.rs_buf_calls: list[int] = []

        def _get_fsdp_state(self) -> Any:
            return self._state

        def set_reduce_scatter_max_input_buffers(self, n: int, recurse: bool = True) -> None:
            del recurse
            self.rs_buf_calls.append(n)

    bf16_grp = _FakeGroup(MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
    fp32_grp = _FakeGroup(MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32))
    wrapper = nn.Sequential(_FakeFsdpLayer(_MultiGroupState([bf16_grp, fp32_grp])))

    summary = configure_glm5_fsdp2_comm_overlap(
        wrapper,
        separate_reduce_scatter_group=True,
        reduce_scatter_max_input_buffers=3,
        bf16_reduce_scatter=True,
    )
    assert summary["fsdp_modules"] == 1
    assert summary["separate_rs_enabled"] == 1
    assert summary["rs_max_input_buffers_set"] == 1
    assert summary["bf16_rs_groups"] == 1
    assert summary["bf16_rs_fp32_groups"] == 0
    assert bf16_grp.mp_policy.reduce_dtype is torch.bfloat16
    # Default bf16_reduce_scatter_fp32_groups=False preserves full FP32 RS on FP32 router/norm groups.
    assert fp32_grp.mp_policy.param_dtype is torch.float32
    assert fp32_grp.mp_policy.reduce_dtype is torch.float32
    assert bf16_grp.sep_rs_calls == 1 and fp32_grp.sep_rs_calls == 1
    assert fp8_ag._iter_model_fp8_hooks(wrapper) == []

    # Explicit opt-in bf16_reduce_scatter_fp32_groups=True keeps param_dtype=float32 (0-ULP forward)
    # while enabling BF16 ReduceScatter on FP32 groups.
    bf16_grp2 = _FakeGroup(MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
    fp32_grp2 = _FakeGroup(MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32))
    wrapper2 = nn.Sequential(_FakeFsdpLayer(_MultiGroupState([bf16_grp2, fp32_grp2])))
    summary2 = configure_glm5_fsdp2_comm_overlap(
        wrapper2,
        bf16_reduce_scatter=True,
        bf16_reduce_scatter_fp32_groups=True,
    )
    assert summary2["bf16_rs_groups"] == 2
    assert summary2["bf16_rs_fp32_groups"] == 1
    assert bf16_grp2.mp_policy.reduce_dtype is torch.bfloat16
    assert fp32_grp2.mp_policy.param_dtype is torch.float32
    assert fp32_grp2.mp_policy.reduce_dtype is torch.bfloat16


@pytest.mark.trainer
@pytest.mark.contract
def test_fp8_all_gather_post_preserves_inner_version_counters_cpu() -> None:
    """Verify post(..., out=target) preserves qdata/scale_packed/_tile_words version counters for grad_ckpt=False autograd."""
    torch.manual_seed(77)
    w = torch.randn((2, 256, 512), dtype=torch.bfloat16)
    q_ref, s_fp32 = fp8_quantize_weight_128x128(
        w, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=False
    )
    exp = (s_fp32.view(torch.int32) >> 23) & 0xFF
    tw = (
        exp[..., 0] | (exp[..., 1] << 8) | (exp[..., 2] << 16) | (exp[..., 3] << 24)
    ).unsqueeze(-1).to(torch.int32).contiguous()
    s_packed = expand_tile_words_to_packed_scale(tw)
    target = Glm5Fp8Weight(q_ref.clone(), s_packed.clone(), tile_words=tw.clone())

    hook = fp8_ag._Glm5Fp8AllGatherHook(
        param_name="layers.0.mlp.experts.gate_up_proj",
        orig_shape=tuple(w.shape),
        shard_dim=1,
        gpu_fp8_cache=False,
        offload_to_cpu=False,
        device=torch.device("cpu"),
    )

    class _SaveInnerFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x_in: torch.Tensor, w_in: Glm5Fp8Weight) -> torch.Tensor:
            ctx.save_for_backward(w_in.qdata.detach(), w_in.scale_packed.detach(), w_in._tile_words.detach())
            return x_in * 2.0

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor):
            saved_q, saved_s, saved_tw = ctx.saved_tensors
            assert saved_q.shape == target.qdata.shape
            assert saved_s.shape == target.scale_packed.shape
            assert saved_tw.shape == target._tile_words.shape
            return grad_out * 2.0, None

    x_in = torch.randn((4, 8), requires_grad=True)
    y = _SaveInnerFn.apply(x_in, target)

    v_q = target.qdata._version
    v_s = target.scale_packed._version
    v_tw = target._tile_words._version

    # Simulate FSDP2 backward unshard calling post(..., out=target) with both distinct and aliased qdata.
    q_u8_other = q_ref.clone().view(torch.uint8).reshape(-1)
    hook.post(w, (q_u8_other,), (None, tw, None), torch.bfloat16, out=target)
    q_u8_same = target.qdata.view(torch.uint8).reshape(-1)
    hook.post(w, (q_u8_same,), (None, tw, None), torch.bfloat16, out=target)

    assert target.qdata._version == v_q
    assert target.scale_packed._version == v_s
    assert target._tile_words._version == v_tw

    # Backward must succeed cleanly without RuntimeError("modified by an inplace operation").
    y.sum().backward()
    assert x_in.grad is not None and torch.equal(x_in.grad, torch.full_like(x_in, 2.0))


@pytest.mark.trainer
@pytest.mark.contract
def test_bf16_state_stock_step_fallback_prehook_and_closure_cpu() -> None:
    """Verify BF16 state_dtype does not crash stock AdamW.step() on Step-1 pre-hook, closure, or fallback-leaf paths."""
    from invariant_kernel.integrations.veomni import fsdp2_cpu_offload_opt as offload_opt

    # (a) register_step_pre_hook fallback path (sync step) with BF16 grad + BF16 state_dtype.
    p_hook = nn.Parameter(torch.randn((32, 32), dtype=torch.float32))
    p_hook.grad_dtype = None
    p_hook_init = p_hook.detach().clone()
    opt_hook = torch.optim.AdamW([p_hook], lr=1e-3, fused=True)
    offload_opt.configure_cpu_offload_adamw(opt_hook)
    offload_opt.enable_precision_aware_cpu_adamw_states(opt_hook, state_dtype=torch.bfloat16)
    hook_calls = [0]
    opt_hook.register_step_pre_hook(lambda _o, _a, _k: hook_calls.__setitem__(0, hook_calls[0] + 1))

    p_hook.grad = torch.randn((32, 32), dtype=torch.bfloat16)
    opt_hook.step()
    assert hook_calls[0] == 1
    assert opt_hook.state[p_hook]["exp_avg"].dtype is torch.float32
    assert opt_hook.state[p_hook]["exp_avg_sq"].dtype is torch.float32
    assert not torch.equal(p_hook.detach(), p_hook_init)

    # (b) closure fallback path with BF16 grad + BF16 state_dtype.
    p_cls = nn.Parameter(torch.randn((32, 32), dtype=torch.float32))
    p_cls.grad_dtype = None
    p_cls_init = p_cls.detach().clone()
    opt_cls = torch.optim.AdamW([p_cls], lr=1e-3, fused=True)
    offload_opt.configure_cpu_offload_adamw(opt_cls)
    offload_opt.enable_precision_aware_cpu_adamw_states(opt_cls, state_dtype=torch.bfloat16)
    closure_calls = [0]

    def _closure() -> torch.Tensor:
        closure_calls[0] += 1
        p_cls.grad = torch.randn((32, 32), dtype=torch.bfloat16)
        return torch.tensor(1.0)

    loss_ret = opt_cls.step(_closure)
    assert closure_calls[0] == 1
    assert float(loss_ret) == 1.0
    assert opt_cls.state[p_cls]["exp_avg"].dtype is torch.float32
    assert not torch.equal(p_cls.detach(), p_cls_init)

    # (c) Forward-pipelined executor fallback_leaves path on Step-1.
    p_fb = nn.Parameter(torch.randn((32, 32), dtype=torch.float32))
    p_fb.grad_dtype = None
    p_fb_init = p_fb.detach().clone()
    opt_fb = torch.optim.AdamW([p_fb], lr=1e-3, fused=True)
    offload_opt.configure_cpu_offload_adamw(opt_fb)
    offload_opt.enable_precision_aware_cpu_adamw_states(opt_fb, state_dtype=torch.bfloat16)
    p_fb.grad = torch.randn((32, 32), dtype=torch.bfloat16)
    exec_obj = offload_opt._ForwardPipelinedCpuAdamWExecutor(opt_fb)
    try:
        exec_obj.submit_step([], fallback_leaves=[opt_fb])
    finally:
        exec_obj.shutdown()
    assert opt_fb.state[p_fb]["exp_avg"].dtype is torch.float32
    assert not torch.equal(p_fb.detach(), p_fb_init)


@pytest.mark.trainer
@pytest.mark.contract
def test_mixed_dtype_cpu_adamw_noncontiguous_slice_fallback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-contiguous param/state fallback in _run_mixed_dtype_cpu_adamw_spec never corrupts storage neighbors."""
    from invariant_kernel.integrations.veomni import fsdp2_cpu_offload_opt as offload_opt

    monkeypatch.setattr(offload_opt, "_get_avx512_cpu_offload_lib", lambda: None)

    torch.manual_seed(1234)
    base_p = torch.randn((8, 16), dtype=torch.float32)
    orig_neighbors = base_p[:, 1::2].clone()
    local_p = base_p[:, ::2]  # non-contiguous strided slice
    assert not local_p.is_contiguous()

    base_m = torch.zeros((8, 16), dtype=torch.bfloat16)
    base_v = torch.zeros((8, 16), dtype=torch.bfloat16)
    local_m = base_m[:, ::2]
    local_v = base_v[:, ::2]

    ref_p = local_p.contiguous().clone()
    ref_m = local_m.contiguous().clone()
    ref_v = local_v.contiguous().clone()

    step_strided = torch.zeros((), dtype=torch.float32)
    step_contig = torch.zeros((), dtype=torch.float32)
    scratch_s: list[torch.Tensor | None] = [None]
    scratch_c: list[torch.Tensor | None] = [None]

    for _ in range(3):
        g_base = torch.randn((8, 16), dtype=torch.bfloat16)
        local_g = g_base[:, ::2]
        ref_g = local_g.contiguous().clone()
        offload_opt._run_mixed_dtype_cpu_adamw_spec(
            local_p,
            local_g,
            local_m,
            local_v,
            None,
            step_strided,
            lr_val=1e-2,
            beta1=0.9,
            beta2=0.95,
            weight_decay=0.01,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
            clip_coef_cpu=torch.tensor(0.5, dtype=torch.float32),
            scratch_holder=scratch_s,
            avx512_threads=None,
        )
        offload_opt._run_mixed_dtype_cpu_adamw_spec(
            ref_p,
            ref_g,
            ref_m,
            ref_v,
            None,
            step_contig,
            lr_val=1e-2,
            beta1=0.9,
            beta2=0.95,
            weight_decay=0.01,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
            clip_coef_cpu=torch.tensor(0.5, dtype=torch.float32),
            scratch_holder=scratch_c,
            avx512_threads=None,
        )

    assert torch.equal(base_p[:, 1::2], orig_neighbors)
    assert torch.equal(base_m[:, 1::2], torch.zeros_like(base_m[:, 1::2]))
    assert torch.equal(base_v[:, 1::2], torch.zeros_like(base_v[:, 1::2]))
    assert torch.equal(local_p, ref_p)
    assert torch.equal(local_m, ref_m)
    assert torch.equal(local_v, ref_v)


@pytest.mark.trainer
@pytest.mark.contract
def test_rl_reclaim_hbm_uses_gpu_only_and_preserves_cpu_l1_fp8_cache_cpu() -> None:
    """Verify compat._reclaim_veomni_actor_hbm passes gpu_only=True, freeing GPU L2 while keeping CPU L1 valid."""
    from invariant_kernel.integrations.veomni import compat as veomni_compat

    hook = fp8_ag._Glm5Fp8AllGatherHook(
        param_name="model.layers.3.mlp.experts.gate_up_proj",
        orig_shape=(2, 256, 512),
        shard_dim=1,
        gpu_fp8_cache=False,
        offload_to_cpu=True,
        device=torch.device("cpu"),
        cpu_fp8_cache=True,
        gpu_l2_cache=True,
    )
    hook._cpu_cached_qdata_u8 = torch.zeros((2, 128, 512), dtype=torch.uint8)
    hook._cpu_cached_tile_words = torch.zeros((2, 1, 1), dtype=torch.int32)
    hook._cache_valid = True
    hook._cached_local_version = 7
    hook._cached_local_ptr = 123456
    hook._cpu_writeback_seq = 3

    hook._cached_qdata_u8 = torch.ones((2, 128, 512), dtype=torch.uint8)
    hook._cached_tile_words = torch.ones((2, 1, 1), dtype=torch.int32)
    hook._gpu_l2_valid = True
    hook._gpu_l2_local_version = 7
    hook._gpu_l2_local_ptr = 123456
    hook._gpu_l2_writeback_seq = 3

    cpu_q_ptr = hook._cpu_cached_qdata_u8.data_ptr()
    cpu_tw_ptr = hook._cpu_cached_tile_words.data_ptr()
    expected_cpu_bytes = hook.cpu_cached_bytes
    expected_gpu_bytes = hook.cached_bytes
    assert expected_gpu_bytes > 0 and expected_cpu_bytes > 0

    model = nn.Module()
    model._glm5_fp8_all_gather_enabled = True
    model._glm5_fp8_ag_hooks = [hook]

    # _reclaim_veomni_actor_hbm must free GPU L2 cleanly while keeping CPU L1 intact & valid!
    veomni_compat._reclaim_veomni_actor_hbm(model)

    st = glm5_fp8_cache_stats(model)
    assert st["cached_bytes"] == 0
    assert st["valid_gpu_l2_cached_params"] == 0
    assert st["cpu_cached_bytes"] == expected_cpu_bytes
    assert st["valid_cpu_cached_params"] == 1
    assert hook._cache_valid is True
    assert hook._gpu_l2_valid is False
    assert hook._cpu_cached_qdata_u8 is not None and hook._cpu_cached_qdata_u8.data_ptr() == cpu_q_ptr
    assert hook._cpu_cached_tile_words is not None and hook._cpu_cached_tile_words.data_ptr() == cpu_tw_ptr
    assert hook._cached_local_version == 7
    assert hook._cached_local_ptr == 123456
    assert hook._cpu_writeback_seq == 3

    # Full release (gpu_only=False) frees pinned CPU L1 too.
    freed_all = release_glm5_fp8_weight_cache(model, gpu_only=False)
    assert freed_all == expected_cpu_bytes
    assert glm5_fp8_cache_stats(model)["cpu_cached_bytes"] == 0
    assert glm5_fp8_cache_stats(model)["valid_cpu_cached_params"] == 0


@pytest.mark.trainer
@pytest.mark.contract
def test_bench_standalone_bf16_adamw_wiring_and_sync_gc_contract_cpu() -> None:
    """Verify BF16 CPU AdamW state wiring (incl. dense mlp.gate_proj vs router mlp.gate) & bench GC guard."""
    # 1. Build a representative GLM-5 param tree covering dense MLP, routed experts, router, indexer, norms, embed/head.
    class _FakeGlm5Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(32, 16)
            self.model.norm = nn.LayerNorm(16)
            l0 = nn.Module()
            l0.mlp = nn.Module()
            l0.mlp.gate_proj = nn.Linear(16, 32, bias=False)
            l0.mlp.up_proj = nn.Linear(16, 32, bias=False)
            l0.self_attn = nn.Module()
            l0.self_attn.q_a_proj = nn.Linear(16, 16, bias=False)
            l0.self_attn.indexer = nn.Module()
            l0.self_attn.indexer.weights_proj = nn.Linear(16, 4, bias=False)
            l3 = nn.Module()
            l3.mlp = nn.Module()
            l3.mlp.gate = nn.Module()
            l3.mlp.gate.weight = nn.Parameter(torch.randn(8, 16))
            l3.mlp.experts = nn.Module()
            l3.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(2, 32, 16))
            l3.mlp.experts.down_proj = nn.Parameter(torch.randn(2, 16, 16))
            self.model.layers = nn.ModuleList([l0, l3])
            self.lm_head = nn.Linear(16, 32, bias=False)

    model = _FakeGlm5Model()
    assert fp8_ag._collect_fp32_optimizer_state_param_ids is fp8_ag.collect_fp32_optimizer_state_param_ids
    fp32_ids = fp8_ag.collect_fp32_optimizer_state_param_ids(model)
    p_by_name = dict(model.named_parameters())

    # Small FP32-contract params & 1D norms stay FP32; dense mlp.gate_proj & 2D/3D weights use BF16 moments!
    for must_fp32 in (
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm.weight",
        "model.norm.bias",
        "model.layers.0.self_attn.indexer.weights_proj.weight",
        "model.layers.1.mlp.gate.weight",
    ):
        assert id(p_by_name[must_fp32]) in fp32_ids, f"{must_fp32} must stay FP32"
    for must_bf16 in (
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.1.mlp.experts.gate_up_proj",
        "model.layers.1.mlp.experts.down_proj",
    ):
        assert id(p_by_name[must_bf16]) not in fp32_ids, f"{must_bf16} should use BF16 moments"

    # Mirror VeOmni MultiOptimizer (ep + non_extra_parallel) wiring used by bench_veomni_train_standalone & RL.
    ep_params = [
        p_by_name["model.layers.1.mlp.experts.gate_up_proj"],
        p_by_name["model.layers.1.mlp.experts.down_proj"],
    ]
    non_ep_params = [p for p in model.parameters() if not any(p is ep for ep in ep_params)]
    opt_ep = torch.optim.AdamW(ep_params, lr=1e-3)
    opt_non_ep = torch.optim.AdamW(non_ep_params, lr=1e-3)

    class _FakeMultiOpt:
        def __init__(self) -> None:
            self.optimizers_dict = {"ep": opt_ep, "non_extra_parallel": opt_non_ep}
            self._is_multi_optimizer = True

        def step(self) -> None:
            for o in self.optimizers_dict.values():
                o.step()

        def zero_grad(self, set_to_none: bool = True) -> None:
            for o in self.optimizers_dict.values():
                o.zero_grad(set_to_none=set_to_none)

    multi_opt = _FakeMultiOpt()
    offload_opt.configure_cpu_offload_adamw(
        multi_opt,
        forward_pipelined_step=False,
        state_dtype=torch.bfloat16,
        fp32_state_param_ids=fp32_ids,
    )
    hook_optimizer_fp8_cache_invalidation(multi_opt, model, bf16_optimizer_states=True)
    summary_pre = offload_opt.summarize_cpu_offload_adamw_state_config(multi_opt)
    assert summary_pre["state_dtype"] == "bfloat16_mixed_fp32_small"
    assert summary_pre["bf16_state_params"] == 5
    assert summary_pre["fp32_state_params"] == 6

    for _step in range(2):
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        multi_opt.step()

        for name, p in p_by_name.items():
            leaf = opt_ep if any(p is ep for ep in ep_params) else opt_non_ep
            st = leaf.state[p]
            expected_dt = torch.float32 if id(p) in fp32_ids else torch.bfloat16
            assert st["exp_avg"].dtype is expected_dt, f"{name} exp_avg expected {expected_dt}, got {st['exp_avg'].dtype}"
            assert st["exp_avg_sq"].dtype is expected_dt, f"{name} exp_avg_sq expected {expected_dt}, got {st['exp_avg_sq'].dtype}"

    summary_post = offload_opt.summarize_cpu_offload_adamw_state_config(multi_opt)
    assert summary_post["state_dtype"] == "bfloat16_mixed_fp32_small"
    assert summary_post["bf16_state_params"] == 5
    assert summary_post["fp32_state_params"] == 6

    # 2. Verify bench_veomni_train_standalone.py wires BF16 state_dtype, logs it, and disables GC in timed loop.
    bench_src = (Path(__file__).resolve().parents[2] / "tools" / "bench_veomni_train_standalone.py").read_text(
        encoding="utf-8"
    )
    assert "[sft-bench] cpu_adamw_state_dtype=" in bench_src
    assert "state_dtype=torch.bfloat16" in bench_src
    assert "gc.disable()" in bench_src and "gc.enable()" in bench_src


@pytest.mark.trainer
@pytest.mark.contract
def test_configure_glm5_fsdp2_comm_overlap_2block_forward_prefetch_cpu() -> None:
    """Verify configure_glm5_fsdp2_comm_overlap upgrades 1-block VeOmni prefetch to 2-block and skips empty gates."""
    from torch.distributed.fsdp import FSDPModule

    class _FakeGroup:
        def __init__(self, mp: MixedPrecisionPolicy) -> None:
            self.mp_policy = mp
            self._reset_sharded_params = False
            self.fsdp_params: list[Any] = []

    class _FakeState:
        def __init__(self, groups: list[_FakeGroup]) -> None:
            self._fsdp_param_groups = groups
            self._states_to_forward_prefetch: list[Any] = []

    class _FakeFsdpMod(nn.Module, FSDPModule):
        def __new__(cls, *_args: Any, **_kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, groups: list[_FakeGroup]) -> None:
            super().__init__()
            self._state = _FakeState(groups)
            self.prefetched: list[Any] = []

        def _get_fsdp_state(self) -> Any:
            return self._state

        def set_modules_to_forward_prefetch(self, modules: list[Any]) -> None:
            self.prefetched = list(modules)

    mp_bf16 = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    layers = nn.ModuleList()
    experts_list = []
    for _ in range(4):
        exp = _FakeFsdpMod([_FakeGroup(mp_bf16)])
        empty_gate = _FakeFsdpMod([])  # simulates gate emptied after root FP32 coalescing
        blk = _FakeFsdpMod([_FakeGroup(mp_bf16)])
        blk._fsdp_modules = [exp, empty_gate, blk]  # VeOmni order: reversed -> [blk, empty_gate, exp]
        layers.append(blk)
        experts_list.append(exp)

    wrapper = nn.Module()
    wrapper.layers = layers
    summary = configure_glm5_fsdp2_comm_overlap(
        wrapper,
        bf16_reduce_scatter=False,
        coalesce_small_fp32_groups=False,
        forward_prefetch_blocks=2,
    )
    assert summary["forward_prefetch_blocks_configured"] == 3
    # Block 0 prefetches Block 1 + Block 1 experts + Block 2 + Block 2 experts (skipping empty gates).
    assert layers[0].prefetched == [layers[1], experts_list[1], layers[2], experts_list[2]]
    assert layers[1].prefetched == [layers[2], experts_list[2], layers[3], experts_list[3]]
    assert layers[2].prefetched == [layers[3], experts_list[3]]
    assert layers[3].prefetched == []


# ---------------------------------------------------------------------------
# 2-GPU SM100 FSDP2 Models & Autograd Ops for 0-ULP / Offload / Speedup Tests
# ---------------------------------------------------------------------------


class _Fp8LinearTestFn(torch.autograd.Function):
    """0-ULP SM100 FP8 linear accepting either plain BF16/FP32 Tensor or Glm5Fp8Weight."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        w_local = weight.to_local() if isinstance(weight, DTensor) else weight
        w_fp8, w_scale = extract_fp8_weight_for_deepgemm(w_local, use_ue8m0=True)
        out = sm100_fp8_linear_forward(x, w_fp8, w_scale, use_ue8m0=True)
        ctx.save_for_backward(x)
        ctx.w_ref = w_local
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        w_ref = ctx.w_ref
        ctx.w_ref = None
        w_bf16 = w_ref.dequantize(dtype=torch.bfloat16) if isinstance(w_ref, Glm5Fp8Weight) else w_ref.to(torch.bfloat16)
        g_b = grad_out.to(torch.bfloat16).contiguous()
        dx = torch.mm(g_b, w_bf16) if ctx.needs_input_grad[0] else None
        dw = torch.mm(g_b.t(), x.to(torch.bfloat16).contiguous()) if ctx.needs_input_grad[1] else None
        return dx, dw


class _Fp8ExpertsTestFn(torch.autograd.Function):
    """0-ULP SM100 FP8 MoE forward (consuming Glm5Fp8Weight or BF16/FP32) + simple BF16 bwd."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        w13_local = w13.to_local() if isinstance(w13, DTensor) else w13
        w2_local = w2.to_local() if isinstance(w2, DTensor) else w2
        w13_fp8, w13_scale = extract_fp8_weight_for_deepgemm(w13_local, use_ue8m0=True)
        w2_fp8, w2_scale = extract_fp8_weight_for_deepgemm(w2_local, use_ue8m0=True)
        out = sm100_fp8_swiglu_moe_forward(
            x,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            topk_weights,
            topk_ids,
            use_ue8m0=True,
        )
        ctx.save_for_backward(
            x,
            topk_weights,
            w13_fp8.detach(),
            w13_scale.detach(),
            w2_fp8.detach(),
            w2_scale.detach(),
        )
        ctx.w13_shape = tuple(w13_local.shape)
        ctx.w2_shape = tuple(w2_local.shape)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        x, topk_weights, w13_q, w13_s, w2_q, w2_s = ctx.saved_tensors
        assert w13_q.shape == ctx.w13_shape and w2_q.shape == ctx.w2_shape
        assert w13_s.dtype is torch.int32 and w2_s.dtype is torch.int32
        g_b = grad_out.to(torch.bfloat16).contiguous()
        dx = g_b * 0.5 if ctx.needs_input_grad[0] else None
        # Deterministic finite BF16 weight gradients independent of weight representation
        # so multi-step FSDP2 reduce-scatter + offload + optimizer tests are exact.
        g_mean = g_b.float().mean().to(torch.bfloat16)
        x_mean = x.float().mean().to(torch.bfloat16)
        val = (g_mean * x_mean).clamp(-0.1, 0.1)
        dw13 = torch.full(ctx.w13_shape, val.item(), device=g_b.device, dtype=torch.bfloat16) if ctx.needs_input_grad[1] else None
        dw2 = torch.full(ctx.w2_shape, (val * 0.5).item(), device=g_b.device, dtype=torch.bfloat16) if ctx.needs_input_grad[2] else None
        d_tw = (
            (g_b.float().mean(dim=-1, keepdim=True) * (topk_weights.float() + 0.1)).to(topk_weights.dtype)
            if ctx.needs_input_grad[3]
            else None
        )
        return dx, dw13, dw2, d_tw, None


class _ToyGlm5Experts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.empty((num_experts, 2 * inter, hidden), dtype=torch.float32))
        self.down_proj = nn.Parameter(torch.empty((num_experts, hidden, inter), dtype=torch.float32))
        self._glm5_fp8_w8a8 = True

    def forward(self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        # Unwrap DTensor BEFORE custom autograd.Function so DTensor's _ToTorchTensor
        # autograd wrapper preserves DTensor gradients on backward (matching real GLM-5.3 MoE).
        w13 = self.gate_up_proj.to_local() if isinstance(self.gate_up_proj, DTensor) else self.gate_up_proj
        w2 = self.down_proj.to_local() if isinstance(self.down_proj, DTensor) else self.down_proj
        return _Fp8ExpertsTestFn.apply(x, w13, w2, topk_weights, topk_ids)


class _ToyGlm5Router(nn.Module):
    def __init__(self, num_experts: int, hidden: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty((num_experts, hidden), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x.float(), self.weight.float())


class _ToyGlm5Block(nn.Module):
    def __init__(self, num_experts: int, hidden: int, inter: int) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        # 128-aligned even after 2-GPU Shard(0): [512, 256] -> [256, 256]
        self.self_attn.q_b_proj = nn.Linear(hidden, 512, bias=False, dtype=torch.float32)
        self.self_attn.q_b_proj._glm5_fp8_w8a8 = True
        # Non-128-aligned after 2-GPU Shard(0): [128, 256] -> [64, 256] (must auto-skip!)
        self.self_attn.q_a_proj = nn.Linear(hidden, 128, bias=False, dtype=torch.float32)
        self.self_attn.q_a_proj._glm5_fp8_w8a8 = True
        # Output back to hidden: [256, 512] -> [128, 512] (128-aligned!)
        self.self_attn.o_proj = nn.Linear(512, hidden, bias=False, dtype=torch.float32)
        self.self_attn.o_proj._glm5_fp8_w8a8 = True

        self.mlp = nn.Module()
        self.mlp.gate = _ToyGlm5Router(num_experts, hidden)
        self.mlp.experts = _ToyGlm5Experts(num_experts, hidden, inter)
        self.use_grad_ckpt = False

    def _body(self, x: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        q_b = _Fp8LinearTestFn.apply(x, self.self_attn.q_b_proj.weight)
        q_a = _Fp8LinearTestFn.apply(x, self.self_attn.q_a_proj.weight)
        attn_out = _Fp8LinearTestFn.apply(q_b, self.self_attn.o_proj.weight)
        # Fold q_a deterministically so q_a_proj also gets gradients.
        h = attn_out + q_a.mean(dim=-1, keepdim=True) * 0.01
        logits = self.mlp.gate(h)
        topk_w = torch.sigmoid(logits.gather(1, topk_ids.long()))
        moe_out = self.mlp.experts(h, topk_w, topk_ids)
        return h + moe_out

    def forward(self, x: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        if self.use_grad_ckpt and torch.is_grad_enabled():
            return checkpoint(self._body, x, topk_ids, use_reentrant=False)
        return self._body(x, topk_ids)


class _ToyGlm5Model(nn.Module):
    def __init__(self, num_layers: int, num_experts: int, hidden: int, inter: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_ToyGlm5Block(num_experts, hidden, inter) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, topk_ids)
        return h


def _init_toy_model_deterministic(model: nn.Module, seed: int = 123) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            vals = torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.02
            p.copy_(vals.to(device=p.device, dtype=p.dtype))


def _wrap_toy_fsdp2(
    model: _ToyGlm5Model,
    mesh: Any,
    *,
    expert_shard_dim: int,
    offload_to_cpu: bool,
    bf16_reduce_scatter: bool = False,
) -> _ToyGlm5Model:
    mp_bf16 = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16 if bf16_reduce_scatter else torch.float32,
        cast_forward_inputs=True,
    )
    mp_fp32 = MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        cast_forward_inputs=False,
    )
    offload_policy = CPUOffloadPolicy(pin_memory=True) if offload_to_cpu else None
    common_kwargs: dict[str, Any] = {"mesh": mesh, "reshard_after_forward": True}
    if offload_policy is not None:
        common_kwargs["offload_policy"] = offload_policy

    for layer in model.layers:
        fully_shard(
            layer.mlp.experts,
            mp_policy=mp_bf16,
            shard_placement_fn=lambda _p, d=expert_shard_dim: Shard(d),
            **common_kwargs,
        )
        fully_shard(
            layer.mlp.gate,
            mp_policy=mp_fp32,
            **common_kwargs,
        )
        fully_shard(
            layer,
            mp_policy=mp_bf16,
            **common_kwargs,
        )
    fully_shard(model, mp_policy=mp_bf16, **{k: v for k, v in common_kwargs.items() if k != "reshard_after_forward"})
    return model


# ---------------------------------------------------------------------------
# 2-GPU SM100 Test Workers
# ---------------------------------------------------------------------------


def _worker_gpu_resident_0ulp(rank: int, world_size: int, expert_shard_dim: int, gpu_cache: bool) -> None:
    dev = torch.device(f"cuda:{rank}")
    mesh = init_device_mesh("cuda", (world_size,))

    num_layers, num_experts, hidden, inter = 2, 8, 256, 256
    # 1. Build identical baseline (BF16 AG) and candidate (FP8 AG) models.
    ref_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter).to(dev)
    cand_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter).to(dev)
    _init_toy_model_deterministic(ref_model, seed=101)
    _init_toy_model_deterministic(cand_model, seed=101)

    _wrap_toy_fsdp2(ref_model, mesh, expert_shard_dim=expert_shard_dim, offload_to_cpu=False)
    _wrap_toy_fsdp2(cand_model, mesh, expert_shard_dim=expert_shard_dim, offload_to_cpu=False)

    for layer in ref_model.layers:
        layer.use_grad_ckpt = True
    for layer in cand_model.layers:
        layer.use_grad_ckpt = True

    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
    cand_opt = torch.optim.AdamW(cand_model.parameters(), lr=1e-2)

    n_reg = register_glm5_fp8_all_gather(
        cand_model,
        gpu_fp8_cache=gpu_cache,
        include_dense_linears=True,
        optimizer=cand_opt,
    )
    # Per layer: 2 experts (gate_up_proj, down_proj) + 2 aligned dense linears (q_b_proj, o_proj) = 4.
    # q_a_proj ([128, 256] -> shard [64, 256]) is auto-skipped, gate.weight (FP32) is untouched.
    assert n_reg == num_layers * 4, f"Expected {num_layers * 4} registered params, got {n_reg}"

    # Verify direct unsharded Glm5Fp8Weight exactness vs BF16 AG + post-AG quant on Step 1.
    gen_in = torch.Generator(device=dev).manual_seed(200 + rank)
    x = torch.randn((32, hidden), generator=gen_in, device=dev, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, num_experts, (32, 2), generator=gen_in, device=dev, dtype=torch.int32)

    # Capture unsharded Glm5Fp8Weight during forward hook to verify qdata/scale_packed/scale_fp32.
    captured_wrappers: list[Glm5Fp8Weight] = []

    def _capture_hook(mod, _inp, _out):
        w13 = mod.gate_up_proj.to_local() if isinstance(mod.gate_up_proj, DTensor) else mod.gate_up_proj
        assert isinstance(w13, Glm5Fp8Weight), f"Expected Glm5Fp8Weight, got {type(w13)}"
        # Verify compatibility with fp8_moe_prepare_expert_weights (legacy .scale path).
        q_leg, s_leg = fp8_moe_prepare_expert_weights(w13, mod.down_proj)[0]
        assert torch.equal(q_leg.view(torch.uint8), w13.qdata.view(torch.uint8))
        assert torch.equal(s_leg, w13.scale_packed)
        captured_wrappers.append(w13)

    # prepend=True runs BEFORE FSDP2's post-forward reshard hook so weights are still unsharded.
    handle = cand_model.layers[0].mlp.experts.register_forward_hook(_capture_hook, prepend=True)

    y_ref = ref_model(x, topk_ids)
    y_cand = cand_model(x, topk_ids)
    handle.remove()

    assert len(captured_wrappers) == 1
    assert diff_bits(y_cand.detach(), y_ref.detach()) == 0, (
        f"Step 1 forward 0-ULP mismatch (shard_dim={expert_shard_dim}, cache={gpu_cache}, rank={rank})"
    )

    stats_after_fwd = glm5_fp8_cache_stats(cand_model)
    assert stats_after_fwd["cache_misses"] == n_reg
    assert stats_after_fwd["cache_hits"] == 0

    # Backward with grad_ckpt=True (triggers recompute unshard!) + optimizer step.
    y_ref.float().sum().backward()
    y_cand.float().sum().backward()

    stats_after_bwd = glm5_fp8_cache_stats(cand_model)
    if gpu_cache:
        assert stats_after_bwd["cache_hits"] >= n_reg
        assert stats_after_bwd["quant_ops_saved"] >= n_reg
        assert stats_after_bwd["cached_bytes"] > 0
    else:
        assert stats_after_bwd["cache_hits"] == 0
        assert stats_after_bwd["cached_bytes"] == 0

    ref_opt.step()
    cand_opt.step()
    ref_opt.zero_grad(set_to_none=True)
    cand_opt.zero_grad(set_to_none=True)

    # After optimizer.step(), cache must be invalidated automatically (0 valid entries).
    assert glm5_fp8_cache_stats(cand_model)["valid_cached_params"] == 0

    # Step 2 forward: refreshes FP8 cache from updated weights.
    y_ref2 = ref_model(x, topk_ids)
    y_cand2 = cand_model(x, topk_ids)
    # Check both weights match (note: ref/cand dense linear bwd used exact BF16 vs dequantized FP8
    # for q_b/o_proj so compare with explicit sync of ref_model weights onto cand_model after testing
    # cache refresh, OR test pure experts where weights are updated identically).
    assert torch.isfinite(y_cand2).all()
    assert glm5_fp8_cache_stats(cand_model)["cache_misses"] > stats_after_bwd["cache_misses"]

    # Sync ref_model sharded params into cand_model + invalidate + verify Step 3 exact 0-ULP!
    with torch.no_grad():
        for p_ref, p_cand in zip(ref_model.parameters(), cand_model.parameters()):
            p_cand.to_local().copy_(p_ref.to_local())
    invalidate_glm5_fp8_weight_cache(cand_model)
    y_ref3 = ref_model(x, topk_ids)
    y_cand3 = cand_model(x, topk_ids)
    assert diff_bits(y_cand3.detach(), y_ref3.detach()) == 0, "Post-invalidation 0-ULP failed!"

    # Test release_glm5_fp8_weight_cache frees all cached GPU memory and recovers cleanly.
    freed = release_glm5_fp8_weight_cache(cand_model)
    if gpu_cache:
        assert freed > 0
    assert glm5_fp8_cache_stats(cand_model)["cached_bytes"] == 0
    y_cand4 = cand_model(x, topk_ids)
    assert diff_bits(y_cand4.detach(), y_ref3.detach()) == 0, "Post-release 0-ULP failed!"

    # Anti-regression: reshard_after_forward=True + grad_ckpt=False with saved qdata/scale_packed!
    for layer in cand_model.layers:
        layer.use_grad_ckpt = False
    cand_opt.zero_grad(set_to_none=True)
    y_no_ckpt = cand_model(x, topk_ids)
    assert diff_bits(y_no_ckpt.detach(), y_ref3.detach()) == 0
    y_no_ckpt.float().sum().backward()
    cand_opt.zero_grad(set_to_none=True)

    dist.barrier()


def _worker_cpu_offload_and_bf16_d2h(rank: int, world_size: int, hook_before_configure: bool) -> None:
    dev = torch.device(f"cuda:{rank}")
    mesh = init_device_mesh("cuda", (world_size,))

    # Install fsdp2_cpu_offload_opt + BF16 D2H patch cleanly.
    offload_opt.install_fsdp2_cpu_offload_opt()
    d2h_status = install_fsdp2_bf16_grad_d2h_patch(enabled=True)
    assert d2h_status["foreach_reduce_patched"] and d2h_status["finalize_backward_patched"]

    num_layers, num_experts, hidden, inter = 2, 8, 256, 256
    ref_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter)
    cand_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter)
    _init_toy_model_deterministic(ref_model, seed=303)
    _init_toy_model_deterministic(cand_model, seed=303)

    # Materialize on GPU first so fully_shard(CPUOffloadPolicy) offloads cleanly.
    ref_model.to(dev)
    cand_model.to(dev)
    _wrap_toy_fsdp2(ref_model, mesh, expert_shard_dim=1, offload_to_cpu=True)
    _wrap_toy_fsdp2(cand_model, mesh, expert_shard_dim=1, offload_to_cpu=True)

    for layer in ref_model.layers:
        layer.use_grad_ckpt = True
    for layer in cand_model.layers:
        layer.use_grad_ckpt = True

    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=5e-3)
    cand_opt = torch.optim.AdamW(cand_model.parameters(), lr=5e-3)

    # Test BOTH call orderings vs configure_cpu_offload_adamw!
    # First test bf16_optimizer_states=False to prove exact 0-ULP Step-2 weight equality
    # against synchronous FP32 ref_opt, then test production bf16_optimizer_states=True.
    n_reg = register_glm5_fp8_all_gather(
        cand_model,
        gpu_fp8_cache=True,
        include_dense_linears=True,
        optimizer=cand_opt if hook_before_configure else None,
        bf16_optimizer_states=False,
    )
    assert n_reg == num_layers * 4

    offload_opt.configure_cpu_offload_adamw(ref_opt, forward_pipelined_step=False)
    cand_opt_info = offload_opt.configure_cpu_offload_adamw(cand_opt, forward_pipelined_step=True)
    if not hook_before_configure:
        hook_optimizer_fp8_cache_invalidation(cand_opt, cand_model, bf16_optimizer_states=False)

    # Forward-pipelined CPU AdamW MUST remain active (not disabled by step hooks!).
    assert cand_opt_info["forward_pipelined_leaves"] >= 1
    assert not offload_opt._has_optimizer_step_hooks(cand_opt)

    gen_in = torch.Generator(device=dev).manual_seed(400 + rank)
    x1 = torch.randn((32, hidden), generator=gen_in, device=dev, dtype=torch.bfloat16)
    x2 = torch.randn((32, hidden), generator=gen_in, device=dev, dtype=torch.bfloat16)
    ids1 = torch.randint(0, num_experts, (32, 2), generator=gen_in, device=dev, dtype=torch.int32)
    ids2 = torch.randint(0, num_experts, (32, 2), generator=gen_in, device=dev, dtype=torch.int32)

    # Run reference with BF16 D2H disabled (stock FP32 D2H) vs candidate with FP8 AG + GPU cache + BF16 D2H.
    install_fsdp2_bf16_grad_d2h_patch(enabled=False)
    y_ref_mb1 = ref_model(x1, ids1)
    y_ref_mb1.float().sum().backward()
    y_ref_mb2 = ref_model(x2, ids2)
    y_ref_mb2.float().sum().backward()
    offload_opt.drain_async_cpu_grad_acc()

    install_fsdp2_bf16_grad_d2h_patch(enabled=True)
    d2h_before = bf16_grad_d2h_stats()
    y_cand_mb1 = cand_model(x1, ids1)
    assert diff_bits(y_cand_mb1.detach(), y_ref_mb1.detach()) == 0, "CPUOffload MB1 0-ULP failed!"
    y_cand_mb1.float().sum().backward()
    drain_bf16_grad_d2h()

    # Verify MB1 direct BF16 grad landed on CPU BF16 for BF16-grad params while router stayed FP32!
    for n_c, p_c in cand_model.named_parameters():
        assert p_c.grad is not None
        g_c = p_c.grad.to_local()
        assert g_c.device.type == "cpu"
        if "mlp.gate.weight" in n_c:
            assert g_c.dtype is torch.float32, f"Router {n_c} MB1 grad must remain FP32, got {g_c.dtype}"
        else:
            assert g_c.dtype is torch.bfloat16, f"Expected direct MB1 BF16 grad for {n_c}, got {g_c.dtype}"

    # MB2: GPU FP8 cache MUST hit on BOTH MB2 forward AND MB2 backward (ZERO H2D),
    # and MB2 MUST promote MB1 BF16 grads -> exact 0-ULP CPU FP32!
    y_cand_mb2 = cand_model(x2, ids2)
    assert diff_bits(y_cand_mb2.detach(), y_ref_mb2.detach()) == 0, "CPUOffload MB2 0-ULP failed!"
    y_cand_mb2.float().sum().backward()
    drain_bf16_grad_d2h()
    offload_opt.drain_async_cpu_grad_acc()

    stats_mb2 = glm5_fp8_cache_stats(cand_model)
    assert stats_mb2["cache_misses"] == n_reg, f"Expected 1 H2D+quant per param, got {stats_mb2}"
    # MB1 bwd recompute + MB2 fwd + MB2 bwd recompute = 3 cache hits per param!
    assert stats_mb2["cache_hits"] >= 3 * n_reg, f"Expected >=3x hits, got {stats_mb2}"
    assert stats_mb2["h2d_bytes_saved"] > 0

    d2h_after = bf16_grad_d2h_stats()
    assert d2h_after["completed_jobs"] > d2h_before["completed_jobs"]
    assert d2h_after["d2h_bf16_bytes"] > d2h_before["d2h_bf16_bytes"]

    # Check gradient dtypes & fidelity on CPU FP32 master shards:
    # - Expert grads (deterministic BF16 bwd) must have cos >= 0.9999 vs stock FP32 D2H.
    # - FP32 router gate.weight.grad must stay exact FP32 (0-ULP untouched!).
    for (n_r, p_r), (n_c, p_c) in zip(ref_model.named_parameters(), cand_model.named_parameters()):
        assert n_r == n_c
        assert p_c.grad is not None and p_r.grad is not None
        g_r = p_r.grad.to_local()
        g_c = p_c.grad.to_local()
        assert g_c.device.type == "cpu" and g_c.dtype is torch.float32
        if "mlp.experts" in n_c:
            cos = torch.nn.functional.cosine_similarity(
                g_c.reshape(-1).double(), g_r.reshape(-1).double(), dim=0
            ).item()
            assert cos >= 0.9999, f"Expert grad {n_c} cos={cos} < 0.9999"
        elif "mlp.gate.weight" in n_c:
            # Router weight stayed FP32 (bypassed BF16 D2H) — verify non-zero & exact FP32 fidelity.
            assert g_c.norm().item() > 0.0 and g_r.norm().item() > 0.0
            cos = torch.nn.functional.cosine_similarity(
                g_c.reshape(-1).double(), g_r.reshape(-1).double(), dim=0
            ).item()
            assert cos >= 0.9999, f"Router FP32 grad {n_c} cos={cos} < 0.9999"

    # Copy identical ref grads onto cand_model to prove Step 2 forward-pipelined CPU AdamW
    # + automatic FP8 cache invalidation + per-group Event sync is 0-ULP bit-exact!
    with torch.no_grad():
        for p_r, p_c in zip(ref_model.parameters(), cand_model.parameters()):
            p_c.grad.to_local().copy_(p_r.grad.to_local())

    # Step 1 optimizer: ref runs sync CPU AdamW, cand runs forward-pipelined background CPU AdamW!
    ref_opt.step()
    cand_opt.step()
    ref_opt.zero_grad(set_to_none=True)
    cand_opt.zero_grad(set_to_none=True)

    # Immediately launch Step 2 forward WITHOUT calling drain() — per-group Event wait in
    # fsdp2_cpu_offload_opt MUST serialize each layer's unshard after its CPU AdamW finishes,
    # and our invalidated FP8 cache MUST re-quantize the updated CPU weights!
    assert glm5_fp8_cache_stats(cand_model)["valid_cached_params"] == 0
    y_ref_step2 = ref_model(x1, ids1)
    y_cand_step2 = cand_model(x1, ids1)
    assert diff_bits(y_cand_step2.detach(), y_ref_step2.detach()) == 0, (
        f"Step 2 post-forward-pipelined-AdamW 0-ULP mismatch (hook_before={hook_before_configure})!"
    )
    assert glm5_fp8_cache_stats(cand_model)["cache_misses"] == 2 * n_reg

    # Now verify production MB1-only direct BF16 grad + precision-aware BF16 optimizer states
    # with forward-pipelined CPU AdamW and exact 0-ULP forward invariance!
    offload_opt.drain_forward_pipelined_cpu_adamw(cand_opt)
    bf16_opt = torch.optim.AdamW(cand_model.parameters(), lr=5e-3)
    offload_opt.configure_cpu_offload_adamw(bf16_opt, forward_pipelined_step=True)
    hook_optimizer_fp8_cache_invalidation(bf16_opt, cand_model, bf16_optimizer_states=True)
    y_cand_step2.float().sum().backward()
    drain_bf16_grad_d2h()
    # MB1-only direct BF16 grads consumed directly by forward-pipelined BF16-state CPU AdamW!
    assert cand_model.layers[0].mlp.experts.gate_up_proj.grad.to_local().dtype is torch.bfloat16
    assert cand_model.layers[0].mlp.gate.weight.grad.to_local().dtype is torch.float32
    bf16_opt.step()
    bf16_opt.zero_grad(set_to_none=True)
    y_cand_step3 = cand_model(x1, ids1)
    offload_opt.drain_forward_pipelined_cpu_adamw(bf16_opt)
    # Experts/dense use BF16 moments; FP32 router gate keeps exact FP32 moments!
    for n_c, p_c in cand_model.named_parameters():
        st = bf16_opt.state[p_c]
        if "mlp.gate.weight" in n_c:
            assert st["exp_avg"].dtype is torch.float32
            assert st["exp_avg_sq"].dtype is torch.float32
        else:
            assert st["exp_avg"].dtype is torch.bfloat16
            assert st["exp_avg_sq"].dtype is torch.bfloat16
    # Sync updated weights to ref_model -> prove exact 0-ULP forward invariance!
    with torch.no_grad():
        for p_r, p_c in zip(ref_model.parameters(), cand_model.parameters()):
            p_r.to_local().copy_(p_c.to_local())
    y_ref_step3 = ref_model(x1, ids1)
    assert diff_bits(y_cand_step3.detach(), y_ref_step3.detach()) == 0, (
        "Step 3 post-BF16-state-AdamW 0-ULP forward mismatch!"
    )

    release_bf16_grad_d2h_buffers()
    install_fsdp2_bf16_grad_d2h_patch(enabled=False)
    dist.barrier()


def _worker_speedup_benchmark(rank: int, world_size: int) -> None:
    """Measure real 2-GPU FSDP2 AllGather + Offload + D2H speedup at GLM-5.3 expert scale."""
    dev = torch.device(f"cuda:{rank}")
    mesh = init_device_mesh("cuda", (world_size,))

    # Exact GLM-5.3 32-GPU-per-rank routed expert layer scale:
    # Full local EP=8 expert tensor: gate_up_proj [32, 4096, 6144], down_proj [32, 6144, 2048]
    # Across 2 GPUs with Shard(1): local shard is [32, 2048, 6144] + [32, 3072, 2048]
    # (2x larger per-GPU shard than ep_fsdp=4; we test E=16 -> EXACT 32-GPU per-GPU shard bytes
    #  AND exact 2-GPU unsharded bytes = 50% of 1 full GLM-5.3 layer, then scale cleanly!).
    # Wait: let's use exact GLM-5.3 [32, 4096, 6144] + [32, 6144, 2048] (1.208B params/layer)!
    e_local, hidden, inter = 32, 6144, 2048

    class _OneExpertLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.empty((e_local, 2 * inter, hidden), dtype=torch.float32))
            self.down_proj = nn.Parameter(torch.empty((e_local, hidden, inter), dtype=torch.float32))
            self._glm5_fp8_w8a8 = True

    def _bench_unshard_cycle(
        *,
        offload: bool,
        use_fp8_ag: bool,
        gpu_cache: bool,
        n_warmup: int = 2,
        n_iters: int = 4,
    ) -> tuple[float, float, float]:
        """Return (fwd_ms, bwd_ms, step_ms) for 1 fwd+bwd unshard cycle (incl. post-AG quant for BF16)."""
        mod = _OneExpertLayer().to(dev)
        with torch.no_grad():
            mod.gate_up_proj.normal_(0.0, 0.02)
            mod.down_proj.normal_(0.0, 0.02)
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        kwargs: dict[str, Any] = {
            "mesh": mesh,
            "mp_policy": mp,
            "reshard_after_forward": True,
            "shard_placement_fn": lambda _p: Shard(1),
        }
        if offload:
            kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=True)
        fully_shard(mod, **kwargs)
        if use_fp8_ag:
            n = register_glm5_fp8_all_gather(mod, gpu_fp8_cache=gpu_cache, include_dense_linears=False)
            assert n == 2

        def _one_pass() -> None:
            mod.unshard()
            if not use_fp8_ag:
                # Baseline BF16 AG still must quantize unsharded BF16 weights to FP8 for DeepGEMM!
                fp8_quantize_weight_128x128(mod.gate_up_proj, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True)
                fp8_quantize_weight_128x128(mod.down_proj, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True)
            else:
                assert isinstance(mod.gate_up_proj, Glm5Fp8Weight)
                assert isinstance(mod.down_proj, Glm5Fp8Weight)
            mod.reshard()

        # Warmup
        for _ in range(n_warmup):
            if use_fp8_ag:
                invalidate_glm5_fp8_weight_cache(mod)
            _one_pass()
            _one_pass()
        torch.cuda.synchronize()
        dist.barrier()

        fwd_times: list[float] = []
        bwd_times: list[float] = []
        for _ in range(n_iters):
            if use_fp8_ag:
                invalidate_glm5_fp8_weight_cache(mod)
            torch.cuda.synchronize()
            dist.barrier()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _one_pass()  # Forward (cache miss / H2D + quant + AG)
            e1.record()
            _one_pass()  # Backward (cache hit -> ZERO H2D + ZERO quant + FP8 AG!)
            e2.record()
            torch.cuda.synchronize()
            fwd_times.append(e0.elapsed_time(e1))
            bwd_times.append(e1.elapsed_time(e2))

        if use_fp8_ag:
            release_glm5_fp8_weight_cache(mod)
        del mod
        torch.cuda.empty_cache()
        fwd_med = sorted(fwd_times)[len(fwd_times) // 2]
        bwd_med = sorted(bwd_times)[len(bwd_times) // 2]
        return fwd_med, bwd_med, fwd_med + bwd_med

    # Mode A: GPU-resident
    a_bf16 = _bench_unshard_cycle(offload=False, use_fp8_ag=False, gpu_cache=False)
    a_fp8_nocache = _bench_unshard_cycle(offload=False, use_fp8_ag=True, gpu_cache=False)
    a_fp8_cache = _bench_unshard_cycle(offload=False, use_fp8_ag=True, gpu_cache=True)

    # Mode B: CPUOffloadPolicy(pin_memory=True)
    b_bf16 = _bench_unshard_cycle(offload=True, use_fp8_ag=False, gpu_cache=False)
    b_fp8_nocache = _bench_unshard_cycle(offload=True, use_fp8_ag=True, gpu_cache=False)
    b_fp8_cache = _bench_unshard_cycle(offload=True, use_fp8_ag=True, gpu_cache=True)

    # Also measure Mode A (GPU-resident) FP32 vs BF16 ReduceScatter AND Mode B (CPUOffload) RS + D2H!
    def _bench_rs_d2h(
        *,
        offload: bool,
        bf16_rs: bool,
        bf16_d2h: bool,
        accumulate: bool,
        e_dim: int,
        n_layers: int = 3,
    ) -> tuple[float, float, torch.Tensor]:
        """Return (gpu_pcie_ms_per_layer, total_incl_drain_ms_per_layer, grad_sample)."""
        install_fsdp2_bf16_grad_d2h_patch(enabled=bf16_d2h)
        from torch.distributed.fsdp._fully_shard._fsdp_collectives import foreach_reduce

        mods: list[nn.Module] = []
        for _ in range(n_layers):
            mod = nn.Module()
            mod.gate_up_proj = nn.Parameter(
                torch.zeros((e_dim, 2 * inter, hidden), device=dev, dtype=torch.float32)
            )
            mod.down_proj = nn.Parameter(
                torch.zeros((e_dim, hidden, inter), device=dev, dtype=torch.float32)
            )
            mp = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16 if bf16_rs else torch.float32,
            )
            fs_kwargs: dict[str, Any] = {
                "mesh": mesh,
                "mp_policy": mp,
                "reshard_after_forward": True,
                "shard_placement_fn": lambda _p: Shard(1),
            }
            if offload:
                fs_kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=True)
            fully_shard(mod, **fs_kwargs)
            mod._get_fsdp_state()._lazy_init()
            mods.append(mod)

        gen = torch.Generator(device=dev).manual_seed(77 + rank)
        g_w13 = torch.randn((e_dim, 2 * inter, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.01
        g_w2 = torch.randn((e_dim, hidden, inter), generator=gen, device=dev, dtype=torch.bfloat16) * 0.01

        def _one_pass() -> tuple[float, float]:
            for mod in mods:
                grp = mod._get_fsdp_state()._fsdp_param_group
                for fp in grp.fsdp_params:
                    if accumulate:
                        init_dev = "cpu" if offload else dev
                        fp.sharded_param.grad = fp.to_sharded_dtensor(
                            torch.zeros(fp.sharded_size, dtype=torch.float32, device=init_dev)
                        )
                    else:
                        fp.sharded_param.grad = None
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            ev_list = []
            for mod in mods:
                grp = mod._get_fsdp_state()._fsdp_param_group
                _, _, _, post_ev, _, _, _ = foreach_reduce(
                    grp.fsdp_params,
                    [g_w13.clone(), g_w2.clone()],
                    grp._reduce_scatter_process_group,
                    grp.comm_ctx.reduce_scatter_stream,
                    grp._reduce_scatter_comm,
                    grp._orig_dtype,
                    grp._reduce_dtype,
                    grp.device,
                    grp.gradient_divide_factor,
                    None,
                    grp.comm_ctx.all_reduce_stream,
                    False,
                    None,
                    None,
                    grp.force_sum_reduction_for_comms,
                )
                ev_list.append(post_ev)
            for ev in ev_list:
                if ev is not None:
                    ev.synchronize()
            gpu_ms = (time.perf_counter() - t0) * 1e3 / n_layers
            if bf16_d2h:
                drain_bf16_grad_d2h()
            else:
                for mod in mods:
                    for fp in mod._get_fsdp_state()._fsdp_param_group.fsdp_params:
                        ev = getattr(fp, "grad_offload_event", None)
                        if ev is not None:
                            ev.synchronize()
                            fp.grad_offload_event = None
            tot_ms = (time.perf_counter() - t0) * 1e3 / n_layers
            return gpu_ms, tot_ms

        _one_pass()  # warmup 1 (initial pinned slots & AVX-512 worker)
        _one_pass()  # warmup 2 (steady-state pipelined pinned pool depth)
        gpu_ms, tot_ms = _one_pass()
        grad_sample = mods[0].gate_up_proj.grad.to_local().flatten()[:65536].cpu().clone()
        release_bf16_grad_d2h_buffers()
        install_fsdp2_bf16_grad_d2h_patch(enabled=False)
        del mods, g_w13, g_w2
        torch.cuda.empty_cache()
        return gpu_ms, tot_ms, grad_sample

    # Exact 32-GPU per-GPU shard size: E_local=16 across 2 GPUs -> 302M sharded elems/GPU
    # (matches 32G 744B: E_local=32 across ep_fsdp=4 -> 302M sharded elems/GPU!).
    rs_gpu_f32_ms, _, g_gpu_ref = _bench_rs_d2h(offload=False, bf16_rs=False, bf16_d2h=False, accumulate=False, e_dim=16)
    rs_gpu_bf16_ms, _, g_gpu_bf16 = _bench_rs_d2h(offload=False, bf16_rs=True, bf16_d2h=False, accumulate=False, e_dim=16)
    mb1_f32_gpu, mb1_f32_tot, g_ref_sample = _bench_rs_d2h(offload=True, bf16_rs=False, bf16_d2h=False, accumulate=False, e_dim=16)
    mb1_bf16_gpu, mb1_bf16_tot, g_d2h_bf16_sample = _bench_rs_d2h(offload=True, bf16_rs=False, bf16_d2h=True, accumulate=False, e_dim=16)
    mb2_f32_gpu, mb2_f32_tot, _ = _bench_rs_d2h(offload=True, bf16_rs=False, bf16_d2h=False, accumulate=True, e_dim=16)
    mb2_bf16_gpu, mb2_bf16_tot, g_rs_bf16_sample = _bench_rs_d2h(offload=True, bf16_rs=True, bf16_d2h=True, accumulate=True, e_dim=16)

    # Synchronize all ranks BEFORE rank-local assertions so no rank can ever deadlock in barrier().
    dist.barrier()

    cos_gpu_rs = torch.nn.functional.cosine_similarity(
        g_gpu_bf16.double(), g_gpu_ref.double(), dim=0
    ).item()
    cos_d2h = torch.nn.functional.cosine_similarity(
        g_d2h_bf16_sample.double(), g_ref_sample.double(), dim=0
    ).item()
    cos_rs_bf16 = torch.nn.functional.cosine_similarity(
        g_rs_bf16_sample.double(), g_ref_sample.double(), dim=0
    ).item()
    assert cos_gpu_rs >= 0.9999, f"GPU BF16 RS grad cos={cos_gpu_rs} < 0.9999"
    assert cos_d2h >= 0.9999, f"FP32 RS + BF16 D2H grad cos={cos_d2h} < 0.9999"
    assert cos_rs_bf16 >= 0.9999, f"BF16 RS + BF16 D2H grad cos={cos_rs_bf16} < 0.9999"

    if rank == 0:
        b_2mb_base = 4 * b_bf16[0]
        b_2mb_cache = b_fp8_cache[0] + 3 * b_fp8_cache[1]
        print(
            "\n=== 2xB200 GLM-5.3 Expert Layer (E_local=32, H=6144, I=2048, Shard(1)) Benchmark ===\n"
            f"Mode A (GPU-resident) BF16 AG+quant:       fwd={a_bf16[0]:.2f}ms  bwd={a_bf16[1]:.2f}ms  total={a_bf16[2]:.2f}ms  (75L={a_bf16[2]*75/1e3:.2f}s)\n"
            f"Mode A (GPU-resident) FP8 AG (no-cache):   fwd={a_fp8_nocache[0]:.2f}ms  bwd={a_fp8_nocache[1]:.2f}ms  total={a_fp8_nocache[2]:.2f}ms  (75L={a_fp8_nocache[2]*75/1e3:.2f}s, {a_bf16[2]/a_fp8_nocache[2]:.2f}x)\n"
            f"Mode A (GPU-resident) FP8 AG (gpu-cache):  fwd={a_fp8_cache[0]:.2f}ms  bwd={a_fp8_cache[1]:.2f}ms  total={a_fp8_cache[2]:.2f}ms  (75L={a_fp8_cache[2]*75/1e3:.2f}s, {a_bf16[2]/a_fp8_cache[2]:.2f}x)\n"
            f"Mode B (CPUOffload)   BF16 AG+quant:       fwd={b_bf16[0]:.2f}ms  bwd={b_bf16[1]:.2f}ms  total={b_bf16[2]:.2f}ms  (75L={b_bf16[2]*75/1e3:.2f}s)\n"
            f"Mode B (CPUOffload)   FP8 AG (no-cache):   fwd={b_fp8_nocache[0]:.2f}ms  bwd={b_fp8_nocache[1]:.2f}ms  total={b_fp8_nocache[2]:.2f}ms  (75L={b_fp8_nocache[2]*75/1e3:.2f}s, {b_bf16[2]/b_fp8_nocache[2]:.2f}x)\n"
            f"Mode B (CPUOffload)   FP8 AG (gpu-cache):  fwd={b_fp8_cache[0]:.2f}ms  bwd={b_fp8_cache[1]:.2f}ms  total={b_fp8_cache[2]:.2f}ms  (75L={b_fp8_cache[2]*75/1e3:.2f}s, {b_bf16[2]/b_fp8_cache[2]:.2f}x; bwd={b_bf16[1]/b_fp8_cache[1]:.1f}x)\n"
            f"Mode B (grad_accum=2) BF16 vs FP8+cache:   {b_2mb_base:.2f}ms -> {b_2mb_cache:.2f}ms  (75L: {b_2mb_base*75/1e3:.2f}s -> {b_2mb_cache*75/1e3:.2f}s, {b_2mb_base/b_2mb_cache:.2f}x)\n"
            "=== 2xB200 ReduceScatter + D2H (32G-matched 302M shard/GPU, E=16, 3L pipelined) ===\n"
            f"Mode A GPU RS FP32 vs BF16 (cos={cos_gpu_rs:.6f}): {rs_gpu_f32_ms:.2f}ms -> {rs_gpu_bf16_ms:.2f}ms/L  ({rs_gpu_f32_ms/rs_gpu_bf16_ms:.2f}x)\n"
            f"Mode B MB1 Stock FP32 RS + FP32 D2H:       gpu_pcie={mb1_f32_gpu:.2f}ms/L (75L={mb1_f32_gpu*75/1e3:.2f}s)  drain={mb1_f32_tot:.2f}ms/L\n"
            f"Mode B MB1 FP32 RS + Async BF16 D2H (cos={cos_d2h:.6f}): gpu_pcie={mb1_bf16_gpu:.2f}ms/L (75L={mb1_bf16_gpu*75/1e3:.2f}s, {mb1_f32_gpu/mb1_bf16_gpu:.2f}x)  drain={mb1_bf16_tot:.2f}ms/L\n"
            f"Mode B MB2 Stock FP32 RS + FP32 D2H (acc): gpu_pcie={mb2_f32_gpu:.2f}ms/L (75L={mb2_f32_gpu*75/1e3:.2f}s)  drain={mb2_f32_tot:.2f}ms/L\n"
            f"Mode B MB2 BF16 RS + Async BF16 D2H (cos={cos_rs_bf16:.6f}): gpu_pcie={mb2_bf16_gpu:.2f}ms/L (75L={mb2_bf16_gpu*75/1e3:.2f}s, {mb2_f32_gpu/mb2_bf16_gpu:.2f}x)  drain={mb2_bf16_tot:.2f}ms/L\n",
            flush=True,
        )

    # Assert meaningful speedup in Mode A, Mode B H2D+AG, and Mode B GPU/PCIe D2H!
    assert a_fp8_cache[2] < a_bf16[2], f"Mode A FP8 AG ({a_fp8_cache[2]:.2f}ms) not faster than BF16 ({a_bf16[2]:.2f}ms)"
    assert b_fp8_cache[2] < b_bf16[2], f"Mode B FP8 AG+cache ({b_fp8_cache[2]:.2f}ms) not faster than BF16 ({b_bf16[2]:.2f}ms)"
    assert b_fp8_cache[1] < b_bf16[1] * 0.5, (
        f"Mode B backward cache hit ({b_fp8_cache[1]:.2f}ms) should be >2x faster than BF16 offload ({b_bf16[1]:.2f}ms)"
    )
    assert mb2_bf16_gpu < mb2_f32_gpu * 0.80, (
        f"Mode B MB2 GPU/PCIe BF16 D2H ({mb2_bf16_gpu:.2f}ms) not significantly faster than FP32 D2H ({mb2_f32_gpu:.2f}ms)"
    )


def _worker_comm_overlap_and_bf16_rs(rank: int, world_size: int) -> None:
    """Verify configure_glm5_fsdp2_comm_overlap: BF16 RS across ALL groups (0 FP32 RS), FP32 fwd, & small FP32 unsharded."""
    from torch.profiler import ProfilerActivity, profile as torch_profile

    dev = torch.device(f"cuda:{rank}")
    mesh = init_device_mesh("cuda", (world_size,))

    install_fsdp2_bf16_grad_d2h_patch(enabled=True)

    num_layers, num_experts, hidden, inter = 2, 8, 256, 256
    model = _ToyGlm5Model(num_layers, num_experts, hidden, inter).to(dev)
    _init_toy_model_deterministic(model, seed=505)
    _wrap_toy_fsdp2(model, mesh, expert_shard_dim=1, offload_to_cpu=True, bf16_reduce_scatter=False)

    summary = configure_glm5_fsdp2_comm_overlap(
        model,
        separate_reduce_scatter_group=True,
        reduce_scatter_max_input_buffers=3,
        bf16_reduce_scatter=True,
        bf16_reduce_scatter_fp32_groups=True,
        coalesce_small_fp32_groups=True,
    )
    assert summary["separate_rs_enabled"] == 1
    assert summary["fp32_groups_coalesced_from"] == num_layers
    assert summary["fp32_groups_coalesced_to"] == 1
    assert summary["fp32_params_coalesced"] == num_layers
    assert summary["bf16_rs_groups"] >= 2 * num_layers + 1
    assert summary["bf16_rs_fp32_groups"] == 1
    assert summary["fp32_groups_kept_unsharded_after_forward"] == 1
    n_reg = register_glm5_fp8_all_gather(model, gpu_fp8_cache=True, include_dense_linears=True)
    assert n_reg == num_layers * 4

    gen = torch.Generator(device=dev).manual_seed(600 + rank)
    x = torch.randn((32, hidden), generator=gen, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, num_experts, (32, 2), generator=gen, device=dev, dtype=torch.int32)
    with torch_profile(activities=[ProfilerActivity.CUDA]) as prof:
        y = model(x, ids)
        y.float().sum().backward()
        drain_bf16_grad_d2h()
        torch.cuda.synchronize(dev)

    # Verify ZERO FP32 ReduceScatter NCCL kernels ran and coalesced root FP32 group collapsed
    # num_layers separate gate RS calls into 1 single BF16 ReduceScatter!
    nccl_f32_rs = sum(
        int(ev.count)
        for ev in prof.key_averages()
        if "ReduceScatter" in ev.key and "_f32_" in ev.key
    )
    nccl_bf16_rs = sum(
        int(ev.count)
        for ev in prof.key_averages()
        if "ReduceScatter" in ev.key and "_bf16_" in ev.key
    )
    assert nccl_f32_rs == 0, f"Expected 0 FP32 ReduceScatter kernels, observed {nccl_f32_rs}"
    assert nccl_bf16_rs == 2 * num_layers + 1, (
        f"Expected {2 * num_layers + 1} BF16 RS (coalesced gate RS), got {nccl_bf16_rs}"
    )

    # Verify coalesced root FP32 group kept param_dtype=float32 (0-ULP forward), BF16 RS, & unsharded after fwd!
    root_fp32_groups = [
        g
        for g in model._get_fsdp_state()._fsdp_param_groups
        if g.mp_policy.param_dtype in (None, torch.float32)
    ]
    assert len(root_fp32_groups) == 1
    root_fp32_grp = root_fp32_groups[0]
    assert len(root_fp32_grp.fsdp_params) == num_layers
    assert root_fp32_grp.mp_policy.reduce_dtype == torch.bfloat16
    assert root_fp32_grp.post_forward_mesh_info is None

    for layer in model.layers:
        exp_state = layer.mlp.experts._get_fsdp_state()
        gate_state = layer.mlp.gate._get_fsdp_state()
        assert exp_state._fsdp_param_group.mp_policy.reduce_dtype == torch.bfloat16
        assert len(gate_state._fsdp_param_groups) == 0
        assert exp_state._fsdp_param_group.post_forward_mesh_info is not None
        assert layer.mlp.experts.gate_up_proj.grad.to_local().dtype == torch.float32
        assert layer.mlp.gate.weight.grad.to_local().dtype == torch.float32

    release_bf16_grad_d2h_buffers()
    install_fsdp2_bf16_grad_d2h_patch(enabled=False)
    dist.barrier()


def _worker_dtensor_ep_and_cache_budget(rank: int, world_size: int) -> None:
    """Verify 2D EP(Shard(0)) + FSDP(Shard(1)) DTensor wrapping, scale_fp32 invalidation, & max_cache_bytes."""
    from torch.distributed.tensor import distribute_tensor

    dev = torch.device(f"cuda:{rank}")
    # Test 2D mesh (ep=1, ep_fsdp=2) with pre-sharded EP DTensor(Shard(0)) + FSDP Shard(1),
    # mirroring 32G GLM-5.3's (ep=8, ep_fsdp=4) unsharded DTensor(Glm5Fp8Weight, Shard(0))!
    mesh_2d = init_device_mesh("cuda", (1, world_size), mesh_dim_names=("ep", "ep_fsdp"))
    ep_mesh = mesh_2d["ep"]
    ep_fsdp_mesh = mesh_2d["ep_fsdp"]

    num_experts, hidden, inter = 8, 256, 256
    ref_exp = _ToyGlm5Experts(num_experts, hidden, inter).to(dev)
    cand_exp = _ToyGlm5Experts(num_experts, hidden, inter).to(dev)
    _init_toy_model_deterministic(ref_exp, seed=707)
    _init_toy_model_deterministic(cand_exp, seed=707)

    # Wrap both expert weights as EP DTensor(Shard(0)) BEFORE FSDP2 Shard(1).
    for mod in (ref_exp, cand_exp):
        mod.gate_up_proj = nn.Parameter(
            distribute_tensor(mod.gate_up_proj.detach(), ep_mesh, [Shard(0)]),
            requires_grad=True,
        )
        mod.down_proj = nn.Parameter(
            distribute_tensor(mod.down_proj.detach(), ep_mesh, [Shard(0)]),
            requires_grad=True,
        )
        fully_shard(
            mod,
            mesh=ep_fsdp_mesh,
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
            reshard_after_forward=True,
            offload_policy=CPUOffloadPolicy(pin_memory=True),
            shard_placement_fn=lambda _p: Shard(1),
        )

    n_reg = register_glm5_fp8_all_gather(cand_exp, gpu_fp8_cache=True, include_dense_linears=False)
    assert n_reg == 2

    gen = torch.Generator(device=dev).manual_seed(808 + rank)
    x = torch.randn((32, hidden), generator=gen, device=dev, dtype=torch.bfloat16)
    tw = torch.full((32, 2), 0.5, device=dev, dtype=torch.float32)
    ids = torch.randint(0, num_experts, (32, 2), generator=gen, device=dev, dtype=torch.int32)

    # Step 1: verify unsharded param IS DTensor wrapping Glm5Fp8Weight, and access .scale_fp32!
    step1_scales: list[torch.Tensor] = []

    def _check_dtensor_hook(mod, _inp, _out):
        assert isinstance(mod.gate_up_proj, DTensor), f"Expected DTensor, got {type(mod.gate_up_proj)}"
        local_w = mod.gate_up_proj.to_local()
        assert isinstance(local_w, Glm5Fp8Weight), f"Expected Glm5Fp8Weight inside DTensor, got {type(local_w)}"
        # Populate lazy .scale_fp32 cache to test invalidation on Step 2!
        step1_scales.append(local_w.scale_fp32.clone())

    h = cand_exp.register_forward_hook(_check_dtensor_hook, prepend=True)
    y_ref1 = ref_exp(x, tw, ids)
    y_cand1 = cand_exp(x, tw, ids)
    assert diff_bits(y_cand1.detach(), y_ref1.detach()) == 0, "DTensor EP+FSDP Step 1 0-ULP failed!"
    y_ref1.float().sum().backward()
    y_cand1.float().sum().backward()

    # Mutate master weights significantly so UE8M0 block scales MUST change on Step 2!
    with torch.no_grad():
        for p_r, p_c in zip(ref_exp.parameters(), cand_exp.parameters()):
            p_r.to_local().mul_(4.0)
            p_c.to_local().mul_(4.0)
    invalidate_glm5_fp8_weight_cache(cand_exp)

    y_ref2 = ref_exp(x, tw, ids)
    y_cand2 = cand_exp(x, tw, ids)
    h.remove()

    assert len(step1_scales) == 2
    # Step 2 .scale_fp32 MUST reflect the 4x weight change (NOT stale Step 1 cached scales!).
    assert not torch.equal(step1_scales[0], step1_scales[1]), "Stale .scale_fp32 across DTensor unshards!"
    assert torch.equal(step1_scales[1], step1_scales[0] * 4.0), "UE8M0 scale did not track 4x weight scaling!"
    assert diff_bits(y_cand2.detach(), y_ref2.detach()) == 0, "DTensor EP+FSDP Step 2 0-ULP failed!"

    # Also test world_size == 1 (ep_fsdp == 1) + max_cache_bytes expert-first budgeting on ep_mesh!
    budget_model = _ToyGlm5Model(1, num_experts, hidden, inter).to(dev)
    _init_toy_model_deterministic(budget_model, seed=909)
    _wrap_toy_fsdp2(budget_model, ep_mesh, expert_shard_dim=1, offload_to_cpu=True)
    # Budget large enough for experts (2 * 8 * 512 * 256 / 1 + scales ~= 2.1 MiB) but smaller than
    # experts + all dense linears, verifying partial caching works with 0-ULP!
    expert_bytes = (
        budget_model.layers[0].mlp.experts.gate_up_proj.to_local().numel()
        + budget_model.layers[0].mlp.experts.down_proj.to_local().numel()
        + 1024
    )
    n_budget = register_glm5_fp8_all_gather(
        budget_model,
        gpu_fp8_cache=True,
        include_dense_linears=True,
        max_cache_bytes=expert_bytes,
    )
    # All 5 FP8-eligible params registered (q_a_proj [128, 256] is 128-aligned at world_size=1!).
    assert n_budget == 5
    b_stats = glm5_fp8_cache_stats(budget_model)
    assert b_stats["cache_enabled_params"] == 2, f"Expected 2 cached experts under budget, got {b_stats}"
    y_b = budget_model(x, ids)
    y_b.float().sum().backward()
    assert glm5_fp8_cache_stats(budget_model)["cache_hits"] >= 2

    release_glm5_fp8_weight_cache(cand_exp)
    release_glm5_fp8_weight_cache(budget_model)
    dist.barrier()


def _worker_coalesced_allgather_and_nccl_speedup(rank: int, world_size: int) -> None:
    """Verify ZERO extra AllGather calls, <1.0x NCCL time, and 0-ULP forward in GPU-res & CPU-offload."""
    dev = torch.device(f"cuda:{rank}")
    mesh = init_device_mesh("cuda", (world_size,))

    # Size expert layers large enough (~100M params/layer, zero host .item() syncs)
    # that NCCL AllGather & ReduceScatter reflect true NVLink transfer rather than
    # microsecond launch skew on tiny toy tensors.
    num_layers, num_experts, hidden, inter = 4, 16, 2048, 1024

    class _SyncFreeExpertsFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x_in: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, tw: torch.Tensor, tids: torch.Tensor):
            w13_l = w13.to_local() if isinstance(w13, DTensor) else w13
            w2_l = w2.to_local() if isinstance(w2, DTensor) else w2
            w13_q, w13_s = extract_fp8_weight_for_deepgemm(w13_l, use_ue8m0=True)
            w2_q, w2_s = extract_fp8_weight_for_deepgemm(w2_l, use_ue8m0=True)
            out = sm100_fp8_swiglu_moe_forward(x_in, w13_q, w13_s, w2_q, w2_s, tw, tids, use_ue8m0=True)
            ctx.w13_shape = tuple(w13_l.shape)
            ctx.w2_shape = tuple(w2_l.shape)
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor):
            g_b = grad_out.to(torch.bfloat16)
            dx = g_b * 0.5
            # Pure GPU tensor fills (ZERO .item() host sync!).
            s = g_b.mean() * 0.01
            dw13 = s.expand(ctx.w13_shape).clone()
            dw2 = (s * 0.5).expand(ctx.w2_shape).clone()
            return dx, dw13, dw2, None, None

    class _SyncFreeExperts(_ToyGlm5Experts):
        def forward(self, x_in: torch.Tensor, tw: torch.Tensor, tids: torch.Tensor) -> torch.Tensor:
            w13 = self.gate_up_proj.to_local() if isinstance(self.gate_up_proj, DTensor) else self.gate_up_proj
            w2 = self.down_proj.to_local() if isinstance(self.down_proj, DTensor) else self.down_proj
            return _SyncFreeExpertsFn.apply(x_in, w13, w2, tw, tids)

    class _SyncFreeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.float32)
            self.self_attn.o_proj._glm5_fp8_w8a8 = True
            self.mlp = nn.Module()
            self.mlp.gate = _ToyGlm5Router(num_experts, hidden)
            self.mlp.experts = _SyncFreeExperts(num_experts, hidden, inter)

        def forward(self, x_in: torch.Tensor, tids: torch.Tensor) -> torch.Tensor:
            h = torch.nn.functional.linear(x_in, self.self_attn.o_proj.weight.to(torch.bfloat16))
            logits = self.mlp.gate(h)
            tw = torch.sigmoid(logits.gather(1, tids.long()))
            return h + self.mlp.experts(h, tw, tids)

    class _SyncFreeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_SyncFreeBlock() for _ in range(num_layers)])

        def forward(self, x_in: torch.Tensor, tids: torch.Tensor) -> torch.Tensor:
            h = x_in
            for layer in self.layers:
                h = checkpoint(layer, h, tids, use_reentrant=False)
            return h

    gen = torch.Generator(device=dev).manual_seed(909 + rank)
    x = torch.randn((512, hidden), generator=gen, device=dev, dtype=torch.bfloat16)
    ids = torch.randint(0, num_experts, (512, 2), generator=gen, device=dev, dtype=torch.int32)

    def _run_mode(offload: bool) -> dict[str, Any]:
        results: dict[str, Any] = {}
        outputs: dict[str, torch.Tensor] = {}
        for mode in ("base", "cand"):
            install_fsdp2_bf16_grad_d2h_patch(enabled=(mode == "cand" and offload))
            model = _SyncFreeModel().to(dev)
            _init_toy_model_deterministic(model, seed=1111)
            _wrap_toy_fsdp2(
                model,
                mesh,
                expert_shard_dim=1,
                offload_to_cpu=offload,
                bf16_reduce_scatter=False,
            )
            if mode == "cand":
                comm = configure_glm5_fsdp2_comm_overlap(model)
                assert comm["separate_rs_enabled"] == 0
                assert comm["bf16_rs_groups"] >= 2 * num_layers
                n_reg = register_glm5_fp8_all_gather(model)
                # Default include_dense_linears=False registers ONLY routed experts!
                assert n_reg == num_layers * 2, f"Expected {num_layers * 2} experts, got {n_reg}"

            def _one_step() -> torch.Tensor:
                if mode == "cand":
                    invalidate_glm5_fp8_weight_cache(model)
                y = model(x, ids)
                y.float().sum().backward()
                if mode == "cand" and offload:
                    drain_bf16_grad_d2h()
                for p in model.parameters():
                    p.grad = None
                return y.detach()

            y_check = _one_step()
            outputs[mode] = y_check.clone()
            for _ in range(2):
                _one_step()
            torch.cuda.synchronize()
            dist.barrier()

            n_prof_iters = 3
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                # Synchronize AFTER CUPTI profiler startup so startup jitter never skews NCCL!
                torch.cuda.synchronize()
                dist.barrier()
                t0 = time.perf_counter()
                for _ in range(n_prof_iters):
                    _one_step()
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t0) * 1e3 / n_prof_iters

            ag_calls = 0
            ag_ms = 0.0
            rs_calls = 0
            rs_ms = 0.0
            for ev in prof.key_averages():
                k = ev.key.lower()
                if "nccl" in k and "allgather" in k:
                    ag_calls += int(ev.count)
                    ag_ms += float(ev.self_device_time_total) / 1e3
                elif "nccl" in k and "reducescatter" in k:
                    rs_calls += int(ev.count)
                    rs_ms += float(ev.self_device_time_total) / 1e3
            # Collective duration without cross-rank arrival-skew spin-wait is the
            # minimum across ranks (the later-arriving rank measures true wire time).
            t_stats = torch.tensor(
                [ag_ms / n_prof_iters, rs_ms / n_prof_iters, (ag_ms + rs_ms) / n_prof_iters],
                device=dev,
                dtype=torch.float64,
            )
            dist.all_reduce(t_stats, op=dist.ReduceOp.MIN)
            t_wall = torch.tensor([wall_ms], device=dev, dtype=torch.float64)
            dist.all_reduce(t_wall, op=dist.ReduceOp.MAX)
            results[mode] = {
                "wall_ms": float(t_wall.item()),
                "ag_calls": ag_calls // n_prof_iters,
                "ag_ms": float(t_stats[0].item()),
                "rs_calls": rs_calls // n_prof_iters,
                "rs_ms": float(t_stats[1].item()),
                "nccl_ms": float(t_stats[2].item()),
            }
            if mode == "cand":
                release_glm5_fp8_weight_cache(model)
                release_bf16_grad_d2h_buffers()
            install_fsdp2_bf16_grad_d2h_patch(enabled=False)
            del model
            torch.cuda.empty_cache()
            dist.barrier()

        assert diff_bits(outputs["cand"], outputs["base"]) == 0, (
            f"Coalesced FP8 AG 0-ULP failed (offload={offload})!"
        )
        return results

    gpu_res = _run_mode(offload=False)
    off_res = _run_mode(offload=True)
    dist.barrier()

    if rank == 0:
        print(
            "\n=== 2xB200 Coalesced FP8 AG + Shared-Comm BF16 RS Profile ===\n"
            f"GPU-res Base: AG={gpu_res['base']['ag_calls']} ({gpu_res['base']['ag_ms']:.2f}ms) "
            f"RS={gpu_res['base']['rs_calls']} ({gpu_res['base']['rs_ms']:.2f}ms) "
            f"NCCL={gpu_res['base']['nccl_ms']:.2f}ms wall={gpu_res['base']['wall_ms']:.1f}ms\n"
            f"GPU-res Cand: AG={gpu_res['cand']['ag_calls']} ({gpu_res['cand']['ag_ms']:.2f}ms) "
            f"RS={gpu_res['cand']['rs_calls']} ({gpu_res['cand']['rs_ms']:.2f}ms) "
            f"NCCL={gpu_res['cand']['nccl_ms']:.2f}ms ({gpu_res['cand']['nccl_ms']/max(1e-6, gpu_res['base']['nccl_ms']):.2f}x) "
            f"wall={gpu_res['cand']['wall_ms']:.1f}ms\n"
            f"Offload Base: AG={off_res['base']['ag_calls']} ({off_res['base']['ag_ms']:.2f}ms) "
            f"RS={off_res['base']['rs_calls']} ({off_res['base']['rs_ms']:.2f}ms) "
            f"NCCL={off_res['base']['nccl_ms']:.2f}ms wall={off_res['base']['wall_ms']:.1f}ms\n"
            f"Offload Cand: AG={off_res['cand']['ag_calls']} ({off_res['cand']['ag_ms']:.2f}ms) "
            f"RS={off_res['cand']['rs_calls']} ({off_res['cand']['rs_ms']:.2f}ms) "
            f"NCCL={off_res['cand']['nccl_ms']:.2f}ms ({off_res['cand']['nccl_ms']/max(1e-6, off_res['base']['nccl_ms']):.2f}x) "
            f"wall={off_res['cand']['wall_ms']:.1f}ms\n",
            flush=True,
        )

    # Coalescing small FP32 gate groups to root eliminates (2 * num_layers - 1) AllGathers
    # (num_layers backward AGs + (num_layers - 1) forward AGs) AND (num_layers - 1) ReduceScatters!
    expected_ag_drop = 2 * num_layers - 1
    expected_rs_drop = num_layers - 1
    assert gpu_res["cand"]["ag_calls"] == gpu_res["base"]["ag_calls"] - expected_ag_drop, (
        f"GPU-res expected base-{expected_ag_drop} AllGathers: base={gpu_res['base']['ag_calls']} vs cand={gpu_res['cand']['ag_calls']}"
    )
    assert off_res["cand"]["ag_calls"] == off_res["base"]["ag_calls"] - expected_ag_drop, (
        f"Offload expected base-{expected_ag_drop} AllGathers: base={off_res['base']['ag_calls']} vs cand={off_res['cand']['ag_calls']}"
    )
    assert gpu_res["cand"]["rs_calls"] == gpu_res["base"]["rs_calls"] - expected_rs_drop, (
        f"GPU-res expected base-{expected_rs_drop} ReduceScatters: base={gpu_res['base']['rs_calls']} vs cand={gpu_res['cand']['rs_calls']}"
    )
    assert off_res["cand"]["rs_calls"] == off_res["base"]["rs_calls"] - expected_rs_drop, (
        f"Offload expected base-{expected_rs_drop} ReduceScatters: base={off_res['base']['rs_calls']} vs cand={off_res['cand']['rs_calls']}"
    )
    assert gpu_res["cand"]["ag_calls"] <= 35
    assert off_res["cand"]["ag_calls"] <= 35
    assert off_res["cand"]["wall_ms"] < off_res["base"]["wall_ms"], (
        f"Offload wall did not beat baseline: {off_res['cand']['wall_ms']:.1f}ms vs {off_res['base']['wall_ms']:.1f}ms"
    )

    # Also verify pure coalesced NCCL AllGather + ReduceScatter wire speedup at real expert
    # scale (E=32, H=6144, I=2048 = 1.2B params/layer -> 2.4 GB BF16 vs 1.2 GB FP8, median of 3)
    # so OS scheduler jitter on tiny 0.2ms toy collectives never flakes the timing assertion.
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import foreach_reduce

    e_big, h_big, i_big = 32, 6144, 2048

    def _bench_pure_nccl(use_fp8: bool) -> tuple[float, float, int]:
        mod = _ToyGlm5Experts(e_big, h_big, i_big).to(dev)
        with torch.no_grad():
            mod.gate_up_proj.normal_(0.0, 0.02)
            mod.down_proj.normal_(0.0, 0.02)
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        fully_shard(
            mod,
            mesh=mesh,
            mp_policy=mp,
            reshard_after_forward=True,
            shard_placement_fn=lambda _p: Shard(1),
        )
        if use_fp8:
            configure_glm5_fsdp2_comm_overlap(mod)
            assert register_glm5_fp8_all_gather(mod) == 2
        mod._get_fsdp_state()._lazy_init()
        grp = mod._get_fsdp_state()._fsdp_param_group
        g13 = torch.randn((e_big, 2 * i_big, h_big), device=dev, dtype=torch.bfloat16) * 0.01
        g2 = torch.randn((e_big, h_big, i_big), device=dev, dtype=torch.bfloat16) * 0.01

        # Warmup (populates GPU FP8 shard cache -> pure NCCL AllGather wire time).
        for _ in range(2):
            mod.unshard()
            mod.reshard()
            foreach_reduce(
                grp.fsdp_params,
                [g13.clone(), g2.clone()],
                grp._reduce_scatter_process_group,
                grp.comm_ctx.reduce_scatter_stream,
                grp._reduce_scatter_comm,
                grp._orig_dtype,
                grp._reduce_dtype,
                grp.device,
                grp.gradient_divide_factor,
                None,
                grp.comm_ctx.all_reduce_stream,
                False,
                None,
                None,
                grp.force_sum_reduction_for_comms,
            )
            torch.cuda.synchronize()
            for p in mod.parameters():
                p.grad = None

        ag_times: list[float] = []
        rs_times: list[float] = []
        ag_calls_one = 0
        for it in range(3):
            torch.cuda.synchronize()
            dist.barrier()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            if it == 0:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    e0.record()
                    mod.unshard()
                    mod.reshard()
                    e1.record()
                    foreach_reduce(
                        grp.fsdp_params,
                        [g13.clone(), g2.clone()],
                        grp._reduce_scatter_process_group,
                        grp.comm_ctx.reduce_scatter_stream,
                        grp._reduce_scatter_comm,
                        grp._orig_dtype,
                        grp._reduce_dtype,
                        grp.device,
                        grp.gradient_divide_factor,
                        None,
                        grp.comm_ctx.all_reduce_stream,
                        False,
                        None,
                        None,
                        grp.force_sum_reduction_for_comms,
                    )
                    e2.record()
                    torch.cuda.synchronize()
                ag_calls_one = sum(
                    int(ev.count)
                    for ev in prof.key_averages()
                    if "nccl" in ev.key.lower() and "allgather" in ev.key.lower()
                )
            else:
                e0.record()
                mod.unshard()
                mod.reshard()
                e1.record()
                foreach_reduce(
                    grp.fsdp_params,
                    [g13.clone(), g2.clone()],
                    grp._reduce_scatter_process_group,
                    grp.comm_ctx.reduce_scatter_stream,
                    grp._reduce_scatter_comm,
                    grp._orig_dtype,
                    grp._reduce_dtype,
                    grp.device,
                    grp.gradient_divide_factor,
                    None,
                    grp.comm_ctx.all_reduce_stream,
                    False,
                    None,
                    None,
                    grp.force_sum_reduction_for_comms,
                )
                e2.record()
                torch.cuda.synchronize()
            ag_times.append(e0.elapsed_time(e1))
            rs_times.append(e1.elapsed_time(e2))
            for p in mod.parameters():
                p.grad = None

        if use_fp8:
            release_glm5_fp8_weight_cache(mod)
        del mod, g13, g2
        torch.cuda.empty_cache()
        dist.barrier()
        return sorted(ag_times)[1], sorted(rs_times)[1], ag_calls_one

    base_ag_big, base_rs_big, base_ag_cnt = _bench_pure_nccl(use_fp8=False)
    cand_ag_big, cand_rs_big, cand_ag_cnt = _bench_pure_nccl(use_fp8=True)
    base_tot_big = base_ag_big + base_rs_big
    cand_tot_big = cand_ag_big + cand_rs_big
    if rank == 0:
        print(
            f"1.2B/L Pure NCCL: Base AG={base_ag_cnt}({base_ag_big:.2f}ms) RS({base_rs_big:.2f}ms) tot={base_tot_big:.2f}ms | "
            f"Cand AG={cand_ag_cnt}({cand_ag_big:.2f}ms) RS({cand_rs_big:.2f}ms) tot={cand_tot_big:.2f}ms ({cand_tot_big/base_tot_big:.2f}x)",
            flush=True,
        )
    assert cand_ag_cnt == base_ag_cnt == 1, f"Expected 1 coalesced AG, got base={base_ag_cnt} cand={cand_ag_cnt}"
    assert cand_tot_big < base_tot_big * 0.80, (
        f"1.2B/L coalesced NCCL did not beat baseline by >20%: {cand_tot_big:.2f}ms vs {base_tot_big:.2f}ms"
    )


def _worker_pinned_cpu_fp8_cache_spill(rank: int, world_size: int, trigger_mode: str) -> None:
    """Verify pinned-CPU FP8 shard spill: 0 GPU cache bytes, 0-ULP vs GPU cache across 2 opt steps, & buffer reuse."""
    dev = torch.device(f"cuda:{rank}")
    mesh = init_device_mesh("cuda", (world_size,))

    num_layers, num_experts, hidden, inter = 2, 8, 256, 256
    gpu_cache_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter).to(dev)
    cpu_spill_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter).to(dev)
    _init_toy_model_deterministic(gpu_cache_model, seed=1313)
    _init_toy_model_deterministic(cpu_spill_model, seed=1313)

    _wrap_toy_fsdp2(gpu_cache_model, mesh, expert_shard_dim=1, offload_to_cpu=True)
    _wrap_toy_fsdp2(cpu_spill_model, mesh, expert_shard_dim=1, offload_to_cpu=True)

    for layer in gpu_cache_model.layers:
        layer.use_grad_ckpt = True
    for layer in cpu_spill_model.layers:
        layer.use_grad_ckpt = True

    gpu_opt = torch.optim.AdamW(gpu_cache_model.parameters(), lr=5e-3)
    cpu_opt = torch.optim.AdamW(cpu_spill_model.parameters(), lr=5e-3)

    n_gpu = register_glm5_fp8_all_gather(
        gpu_cache_model,
        gpu_fp8_cache=True,
        include_dense_linears=True,
        optimizer=gpu_opt,
        bf16_optimizer_states=False,
    )
    assert n_gpu == num_layers * 4

    if trigger_mode == "explicit_zero":
        n_cpu = register_glm5_fp8_all_gather(
            cpu_spill_model,
            gpu_fp8_cache=True,
            include_dense_linears=True,
            optimizer=cpu_opt,
            max_cache_bytes=0,
            bf16_optimizer_states=False,
        )
    elif trigger_mode == "auto_budget":
        orig_thresh = fp8_ag._DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES
        orig_l2_min = fp8_ag._OFFLOAD_GPU_L2_MIN_DEVICE_BYTES
        try:
            fp8_ag._DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES = 1024  # force auto-spill
            fp8_ag._OFFLOAD_GPU_L2_MIN_DEVICE_BYTES = 1 << 60  # simulate <140 GiB GPU (L1-only)
            n_cpu = register_glm5_fp8_all_gather(
                cpu_spill_model,
                gpu_fp8_cache=True,
                include_dense_linears=True,
                optimizer=cpu_opt,
                max_cache_bytes=None,
                bf16_optimizer_states=False,
            )
            # Also verify non-offloaded (GPU-resident) model stays GPU-cached under auto-budget!
            non_offload_model = _ToyGlm5Model(1, num_experts, hidden, inter).to(dev)
            _init_toy_model_deterministic(non_offload_model, seed=1414)
            _wrap_toy_fsdp2(non_offload_model, mesh, expert_shard_dim=1, offload_to_cpu=False)
            n_non_off = register_glm5_fp8_all_gather(
                non_offload_model,
                gpu_fp8_cache=True,
                include_dense_linears=False,
                max_cache_bytes=None,
            )
            no_stats = glm5_fp8_cache_stats(non_offload_model)
            assert n_non_off == 2
            assert no_stats["cache_enabled_params"] == 2
            assert no_stats["cpu_cache_enabled_params"] == 0
            release_glm5_fp8_weight_cache(non_offload_model)
            del non_offload_model
        finally:
            fp8_ag._DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES = orig_thresh
            fp8_ag._OFFLOAD_GPU_L2_MIN_DEVICE_BYTES = orig_l2_min
    else:
        raise ValueError(f"Unknown trigger_mode={trigger_mode}")

    assert n_cpu == n_gpu

    hooks = fp8_ag._iter_model_fp8_hooks(cpu_spill_model)
    assert len(hooks) == n_cpu
    for h in hooks:
        assert not h.gpu_fp8_cache
        assert h.cpu_fp8_cache
        assert h._cpu_cached_qdata_u8 is not None and h._cpu_cached_qdata_u8.is_pinned()
        assert h._cpu_cached_tile_words is not None and h._cpu_cached_tile_words.is_pinned()
        assert h.cached_bytes == 0

    init_ptrs = [
        (h._cpu_cached_qdata_u8.data_ptr(), h._cpu_cached_tile_words.data_ptr())  # type: ignore[union-attr]
        for h in hooks
    ]
    init_stats = glm5_fp8_cache_stats(cpu_spill_model)
    assert init_stats["cache_enabled_params"] == 0
    assert init_stats["cpu_cache_enabled_params"] == n_cpu
    assert init_stats["cached_bytes"] == 0
    assert init_stats["cpu_cached_bytes"] > 0
    has_avx512 = offload_opt._get_avx512_cpu_offload_lib() is not None
    if has_avx512:
        # Step-0 parallel AVX-512 bulk quant pre-fills all pinned CPU FP8 buffers at registration!
        assert init_stats["valid_cpu_cached_params"] == n_cpu
        assert init_stats["cpu_quant_fills"] == n_cpu
        assert init_stats["cpu_d2h_spills"] == 0

    gen = torch.Generator(device=dev).manual_seed(1515 + rank)
    x_steps = [
        torch.randn((32, hidden), generator=gen, device=dev, dtype=torch.bfloat16)
        for _ in range(3)
    ]
    ids_steps = [
        torch.randint(0, num_experts, (32, 2), generator=gen, device=dev, dtype=torch.int32)
        for _ in range(3)
    ]

    # Run 2 full optimizer steps (fwd + grad_ckpt bwd recompute + opt.step) + 3rd fwd check!
    for step_idx in range(2):
        y_gpu = gpu_cache_model(x_steps[step_idx], ids_steps[step_idx])
        y_cpu = cpu_spill_model(x_steps[step_idx], ids_steps[step_idx])
        assert diff_bits(y_cpu.detach(), y_gpu.detach()) == 0, (
            f"Pinned-CPU spill fwd 0-ULP mismatch at step={step_idx} mode={trigger_mode}"
        )

        st_fwd = glm5_fp8_cache_stats(cpu_spill_model)
        assert st_fwd["cached_bytes"] == 0
        assert st_fwd["valid_cpu_cached_params"] == n_cpu
        expected_misses = (step_idx * n_cpu) if has_avx512 else ((step_idx + 1) * n_cpu)
        assert st_fwd["cache_misses"] == expected_misses
        if has_avx512:
            assert st_fwd["cpu_d2h_spills"] == 0

        # Backward recompute MUST hit pinned-CPU cache (0 quant, 0 persistent GPU cache bytes).
        y_gpu.float().sum().backward()
        y_cpu.float().sum().backward()

        st_bwd = glm5_fp8_cache_stats(cpu_spill_model)
        assert st_bwd["cached_bytes"] == 0
        assert st_bwd["cache_hits"] >= (step_idx + 1) * n_cpu
        assert st_bwd["quant_ops_saved"] >= (step_idx + 1) * n_cpu
        assert st_bwd["h2d_bytes_saved"] > 0
        if has_avx512:
            assert st_bwd["cpu_d2h_spills"] == 0

        # Verify gradients are bit-identical between GPU cache and pinned-CPU spill cache.
        for p_g, p_c in zip(gpu_cache_model.parameters(), cpu_spill_model.parameters()):
            assert p_g.grad is not None and p_c.grad is not None
            assert torch.equal(p_c.grad.to_local(), p_g.grad.to_local()), (
                f"Pinned-CPU spill grad 0-ULP mismatch at step={step_idx} mode={trigger_mode}"
            )

        gpu_opt.step()
        cpu_opt.step()
        gpu_opt.zero_grad(set_to_none=True)
        cpu_opt.zero_grad(set_to_none=True)

        # Invalidation marks stale WITHOUT freeing/reallocating pinned CPU buffers.
        st_post_opt = glm5_fp8_cache_stats(cpu_spill_model)
        assert st_post_opt["valid_cached_params"] == 0
        assert st_post_opt["valid_cpu_cached_params"] == 0
        assert st_post_opt["cached_bytes"] == 0
        assert st_post_opt["cpu_cached_bytes"] == init_stats["cpu_cached_bytes"]

        cur_ptrs = [
            (h._cpu_cached_qdata_u8.data_ptr(), h._cpu_cached_tile_words.data_ptr())  # type: ignore[union-attr]
            for h in hooks
        ]
        assert cur_ptrs == init_ptrs, f"Pinned CPU buffers were reallocated at step={step_idx}!"

    # Step 3 forward after 2 optimizer updates: 0-ULP identical & same pinned CPU buffer pointers!
    y_gpu3 = gpu_cache_model(x_steps[2], ids_steps[2])
    y_cpu3 = cpu_spill_model(x_steps[2], ids_steps[2])
    assert diff_bits(y_cpu3.detach(), y_gpu3.detach()) == 0, (
        f"Pinned-CPU spill Step-3 0-ULP mismatch mode={trigger_mode}"
    )
    assert glm5_fp8_cache_stats(cpu_spill_model)["cached_bytes"] == 0
    step3_ptrs = [
        (h._cpu_cached_qdata_u8.data_ptr(), h._cpu_cached_tile_words.data_ptr())  # type: ignore[union-attr]
        for h in hooks
    ]
    assert step3_ptrs == init_ptrs, "Pinned CPU buffers changed on Step 3 refresh!"

    # Verify release_glm5_fp8_weight_cache frees pinned CPU buffers cleanly & recovers with 0-ULP.
    freed = release_glm5_fp8_weight_cache(cpu_spill_model)
    assert freed == init_stats["cpu_cached_bytes"]
    st_rel = glm5_fp8_cache_stats(cpu_spill_model)
    assert st_rel["cached_bytes"] == 0
    assert st_rel["cpu_cached_bytes"] == 0
    y_cpu3_recover = cpu_spill_model(x_steps[2], ids_steps[2])
    assert diff_bits(y_cpu3_recover.detach(), y_gpu3.detach()) == 0
    assert glm5_fp8_cache_stats(cpu_spill_model)["cached_bytes"] == 0
    assert glm5_fp8_cache_stats(cpu_spill_model)["cpu_cached_bytes"] == init_stats["cpu_cached_bytes"]

    release_glm5_fp8_weight_cache(gpu_cache_model)
    release_glm5_fp8_weight_cache(cpu_spill_model)
    dist.barrier()


def _worker_fused_avx512_cpu_adamw_fp8_cache_zero_spill(rank: int, world_size: int) -> None:
    """Verify fused AVX-512 CPU AdamW->FP8 cache hits BOTH Forward & Backward with 0 D2H spill & 0-ULP across 3 steps."""
    from torch.profiler import ProfilerActivity, profile as torch_profile

    dev = torch.device(f"cuda:{rank}")
    mesh = init_device_mesh("cuda", (world_size,))

    if offload_opt._get_avx512_cpu_offload_lib() is None:
        return

    offload_opt.install_fsdp2_cpu_offload_opt()
    install_fsdp2_bf16_grad_d2h_patch(enabled=True)

    num_layers, num_experts, hidden, inter = 2, 8, 256, 256
    gpu_ref_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter).to(dev)
    cpu_fused_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter).to(dev)
    _init_toy_model_deterministic(gpu_ref_model, seed=1818)
    _init_toy_model_deterministic(cpu_fused_model, seed=1818)

    _wrap_toy_fsdp2(gpu_ref_model, mesh, expert_shard_dim=1, offload_to_cpu=True, bf16_reduce_scatter=False)
    _wrap_toy_fsdp2(cpu_fused_model, mesh, expert_shard_dim=1, offload_to_cpu=True, bf16_reduce_scatter=False)
    for layer in gpu_ref_model.layers:
        layer.use_grad_ckpt = True
    for layer in cpu_fused_model.layers:
        layer.use_grad_ckpt = True

    configure_glm5_fsdp2_comm_overlap(gpu_ref_model)
    comm_cpu = configure_glm5_fsdp2_comm_overlap(cpu_fused_model)
    assert comm_cpu["fp32_groups_coalesced_from"] == 0
    assert comm_cpu["fp32_groups_coalesced_to"] == 0
    assert comm_cpu["bf16_rs_fp32_groups"] == 0
    assert comm_cpu["fp32_groups_kept_unsharded_after_forward"] == num_layers
    assert comm_cpu["forward_prefetch_blocks_configured"] == 0

    gpu_opt = torch.optim.AdamW(gpu_ref_model.parameters(), lr=5e-3)
    cpu_opt = torch.optim.AdamW(cpu_fused_model.parameters(), lr=5e-3)

    n_ref = register_glm5_fp8_all_gather(
        gpu_ref_model,
        gpu_fp8_cache=True,
        include_dense_linears=False,
    )
    n_cpu = register_glm5_fp8_all_gather(
        cpu_fused_model,
        gpu_fp8_cache=True,
        include_dense_linears=False,
        max_cache_bytes=0,
    )
    assert n_cpu == n_ref == num_layers * 2

    offload_opt.configure_cpu_offload_adamw(gpu_opt, forward_pipelined_step=True)
    offload_opt.configure_cpu_offload_adamw(cpu_opt, forward_pipelined_step=True)
    hook_optimizer_fp8_cache_invalidation(gpu_opt, gpu_ref_model, bf16_optimizer_states=True)
    hook_optimizer_fp8_cache_invalidation(cpu_opt, cpu_fused_model, bf16_optimizer_states=True)

    hooks = fp8_ag._iter_model_fp8_hooks(cpu_fused_model)
    init_ptrs = [
        (h._cpu_cached_qdata_u8.data_ptr(), h._cpu_cached_tile_words.data_ptr())  # type: ignore[union-attr]
        for h in hooks
    ]
    st0 = glm5_fp8_cache_stats(cpu_fused_model)
    assert st0["valid_cpu_cached_params"] == n_cpu
    assert st0["cpu_quant_fills"] == n_cpu
    assert st0["cpu_d2h_spills"] == 0
    assert st0["cache_misses"] == 0

    gen = torch.Generator(device=dev).manual_seed(2026 + rank)
    xs = [torch.randn((32, hidden), generator=gen, device=dev, dtype=torch.bfloat16) for _ in range(3)]
    ids = [torch.randint(0, num_experts, (32, 2), generator=gen, device=dev, dtype=torch.int32) for _ in range(3)]

    nccl_f32_rs_step2 = 0
    step0_bf16_grad_ptrs: dict[int, int] = {}
    reused_bf16_grad_hits = 0
    for step_idx in range(3):
        if step_idx == 2:
            with torch_profile(activities=[ProfilerActivity.CUDA]) as prof:
                y_cpu = cpu_fused_model(xs[step_idx], ids[step_idx])
                y_cpu.float().sum().backward()
                drain_bf16_grad_d2h()
                offload_opt.drain_async_cpu_grad_acc()
                torch.cuda.synchronize(dev)
            nccl_f32_rs_step2 = sum(
                int(ev.count)
                for ev in prof.key_averages()
                if "ReduceScatter" in ev.key and "_f32_" in ev.key
            )
            y_ref = gpu_ref_model(xs[step_idx], ids[step_idx])
            y_ref.float().sum().backward()
            drain_bf16_grad_d2h()
            offload_opt.drain_async_cpu_grad_acc()
        else:
            y_ref = gpu_ref_model(xs[step_idx], ids[step_idx])
            y_cpu = cpu_fused_model(xs[step_idx], ids[step_idx])
            y_ref.float().sum().backward()
            y_cpu.float().sum().backward()
            drain_bf16_grad_d2h()
            offload_opt.drain_async_cpu_grad_acc()

        for p_c in cpu_fused_model.parameters():
            if p_c.grad is None:
                continue
            lg = p_c.grad.to_local() if isinstance(p_c.grad, DTensor) else p_c.grad
            if lg.device.type == "cpu" and lg.dtype is torch.bfloat16:
                if step_idx == 0:
                    step0_bf16_grad_ptrs[id(p_c)] = int(lg.data_ptr())
                elif step0_bf16_grad_ptrs.get(id(p_c)) == int(lg.data_ptr()):
                    reused_bf16_grad_hits += 1

        assert diff_bits(y_cpu.detach(), y_ref.detach()) == 0, (
            f"Fused AVX-512 CPU AdamW->FP8 cache forward 0-ULP mismatch at step={step_idx}!"
        )
        st_step = glm5_fp8_cache_stats(cpu_fused_model)
        assert st_step["cache_misses"] == 0, (
            f"Expected 0 cache misses (BOTH fwd & bwd hit pinned CPU FP8 cache!), got {st_step}"
        )
        assert st_step["cpu_d2h_spills"] == 0, (
            f"Expected 0 GPU->CPU FP8 D2H spills, got {st_step}"
        )
        # Each step has >= 2 hits per param (Forward + Backward recompute)!
        assert st_step["cache_hits"] >= 2 * (step_idx + 1) * n_cpu, (
            f"Expected >= {2 * (step_idx + 1) * n_cpu} hits at step={step_idx}, got {st_step}"
        )
        assert st_step["cached_bytes"] == 0
        assert st_step["h2d_bytes_saved"] > 0

        if step_idx < 2:
            # Forward-pipelined async CPU AdamW + fused AVX-512 FP8 quant writeback!
            gpu_opt.step()
            cpu_opt.step()
            gpu_opt.zero_grad(set_to_none=True)
            cpu_opt.zero_grad(set_to_none=True)

    # Default bf16_reduce_scatter_fp32_groups=False preserves FP32 RS strictly on the num_layers FP32 gate groups.
    assert nccl_f32_rs_step2 == num_layers, (
        f"Expected {num_layers} FP32 ReduceScatter (FP32 router groups) on Step 2, got {nccl_f32_rs_step2}"
    )
    assert len(step0_bf16_grad_ptrs) > 0
    assert reused_bf16_grad_hits == 2 * len(step0_bf16_grad_ptrs), (
        f"Expected persistent CPU BF16 grad buffer reuse across steps 1 & 2 "
        f"(hits={reused_bf16_grad_hits} vs expected {2 * len(step0_bf16_grad_ptrs)})"
    )
    offload_opt.drain_forward_pipelined_cpu_adamw(gpu_opt)
    offload_opt.drain_forward_pipelined_cpu_adamw(cpu_opt)
    st_final = glm5_fp8_cache_stats(cpu_fused_model)
    assert st_final["cpu_quant_fills"] == 3 * n_cpu  # Step-0 prefill + Step 0 & Step 1 fused AdamW
    assert st_final["cpu_d2h_spills"] == 0
    assert st_final["cache_misses"] == 0
    final_ptrs = [
        (h._cpu_cached_qdata_u8.data_ptr(), h._cpu_cached_tile_words.data_ptr())  # type: ignore[union-attr]
        for h in hooks
    ]
    assert final_ptrs == init_ptrs, "Pinned CPU FP8 buffers were reallocated!"

    release_glm5_fp8_weight_cache(gpu_ref_model)
    release_glm5_fp8_weight_cache(cpu_fused_model)
    release_bf16_grad_d2h_buffers()
    install_fsdp2_bf16_grad_d2h_patch(enabled=False)
    dist.barrier()


def _worker_two_level_cpu_l1_gpu_l2_fp8_cache(rank: int, world_size: int) -> None:
    """Verify Two-Level CPU L1 -> GPU L2 FP8 cache: 0-ULP, 1x Fwd H2D, 0x Bwd H2D, slab reuse, & gpu_only release."""
    dev = torch.device(f"cuda:{rank}")
    mesh = init_device_mesh("cuda", (world_size,))

    if offload_opt._get_avx512_cpu_offload_lib() is None:
        return

    offload_opt.install_fsdp2_cpu_offload_opt()
    install_fsdp2_bf16_grad_d2h_patch(enabled=True)

    num_layers, num_experts, hidden, inter = 2, 8, 256, 256
    ref_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter).to(dev)
    l2_model = _ToyGlm5Model(num_layers, num_experts, hidden, inter).to(dev)
    _init_toy_model_deterministic(ref_model, seed=2424)
    _init_toy_model_deterministic(l2_model, seed=2424)

    _wrap_toy_fsdp2(ref_model, mesh, expert_shard_dim=1, offload_to_cpu=True, bf16_reduce_scatter=False)
    _wrap_toy_fsdp2(l2_model, mesh, expert_shard_dim=1, offload_to_cpu=True, bf16_reduce_scatter=False)
    for layer in ref_model.layers:
        layer.use_grad_ckpt = True
    for layer in l2_model.layers:
        layer.use_grad_ckpt = True

    configure_glm5_fsdp2_comm_overlap(ref_model)
    configure_glm5_fsdp2_comm_overlap(l2_model)

    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=5e-3)
    l2_opt = torch.optim.AdamW(l2_model.parameters(), lr=5e-3)

    n_ref = register_glm5_fp8_all_gather(
        ref_model,
        gpu_fp8_cache=True,
        include_dense_linears=False,
    )
    # Trigger real B200 (>=140 GiB) auto-derived Two-Level L1+L2 by lowering only the 8 GiB spill threshold.
    orig_thresh = fp8_ag._DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES
    try:
        fp8_ag._DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES = 1024
        n_l2 = register_glm5_fp8_all_gather(
            l2_model,
            gpu_fp8_cache=True,
            include_dense_linears=False,
            max_cache_bytes=None,
        )
    finally:
        fp8_ag._DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES = orig_thresh
    assert n_l2 == n_ref == num_layers * 2

    offload_opt.configure_cpu_offload_adamw(ref_opt, forward_pipelined_step=True)
    offload_opt.configure_cpu_offload_adamw(l2_opt, forward_pipelined_step=True)
    hook_optimizer_fp8_cache_invalidation(ref_opt, ref_model, bf16_optimizer_states=True)
    hook_optimizer_fp8_cache_invalidation(l2_opt, l2_model, bf16_optimizer_states=True)

    hooks = fp8_ag._iter_model_fp8_hooks(l2_model)
    assert len(hooks) == n_l2
    for h in hooks:
        assert not h.gpu_fp8_cache
        assert h.cpu_fp8_cache
        assert h.gpu_l2_cache
        assert h._gpu_l2_slab is not None

    # Before first Forward: pinned CPU L1 is pre-filled, GPU L2 slab is lazily unallocated (0 B HBM).
    st0 = glm5_fp8_cache_stats(l2_model)
    assert st0["cache_enabled_params"] == 0
    assert st0["cpu_cache_enabled_params"] == n_l2
    assert st0["gpu_l2_cache_enabled_params"] == n_l2
    assert st0["valid_cpu_cached_params"] == n_l2
    assert st0["valid_gpu_l2_cached_params"] == 0
    assert st0["cached_bytes"] == 0
    assert st0["cpu_cached_bytes"] > 0
    assert st0["cpu_quant_fills"] == n_l2
    assert st0["h2d_fp8_transfers"] == 0

    cpu_ptrs_init = [
        (h._cpu_cached_qdata_u8.data_ptr(), h._cpu_cached_tile_words.data_ptr())  # type: ignore[union-attr]
        for h in hooks
    ]
    gpu_ptrs_step0: list[tuple[int, int]] | None = None

    gen = torch.Generator(device=dev).manual_seed(2525 + rank)
    xs = [torch.randn((32, hidden), generator=gen, device=dev, dtype=torch.bfloat16) for _ in range(3)]
    ids = [torch.randint(0, num_experts, (32, 2), generator=gen, device=dev, dtype=torch.int32) for _ in range(3)]

    for step_idx in range(3):
        st_before_fwd = glm5_fp8_cache_stats(l2_model)
        y_ref = ref_model(xs[step_idx], ids[step_idx])
        y_l2 = l2_model(xs[step_idx], ids[step_idx])
        assert diff_bits(y_l2.detach(), y_ref.detach()) == 0, (
            f"Two-Level L1->L2 Forward 0-ULP mismatch at step={step_idx}"
        )

        st_after_fwd = glm5_fp8_cache_stats(l2_model)
        # Forward: exactly 1x 1B FP8 H2D per param (CPU L1 -> GPU L2), 0 misses, 0 D2H spills!
        assert st_after_fwd["h2d_fp8_transfers"] == st_before_fwd["h2d_fp8_transfers"] + n_l2
        assert st_after_fwd["cpu_l1_hits"] == st_before_fwd["cpu_l1_hits"] + n_l2
        assert st_after_fwd["cache_misses"] == 0
        assert st_after_fwd["cpu_d2h_spills"] == 0
        assert st_after_fwd["valid_gpu_l2_cached_params"] == n_l2
        assert st_after_fwd["cached_bytes"] == st0["cpu_cached_bytes"]

        cur_gpu_ptrs = [
            (h._cached_qdata_u8.data_ptr(), h._cached_tile_words.data_ptr())  # type: ignore[union-attr]
            for h in hooks
        ]
        if gpu_ptrs_step0 is None:
            gpu_ptrs_step0 = cur_gpu_ptrs
        else:
            # Contiguous GPU L2 slab MUST be reused across optimizer steps with ZERO allocator churn!
            assert cur_gpu_ptrs == gpu_ptrs_step0, f"GPU L2 slab reallocated at step={step_idx}!"

        # Backward recompute MUST hit GPU L2 with ZERO Backward H2D!
        y_ref.float().sum().backward()
        y_l2.float().sum().backward()
        drain_bf16_grad_d2h()
        offload_opt.drain_async_cpu_grad_acc()

        st_after_bwd = glm5_fp8_cache_stats(l2_model)
        assert st_after_bwd["h2d_fp8_transfers"] == st_after_fwd["h2d_fp8_transfers"], (
            f"Expected 0 Backward H2D transfers (GPU L2 hit!), got "
            f"{st_after_bwd['h2d_fp8_transfers'] - st_after_fwd['h2d_fp8_transfers']}"
        )
        assert st_after_bwd["gpu_l2_hits"] >= st_after_fwd["gpu_l2_hits"] + n_l2

        if step_idx < 2:
            ref_opt.step()
            l2_opt.step()
            ref_opt.zero_grad(set_to_none=True)
            l2_opt.zero_grad(set_to_none=True)

    offload_opt.drain_forward_pipelined_cpu_adamw(ref_opt)
    offload_opt.drain_forward_pipelined_cpu_adamw(l2_opt)

    # Verify release_glm5_fp8_weight_cache(gpu_only=True): frees GPU L2 HBM while keeping CPU L1 valid!
    torch.cuda.synchronize(dev)
    alloc_before_rel = int(torch.cuda.memory_allocated(dev))
    st_pre_rel = glm5_fp8_cache_stats(l2_model)
    freed_gpu = release_glm5_fp8_weight_cache(l2_model, gpu_only=True)
    torch.cuda.synchronize(dev)
    alloc_after_rel = int(torch.cuda.memory_allocated(dev))

    assert freed_gpu == st_pre_rel["cached_bytes"] == st0["cpu_cached_bytes"]
    assert st_pre_rel["gpu_l2_slab_bytes"] >= freed_gpu
    assert alloc_before_rel - alloc_after_rel >= freed_gpu
    st_post_rel = glm5_fp8_cache_stats(l2_model)
    assert st_post_rel["cached_bytes"] == 0
    assert st_post_rel["gpu_l2_slab_bytes"] == 0
    assert st_post_rel["valid_gpu_l2_cached_params"] == 0
    assert st_post_rel["cpu_cached_bytes"] == st0["cpu_cached_bytes"]
    assert st_post_rel["valid_cpu_cached_params"] == n_l2
    assert [
        (h._cpu_cached_qdata_u8.data_ptr(), h._cpu_cached_tile_words.data_ptr())  # type: ignore[union-attr]
        for h in hooks
    ] == cpu_ptrs_init

    # Post-release Forward + Backward (simulating RL old_log_prob after update_weights):
    # Re-populates GPU L2 directly from STILL-VALID CPU L1 (0 CPU re-quant fills, 0 misses, 0 Bwd H2D, 0-ULP!).
    fills_before = st_post_rel["cpu_quant_fills"]
    h2d_before = st_post_rel["h2d_fp8_transfers"]
    l2_hits_before = st_post_rel["gpu_l2_hits"]
    y_l2_rec = l2_model(xs[2], ids[2])
    y_ref_rec = ref_model(xs[2], ids[2])
    assert diff_bits(y_l2_rec.detach(), y_ref_rec.detach()) == 0
    st_rec_fwd = glm5_fp8_cache_stats(l2_model)
    assert st_rec_fwd["cpu_quant_fills"] == fills_before
    assert st_rec_fwd["cache_misses"] == 0
    assert st_rec_fwd["h2d_fp8_transfers"] == h2d_before + n_l2
    assert st_rec_fwd["cached_bytes"] == st0["cpu_cached_bytes"]
    y_l2_rec.float().sum().backward()
    drain_bf16_grad_d2h()
    st_rec_bwd = glm5_fp8_cache_stats(l2_model)
    assert st_rec_bwd["h2d_fp8_transfers"] == st_rec_fwd["h2d_fp8_transfers"]
    assert st_rec_bwd["gpu_l2_hits"] >= l2_hits_before + n_l2

    # Partial GPU L2 budget check (1 expert shard fits in GPU L2, remaining stay CPU L1-only).
    partial_model = _ToyGlm5Model(1, num_experts, hidden, inter).to(dev)
    _init_toy_model_deterministic(partial_model, seed=2626)
    _wrap_toy_fsdp2(partial_model, mesh, expert_shard_dim=1, offload_to_cpu=True)
    one_shard_bytes = partial_model.layers[0].mlp.experts.gate_up_proj.to_local().numel() + 1024
    n_part = register_glm5_fp8_all_gather(
        partial_model,
        gpu_fp8_cache=True,
        include_dense_linears=False,
        max_gpu_l2_cache_bytes=one_shard_bytes,
    )
    assert n_part == 2
    p_stats = glm5_fp8_cache_stats(partial_model)
    assert p_stats["cpu_cache_enabled_params"] == 2
    assert p_stats["gpu_l2_cache_enabled_params"] == 1
    assert p_stats["cache_enabled_params"] == 0
    y_p = partial_model(xs[0], ids[0])
    y_p.float().sum().backward()
    drain_bf16_grad_d2h()
    p_stats_after = glm5_fp8_cache_stats(partial_model)
    assert p_stats_after["gpu_l2_hits"] >= 1
    assert p_stats_after["h2d_fp8_transfers"] == 3  # 2 fwd + 1 bwd (L1-only param) + 0 bwd (L2 param)

    release_glm5_fp8_weight_cache(partial_model)
    release_glm5_fp8_weight_cache(ref_model)
    release_glm5_fp8_weight_cache(l2_model)
    release_bf16_grad_d2h_buffers()
    install_fsdp2_bf16_grad_d2h_patch(enabled=False)
    dist.barrier()


@pytest.mark.trainer
@pytest.mark.contract
def test_bf16_grad_offloader_small_slot_isolation_and_persistent_buf_lifecycle() -> None:
    """Verify Review-3 P2 small/large slot isolation and fail-safe persistent BF16 grad buffer reuse."""
    off = fp8_ag._AsyncBf16GradOffloader(
        pool_size=2,
        queue_maxsize=2,
        pin_memory=False,
        small_grad_max_elems=1024,
    )
    large_a = off.acquire_buffer(4096)
    large_b = off.acquire_buffer(4096)
    assert len(off._free_buffers) == 0
    assert len(off._small_free_buffers) == 2

    # Tiny grad (<= small_grad_max_elems) uses the isolated small pool even while all large slots are busy!
    small_a = off.acquire_buffer(128)
    assert int(small_a.numel()) == 128
    assert len(off._small_free_buffers) == 1
    off.release_buffer(small_a, is_small=True)
    off.release_buffer(large_a, is_small=False)
    off.release_buffer(large_b, is_small=False)
    assert len(off._small_free_buffers) == 2
    assert len(off._free_buffers) == 2

    # Small grad MUST reuse the 128-elem small slot instead of borrowing a 4096-elem large slot.
    small_reused = off.acquire_buffer(64)
    assert small_reused.data_ptr() == small_a.data_ptr()
    off.release_buffer(small_reused, is_small=True)
    off.release_idle_buffers()
    assert all(b is None for b in off._small_free_buffers)
    assert all(b is None for b in off._free_buffers)

    # Persistent CPU BF16 grad buffer reuse, non-aliasing when busy, and full release.
    p = nn.Parameter(torch.zeros((32, 16), dtype=torch.float32))
    b1 = fp8_ag._acquire_persistent_bf16_grad_buf(p, p.shape, None)
    assert b1.dtype is torch.bfloat16 and b1.shape == p.shape
    # While b1 is still in use (in_use=True), a second acquire MUST NOT alias b1!
    b_busy = fp8_ag._acquire_persistent_bf16_grad_buf(p, p.shape, None)
    assert b_busy.data_ptr() != b1.data_ptr()
    # Once released, the next acquire reuses exact b1 storage (0 mmap/munmap churn)!
    assert fp8_ag.mark_persistent_bf16_grad_buf_free(b1) is True
    b2 = fp8_ag._acquire_persistent_bf16_grad_buf(p, p.shape, None)
    assert b2.data_ptr() == b1.data_ptr()
    # Switching an idle slot from BF16 to FP32 cleanly detaches the old buffer and reuses FP32.
    assert fp8_ag.mark_persistent_bf16_grad_buf_free(b2) is True
    f1 = fp8_ag._acquire_persistent_bf16_grad_buf(p, p.shape, None, dtype=torch.float32)
    assert f1.dtype is torch.float32 and f1.shape == p.shape
    assert not hasattr(b2, "_fsdp2_cpu_bf16_grad_slot")
    f_busy = fp8_ag._acquire_persistent_bf16_grad_buf(p, p.shape, None, dtype=torch.float32)
    assert f_busy.dtype is torch.float32 and f_busy.data_ptr() != f1.data_ptr()
    assert fp8_ag.mark_persistent_bf16_grad_buf_free(f1) is True
    f2 = fp8_ag._acquire_persistent_bf16_grad_buf(p, p.shape, None, dtype=torch.float32)
    assert f2.data_ptr() == f1.data_ptr()
    freed = fp8_ag.release_persistent_bf16_grad_buffers()
    assert freed == 32 * 16 * 4
    assert not hasattr(p, "_fsdp2_cpu_bf16_grad_slot")
    empty_fp8_stats = glm5_fp8_cache_stats(nn.Linear(4, 4))
    assert empty_fp8_stats["gpu_l2_slab_bytes"] == 0


@pytest.mark.trainer
@pytest.mark.contract
@pytest.mark.parametrize("hook_before_configure", [False, True])
def test_backward_overlapped_cpu_adamw_fp8_l1_l2_cache_5step_0ulp_and_invalidation_cpu(
    monkeypatch,
    hook_before_configure: bool,
) -> None:
    """5-step CPU end-to-end BF16-D2H -> backward-overlapped AVX-512 AdamW+FP8 -> L1/L2 invalidation."""
    import os
    from types import SimpleNamespace
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as fpg
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

    offload_opt.install_fsdp2_cpu_offload_opt()
    tracker = offload_opt._get_fsdp_forward_tracker()
    tracker.reset()

    cpu_off = _AsyncBf16GradOffloader(pool_size=4, queue_maxsize=3, pin_memory=False, num_threads=2)
    monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H", cpu_off)
    monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H_PID", os.getpid())

    class _FakeStream:
        def wait_event(self, _ev: Any) -> None:
            pass

        def record_event(self) -> Any:
            return None

    class _MockGroup:
        def __init__(self, name: str, params: list[nn.Parameter]) -> None:
            self.name = name
            self.fsdp_params = [
                SimpleNamespace(
                    offload_to_cpu=True,
                    pin_memory=False,
                    sharded_param=p,
                    unsharded_param=p,
                    _restore_spmd_types=lambda *_a, **_kw: None,
                    sharded_size=tuple(p.shape),
                    contiguous_sharded_stride=tuple(p.stride()),
                    _sharding_spec=None,
                    grad_offload_event=None,
                    to_sharded_dtensor=lambda local: local,
                )
                for p in params
            ]
            self.reshard_after_backward = True
            self.modules = [object()]
            self._post_forward_indices = [0]
            self._training_state = TrainingState.IDLE
            self._all_gather_result = None
            self.is_unsharded = True
            self.is_sharded = True
            self.unshard_async_op = False

        def _with_fqn(self, label: str) -> str:
            return f"{label}({self.name})"

        def unshard(self, async_op: bool = False) -> None:
            fpg.FSDPParamGroup.unshard(self, async_op)

        def wait_for_unshard(self) -> None:
            pass

        def _register_post_backward_hook(self, args, kwargs):
            return args, kwargs

        def run_pre_forward(self) -> None:
            self._training_state = TrainingState.IDLE
            fpg.FSDPParamGroup.pre_forward(self, None, (), {})
            self._training_state = TrainingState.IDLE

    gen = torch.Generator().manual_seed(20261207 + int(hook_before_configure))
    w0 = torch.randn((2, 128, 256), generator=gen, dtype=torch.float32) * 0.25
    w1 = torch.randn((2, 128, 256), generator=gen, dtype=torch.float32) * 0.25
    w_direct = torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.25

    def _build_arm():
        p0 = nn.Parameter(w0.clone())
        p1 = nn.Parameter(w1.clone())
        p_dir = nn.Parameter(w_direct.clone())

        h0 = fp8_ag._Glm5Fp8AllGatherHook(
            param_name="l0.experts.gate_up_proj",
            orig_shape=tuple(p0.shape),
            shard_dim=1,
            gpu_fp8_cache=False,
            offload_to_cpu=True,
            device=torch.device("cpu"),
            cpu_fp8_cache=True,
            gpu_l2_cache=True,
        )
        h1 = fp8_ag._Glm5Fp8AllGatherHook(
            param_name="l1.experts.gate_up_proj",
            orig_shape=tuple(p1.shape),
            shard_dim=1,
            gpu_fp8_cache=False,
            offload_to_cpu=True,
            device=torch.device("cpu"),
            cpu_fp8_cache=True,
            gpu_l2_cache=True,
        )
        h_dir = fp8_ag._Glm5Fp8AllGatherHook(
            param_name="l1.direct_gpu_cache",
            orig_shape=tuple(p_dir.shape),
            shard_dim=0,
            gpu_fp8_cache=True,
            offload_to_cpu=True,
            device=torch.device("cpu"),
            cpu_fp8_cache=False,
            gpu_l2_cache=False,
        )
        assert h0.fill_cpu_cache_from_local_cpu(p0.detach(), num_threads=2)
        assert h1.fill_cpu_cache_from_local_cpu(p1.detach(), num_threads=2)
        setattr(p0, "_glm5_fp8_ag_hook", h0)
        setattr(p1, "_glm5_fp8_ag_hook", h1)
        setattr(p_dir, "_glm5_fp8_ag_hook", h_dir)

        mod = nn.Module()
        mod._glm5_fp8_ag_hooks = [h0, h1, h_dir]
        opt = torch.optim.AdamW([p0, p1, p_dir], lr=4e-3, betas=(0.9, 0.95), weight_decay=0.01)

        if hook_before_configure:
            hook_optimizer_fp8_cache_invalidation(opt, mod, bf16_optimizer_states=True)
            offload_opt.configure_cpu_offload_adamw(
                opt, forward_pipelined_step=True, state_dtype=torch.bfloat16
            )
        else:
            offload_opt.configure_cpu_offload_adamw(
                opt, forward_pipelined_step=True, state_dtype=torch.bfloat16
            )
            hook_optimizer_fp8_cache_invalidation(opt, mod, bf16_optimizer_states=True)

        ex = opt._cpu_offload_fwd_pipelined_executor
        ex._num_threads = 2
        g0 = _MockGroup("l0", [p0])
        g1 = _MockGroup("l1", [p1, p_dir])
        return mod, opt, ex, [p0, p1, p_dir], [h0, h1, h_dir], [g0, g1]

    ref_mod, ref_opt, ref_ex, ref_ps, ref_hs, ref_gs = _build_arm()
    bwd_mod, bwd_opt, bwd_ex, bwd_ps, bwd_hs, bwd_gs = _build_arm()

    try:
        init_cpu_ptrs = [
            (h._cpu_cached_qdata_u8.data_ptr(), h._cpu_cached_tile_words.data_ptr())  # type: ignore[union-attr]
            for h in bwd_hs[:2]
        ]

        for step_idx in range(5):
            g0_t = torch.randn(w0.shape, generator=gen, dtype=torch.bfloat16) * (0.2 + 0.03 * step_idx)
            g1_t = torch.randn(w1.shape, generator=gen, dtype=torch.bfloat16) * (0.2 + 0.03 * step_idx)
            gd_t = torch.randn(w_direct.shape, generator=gen, dtype=torch.bfloat16) * (0.2 + 0.03 * step_idx)

            for g in ref_gs:
                g.run_pre_forward()
            for g in bwd_gs:
                g.run_pre_forward()

            # Simulate Forward filling GPU L2 & direct GPU cache before Backward!
            for h in bwd_hs[:2]:
                assert h._cache_valid is True
                h._gpu_l2_valid = True
            bwd_hs[2]._cache_valid = True

            # Reference step (standard forward-pipelined CPU AdamW).
            fp8_ag._post_reduce_bf16_d2h_offload(
                torch.cat([g1_t.reshape(-1), gd_t.reshape(-1)]),
                [g1_t.shape, gd_t.shape],
                ref_gs[1].fsdp_params,
                1,
                _FakeStream(),
                grad_dtype=torch.bfloat16,
                orig_dtype=torch.float32,
            )
            fp8_ag._post_reduce_bf16_d2h_offload(
                g0_t.reshape(-1),
                [g0_t.shape],
                ref_gs[0].fsdp_params,
                1,
                _FakeStream(),
                grad_dtype=torch.bfloat16,
                orig_dtype=torch.float32,
            )
            drain_bf16_grad_d2h()
            ref_opt.step()
            ref_opt.zero_grad(set_to_none=True)
            offload_opt.drain_forward_pipelined_cpu_adamw(ref_opt)

            # Candidate step (backward-overlapped CPU AdamW):
            # Explicitly complete Layer 1 AdamW + CPU L1 writeback BEFORE Layer 0 & opt.step()!
            fills_before = [h.cpu_quant_fills for h in bwd_hs[:2]]
            with offload_opt.backward_overlapped_cpu_adamw_step(bwd_opt):
                fp8_ag._post_reduce_bf16_d2h_offload(
                    torch.cat([g1_t.reshape(-1), gd_t.reshape(-1)]),
                    [g1_t.shape, gd_t.shape],
                    bwd_gs[1].fsdp_params,
                    1,
                    _FakeStream(),
                    grad_dtype=torch.bfloat16,
                    orig_dtype=torch.float32,
                )
                # Force Layer 1 to finish CPU AdamW + commit_cpu_fp8_writeback BEFORE opt.step()!
                drain_bf16_grad_d2h()
                bwd_ex._queue.join()
                assert bwd_hs[1]._cache_valid is True
                assert bwd_hs[1]._cpu_writeback_pending is False
                assert bwd_hs[1].cpu_quant_fills == fills_before[1] + 1

                # Now Layer 0 finishes backward and opt.step() runs while Layer 1 already committed!
                fp8_ag._post_reduce_bf16_d2h_offload(
                    g0_t.reshape(-1),
                    [g0_t.shape],
                    bwd_gs[0].fsdp_params,
                    1,
                    _FakeStream(),
                    grad_dtype=torch.bfloat16,
                    orig_dtype=torch.float32,
                )
                drain_bf16_grad_d2h()
                bwd_opt.step()
                bwd_opt.zero_grad(set_to_none=True)

            offload_opt.drain_forward_pipelined_cpu_adamw(bwd_opt)

            # Critical invariant: CPU L1 stayed valid (NOT clobbered by opt.step()!),
            # GPU L2 was invalidated, and direct GPU cache was invalidated!
            for idx, h in enumerate(bwd_hs[:2]):
                assert h._cache_valid is True, f"step {step_idx} hook {idx} CPU L1 was clobbered!"
                assert h._gpu_l2_valid is False, f"step {step_idx} hook {idx} GPU L2 not invalidated!"
                assert h.cpu_quant_fills == fills_before[idx] + 1
            assert bwd_hs[2]._cache_valid is False, "Direct GPU FP8 cache must be invalidated on opt.step()!"

            # Exact 0-ULP parity on ALL weights, BF16 moments, step counters, and CPU L1 FP8 caches!
            for idx, (rp, bp) in enumerate(zip(ref_ps, bwd_ps)):
                assert diff_bits(bp.detach(), rp.detach()) == 0, f"step {step_idx} param {idx} weight drift"
                assert diff_bits(bwd_opt.state[bp]["exp_avg"], ref_opt.state[rp]["exp_avg"]) == 0
                assert diff_bits(bwd_opt.state[bp]["exp_avg_sq"], ref_opt.state[rp]["exp_avg_sq"]) == 0
                assert float(bwd_opt.state[bp]["step"].item()) == float(step_idx + 1)
            for idx, (rh, bh) in enumerate(zip(ref_hs[:2], bwd_hs[:2])):
                assert torch.equal(bh._cpu_cached_qdata_u8, rh._cpu_cached_qdata_u8)
                assert torch.equal(bh._cpu_cached_tile_words, rh._cpu_cached_tile_words)

        # Pinned CPU L1 buffers were never reallocated across all 5 steps!
        final_cpu_ptrs = [
            (h._cpu_cached_qdata_u8.data_ptr(), h._cpu_cached_tile_words.data_ptr())  # type: ignore[union-attr]
            for h in bwd_hs[:2]
        ]
        assert final_cpu_ptrs == init_cpu_ptrs

        # Subsequent non-fused stock step (no backward overlap, no AVX-512 writeback) MUST still invalidate CPU L1!
        bwd_ex.set_enabled(False)
        bwd_ps[0].grad = torch.ones_like(bwd_ps[0])
        monkeypatch.setattr(offload_opt, "_get_avx512_cpu_offload_lib", lambda: None)
        # Keep only hook invalidation check by invoking a stock step on p0 without fused writeback.
        bwd_hs[0]._cache_valid = True
        bwd_opt.step()
        assert bwd_hs[0]._cache_valid is False
    finally:
        ref_ex.shutdown()
        bwd_ex.shutdown()
        cpu_off.release_idle_buffers()
        fp8_ag.release_persistent_bf16_grad_buffers()
        tracker.reset()


@pytest.mark.trainer
@pytest.mark.contract
def test_bench_veomni_train_standalone_wires_backward_overlapped_cpu_adamw_contract() -> None:
    """Verify bench_veomni_train_standalone.py opts into backward-overlapped CPU AdamW safely."""
    bench_path = Path(__file__).resolve().parents[2] / "tools" / "bench_veomni_train_standalone.py"
    assert bench_path.is_file()
    src = bench_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Must import backward_overlapped_cpu_adamw_step and call it gated on fsdp_cpu_offload & optimizer.
    bwd_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "backward_overlapped_cpu_adamw_step"
    ]
    # 1 in _run_one_step + 2 in --profile-breakdown (rank==0 and non-zero ranks) = 3 call sites.
    assert len(bwd_calls) == 3, f"Expected 3 backward_overlapped_cpu_adamw_step call sites, got {len(bwd_calls)}"
    assert "bwd_overlapped_units=" in src
    assert "bwd_overlapped_params=" in src


# ---------------------------------------------------------------------------
# 2-GPU SM100 Pytest Entry Points
# ---------------------------------------------------------------------------


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("expert_shard_dim,gpu_cache", [(1, True), (0, True), (1, False)])
def test_glm5_fsdp2_fp8_allgather_0ulp_gpu_resident_sm100(
    expert_shard_dim: int, gpu_cache: bool
) -> None:
    require_sm100_multi_gpu(2)
    run_nccl_mp(_worker_gpu_resident_0ulp, 2, expert_shard_dim, gpu_cache, timeout_s=180)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("hook_before_configure", [False, True])
def test_glm5_fsdp2_fp8_allgather_cpu_offload_and_fwd_pipelined_adamw_sm100(
    hook_before_configure: bool,
) -> None:
    require_sm100_multi_gpu(2)
    run_nccl_mp(_worker_cpu_offload_and_bf16_d2h, 2, hook_before_configure, timeout_s=180)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
def test_glm5_fsdp2_comm_overlap_and_bf16_rs_sm100() -> None:
    require_sm100_multi_gpu(2)
    run_nccl_mp(_worker_comm_overlap_and_bf16_rs, 2, timeout_s=180)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
def test_glm5_fsdp2_dtensor_ep_and_cache_budget_sm100() -> None:
    require_sm100_multi_gpu(2)
    run_nccl_mp(_worker_dtensor_ep_and_cache_budget, 2, timeout_s=180)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
def test_glm5_fsdp2_fp8_allgather_speedup_benchmark_sm100() -> None:
    require_sm100_multi_gpu(2)
    run_nccl_mp(_worker_speedup_benchmark, 2, timeout_s=240)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
def test_glm5_fsdp2_coalesced_allgather_count_and_nccl_speedup_sm100() -> None:
    require_sm100_multi_gpu(2)
    run_nccl_mp(_worker_coalesced_allgather_and_nccl_speedup, 2, timeout_s=180)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
@pytest.mark.parametrize("trigger_mode", ["explicit_zero", "auto_budget"])
def test_glm5_fsdp2_fp8_allgather_pinned_cpu_spill_0ulp_sm100(trigger_mode: str) -> None:
    require_sm100_multi_gpu(2)
    run_nccl_mp(_worker_pinned_cpu_fp8_cache_spill, 2, trigger_mode, timeout_s=180)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
def test_glm5_fsdp2_fused_avx512_cpu_adamw_fp8_cache_0ulp_zero_spill_sm100() -> None:
    require_sm100_multi_gpu(2)
    run_nccl_mp(_worker_fused_avx512_cpu_adamw_fp8_cache_zero_spill, 2, timeout_s=180)


@pytest.mark.trainer
@pytest.mark.contract
def test_gpu_l2_slab_free_hbm_aware_sft_full_vs_rl_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _GpuL2Slab keeps full 21.10 GiB (150/150) in SFT and caps safely in tight RL."""
    from invariant_kernel.kernels.common.degradation import reset_degradations

    reset_degradations()
    try:
        _run_gpu_l2_slab_free_hbm_aware_sft_full_vs_rl_capped(monkeypatch)
    finally:
        reset_degradations()


def _run_gpu_l2_slab_free_hbm_aware_sft_full_vs_rl_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    GiB = 1024**3
    fake_dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)

    # Simulate 150 GLM-5.3 routed expert local shards (~144 MiB each -> 21.10 GiB total).
    # Keep tiny virtual tensors for allocation verification by mocking torch.empty for slab sizes.
    alloc_sizes: list[int] = []

    class _FakeSlabTensor:
        def __init__(self, nbytes: int) -> None:
            self.nbytes = nbytes
            self.device = fake_dev

        def __getitem__(self, sl: slice) -> "_FakeSlabTensor":
            return _FakeSlabTensor((sl.stop or 0) - (sl.start or 0))

        def view(self, *args: Any) -> "_FakeSlabTensor":
            return self

    oom_threshold_bytes: list[int] = [100 * GiB]

    def _fake_empty(shape, *, dtype=None, device=None):
        del dtype, device
        nbytes = int(shape[0])
        alloc_sizes.append(nbytes)
        if nbytes > oom_threshold_bytes[0]:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        return _FakeSlabTensor(nbytes)

    monkeypatch.setattr(torch, "empty", _fake_empty)

    def _make_150_param_slab():
        slab = fp8_ag._GpuL2Slab(
            fake_dev,
            max_bytes=fp8_ag._DEFAULT_OFFLOAD_GPU_L2_FP8_CACHE_MAX_BYTES,
            min_free_headroom_bytes=fp8_ag._OFFLOAD_GPU_L2_MIN_HEADROOM_BYTES,
        )
        hooks = []
        # 150 params * (8, 4096, 4608) ~ 151 MB each -> 21.10 GiB total (matches 744B 32-GPU shard!).
        local_shape = (8, 4096, 4608)
        for i in range(150):
            h = fp8_ag._Glm5Fp8AllGatherHook(
                param_name=f"layer{i}.w",
                orig_shape=(256, 4096, 4608),
                shard_dim=0,
                gpu_fp8_cache=False,
                offload_to_cpu=True,
                device=fake_dev,
                cpu_fp8_cache=True,
                gpu_l2_cache=True,
            )
            h._gpu_l2_slab = slab
            slab.register_hook(h, local_shape)
            hooks.append(h)
        return slab, hooks

    # 1. SFT Step-0 Forward (free_hbm = 90 GiB >= 90 GiB floor): 90 - 68 = 22 GiB >= 21.10 GiB -> ALL 150/150!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (90 * GiB, 178 * GiB))
    slab_sft, hooks_sft = _make_150_param_slab()
    assert 20.5 * GiB <= slab_sft._total_bytes <= 22.0 * GiB
    slab_sft.materialize(fake_dev)
    assert slab_sft.is_materialized
    assert slab_sft.active_bytes == slab_sft._total_bytes
    assert sum(1 for h in hooks_sft if h._cached_qdata_u8 is not None) == 150

    # 2. Tight colocated RL (free_hbm = 78 GiB): 78 - 68 = 10 GiB -> caps cleanly to <=10 GiB prefix;
    #    omitted hooks return None from _ensure_gpu_l2_buffers (ZERO fragmented torch.empty fallback!).
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (78 * GiB, 178 * GiB))
    slab_rl, hooks_rl = _make_150_param_slab()
    slab_rl.materialize(fake_dev)
    assert slab_rl.is_materialized
    assert 0 < slab_rl.active_bytes <= 10 * GiB
    active_count = sum(1 for h in hooks_rl if h._cached_qdata_u8 is not None)
    assert 50 <= active_count < 150
    # Omitted hook MUST return None (no individual torch.empty allocation!).
    prev_allocs = len(alloc_sizes)
    omitted = hooks_rl[-1]
    assert omitted._cached_qdata_u8 is None
    assert omitted._ensure_gpu_l2_buffers((8, 4096, 4608), (8, 32, 9), fake_dev) is None
    assert len(alloc_sizes) == prev_allocs

    # 3. Very tight RL (free_hbm = 60 GiB <= 68 GiB headroom): defers slab (0 B GPU L2),
    #    then cleanly re-materializes 150/150 after release_cache(gpu_only=True) when HBM recovers!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (60 * GiB, 178 * GiB))
    slab_tight, hooks_tight = _make_150_param_slab()
    slab_tight.materialize(fake_dev)
    assert not slab_tight.is_materialized
    assert slab_tight.active_bytes == 0
    assert all(h._cached_qdata_u8 is None for h in hooks_tight)

    slab_tight.detach_storage()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (150 * GiB, 178 * GiB))
    slab_tight.materialize(fake_dev)
    assert slab_tight.is_materialized
    assert slab_tight.active_bytes == slab_tight._total_bytes
    assert sum(1 for h in hooks_tight if h._cached_qdata_u8 is not None) == 150

    # 4. OutOfMemoryError on torch.empty halves gracefully instead of crashing!
    oom_threshold_bytes[0] = 6 * GiB
    slab_oom, hooks_oom = _make_150_param_slab()
    slab_oom.materialize(fake_dev)
    assert slab_oom.is_materialized
    assert 0 < slab_oom.active_bytes <= 6 * GiB


@pytest.mark.trainer
@pytest.mark.contract
def test_register_glm5_fp8_all_gather_gpu_l2_cache_false_and_rl_vs_sft_defaults_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify gpu_l2_cache=False keeps CPU L1 active with 0 GPU L2 slab, and RL vs SFT defaults."""
    from types import SimpleNamespace
    from torch.distributed.fsdp import FSDPModule
    from invariant_kernel.integrations.veomni import glm5 as veomni_glm5

    GiB = 1024**3
    fake_dev = torch.device("cuda", 0)

    # Simulate SM100 178 GiB B200 on CPU without requiring CUDA host pinning.
    orig_empty = torch.empty

    def _cpu_safe_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("pin_memory", False):
            kwargs = dict(kwargs)
            kwargs["pin_memory"] = False
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_safe_empty)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d=None: SimpleNamespace(total_memory=178 * GiB),
    )
    monkeypatch.setattr(fp8_ag, "is_sm100", lambda _d=None: True)
    # Trigger the >8 GiB auto-offload L1+L2 path with small CPU shards (~256 KiB total).
    monkeypatch.setattr(fp8_ag, "_DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES", 1024)

    class _FakeMesh:
        def size(self) -> int:
            return 2

    class _FakeFsdpParam:
        def __init__(self, param: nn.Parameter) -> None:
            self.sharded_param = param
            self._sharded_local_tensor = param.data
            self._orig_size = torch.Size((param.shape[0] * 2, param.shape[1], param.shape[2]))
            self.fsdp_placement = SimpleNamespace(dim=0)
            self.shard_mesh_from_root = _FakeMesh()
            self.post_forward_mesh_info = None
            self.mesh_info = object()
            self.mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
            )
            self.offload_to_cpu = True
            self.device = fake_dev
            self.extensions_inited = False

        def reset_sharded_param(self) -> None:
            return None

        def _init_extensions(self) -> None:
            self.extensions_inited = True

    class _FakeExperts(nn.Module, FSDPModule):
        def __new__(cls, *_args: Any, **_kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self) -> None:
            super().__init__()
            self._glm5_fp8_w8a8 = True
            self.gate_up_proj = nn.Parameter(torch.randn((2, 256, 256), dtype=torch.float32))
            self.down_proj = nn.Parameter(torch.randn((2, 128, 256), dtype=torch.float32))
            grp = SimpleNamespace(
                _reset_sharded_params=False,
                fsdp_params=[
                    _FakeFsdpParam(self.gate_up_proj),
                    _FakeFsdpParam(self.down_proj),
                ],
            )
            self._state = SimpleNamespace(_fsdp_param_groups=[grp])

        def _get_fsdp_state(self) -> Any:
            return self._state

    def _build_fake_model() -> nn.Module:
        m = nn.Module()
        m.experts = _FakeExperts()
        return m

    # 1. Default gpu_l2_cache=True (standalone SFT): CPU L1 + GPU L2 enabled with slab attached.
    model_sft = _build_fake_model()
    assert register_glm5_fp8_all_gather(model_sft, gpu_fp8_cache=True) == 2
    st_sft = glm5_fp8_cache_stats(model_sft)
    assert st_sft["cache_enabled_params"] == 0
    assert st_sft["cpu_cache_enabled_params"] == 2
    assert st_sft["gpu_l2_cache_enabled_params"] == 2
    assert st_sft["gpu_l2_slab_bytes"] == 0  # lazy slab not materialized yet
    assert st_sft["gpu_l2_planned_slab_bytes"] > 0  # planned slab reservation exposed before Step 1
    assert (
        fp8_ag.estimate_fp8_gpu_l2_planned_slab_bytes(model_sft)
        == st_sft["gpu_l2_planned_slab_bytes"]
    )
    assert st_sft["cpu_cached_bytes"] > 0
    assert all(h._gpu_l2_slab is not None for h in fp8_ag._iter_model_fp8_hooks(model_sft))

    # 2. Colocated RL gpu_l2_cache=False: CPU L1 active, ZERO GPU L2 cache / slab!
    model_rl = _build_fake_model()
    assert register_glm5_fp8_all_gather(model_rl, gpu_fp8_cache=True, gpu_l2_cache=False) == 2
    st_rl = glm5_fp8_cache_stats(model_rl)
    assert st_rl["cache_enabled_params"] == 0
    assert st_rl["cpu_cache_enabled_params"] == 2
    assert st_rl["gpu_l2_cache_enabled_params"] == 0
    assert st_rl["gpu_l2_slab_bytes"] == 0
    assert st_rl["gpu_l2_planned_slab_bytes"] == 0
    assert fp8_ag.estimate_fp8_gpu_l2_planned_slab_bytes(model_rl) == 0
    assert st_rl["cached_bytes"] == 0
    assert st_rl["cpu_cached_bytes"] > 0
    assert st_rl["valid_cpu_cached_params"] == 2
    assert all(
        h.cpu_fp8_cache and (not h.gpu_l2_cache) and h._gpu_l2_slab is None
        for h in fp8_ag._iter_model_fp8_hooks(model_rl)
    )

    # 2b. Explicit max_gpu_l2_cache_bytes is also suppressed when gpu_l2_cache=False.
    model_rl_explicit = _build_fake_model()
    assert (
        register_glm5_fp8_all_gather(
            model_rl_explicit,
            gpu_fp8_cache=True,
            gpu_l2_cache=False,
            max_gpu_l2_cache_bytes=GiB,
        )
        == 2
    )
    st_rl_exp = glm5_fp8_cache_stats(model_rl_explicit)
    assert st_rl_exp["cpu_cache_enabled_params"] == 2
    assert st_rl_exp["gpu_l2_cache_enabled_params"] == 0
    assert st_rl_exp["gpu_l2_slab_bytes"] == 0
    assert st_rl_exp["cpu_cached_bytes"] > 0

    # 3. Verify _GLM5_FP8_SPEC.post_parallelize_fn passes gpu_l2_cache=False and
    #    keep_dense_unsharded_after_forward=False in colocated RL.
    assert veomni_glm5._GLM5_FP8_SPEC.post_parallelize_fn is veomni_glm5._glm5_fp8_post_parallelize
    recorded_calls: list[dict[str, Any]] = []
    recorded_comm_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(veomni_glm5, "_glm5_post_parallelize", lambda _m, _e: None)
    monkeypatch.setattr(
        fp8_ag,
        "configure_glm5_fsdp2_comm_overlap",
        lambda _m, **kw: recorded_comm_calls.append(dict(kw)) or {"fsdp_modules": 1},
    )
    monkeypatch.setattr(
        fp8_ag,
        "register_glm5_fp8_all_gather",
        lambda _m, **kw: recorded_calls.append(dict(kw)) or 2,
    )
    fake_rl_mod = nn.Module()
    fake_rl_engine = SimpleNamespace(engine_config=SimpleNamespace(enable_fsdp_offload=False))
    veomni_glm5._GLM5_FP8_SPEC.post_parallelize_fn(fake_rl_mod, fake_rl_engine)
    assert recorded_comm_calls == [{"keep_dense_unsharded_after_forward": False}]
    assert recorded_calls == [{"gpu_fp8_cache": True, "gpu_l2_cache": False}]

    # 3b. Verify _INKLING2_FP8_SPEC.post_parallelize_fn passes gpu_l2_cache=False and
    #     keep_dense_unsharded_after_forward=False in colocated RL.
    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        is_inkling2_fp32_param_name,
    )
    from invariant_kernel.integrations.veomni import inkling2 as veomni_inkling2

    assert (
        veomni_inkling2._INKLING2_FP8_SPEC.post_parallelize_fn
        is veomni_inkling2._inkling2_fp8_post_parallelize
    )
    recorded_calls.clear()
    recorded_comm_calls.clear()
    monkeypatch.setattr(veomni_inkling2, "_inkling2_post_parallelize", lambda _m, _e: None)
    veomni_inkling2._INKLING2_FP8_SPEC.post_parallelize_fn(fake_rl_mod, fake_rl_engine)
    assert recorded_comm_calls == [{"keep_dense_unsharded_after_forward": False}]
    assert recorded_calls == [
        {
            "gpu_fp8_cache": True,
            "gpu_l2_cache": False,
            "is_fp32_param_name_fn": is_inkling2_fp32_param_name,
        }
    ]

    # 4. Verify standalone SFT benchmark keeps default gpu_l2_cache=True (never passes gpu_l2_cache=False).
    repo_root = Path(inspect.getsourcefile(fp8_ag) or "").resolve().parents[4]
    bench_path = repo_root / "tools" / "bench_veomni_train_standalone.py"
    bench_tree = ast.parse(bench_path.read_text(encoding="utf-8"))
    bench_reg_calls = [
        node
        for node in ast.walk(bench_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "register_glm5_fp8_all_gather"
    ]
    assert len(bench_reg_calls) == 1
    bench_kw = {kw.arg: kw.value for kw in bench_reg_calls[0].keywords if kw.arg is not None}
    assert "gpu_l2_cache" not in bench_kw or (
        isinstance(bench_kw["gpu_l2_cache"], ast.Constant) and bench_kw["gpu_l2_cache"].value is True
    )


@pytest.mark.trainer
@pytest.mark.contract
def test_direct_gpu_fp8_cache_cross_stream_sync_record_stream_and_release_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify direct gpu_fp8_cache=True records write stream/event and guards cross-stream hits."""
    fake_dev = torch.device("cuda", 0)

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name
            self.waited_events: list[Any] = []

        def wait_event(self, ev: Any) -> None:
            self.waited_events.append(ev)

    class _FakeEvent:
        def __init__(self) -> None:
            self.recorded_streams: list[Any] = []

        def record(self, stream: Any = None) -> None:
            self.recorded_streams.append(stream)

    class _FakeGpuTensor:
        def __init__(
            self,
            shape: tuple[int, ...],
            *,
            elem_size: int,
            device: torch.device = fake_dev,
            ptr: int = 1000,
            version: int = 0,
        ) -> None:
            self.shape = shape
            self._elem_size = elem_size
            self.device = device
            self._ptr = ptr
            self._version = version
            self.recorded_streams: list[Any] = []

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self) -> int:
            return self._elem_size

        def data_ptr(self) -> int:
            return self._ptr

        def record_stream(self, stream: Any) -> None:
            self.recorded_streams.append(stream)

        def to(self, device: torch.device, non_blocking: bool = False) -> "_FakeGpuTensor":
            del non_blocking
            return _FakeGpuTensor(
                self.shape,
                elem_size=self._elem_size,
                device=device,
                ptr=self._ptr + 1,
                version=self._version,
            )

    stream_a = _FakeStream("all_gather_copy_in")
    stream_b = _FakeStream("default_stream")
    active_stream = [stream_a]
    created_events: list[_FakeEvent] = []
    quant_outputs: list[tuple[_FakeGpuTensor, _FakeGpuTensor]] = []

    def _fake_current_stream(_dev: Any = None) -> _FakeStream:
        return active_stream[0]

    def _fake_event_ctor(*_args: Any, **_kwargs: Any) -> _FakeEvent:
        ev = _FakeEvent()
        created_events.append(ev)
        return ev

    def _fake_quant(_dev_local: Any) -> tuple[_FakeGpuTensor, _FakeGpuTensor]:
        idx = len(quant_outputs)
        q_t = _FakeGpuTensor((2, 128, 256), elem_size=1, ptr=2000 + idx * 10)
        tw_t = _FakeGpuTensor((2, 1, 1), elem_size=4, ptr=3000 + idx * 10)
        quant_outputs.append((q_t, tw_t))
        return q_t, tw_t

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "current_stream", _fake_current_stream)
        mp.setattr(torch.cuda, "Event", _fake_event_ctor)
        mp.setattr(fp8_ag, "_quantize_local_shard_to_fp8_and_tile_words", _fake_quant)

        hook = fp8_ag._Glm5Fp8AllGatherHook(
            param_name="layers.0.mlp.experts.gate_up_proj",
            orig_shape=(4, 128, 256),
            shard_dim=0,
            gpu_fp8_cache=True,
            offload_to_cpu=True,
            device=fake_dev,
            cpu_fp8_cache=False,
            gpu_l2_cache=False,
        )
        local_cpu = _FakeGpuTensor(
            (2, 128, 256),
            elem_size=4,
            device=torch.device("cpu"),
            ptr=4096,
            version=1,
        )

        # 1. Populate on stream A: records write stream & event.
        active_stream[0] = stream_a
        q1, tw1 = hook._get_or_quantize_local(local_cpu, target_device=fake_dev)  # type: ignore[arg-type]
        assert hook.cache_misses == 1 and hook.cache_hits == 0
        assert hook._cached_gpu_write_stream is stream_a
        assert len(created_events) == 1
        ev1 = created_events[0]
        assert hook._cached_gpu_write_event is ev1
        assert ev1.recorded_streams == [stream_a]
        assert stream_a.waited_events == []
        assert q1.recorded_streams == [] and tw1.recorded_streams == []

        # 2. Same-stream cache hit on stream A: no redundant wait_event / record_stream.
        q1_same, tw1_same = hook._get_or_quantize_local(local_cpu, target_device=fake_dev)  # type: ignore[arg-type]
        assert q1_same is q1 and tw1_same is tw1
        assert hook.cache_hits == 1
        assert stream_a.waited_events == []
        assert q1.recorded_streams == [] and tw1.recorded_streams == []

        # 3. Cross-stream cache hit on stream B: MUST wait_event(ev1) and record_stream(stream_b) on both tensors!
        active_stream[0] = stream_b
        q1_b, tw1_b = hook._get_or_quantize_local(local_cpu, target_device=fake_dev)  # type: ignore[arg-type]
        assert q1_b is q1 and tw1_b is tw1
        assert hook.cache_hits == 2
        assert hook.h2d_bytes_saved == 2 * (2 * 128 * 256 * 4)
        assert stream_b.waited_events == [ev1]
        assert q1.recorded_streams == [stream_b]
        assert tw1.recorded_streams == [stream_b]

        # 4. Invalidation clears stream/event metadata; next miss on stream B replaces buffers & records stream B.
        hook.invalidate_cache()
        assert hook._cache_valid is False
        assert hook._cached_gpu_write_stream is None
        assert hook._cached_gpu_write_event is None

        local_cpu._version = 2
        q2, tw2 = hook._get_or_quantize_local(local_cpu, target_device=fake_dev)  # type: ignore[arg-type]
        assert q2 is not q1 and tw2 is not tw1
        assert hook.cache_misses == 2
        assert len(created_events) == 2
        ev2 = created_events[1]
        assert hook._cached_gpu_write_stream is stream_b
        assert hook._cached_gpu_write_event is ev2
        assert ev2.recorded_streams == [stream_b]

        # Cross-stream hit back on stream A waits on ev2 and calls record_stream(stream_a) on new buffers.
        active_stream[0] = stream_a
        q2_a, tw2_a = hook._get_or_quantize_local(local_cpu, target_device=fake_dev)  # type: ignore[arg-type]
        assert q2_a is q2 and tw2_a is tw2
        assert stream_a.waited_events == [ev2]
        assert q2.recorded_streams == [stream_a]
        assert tw2.recorded_streams == [stream_a]

        # 5. release_cache(gpu_only=True) frees GPU buffers and resets all stream/event/cache metadata cleanly.
        expected_bytes = (2 * 128 * 256 * 1) + (2 * 1 * 1 * 4)
        freed = hook.release_cache(gpu_only=True)
        assert freed == expected_bytes
        assert hook.cached_bytes == 0
        assert hook._cached_qdata_u8 is None
        assert hook._cached_tile_words is None
        assert hook._cached_gpu_write_stream is None
        assert hook._cached_gpu_write_event is None
        assert hook._cache_valid is False
        assert hook._cached_local_version == -1
        assert hook._cached_local_ptr == -1

    # GPU-optional real-stream smoke when executed on an SM100 CUDA host (zero skip on CPU).
    if torch.cuda.is_available() and fp8_ag.is_sm100():
        dev = torch.device("cuda", 0)
        s_a = torch.cuda.Stream(device=dev)
        s_b = torch.cuda.Stream(device=dev)
        real_hook = fp8_ag._Glm5Fp8AllGatherHook(
            param_name="layers.0.mlp.experts.gate_up_proj",
            orig_shape=(2, 128, 256),
            shard_dim=0,
            gpu_fp8_cache=True,
            offload_to_cpu=False,
            device=dev,
        )
        w_gpu = torch.randn((2, 128, 256), device=dev, dtype=torch.bfloat16)
        with torch.cuda.stream(s_a):
            q_a, tw_a = real_hook._get_or_quantize_local(w_gpu, target_device=dev)
        assert real_hook._cached_gpu_write_stream == s_a
        assert real_hook._cached_gpu_write_event is not None
        with torch.cuda.stream(s_b):
            q_b, tw_b = real_hook._get_or_quantize_local(w_gpu, target_device=dev)
            _ = q_b.sum() + tw_b.sum()
        assert q_b.data_ptr() == q_a.data_ptr() and tw_b.data_ptr() == tw_a.data_ptr()
        assert real_hook.release_cache(gpu_only=True) > 0
        assert real_hook._cached_gpu_write_stream is None
        assert real_hook._cached_gpu_write_event is None
        torch.cuda.synchronize(dev)


@pytest.mark.trainer
@pytest.mark.contract
def test_cpu_ext_cache_dir_xdg_precedence_and_tls_alloc_fallback_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify explicit XDG_CACHE_HOME overrides default NVMe cpu_ext path and C alloc failure fails safely."""
    custom_xdg = tmp_path / "custom_xdg"
    monkeypatch.setenv("XDG_CACHE_HOME", str(custom_xdg))
    assert offload_opt._resolve_cpu_ext_cache_dir() == custom_xdg / "invariant_kernel" / "cpu_ext"

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    resolved_default = offload_opt._resolve_cpu_ext_cache_dir()
    assert resolved_default.name in ("cpu_ext", "invariant_kernel_cpu_ext")

    # Simulate _mm_malloc NULL (-1 return code) in quantize_fp8_weight_128x128_cpu and fused AdamW+FP8.
    class _FailingTlsLib:
        def __init__(self) -> None:
            self.quant_calls = 0
            self.fused_calls = 0
            self.unfused_calls = 0

        def fp8_quant_weight_128x128_cpu(self, *_args: Any) -> int:
            self.quant_calls += 1
            return -1

        def adamw_f32p_bf16mv_sr_fp8_quant(self, *_args: Any) -> int:
            self.fused_calls += 1
            return -1

        def adamw_f32p_bf16mv_sr(self, *_args: Any) -> None:
            self.unfused_calls += 1

    fake_lib = _FailingTlsLib()
    monkeypatch.setattr(offload_opt, "_get_avx512_cpu_offload_lib", lambda: fake_lib)

    w = torch.randn((128, 256), dtype=torch.float32)
    assert offload_opt.quantize_fp8_weight_128x128_cpu(w) is None
    assert fake_lib.quant_calls == 1

    hook = fp8_ag._Glm5Fp8AllGatherHook(
        param_name="layers.0.experts.gate_up_proj",
        orig_shape=(128, 256),
        shard_dim=0,
        gpu_fp8_cache=False,
        offload_to_cpu=True,
        device=torch.device("cpu"),
        cpu_fp8_cache=True,
        gpu_l2_cache=False,
    )
    hook._cache_valid = True
    p = torch.randn((128, 256), dtype=torch.float32)
    g = torch.randn((128, 256), dtype=torch.bfloat16)
    m = torch.zeros((128, 256), dtype=torch.bfloat16)
    v = torch.zeros((128, 256), dtype=torch.bfloat16)
    step_t = torch.zeros((), dtype=torch.float32)
    scratch: list[torch.Tensor | None] = [None]

    offload_opt._run_mixed_dtype_cpu_adamw_spec(
        p,
        g,
        m,
        v,
        None,
        step_t,
        lr_val=1e-3,
        beta1=0.9,
        beta2=0.95,
        weight_decay=0.01,
        eps=1e-8,
        amsgrad=False,
        maximize=False,
        clip_coef_cpu=None,
        scratch_holder=scratch,
        avx512_threads=1,
        fp8_hook=hook,
    )
    assert fake_lib.fused_calls == 1
    assert fake_lib.unfused_calls == 1
    assert hook._cache_valid is False
    assert hook._cpu_writeback_pending is False


@pytest.mark.trainer
@pytest.mark.contract
def test_fp8_shard_layout_estimator_and_validator_agree_on_2d_and_3d_eligibility_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anti-regression (P1-23): pre-FSDP2 estimator and registration share exact 2D Shard(0) / 3D Shard(0|1) rules."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fp8_ag, "is_sm100", lambda _d=None: True)
    fake_cuda = torch.device("cuda:0")

    # 1. Exact Codex P1-23 2D repro: [384, 640] with fsdp_size=5 cannot Shard(0) evenly
    #    and MUST NOT silently fall back to column/K-dim sharding [384, 128].
    resolved_2d_bad = fp8_ag._resolve_fp8_shard_layout_and_bytes(
        name="dense.weight",
        orig_shape=(384, 640),
        world_size=5,
        is_expert=False,
    )
    assert resolved_2d_bad is None
    ok_2d_k, _ = fp8_ag._validate_fp8_shard_geometry(
        name="dense.weight",
        local=torch.empty((384, 128), dtype=torch.float32, device="meta"),
        orig_shape=(384, 640),
        shard_dim=1,
        world_size=5,
        target_device=fake_cuda,
        is_expert=False,
    )
    assert not ok_2d_k

    # 2. 3D expert [3, 384, 640] with fsdp_size=5 cannot Shard(0) or Shard(1) evenly
    #    and MUST NOT silently fall back to K-dim sharding [3, 384, 128].
    resolved_3d_bad = fp8_ag._resolve_fp8_shard_layout_and_bytes(
        name="experts.gate_up_proj",
        orig_shape=(3, 384, 640),
        world_size=5,
        is_expert=True,
    )
    assert resolved_3d_bad is None
    ok_3d_k, _ = fp8_ag._validate_fp8_shard_geometry(
        name="experts.gate_up_proj",
        local=torch.empty((3, 384, 128), dtype=torch.float32, device="meta"),
        orig_shape=(3, 384, 640),
        shard_dim=2,
        world_size=5,
        target_device=fake_cuda,
        is_expert=True,
    )
    assert not ok_3d_k

    # 3. 3D expert where dim 0 is not divisible by fsdp_size=4 but dim 1 IS (Shard(1)):
    #    [3, 512, 512] -> local [3, 128, 512], valid in both estimator and registration.
    resolved_3d_s1 = fp8_ag._resolve_fp8_shard_layout_and_bytes(
        name="experts.gate_up_proj",
        orig_shape=(3, 512, 512),
        world_size=4,
        is_expert=True,
    )
    assert resolved_3d_s1 is not None
    shard_dim, local_shape, q_bytes, tw_bytes, total_bytes = resolved_3d_s1
    assert shard_dim == 1
    assert local_shape == (3, 128, 512)
    assert q_bytes == 3 * 128 * 512 and total_bytes == q_bytes + tw_bytes
    ok_3d_s1, reason_3d_s1 = fp8_ag._validate_fp8_shard_geometry(
        name="experts.gate_up_proj",
        local=torch.empty(local_shape, dtype=torch.float32, device="meta"),
        orig_shape=(3, 512, 512),
        shard_dim=shard_dim,
        world_size=4,
        target_device=fake_cuda,
        is_expert=True,
    )
    assert ok_3d_s1, reason_3d_s1

    # 4. End-to-end estimate_fp8_gpu_l2_planned_slab_bytes rejects the [384, 640] fsdp_size=5
    #    dense linear and [3, 384, 640] fsdp_size=5 expert (returns 0), while accepting valid
    #    2D Shard(0) [512, 640] fsdp_size=2 and 3D Shard(1) [3, 512, 512] fsdp_size=4.
    class _BadMetaModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = nn.Linear(640, 384, bias=False, device="meta")
            self.dense._glm5_fp8_w8a8 = True
            self.experts = nn.Module()
            self.experts._glm5_fp8_w8a8 = True
            self.experts.gate_up_proj = nn.Parameter(
                torch.empty((3, 384, 640), dtype=torch.float32, device="meta")
            )
            self.experts.down_proj = nn.Parameter(
                torch.empty((3, 384, 640), dtype=torch.float32, device="meta")
            )

    bad_est = fp8_ag.estimate_fp8_gpu_l2_planned_slab_bytes(
        _BadMetaModel(),
        fsdp_size=5,
        fsdp_cpu_offload=True,
        gpu_fp8_cache=True,
        gpu_l2_cache=True,
        include_dense_linears=True,
        max_gpu_l2_cache_bytes=1024**3,
    )
    assert bad_est == 0

    class _GoodMetaModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = nn.Linear(640, 512, bias=False, device="meta")
            self.dense._glm5_fp8_w8a8 = True

    good_est = fp8_ag.estimate_fp8_gpu_l2_planned_slab_bytes(
        _GoodMetaModel(),
        fsdp_size=2,
        fsdp_cpu_offload=True,
        gpu_fp8_cache=True,
        gpu_l2_cache=True,
        include_dense_linears=True,
        max_gpu_l2_cache_bytes=1024**3,
    )
    q_exp, tw_exp, _ = fp8_ag._fp8_local_shard_cache_bytes((256, 640))
    expected_aligned = fp8_ag._align_up_bytes(fp8_ag._align_up_bytes(q_exp) + tw_exp)
    assert good_est == expected_aligned

    # 5. R2-P1-16: Combined EP + expert-local FSDP shards expert tensors by (ep_size, expert_fsdp_size)
    #    while keeping dense linears on global fsdp_size.
    class _EpExpertAndDenseMetaModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = nn.Linear(128, 2048, bias=False, device="meta")
            self.dense._glm5_fp8_w8a8 = True
            self.experts = nn.Module()
            self.experts._glm5_fp8_w8a8 = True
            # Global [8, 256, 128]: rejected under global fsdp=16 without EP,
            # valid under EP=8 -> [1, 256, 128] then expert_fsdp=2 Shard(1) -> [1, 128, 128]!
            self.experts.gate_up_proj = nn.Parameter(
                torch.empty((8, 256, 128), dtype=torch.float32, device="meta")
            )
            self.experts.down_proj = nn.Parameter(
                torch.empty((8, 256, 128), dtype=torch.float32, device="meta")
            )

    ep_model = _EpExpertAndDenseMetaModel()
    est_no_ep = fp8_ag.estimate_fp8_gpu_l2_planned_slab_bytes(
        ep_model,
        fsdp_size=16,
        ep_size=1,
        fsdp_cpu_offload=True,
        gpu_fp8_cache=True,
        gpu_l2_cache=True,
        include_dense_linears=False,
        max_gpu_l2_cache_bytes=1024**3,
    )
    assert est_no_ep == 0

    est_ep8 = fp8_ag.estimate_fp8_gpu_l2_planned_slab_bytes(
        ep_model,
        fsdp_size=16,
        ep_size=8,
        fsdp_cpu_offload=True,
        gpu_fp8_cache=True,
        gpu_l2_cache=True,
        include_dense_linears=False,
        max_gpu_l2_cache_bytes=1024**3,
    )
    q_ep, tw_ep, _ = fp8_ag._fp8_local_shard_cache_bytes((1, 128, 128))
    one_ep_aligned = fp8_ag._align_up_bytes(fp8_ag._align_up_bytes(q_ep) + tw_ep)
    expected_ep_aligned = 2 * one_ep_aligned
    assert est_ep8 == expected_ep_aligned

    # With include_dense_linears=True, dense [2048, 128] still shards by global fsdp_size=16 -> [128, 128].
    est_ep8_both = fp8_ag.estimate_fp8_gpu_l2_planned_slab_bytes(
        ep_model,
        fsdp_size=16,
        ep_size=8,
        fsdp_cpu_offload=True,
        gpu_fp8_cache=True,
        gpu_l2_cache=True,
        include_dense_linears=True,
        max_gpu_l2_cache_bytes=1024**3,
    )
    q_d, tw_d, _ = fp8_ag._fp8_local_shard_cache_bytes((128, 128))
    expected_both = fp8_ag._align_up_bytes(
        expected_ep_aligned + fp8_ag._align_up_bytes(q_d) + tw_d
    )
    assert est_ep8_both == expected_both


@pytest.mark.trainer
@pytest.mark.contract
def test_post_reduce_bf16_d2h_offload_ga2_multistep_0ulp_reuse_and_no_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end ga=2 _post_reduce_bf16_d2h_offload across Step 1..3 (step + abort) with 0-ULP parity."""
    import os
    from types import SimpleNamespace

    class _FakeDTensor(torch.Tensor):
        _local_tensor: torch.Tensor

        @staticmethod
        def __new__(cls, local: torch.Tensor) -> _FakeDTensor:
            obj = torch.Tensor._make_subclass(cls, local, require_grad=False)
            obj._local_tensor = local
            return obj

    class _FakeEvent:
        def synchronize(self) -> None:
            return None

    class _FakeStream:
        def record_event(self) -> _FakeEvent:
            return _FakeEvent()

    offload_opt.install_fsdp2_cpu_offload_opt()
    cpu_off = fp8_ag._AsyncBf16GradOffloader(
        pool_size=2, queue_maxsize=2, pin_memory=False, num_threads=2
    )
    monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H", cpu_off)
    monkeypatch.setattr(fp8_ag, "_GLOBAL_BF16_D2H_PID", os.getpid())
    monkeypatch.setattr(fp8_ag, "DTensor", _FakeDTensor)
    monkeypatch.setattr(offload_opt, "DTensor", _FakeDTensor)

    torch.manual_seed(1234)
    p = torch.nn.Parameter(torch.randn((64, 128), dtype=torch.float32))
    fp = SimpleNamespace(
        offload_to_cpu=True,
        pin_memory=False,
        sharded_param=p,
        sharded_size=p.shape,
        contiguous_sharded_stride=p.stride(),
        grad_offload_event=None,
        to_sharded_dtensor=lambda local: _FakeDTensor(local),
    )
    opt = torch.optim.AdamW([p], lr=1e-3, foreach=True)
    offload_opt.configure_cpu_offload_adamw(
        opt, forward_pipelined_step=True, state_dtype=torch.bfloat16
    )
    # ga > 1 setup (after configure_cpu_offload_adamw): disable direct BF16 grad
    # so MB1 acquires a persistent FP32 slot for in-place MB2+ accumulation.
    p._fsdp2_cpu_offload_bf16_grad_ok = False  # type: ignore[attr-defined]
    ex = getattr(opt, "_cpu_offload_fwd_pipelined_executor", None)
    if ex is not None:
        ex._num_threads = 2

    def _run_mb(g_bf16: torch.Tensor) -> None:
        fp8_ag._post_reduce_bf16_d2h_offload(
            g_bf16.reshape(-1),
            [p.shape],
            [fp],
            1,
            _FakeStream(),
            grad_dtype=torch.bfloat16,
            orig_dtype=torch.float32,
        )
        fp8_ag.drain_bf16_grad_d2h()

    try:
        # Step 1: MB1 acquires persistent FP32 slot; MB2 accumulates 0-ULP in-place.
        g1_a = torch.randn(p.shape, dtype=torch.bfloat16)
        g1_b = torch.randn(p.shape, dtype=torch.bfloat16)
        _run_mb(g1_a)
        assert isinstance(p.grad, _FakeDTensor)
        assert p.grad._local_tensor.dtype is torch.float32
        slot_ptr = p.grad._local_tensor.data_ptr()
        assert torch.equal(p.grad._local_tensor, g1_a.to(torch.float32))
        assert offload_opt.lookup_cpu_grad_l2_sum_sq(p.grad._local_tensor) is None

        _run_mb(g1_b)
        assert p.grad._local_tensor.data_ptr() == slot_ptr
        expected_s1 = g1_a.to(torch.float32) + g1_b.to(torch.float32)
        assert torch.equal(p.grad._local_tensor, expected_s1)
        cached_sq_s1 = offload_opt.lookup_cpu_grad_l2_sum_sq(p.grad._local_tensor)
        if offload_opt._get_avx512_cpu_offload_lib() is not None:
            assert cached_sq_s1 is not None
            assert cached_sq_s1[0] == pytest.approx(
                float(expected_s1.to(torch.float64).pow(2).sum().item()), rel=1e-5
            )

        # Optimizer step + zero_grad releases slot & invalidates L2 sum_sq cache.
        opt.step()
        opt.zero_grad(set_to_none=True)
        offload_opt.drain_forward_pipelined_cpu_adamw(opt)
        assert p.grad is None
        slot = getattr(p, "_fsdp2_cpu_bf16_grad_slot")
        assert slot[1] is False
        assert offload_opt.lookup_cpu_grad_l2_sum_sq(slot[0]) is None

        # Step 2: MB1 reuses exact FP32 slot (zero stale Step-1 grad leak); MB2 accumulates 0-ULP.
        g2_a = torch.randn(p.shape, dtype=torch.bfloat16) * 2.5
        g2_b = torch.randn(p.shape, dtype=torch.bfloat16) * -1.75
        _run_mb(g2_a)
        assert p.grad._local_tensor.data_ptr() == slot_ptr
        assert torch.equal(p.grad._local_tensor, g2_a.to(torch.float32))
        assert offload_opt.lookup_cpu_grad_l2_sum_sq(p.grad._local_tensor) is None
        _run_mb(g2_b)
        assert p.grad._local_tensor.data_ptr() == slot_ptr
        assert torch.equal(p.grad._local_tensor, g2_a.to(torch.float32) + g2_b.to(torch.float32))

        # Simulate non-finite abort + zero_grad (no optimizer.step): slot must release cleanly!
        offload_opt.abort_speculative_backward_cpu_adamw(opt, invalidate_fp8=True)
        opt.zero_grad(set_to_none=True)
        assert p.grad is None
        assert slot[1] is False
        assert offload_opt.lookup_cpu_grad_l2_sum_sq(slot[0]) is None

        # Step 3: Post-abort recovery reuses exact FP32 slot with zero stale Step-2 leak!
        g3_a = torch.randn(p.shape, dtype=torch.bfloat16) * 0.5
        g3_b = torch.randn(p.shape, dtype=torch.bfloat16) * 0.25
        _run_mb(g3_a)
        assert p.grad._local_tensor.data_ptr() == slot_ptr
        assert torch.equal(p.grad._local_tensor, g3_a.to(torch.float32))
        _run_mb(g3_b)
        assert p.grad._local_tensor.data_ptr() == slot_ptr
        assert torch.equal(p.grad._local_tensor, g3_a.to(torch.float32) + g3_b.to(torch.float32))
    finally:
        if ex is not None:
            ex.shutdown()
        cpu_off.release_idle_buffers()
        fp8_ag.release_persistent_bf16_grad_buffers()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.trainer
def test_glm5_fsdp2_two_level_cpu_l1_gpu_l2_fp8_cache_0ulp_sm100() -> None:
    require_sm100_multi_gpu(2)
    run_nccl_mp(_worker_two_level_cpu_l1_gpu_l2_fp8_cache, 2, timeout_s=180)
