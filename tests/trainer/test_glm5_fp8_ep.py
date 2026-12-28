# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract & SM100 EP=2 0-ULP/backward tests for GLM-5.3 FP8 EP All-to-All."""

from __future__ import annotations

import functools
import inspect
import pytest
import torch
import torch.distributed as dist
from torch.utils._python_dispatch import return_and_correct_aliasing
from torch.utils.checkpoint import checkpoint

from _shared.dist import has_sm100_multi_gpu, run_nccl_mp
from _shared.numerics import diff_bits
from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.integrations.transformers.glm5.modeling import (
    _Glm5SwiGLUMlpFn,
    glm5_fp8_ep_all2all_moe,
)
from invariant_kernel.kernels.common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_autograd,
    sm100_fp8_swiglu_moe_forward_routed,
)
from invariant_kernel.kernels.common.moe import ep_all2all as _ep_all2all
from invariant_kernel.kernels.common.moe import sm100_swiglu as _sm100_moe
from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import sm100_swiglu_moe_backward
from invariant_kernel.kernels.glm5.ep_tree import glm5_combine_k8_ep_tree


# ---------------------------------------------------------------------------
# CPU Contract Tests (zero skips under `pytest --contract`)
# ---------------------------------------------------------------------------


def test_glm5_fp8_ep_uses_symm_p2p_with_nccl_fallback_contract() -> None:
    """Verify ``glm5_fp8_ep_all2all_moe`` delegates to ``ep_all2all.py`` with SymmP2P & NCCL fallback."""
    sig = inspect.signature(glm5_fp8_ep_all2all_moe)
    assert "use_symm_p2p" in sig.parameters
    assert sig.parameters["use_symm_p2p"].default is True
    assert "ep_tree_leaves" in sig.parameters

    wrapper_src = inspect.getsource(glm5_fp8_ep_all2all_moe)
    assert "ep_all2all_moe" in wrapper_src
    assert "ep_all2all_moe_forward" in wrapper_src
    assert "glm5_combine_k8_ep_tree" in wrapper_src
    # Zero private ep_all2all imports or direct Triton launches in transformers/glm5/modeling.py!
    for forbidden_priv in (
        "_get_or_init_symm_workspace",
        "_stream_dedup_dispatch_wave",
        "_launch_p2p_stream_transfer",
        "_p2p_stream_backward_waves",
        "_dispatch_slots",
    ):
        assert forbidden_priv not in wrapper_src

    ep_sig = inspect.signature(_ep_all2all.ep_all2all_moe)
    assert "combine_fn" in ep_sig.parameters
    assert "shared_mlp_fn" in ep_sig.parameters
    ep_src = inspect.getsource(_ep_all2all)
    for required in (
        "_get_or_init_symm_workspace",
        "_stream_dedup_dispatch_wave",
        "_launch_p2p_stream_transfer",
        "_p2p_stream_backward_waves",
        "_dispatch_slots",
        "# p2p-exempt:",
        "ensure_zero_padding",
    ):
        assert required in ep_src, f"Missing expected SymmP2P/fallback primitive {required!r}"


def test_fp8_ep_fc1_reuse_cap_and_admitted_sms_cpu_contracts() -> None:
    """Verify bounded fc1 save cap (prevents multi-wave OOM) and admitted overlap SM helper."""
    # Over-provisioned 8G Tier-B wave (4 waves, EP=8, n_recv_slot_buf=1048576): capped well below 8.5 GiB!
    cap_tierb = _ep_all2all._compute_fc1_save_cap(
        n_recv_slot_buf=1048576,
        local_experts=32,
        ep_size=8,
        inter=2048,
        num_waves=4,
    )
    m_padded_tierb = _ep_all2all._fp8_padded_rows_bound(1048576, 32, 128)
    assert 131072 <= cap_tierb < m_padded_tierb
    assert cap_tierb % 128 == 0
    assert cap_tierb * 2 * 2048 * 2 * 4 <= int(8.5 * (1024 ** 3))

    # Small single-wave fits full m_padded directly (zero copy!).
    cap_small = _ep_all2all._compute_fc1_save_cap(
        n_recv_slot_buf=512,
        local_experts=8,
        ep_size=2,
        inter=512,
        num_waves=1,
    )
    assert cap_small == _ep_all2all._fp8_padded_rows_bound(512, 8, 128)

    # High wave count (320K-like 20 waves) must never breach 8.5 GiB (either capped or disabled cleanly).
    cap_320k = _ep_all2all._compute_fc1_save_cap(
        n_recv_slot_buf=1048576,
        local_experts=32,
        ep_size=8,
        inter=2048,
        num_waves=20,
    )
    assert cap_320k == 0 or (cap_320k * 2 * 2048 * 2 * 20 <= int(8.5 * (1024 ** 3)))

    # CPU fail-closed / zero for EP=1; strict complementary SM budgets (no oversubscription).
    assert not hasattr(_ep_all2all, "_compute_admitted_overlap_dg_sms")
    assert _ep_all2all._compute_overlap_dg_sms(1, torch.device("cpu"), 12288) == 0
    assert _ep_all2all._compute_overlap_dg_sms(8, torch.device("cpu"), 12288) == 0


@pytest.mark.trainer
@pytest.mark.contract
def test_bwd_meta_host_ring_wraparound_generation_guard_cpu() -> None:
    """Verify bwd_meta_host_ring rejects overwritten slots via generation tag and round-trips schema."""

    class _DummyEvent:
        def __init__(self) -> None:
            self.synced = 0

        def synchronize(self) -> None:
            self.synced += 1

    ring_size = 1024
    ws = object.__new__(_ep_all2all._SymmEPWorkspace)
    ws.bwd_meta_host_ring = torch.full((ring_size,), -1, dtype=torch.int32)
    ws.bwd_meta_events = [_DummyEvent() for _ in range(ring_size)]  # type: ignore[misc]
    ws.bwd_meta_gens = [0] * ring_size
    ws.bwd_meta_ring_cursor = 0
    ws.bwd_meta_gen_counter = 0

    view0, ev0, tok0 = ws.alloc_bwd_meta_slot()
    assert tok0.shape == _ep_all2all._CPU_NEG1_META_I64.shape
    assert tok0.dtype == _ep_all2all._CPU_NEG1_META_I64.dtype
    assert int(tok0[0].item()) == 0 and int(tok0[1].item()) == 1
    view0[0] = 4096
    assert ws.resolve_bwd_meta_end(tok0) == 4096
    assert ev0.synced == 1
    assert ws.resolve_bwd_meta_end(torch.tensor([0, 0], dtype=torch.int64)) is None
    assert ws.resolve_bwd_meta_end(torch.tensor([0, 99], dtype=torch.int64)) is None

    # Wrap all 1024 slots so slot 0 is reused with a newer generation.
    last_view, last_tok = view0, tok0
    for _ in range(ring_size):
        last_view, _ev, last_tok = ws.alloc_bwd_meta_slot()
    assert last_view.data_ptr() == view0.data_ptr()
    assert int(last_tok[0].item()) == 0 and int(last_tok[1].item()) == ring_size + 1
    last_view[0] = 256

    # Stale consumer holding tok0 MUST fail closed (None), never reading overwritten 256!
    assert ws.resolve_bwd_meta_end(tok0) is None
    assert ws.resolve_bwd_meta_end(last_tok) == 256

    # Non-ring sentinel tensors continue resolving cleanly (Pass-1 placeholder & empty recv).
    assert ws.resolve_bwd_meta_end(_ep_all2all._CPU_NEG1_META_I64) is None
    assert ws.resolve_bwd_meta_end(_ep_all2all._CPU_ZERO_META_I64) == 0

    # Wave pack/unpack preserves the immutable [slot, gen] token cleanly.
    dummy_t = torch.zeros((2,), dtype=torch.int32)
    wave_in = (
        0, 4, 4, True, 8, 8, 8,
        dummy_t, dummy_t, (dummy_t, dummy_t, dummy_t, dummy_t),
        dummy_t, dummy_t, dummy_t, dummy_t,
        dummy_t, last_tok,
    )
    schemas, flat = _ep_all2all._pack_saved_waves([wave_in])
    unpacked = _ep_all2all._unpack_saved_waves(schemas, tuple(flat))
    assert len(unpacked) == 1 and len(unpacked[0]) == 16
    assert torch.equal(unpacked[0][15], last_tok)


class _MockFp8ExpertWeight(torch.Tensor):
    """Minimal BF16-facing ``FP8ExpertWeight`` / ``Glm5Fp8Weight`` test container (forbids ``zeros_like``)."""

    @staticmethod
    def __new__(
        cls,
        qdata: torch.Tensor,
        scale_packed: torch.Tensor,
        *,
        bf16_ref: torch.Tensor | None = None,
    ) -> "_MockFp8ExpertWeight":
        result = torch.Tensor._make_wrapper_subclass(
            cls,
            qdata.shape,
            strides=qdata.stride(),
            device=qdata.device,
            dtype=torch.bfloat16,
        )
        result.qdata = qdata
        result.scale = scale_packed
        result.scale_packed = scale_packed
        result.bf16_ref = bf16_ref
        return result

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        del types
        kwargs = kwargs or {}
        weight = args[0]
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            result = _MockFp8ExpertWeight(
                weight.qdata, weight.scale_packed, bf16_ref=weight.bf16_ref
            )
            return return_and_correct_aliasing(func, args, kwargs, result)
        if func == torch.ops.aten.as_strided.default:
            size, stride = args[1:3]
            offset = args[3] if len(args) > 3 else kwargs.get("storage_offset", 0)
            if tuple(size) == tuple(weight.shape) and tuple(stride) == weight.stride() and offset == 0:
                result = _MockFp8ExpertWeight(
                    weight.qdata, weight.scale_packed, bf16_ref=weight.bf16_ref
                )
                return return_and_correct_aliasing(func, args, kwargs, result)
        raise NotImplementedError(f"_MockFp8ExpertWeight forbids {func}")

    __torch_function__ = torch._C._disabled_torch_function_impl


def test_ep_all2all_fp8_prequant_and_backward_hook_contracts_cpu() -> None:
    """Verify FP8 pre-dispatch for training, K=8 leaf combine detection, and ``fp8_backward`` hooks."""
    ep_sig = inspect.signature(_ep_all2all.ep_all2all_moe)
    assert "fp8_backward" in ep_sig.parameters
    assert ep_sig.parameters["fp8_backward"].default is False

    bwd_sig = inspect.signature(_ep_all2all._p2p_stream_backward_waves)
    assert "fp8_backward" in bwd_sig.parameters
    assert bwd_sig.parameters["fp8_backward"].default is False
    assert "fp8_use_ue8m0" in bwd_sig.parameters
    assert bwd_sig.parameters["fp8_use_ue8m0"].default is True

    # Forward pre-quantization MUST remain enabled when save_state_for_bwd=True.
    fwd_src = inspect.getsource(_ep_all2all._p2p_stream_forward_waves)
    assert "use_prequant_dispatch = bool(fp8_w8a8 and use_quack_fwd)" in fwd_src
    assert "not save_state_for_bwd" not in fwd_src

    # Backward must dispatch to sm100_fp8_moe_backward_dedup when fp8_backward=True.
    bwd_src = inspect.getsource(_ep_all2all._p2p_stream_backward_waves)
    assert "_get_fp8_moe_backward_dedup" in bwd_src
    assert "dy_uniq_prequant_packed=use_fp8_dy_prequant" in bwd_src
    assert "x_uniq_prequant_packed=x_is_packed" in bwd_src
    assert "_dequant_packed_fp8_to_bf16" in bwd_src

    # Canonical K=8 EP-tree combine_fn partial detection (without importing model modules).
    for leaves in (2, 4, 8):
        p = functools.partial(glm5_combine_k8_ep_tree, ep_tree_leaves=leaves)
        assert _ep_all2all._extract_k8_ep_tree_leaves_from_combine_fn(p) == leaves
    assert _ep_all2all._extract_k8_ep_tree_leaves_from_combine_fn(None) == 0
    assert _ep_all2all._extract_k8_ep_tree_leaves_from_combine_fn(lambda *a, **kw: a[0]) == 0
    assert (
        _ep_all2all._extract_k8_ep_tree_leaves_from_combine_fn(
            functools.partial(glm5_combine_k8_ep_tree, ep_tree_leaves=16)
        )
        == 0
    )

    # FP8 weight wrapper helpers must never invoke unsupported torch.zeros_like on wrappers.
    q = torch.zeros((4, 256, 128), dtype=torch.float8_e4m3fn)
    s = torch.zeros((4, 2, 1), dtype=torch.int32)
    w_wrap = _MockFp8ExpertWeight(q, s)
    assert _ep_all2all._is_fp8_weight_wrapper(w_wrap) is True
    assert _ep_all2all._weight_grad_dtype(w_wrap) is torch.bfloat16
    z = _ep_all2all._zero_weight_grad(w_wrap)
    assert type(z) is torch.Tensor and z.shape == (4, 256, 128) and z.dtype is torch.bfloat16

    # Verify _EPAllToAllSwiGLUMoEFunction.forward positional parameter count matches backward tuple.
    fn_fwd_params = list(inspect.signature(_ep_all2all._EPAllToAllSwiGLUMoEFunction.forward).parameters.values())
    # ctx + 21 explicit args (incl. activation, gate_softcap, up_softcap) + *shared_bwd_params
    assert len(fn_fwd_params) == 23
    assert fn_fwd_params[18].name == "fp8_backward"
    assert fn_fwd_params[19].name == "activation"
    assert fn_fwd_params[20].name == "gate_softcap"
    assert fn_fwd_params[21].name == "up_softcap"
    assert fn_fwd_params[22].name == "shared_bwd_params"

    # Backward dy prequant uses 1e-12 floor while Pass-1 forward x/swiglu/scatter stay strictly 1e-4.
    assert _ep_all2all._FP8_EP_FWD_AMAX_FLOOR == 1e-4
    assert _ep_all2all._FP8_EP_BWD_AMAX_FLOOR == 1e-12
    qpack_sig = inspect.signature(_ep_all2all._quant_pack_local_fp8_rows)
    assert qpack_sig.parameters["amax_floor"].default == 1e-4
    qpack_runner_sig = inspect.signature(_ep_all2all._get_sm100_fp8_ep_quant_pack_local_runner)
    assert qpack_runner_sig.parameters["amax_floor"].default == 1e-4
    disp_src = inspect.getsource(_ep_all2all._stream_dedup_dispatch_wave)
    assert "_FP8_EP_BWD_AMAX_FLOOR" not in disp_src
    assert bwd_src.count("amax_floor=_FP8_EP_BWD_AMAX_FLOOR") == 2
    dx_kern_src = inspect.getsource(_ep_all2all._fp8_ep_quant_pack_dx_active_kernel.fn)
    assert "has_nan" in dx_kern_src and "is_inf" in dx_kern_src and "valid = is_finite & (raw_f32 > 1e-35)" in dx_kern_src


@pytest.mark.trainer
@pytest.mark.contract
def test_ep_p2p_recompute_elision_and_1b_dx_combine_cpu_contracts() -> None:
    """Verify 1B dx row alignment, recompute early-stop probe, scoped SM guard, and fused droute."""
    # 1. 1B/elem symmetric 1x64 INT8 + BF16-scale dx layout: 32B-aligned (~0.516x BF16 at H=6144).
    for h_dim in (1024, 2048, 2560, 6144):
        s_blocks, row_bytes_dx, row_bf16 = _ep_all2all._fp8_dx_packed_row_layout(h_dim)
        assert s_blocks == h_dim // 64
        assert row_bytes_dx % 32 == 0
        assert row_bf16 * 2 == row_bytes_dx
        assert row_bytes_dx < int(h_dim * 2 * 0.55)
    assert _ep_all2all._fp8_dx_packed_row_layout(6144) == (96, 6336, 3168)

    # 2. _inspect_recompute_remaining_saves() probe: None outside recompute / early_stop=False,
    #    exact remaining save count during non-reentrant Pass-2 recompute.
    assert _ep_all2all._inspect_recompute_remaining_saves() is None
    observed: list[tuple[str, int | None]] = []

    class _ProbeFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, tag: str):
            observed.append((tag, _ep_all2all._inspect_recompute_remaining_saves()))
            ctx.save_for_backward(x)
            return x * 2.0

        @staticmethod
        def backward(ctx, g: torch.Tensor):
            (x,) = ctx.saved_tensors
            return g * 2.0 + 0.0 * x, None

    # Last op (+ residual add): Pass-2 sees remaining == 1 (exact match -> safe to elide output!).
    x0 = torch.randn(4, 8, requires_grad=True)
    y0 = checkpoint(lambda t: t + _ProbeFn.apply(torch.nn.functional.silu(t), "last"), x0, use_reentrant=False)
    y0.sum().backward()
    assert observed == [("last", None), ("last", 1)]

    # Post-MLP nonlinear op (silu after op): Pass-2 sees remaining == 2 > 1 -> must NOT elide!
    observed.clear()
    x1 = torch.randn(4, 8, requires_grad=True)
    y1 = checkpoint(
        lambda t: torch.nn.functional.silu(t + _ProbeFn.apply(torch.nn.functional.silu(t), "mid")),
        x1,
        use_reentrant=False,
    )
    y1.sum().backward()
    assert observed == [("mid", None), ("mid", 2)]

    # early_stop=False disables elision safely.
    observed.clear()
    x2 = torch.randn(4, 8, requires_grad=True)
    y2 = checkpoint(
        lambda t: t + _ProbeFn.apply(t, "no_es"),
        x2,
        use_reentrant=False,
        early_stop=False,
    )
    y2.sum().backward()
    assert observed == [("no_es", None), ("no_es", None)]

    # 3. _scoped_dg_num_sms restores SM budget on both normal exit and exception.
    cur_sms = [148]
    orig_cache = _ep_all2all._FP8_MOE_NUM_SMS_OPS_CACHE
    _ep_all2all._FP8_MOE_NUM_SMS_OPS_CACHE = (lambda: cur_sms[0], lambda n: cur_sms.__setitem__(0, int(n)))
    try:
        with _ep_all2all._scoped_dg_num_sms(102):
            assert cur_sms[0] == 102
        assert cur_sms[0] == 148
        with pytest.raises(RuntimeError, match="boom"):
            with _ep_all2all._scoped_dg_num_sms(104):
                assert cur_sms[0] == 104
                raise RuntimeError("boom")
        assert cur_sms[0] == 148
    finally:
        _ep_all2all._FP8_MOE_NUM_SMS_OPS_CACHE = orig_cache

    # 4. Structural contracts: cross-rank consensus for recompute elision, fused droute flush,
    #    and deferred shared_bwd behind P2P_dy[0].
    fwd_src = inspect.getsource(_ep_all2all._p2p_stream_forward_waves)
    assert "recompute_skip_output = all(v == 1 for v in ws.shm.exchange(" in fwd_src
    assert "skip_w2=recompute_skip_output" in fwd_src
    flush_src = inspect.getsource(_ep_all2all._flush_deferred_droute_p2p)
    assert "_ep_droute_gather_pack_wave_kernel" in flush_src
    assert "_ep_droute_scatter_unpack_wave_kernel" in flush_src
    bwd_fn_src = inspect.getsource(_ep_all2all._EPAllToAllSwiGLUMoEFunction.backward)
    assert "on_dy0_enqueued=" in bwd_fn_src
    assert "_scoped_dg_num_sms(sh_dg_sms)" in bwd_fn_src


@pytest.mark.trainer
@pytest.mark.contract
def test_ep_4wave_default_sm_budget_pool_aliasing_and_backoff_cpu_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 4-wave default (1,310,720 slots), NCCL-safe SM budgets, pool aliasing, and nanosleep backoff."""
    assert _ep_all2all._DEFAULT_STREAM_WAVE_MAX_SLOTS == 1310720
    assert _ep_all2all._STREAM_WAVE_MAX_SLOTS == 1310720
    assert _ep_all2all._effective_stream_wave_max_slots() == 1310720
    assert _ep_all2all._effective_stream_wave_max_slots(torch.device("cpu")) == 1310720
    assert _ep_all2all._effective_stream_wave_max_slots(torch.device("cuda", 0)) == 1310720

    # 1. GLM-5.3 744B EP=8 M=65536 K=8 (4,194,304 slots) -> exact 4 waves across all 8 ranks!
    m_64k_ep8 = (65536,) * 8
    plans_64k = [_ep_all2all._stream_wave_plan(m_64k_ep8, r, top_k=8) for r in range(8)]
    assert all(len(p) == 4 for p in plans_64k)
    expected_4w = [
        (0, 16384, 131072),
        (16384, 32768, 131072),
        (32768, 49152, 131072),
        (49152, 65536, 131072),
    ]
    assert all(p == expected_4w for p in plans_64k)
    assert len(_ep_all2all._stream_wave_plan(m_64k_ep8, 0, top_k=8, device=torch.device("cuda", 0))) == 4

    # 2. Qwen3.8 8xB200 32K (2.62M -> 2 waves), 4xB200 32K (1.31M -> 1 wave), 320K (20.97M -> 16 waves).
    assert len(_ep_all2all._stream_wave_plan((32768,) * 8, 0, top_k=10)) == 2
    assert len(_ep_all2all._stream_wave_plan((32768,) * 4, 0, top_k=10)) == 1
    assert len(_ep_all2all._stream_wave_plan((327680,) * 8, 0, top_k=8)) == 16

    # 3. Strict non-oversubscribing SM budgets on 148-SM B200 (Wave-1 compact narrow/medium + wide):
    #    - Never oversubscribes p2p_ctas + dg_sms > sm_count (_compute_admitted_overlap_dg_sms deleted pre-release).
    #    - Narrow FP8/INT8 rows (rb=6336 <= 6656): 30 P2P CTAs + 118 DG SMs = 148 SMs.
    #    - Wide BF16 rows (rb=12288): 46 P2P CTAs + 102 DG SMs = 148 SMs.
    monkeypatch.setattr(_ep_all2all, "_STREAM_CTA_LAYOUT_CACHE", {})
    monkeypatch.setattr(_ep_all2all, "sm_count", lambda _d: 148)
    monkeypatch.setattr(_ep_all2all, "is_sm100", lambda _d: True)
    fake_dev = torch.device("cuda", 0)
    assert not hasattr(_ep_all2all, "_compute_admitted_overlap_dg_sms")
    assert _ep_all2all._compute_overlap_dg_sms(1, fake_dev, 12288) == 0
    for ep_sz in (2, 4, 8):
        for rb in (6336, 12288):
            k_ovl, loc_ovl, *_ = _ep_all2all._compute_stream_cta_layout(
                ep_sz, fake_dev, rb, overlap_mode=True
            )
            p2p_ctas = 2 * (ep_sz - 1) * k_ovl + loc_ovl
            dg_sms = _ep_all2all._compute_overlap_dg_sms(ep_sz, fake_dev, rb)
            assert p2p_ctas + dg_sms <= 148 and dg_sms % 2 == 0
    assert _ep_all2all._compute_overlap_dg_sms(8, fake_dev, 6336) == 118
    assert _ep_all2all._compute_overlap_dg_sms(8, fake_dev, 12288) == 102

    # 4. 4-wave EP=8 M=65536 fc1_save cap stays bounded <= 8.5 GiB with 128-row alignment.
    cap_4w = _ep_all2all._compute_fc1_save_cap(
        n_recv_slot_buf=1048576,
        local_experts=32,
        ep_size=8,
        inter=2048,
        num_waves=4,
    )
    assert cap_4w >= 131072 and cap_4w % 128 == 0
    assert cap_4w * 2 * 2048 * 2 * 4 <= int(8.5 * (1024 ** 3))

    # 5. Structural contracts: progressive nanosleep backoff in cute_ptx_mem SSoT, pooled
    #    alias_gu_in_out2 + a1_pool_box, and overlapped W2 using complementary ovl_dg_sms.
    stream_src = inspect.getsource(_ep_all2all._compile_sm100_ep_stream_runner)
    assert "wait_acquire_sys_global_u32_backoff" in stream_src
    assert '"sm100_ep_stream_p2p_v6"' in stream_src
    from pathlib import Path

    ptx_mem_src = (
        Path(_ep_all2all.__file__).resolve().parents[1] / "cute_ptx_mem.py"
    ).read_text(encoding="utf-8")
    assert "def wait_acquire_sys_global_u32_backoff" in ptx_mem_src
    assert "nanosleep.u32" in ptx_mem_src
    local_fwd_src = inspect.getsource(_ep_all2all._stream_local_moe_forward_sorted)
    assert "a1_pool_box" in local_fwd_src
    assert "alias_gu_in_out2" in local_fwd_src
    fwd_waves_src = inspect.getsource(_ep_all2all._p2p_stream_forward_waves)
    assert "a1_pool_box" in fwd_waves_src
    w2_start = fwd_waves_src.index("w2_ovl_sms =")
    w2_end = fwd_waves_src.index("y_src,", w2_start)
    w2_expr = fwd_waves_src[w2_start:w2_end]
    assert "ovl_dg_sms" in w2_expr
    assert "admitted_dg_sms" not in w2_expr


@pytest.mark.trainer
@pytest.mark.contract
def test_ep_all2all_inline_ptx_ssot_and_moe_bwd_3d_tokens_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``ep_all2all.py`` inline-PTX SSoT and ``moe_backward.py`` 3D ``[B, S, H]`` token count."""
    import ast
    import contextlib
    from pathlib import Path

    import invariant_kernel.kernels.common.fp8.moe_backward as fp8_moe_bwd

    # 1. ep_all2all.py must define zero CuTe inline_asm / inline_ptx (SSoT lives in cute_ptx_{math,mem}.py).
    ep_path = Path(_ep_all2all.__file__).resolve()
    ep_src = ep_path.read_text(encoding="utf-8")
    ep_tree = ast.parse(ep_src, filename=str(ep_path))
    for node in ast.walk(ep_tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("environ", "getenv", "inline_asm", "inline_ptx"), (
                f"Forbidden attribute {node.attr} in ep_all2all.py"
            )

    # 2. sm100_fp8_swiglu_moe_backward computes tokens = int(x_full.shape[0]) AFTER flattening 3D hidden.
    bwd_src = inspect.getsource(fp8_moe_bwd.sm100_fp8_swiglu_moe_backward)
    assert bwd_src.index("x_full = hidden.reshape(-1, hidden.shape[-1])") < bwd_src.index(
        "tokens = int(x_full.shape[0])"
    )

    class _FakeCuda3DTensor:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
            self.is_cuda = True
            self.device = torch.device("cpu")
            self.shape = t.shape
            self.dtype = t.dtype

        def reshape(self, *shape: int) -> torch.Tensor:
            return self._t.reshape(*shape)

    seen_sort_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    seen_bwd_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    monkeypatch.setattr(fp8_moe_bwd, "is_sm100", lambda _dev: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())

    def _fake_sort(ids_2d, weights_2d, *_args, **_kwargs):
        seen_sort_shapes.append((tuple(ids_2d.shape), tuple(weights_2d.shape)))
        t = int(ids_2d.shape[0])
        return (
            torch.zeros((3,), dtype=torch.int32),
            torch.arange(t, dtype=torch.int32),
            None,
            torch.arange(t, dtype=torch.int32),
            torch.ones((t,), dtype=torch.float32),
        )

    def _fake_ep1_bwd(x_c, _w13, _w2, _go, *_args, **_kwargs):
        hidden_shape = _args[7]
        seen_bwd_shapes.append((tuple(x_c.shape), tuple(hidden_shape)))
        return (
            torch.zeros(hidden_shape, dtype=torch.bfloat16),
            None,
            None,
            None,
        )

    monkeypatch.setattr(fp8_moe_bwd, "_bitmatrix_moe_sort", _fake_sort)
    monkeypatch.setattr(fp8_moe_bwd, "_fp8_ep1_backward_from_sorted_state", _fake_ep1_bwd)

    w13 = torch.zeros((2, 256, 128), dtype=torch.bfloat16)
    w2 = torch.zeros((2, 128, 128), dtype=torch.bfloat16)
    h3d = _FakeCuda3DTensor(torch.randn((2, 3, 128), dtype=torch.bfloat16))
    go3d = torch.randn((2, 3, 128), dtype=torch.bfloat16)
    ids3d = torch.zeros((2, 3, 2), dtype=torch.int32)
    wts3d = torch.ones((2, 3, 2), dtype=torch.float32)
    dx, dw13, dw2, droute = fp8_moe_bwd.sm100_fp8_swiglu_moe_backward(
        h3d, w13, w2, wts3d, go3d, ids3d, needs=(True, False, False, False)
    )
    assert seen_sort_shapes == [((6, 2), (6, 2))]
    assert seen_bwd_shapes == [((6, 128), (2, 3, 128))]
    assert dx is not None and tuple(dx.shape) == (2, 3, 128)
    assert dw13 is None and dw2 is None and droute is None


@pytest.mark.trainer
@pytest.mark.contract
def test_dist_p2p_vmm_attrs_cleanup_and_asymmetric_failure_non_deadlock_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard CUDA Driver VMM attribute enums (102/103), cleanup device/u64 flags, and Phase-1/3 non-deadlock."""
    import contextlib
    import ctypes
    import socket
    import threading
    from types import SimpleNamespace

    import invariant_kernel.kernels.common.dist_p2p as dp

    # 1. Exact CUDA Driver attribute enum values from cuda.h (NOT 113!).
    assert dp._VMM_ATTR_VMM_SUPPORTED == 102
    assert dp._VMM_ATTR_POSIX_FD_SUPPORTED == 103

    class _BlockingMockStore:
        """Minimal thread-safe blocking TCPStore stub with short timeout to catch deadlocks fast."""

        def __init__(self, timeout_s: float = 2.0) -> None:
            self._timeout_s = timeout_s
            self._cv = threading.Condition()
            self._kv: dict[str, bytes] = {}
            self.set_keys: list[str] = []
            self.get_keys: list[str] = []

        def set(self, key: str, val: bytes) -> None:
            with self._cv:
                self._kv[key] = bytes(val)
                self.set_keys.append(key)
                self._cv.notify_all()

        def get(self, key: str) -> bytes:
            with self._cv:
                self.get_keys.append(key)
                if not self._cv.wait_for(lambda: key in self._kv, timeout=self._timeout_s):
                    raise TimeoutError(f"Mock TCPStore deadlock waiting for key {key!r}")
                return self._kv[key]

    # 2. Phase-1 asymmetric failure: rank 0 passes VMM/POSIX-FD probe (102 & 103), rank 1 fails.
    #    _collective_all_ok MUST run BEFORE any store.set/store.get -> zero hang and zero store touches!
    for fail_attr in (102, 103):
        store_p1 = _BlockingMockStore(timeout_s=2.0)
        barrier_p1 = threading.Barrier(2, timeout=2.0)
        shared_flags: list[bool] = [True, True]
        attrs_probed: dict[int, list[int]] = {0: [], 1: []}
        results_p1: dict[int, tuple[object, object]] = {}
        errors_p1: list[BaseException] = []
        tls = threading.local()

        class _FakeLibCudaP1:
            def cuDeviceGetAttribute(self, out_ptr, attr: int, _dev_idx: int) -> int:
                r = tls.rank
                attrs_probed[r].append(int(attr))
                val = 0 if (r == 1 and int(attr) == fail_attr) else 1
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_int))[0] = val
                return 0

            def cuDeviceGetUuid(self, out_ptr, _dev_idx: int) -> int:
                buf = ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_ubyte * 16)).contents
                for i in range(16):
                    buf[i] = (tls.rank + 1) * 16 + i
                return 0

            def cuMemGetAllocationGranularity(self, out_ptr, _prop_ptr, _opt: int) -> int:
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_size_t))[0] = 2 * 1024 * 1024
                return 0

        def _fake_all_ok_p1(_pg, _dev, local_ok: bool) -> bool:
            shared_flags[tls.rank] = bool(local_ok)
            barrier_p1.wait()
            res = all(shared_flags)
            barrier_p1.wait()
            return res

        monkeypatch.setattr(dp, "_get_libcuda", lambda: _FakeLibCudaP1())
        monkeypatch.setattr(dp, "_collective_all_ok", _fake_all_ok_p1)
        monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: None)
        monkeypatch.setattr(dp.dist, "get_rank", lambda _pg: tls.rank)
        monkeypatch.setattr(dp.dist, "get_global_rank", lambda _pg, r: int(r))
        monkeypatch.setattr(
            dp.dist,
            "distributed_c10d",
            SimpleNamespace(_get_process_group_store=lambda _pg: store_p1),
        )

        def _worker_p1(rank: int) -> None:
            tls.rank = rank
            try:
                results_p1[rank] = dp._PosixVmmSymmHandle.create(
                    pg="mock_pg",
                    device=torch.device("cuda", 0),
                    alloc_bytes=4096,
                    world_size=2,
                    group_key="ep",
                    tag="test",
                    generation=0,
                )
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors_p1.append(exc)

        threads = [threading.Thread(target=_worker_p1, args=(r,)) for r in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3.0)
            assert not t.is_alive(), f"Phase-1 worker hung for fail_attr={fail_attr}"
        assert not errors_p1, f"Phase-1 errors: {errors_p1}"
        assert results_p1 == {0: (None, None), 1: (None, None)}
        assert attrs_probed[0] == [102, 103]
        assert attrs_probed[1] == [102, 103]
        assert store_p1.set_keys == [] and store_p1.get_keys == []

    # 3. Phase-3 asymmetric failure: rank 0 fails socket.bind() before publishing sock token.
    #    Rank 0 MUST publish empty sentinel b"" so rank 1 unblocks immediately and returns None!
    store_p3 = _BlockingMockStore(timeout_s=2.0)
    orig_socket_cls = socket.socket
    connect_called: list[bool] = []

    class _FailBindSocket:
        def __init__(self, *_a, **_kw) -> None:
            self.closed = False

        def settimeout(self, _t: float) -> None:
            pass

        def bind(self, _addr: str) -> None:
            raise OSError("simulated bind failure")

        def connect(self, _addr: str) -> None:
            connect_called.append(True)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(dp.socket, "socket", _FailBindSocket)
    res_p3: dict[int, list[int] | None] = {}
    errs_p3: list[BaseException] = []

    def _worker_p3(rank: int) -> None:
        try:
            res_p3[rank] = dp._exchange_vmm_fds_star(
                store_p3, "invrl_vmm/0/ep/test/0", rank, 2, local_fd=10 + rank
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errs_p3.append(exc)

    t_p3 = [threading.Thread(target=_worker_p3, args=(r,)) for r in (0, 1)]
    for t in t_p3:
        t.start()
    for t in t_p3:
        t.join(timeout=3.0)
        assert not t.is_alive(), "Phase-3 _exchange_vmm_fds_star hung on rank-0 bind failure"
    monkeypatch.setattr(dp.socket, "socket", orig_socket_cls)
    assert not errs_p3, f"Phase-3 errors: {errs_p3}"
    assert res_p3 == {0: None, 1: None}
    assert store_p3._kv.get("invrl_vmm/0/ep/test/0/sock") == b""
    assert not connect_called

    # 4. _PosixVmmSymmHandle.close() enters torch.cuda.device(self.device) and releases VAs & handles;
    #    64-bit flags in cuMemCreate/Export/AddressReserve/Map use ctypes.c_uint64(0).
    entered_devs: list[torch.device] = []

    @contextlib.contextmanager
    def _track_device(dev: torch.device):
        entered_devs.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "device", _track_device)
    driver_calls: list[tuple[str, int]] = []

    class _TrackCleanupLib:
        def cuMemUnmap(self, va, _sz) -> int:
            assert len(entered_devs) == 1
            driver_calls.append(("unmap", int(va.value)))
            return 0

        def cuMemAddressFree(self, va, _sz) -> int:
            assert len(entered_devs) == 1
            driver_calls.append(("free", int(va.value)))
            return 0

        def cuMemRelease(self, h) -> int:
            assert len(entered_devs) == 1
            driver_calls.append(("release", int(h.value)))
            return 0

    hdl = object.__new__(dp._PosixVmmSymmHandle)
    hdl._closed = False
    hdl._libcuda = _TrackCleanupLib()
    hdl.device = torch.device("cuda", 0)
    hdl.vmm_bytes = 2 * 1024 * 1024
    hdl._peer_u8 = ()
    hdl._vas = [0x1000, 0x2000]
    hdl._handles = [11, 22]
    hdl._dlpack_pins = ["pin"]
    hdl.close()
    assert entered_devs == [torch.device("cuda", 0)]
    assert driver_calls == [
        ("unmap", 0x1000),
        ("free", 0x1000),
        ("unmap", 0x2000),
        ("free", 0x2000),
        ("release", 11),
        ("release", 22),
    ]
    assert hdl._vas == [] and hdl._handles == [] and hdl._dlpack_pins == []

    import ast
    import textwrap

    create_tree = ast.parse(textwrap.dedent(inspect.getsource(dp._PosixVmmSymmHandle.create)))
    u64_flag_calls = {"cuMemCreate", "cuMemExportToShareableHandle", "cuMemAddressReserve", "cuMemMap"}
    checked_calls: set[str] = set()
    for node in ast.walk(create_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in u64_flag_calls:
            checked_calls.add(node.func.attr)
            assert node.args, f"{node.func.attr} missing args"
            assert ast.unparse(node.args[-1]) == "ctypes.c_uint64(0)", (
                f"{node.func.attr} must pass ctypes.c_uint64(0) for 64-bit flags, got {ast.unparse(node.args[-1])}"
            )
    assert checked_calls == u64_flag_calls


@pytest.mark.trainer
@pytest.mark.contract
def test_sparse_mla_checkpoint_tk_i32_reuse_under_non_reentrant_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``sparse_mla.py`` drops broken ``ctx.has_real_tk_i32`` and reuses ``tk_i32_saved`` cleanly."""
    from pathlib import Path

    import invariant_kernel.kernels.glm5.indexer as idx_mod
    import invariant_kernel.kernels.glm5.sparse_mla as smla

    # 1. Static contract: ctx.has_real_tk_i32 is removed and storage-nbytes + prequant_kv gate is active.
    smla_src = Path(smla.__file__).resolve().read_text(encoding="utf-8")
    assert "has_real_tk_i32" not in smla_src
    bwd_src = inspect.getsource(smla._Glm5SparseMlaAutogradFn.backward)
    assert "prequant_kv is not None" in bwd_src
    assert "tk_i32_saved.untyped_storage().nbytes() >= t_q * k_top * 4" in bwd_src

    # 2. Live CPU execution under torch.utils.checkpoint(..., use_reentrant=False):
    #    Pass 1 writes to ctx_1 (saves 4B tk_i32 + 1B/4B kv placeholders), Pass 2 writes to ctx_2
    #    (unpacks uint16 ONCE & returns real kv_fp8/kv_scale), and backward runs on ctx_1 with
    #    swapped tensors -> MUST reuse tk_i32_saved so unpack_calls["bwd"] == 1!
    for t_q, t_kv, k_top, fp8_recomp_enabled in ((5, 8, 4, True), (1, 4, 1, True), (1, 4, 1, False)):
        q_nope = torch.randn((t_q, 2, 512), dtype=torch.bfloat16, requires_grad=True)
        q_pe = torch.randn((t_q, 2, 64), dtype=torch.bfloat16, requires_grad=True)
        kv_latent = torch.randn((t_kv, 576), dtype=torch.bfloat16, requires_grad=True)
        tk_expected = ((torch.arange(t_q * k_top, dtype=torch.int32) + 3) % t_kv).reshape(t_q, k_top)
        tk_u16 = tk_expected.to(torch.uint16)

        # Fill 4B placeholder with deterministic sentinel -999 so accidental reuse is caught even at t_q==k_top==1.
        monkeypatch.setattr(
            smla,
            "_get_topk_i32_recomp_placeholder",
            lambda dev, r, c: torch.full((1,), -999, device=dev, dtype=torch.int32).expand(r, c),
        )

        unpack_calls = {"fwd": 0, "bwd": 0}
        phase = {"cur": "fwd"}
        bwd_seen_tk: list[torch.Tensor] = []

        def _fake_unpack(t: torch.Tensor) -> torch.Tensor:
            assert t.dtype is torch.uint16
            unpack_calls[phase["cur"]] += 1
            return t.to(torch.int32).contiguous()

        def _fake_fwd_contig(qn, _qp, _kv, tk, _scale, **_kw):
            if tk.dtype is torch.uint16:
                _ = idx_mod.glm5_unpack_topk_indices_int32(tk)
            return torch.zeros_like(qn), torch.zeros((t_q, 2), dtype=torch.float32)

        def _fake_fp8_recomp(qn, _qp, kv, _tk_i32, _scale, _cu_q, _cu_k):
            if not fp8_recomp_enabled:
                return None
            return (
                torch.zeros_like(qn),
                torch.zeros((t_q, 2), dtype=torch.float32),
                torch.zeros((int(kv.shape[0]), smla._ABSORBED_QK_DIM), dtype=torch.float8_e4m3fn),
                torch.ones((int(kv.shape[0]),), dtype=torch.float32),
            )

        def _fake_bwd(qn, qp, kv, _out, _go, _lse, tk_i32, *_a, **_kw):
            bwd_seen_tk.append(tk_i32.clone())
            return torch.ones_like(qn), torch.ones_like(qp), torch.ones_like(kv)

        monkeypatch.setattr(idx_mod, "glm5_unpack_topk_indices_int32", _fake_unpack)
        monkeypatch.setattr(smla, "glm5_sparse_mla_forward_contiguous", _fake_fwd_contig)
        monkeypatch.setattr(smla, "_try_cute_sparse_mla_fp8_recomp_forward", _fake_fp8_recomp)
        monkeypatch.setattr(smla, "_try_cute_sparse_mla_backward", _fake_bwd)

        phase["cur"] = "fwd"
        out = checkpoint(
            lambda a, b, c: smla.glm5_sparse_mla_autograd(a, b, c, tk_u16, 0.1),
            q_nope,
            q_pe,
            kv_latent,
            use_reentrant=False,
        )
        phase["cur"] = "bwd"
        out.sum().backward()

        assert unpack_calls["fwd"] == 1
        assert len(bwd_seen_tk) == 1
        assert torch.equal(bwd_seen_tk[0], tk_expected), (
            f"Backward received corrupted/placeholder tk_i32 for shape={(t_q, t_kv, k_top)} fp8={fp8_recomp_enabled}"
        )
        if fp8_recomp_enabled:
            assert unpack_calls["bwd"] == 1, (
                f"Expected exact reuse (1 Pass-2 unpack, 0 redundant bwd unpacks), got {unpack_calls}"
            )
        else:
            # Even at t_q==k_top==1 (4B placeholder == 1*1*4), prequant_kv is None MUST force real unpack!
            assert unpack_calls["bwd"] == 3  # Pass-2 recomp probe + Pass-2 fwd_contig + bwd unpack (never placeholder!)


@pytest.mark.trainer
@pytest.mark.contract
def test_ep_stream_max_save_uniq_tokens_and_unsaved_bwd_tpad_cap_guard_cpu() -> None:
    """Guard ``_STREAM_MAX_SAVE_UNIQ_TOKENS`` >= GLM-5.3 RL EP8 token budget and tight ``t_pad_cap_override`` fallback."""
    from pathlib import Path
    import yaml

    repo_root = Path(__file__).resolve().parents[2]
    glm5_cfg = yaml.safe_load((repo_root / "configs" / "rl" / "models" / "glm5.yaml").read_text(encoding="utf-8"))
    ppo_max_tok = int(glm5_cfg["actor_rollout_ref"]["actor"]["ppo_max_token_len_per_gpu"])
    ep_sizes = [int(glm5_cfg["actor_rollout_ref"]["rollout"]["expert_parallel_size"])]
    for arm_cfg in glm5_cfg.get("_arm_overrides", {}).values():
        veomni_actor = arm_cfg.get("actor_rollout_ref", {}).get("actor", {}).get("veomni", {})
        if "expert_parallel_size" in veomni_actor:
            ep_sizes.append(int(veomni_actor["expert_parallel_size"]))
    ep_size = max(ep_sizes)
    assert _ep_all2all._STREAM_MAX_SAVE_UNIQ_TOKENS >= ppo_max_tok * ep_size, (
        f"_STREAM_MAX_SAVE_UNIQ_TOKENS={_ep_all2all._STREAM_MAX_SAVE_UNIQ_TOKENS} < "
        f"glm5.yaml ppo_max_token_len_per_gpu ({ppo_max_tok}) * EP ({ep_size}) = {ppo_max_tok * ep_size}"
    )
    assert _ep_all2all._STREAM_MAX_SAVE_UNIQ_TOKENS == 655360

    # Exact 64G GLM-5.3 RL numbers: actual_recv_slots=131072 out of n_recv_slot_buf=1048576 (E_local=32)
    # must resolve to 135168 (~1.55 GiB sorted_dx) instead of None / 1052672 (12.05 GiB worst case).
    worst_case_pad = _ep_all2all._fp8_padded_rows_bound(1048576, 32, 128)
    assert worst_case_pad == 1052672
    assert (
        _ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            None,
            is_capturing=False,
            actual_recv_slot=131072,
            recv_totals=None,
            local_experts=32,
            n_recv_slot_buf=1048576,
        )
        == 135168
    )

    # When host actual_recv_slot is unknown (-1), fallback reads recv_totals[1] (received SLOTS),
    # NOT recv_totals[0] (dedup unique tokens, whose bound would under-size at 69632!).
    rt_pair = torch.tensor([65536, 131072], dtype=torch.int32)
    assert (
        _ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            None,
            is_capturing=False,
            actual_recv_slot=-1,
            recv_totals=rt_pair,
            local_experts=32,
            n_recv_slot_buf=1048576,
        )
        == 135168
    )

    # Zero received slots MUST return exact 0 (never 128!) across both host-known and recv_totals paths.
    assert (
        _ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            None,
            is_capturing=False,
            actual_recv_slot=0,
            recv_totals=None,
            local_experts=32,
            n_recv_slot_buf=1048576,
        )
        == 0
    )
    assert (
        _ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            None,
            is_capturing=False,
            actual_recv_slot=-1,
            recv_totals=torch.tensor([0, 0], dtype=torch.int32),
            local_experts=32,
            n_recv_slot_buf=1048576,
        )
        == 0
    )

    # Clamped to _fp8_padded_rows_bound(n_recv_slot_buf, local_experts, 128) if slots exceed buffer cap.
    assert (
        _ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            None,
            is_capturing=False,
            actual_recv_slot=-1,
            recv_totals=torch.tensor([16, 2000000], dtype=torch.int32),
            local_experts=32,
            n_recv_slot_buf=1048576,
        )
        == worst_case_pad
    )

    # Exact forward-sort end_row bypasses recv_totals completely (0 syncs).
    assert (
        _ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            135000,
            is_capturing=False,
            actual_recv_slot=-1,
            recv_totals=None,
            local_experts=32,
            n_recv_slot_buf=1048576,
        )
        == 135040
    )
    assert (
        _ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            0,
            is_capturing=False,
            actual_recv_slot=-1,
            recv_totals=None,
            local_experts=32,
            n_recv_slot_buf=1048576,
        )
        == 0
    )

    # CUDA Graph capture (is_capturing=True) MUST return None with zero host syncs.
    assert (
        _ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            None,
            is_capturing=True,
            actual_recv_slot=-1,
            recv_totals=rt_pair,
            local_experts=32,
            n_recv_slot_buf=1048576,
        )
        is None
    )
    assert (
        _ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            135000,
            is_capturing=True,
            actual_recv_slot=131072,
            recv_totals=rt_pair,
            local_experts=32,
            n_recv_slot_buf=1048576,
        )
        is None
    )

    # Structural contract: both pipelined and cold/non-pipelined call sites wire the helper
    # and require verified end_row before reusing precomputed fc1.
    bwd_src = inspect.getsource(_ep_all2all._p2p_stream_backward_waves)
    assert bwd_src.count("_resolve_fp8_bwd_t_pad_cap_override(") == 2
    assert "and end_row_cur is not None" in bwd_src
    assert "and end_row_c is not None" in bwd_src


# ---------------------------------------------------------------------------
# Multi-GPU SM100 EP=2 vs EP=1 Exact 0-ULP Forward & BF16 STE Backward Parity
# ---------------------------------------------------------------------------


def _make_routing(
    m: int,
    num_experts: int,
    top_k: int,
    local_experts: int,
    *,
    mode: str,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if m == 0:
        return (
            torch.empty((0, top_k), device=device, dtype=torch.float32),
            torch.empty((0, top_k), device=device, dtype=torch.int32),
        )
    gen = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((m, num_experts), generator=gen, device=device, dtype=torch.float32)
    if mode == "skewed_rank0_only":
        # Route 100% of tokens to rank 0 experts [0, local_experts) so rank 1 receives 0 slots.
        logits[:, local_experts:] = -1e9
    elif mode == "skewed_heavy_rank0":
        # Heavy imbalance: ~90% tokens routed to rank 0 experts.
        logits[:, :local_experts] += 4.0
    vals, ids = torch.topk(logits, top_k, dim=-1, sorted=True)
    weights = torch.softmax(vals, dim=-1).to(dtype=torch.float32).contiguous()
    ids_i32 = ids.to(dtype=torch.int32).contiguous()
    return weights, ids_i32


def _assert_grad_close(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    cos_min: float = 0.999,
    rel_l2_max: float = 0.02,
) -> None:
    assert got.shape == ref.shape, f"{name} shape mismatch: {got.shape} vs {ref.shape}"
    assert got.dtype == ref.dtype, f"{name} dtype mismatch: {got.dtype} vs {ref.dtype}"
    assert torch.isfinite(got).all(), f"{name} contains non-finite values"
    if got.numel() == 0:
        return
    # Chunked FP64 reduction avoids >2^31 BLAS dot limits and multi-GiB FP64 copies on E_local=128 w13.
    a_flat = got.reshape(-1)
    b_flat = ref.reshape(-1)
    chunk = 1 << 26
    dot_acc = 0.0
    na2_acc = 0.0
    nb2_acc = 0.0
    diff2_acc = 0.0
    max_err = 0.0
    n_total = a_flat.numel()
    for start in range(0, n_total, chunk):
        end = min(start + chunk, n_total)
        ac = a_flat[start:end].to(torch.float64)
        bc = b_flat[start:end].to(torch.float64)
        diff = ac - bc
        dot_acc += float((ac * bc).sum().item())
        na2_acc += float((ac * ac).sum().item())
        nb2_acc += float((bc * bc).sum().item())
        diff2_acc += float((diff * diff).sum().item())
        max_err = max(max_err, float(diff.abs().max().item()))
    ref_norm = nb2_acc ** 0.5
    got_norm = na2_acc ** 0.5
    if ref_norm < 1e-6:
        assert max_err < 1e-3, f"{name} zero-ref max_err={max_err}"
        return
    assert got_norm > 0.0, f"{name} unexpectedly zero (ref_norm={ref_norm})"
    cos = dot_acc / (got_norm * ref_norm)
    rel_l2 = (diff2_acc ** 0.5) / max(ref_norm, 1e-12)
    assert cos >= cos_min and rel_l2 <= rel_l2_max, (
        f"{name} backward drift: cos={cos:.6f} (min {cos_min}), rel_l2={rel_l2:.6f} (max {rel_l2_max}), "
        f"got_norm={got_norm:.4f}, ref_norm={ref_norm:.4f}"
    )


def _glm5_fp8_ep2_worker(rank: int, world_size: int, use_symm_p2p: bool) -> None:
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    H = 6144
    E = 256
    I = 2048
    K = 8
    E_local = E // world_size
    elo, ehi = rank * E_local, (rank + 1) * E_local

    # Deterministic full EP=1 weights shared across ranks; each rank shards [elo:ehi].
    gen_w = torch.Generator(device=dev).manual_seed(2026053)
    w13_full = torch.randn((E, 2 * I, H), generator=gen_w, device=dev, dtype=torch.bfloat16) * 0.02
    w2_full = torch.randn((E, H, I), generator=gen_w, device=dev, dtype=torch.bfloat16) * 0.02
    w13_local_base = w13_full[elo:ehi].contiguous()
    w2_local_base = w2_full[elo:ehi].contiguous()

    if use_symm_p2p:
        scenarios: list[tuple[str, list[int], str]] = [
            ("uniform_M1", [1, 1], "uniform"),
            ("uniform_M17", [17, 17], "uniform"),
            ("uniform_M513", [513, 513], "uniform"),
            ("uniform_M4097", [4097, 4097], "uniform"),
            ("skewed_heavy_M513", [513, 513], "skewed_heavy_rank0"),
            ("skewed_empty_recv_M17", [17, 17], "skewed_rank0_only"),
            ("skewed_empty_recv_M513", [513, 513], "skewed_rank0_only"),
            ("empty_input_rank0", [0, 513], "uniform"),
            ("empty_input_rank1", [17, 0], "uniform"),
            ("empty_all_ranks", [0, 0], "uniform"),
        ]
    else:
        scenarios = [
            ("nccl_uniform_M17", [17, 17], "uniform"),
            ("nccl_uniform_M513", [513, 513], "uniform"),
            ("nccl_skewed_empty_recv_M17", [17, 17], "skewed_rank0_only"),
            ("nccl_empty_input_rank0", [0, 17], "uniform"),
        ]

    for idx, (name, m_per_rank, route_mode) in enumerate(scenarios):
        m_total = sum(m_per_rank)
        m_local = m_per_rank[rank]
        lo = sum(m_per_rank[:rank])
        hi = lo + m_local

        gen_x = torch.Generator(device=dev).manual_seed(5000 + idx * 31)
        x_full = (
            torch.randn((m_total, H), generator=gen_x, device=dev, dtype=torch.bfloat16) * 0.25
            if m_total > 0
            else torch.empty((0, H), device=dev, dtype=torch.bfloat16)
        )
        dy_full = (
            torch.randn((m_total, H), generator=gen_x, device=dev, dtype=torch.bfloat16) * 0.1
            if m_total > 0
            else torch.empty((0, H), device=dev, dtype=torch.bfloat16)
        )
        w_full, ids_full = _make_routing(
            m_total, E, K, E_local, mode=route_mode, seed=7000 + idx * 37, device=dev
        )

        x_local = x_full[lo:hi].contiguous()
        dy_local = dy_full[lo:hi].contiguous()
        w_local = w_full[lo:hi].contiguous()
        ids_local = ids_full[lo:hi].contiguous()

        # 1. Inference (no_grad) exact 0-ULP forward check.
        with torch.no_grad():
            y_ref_inf = sm100_fp8_swiglu_moe_autograd(
                x_full, w13_full, w2_full, w_full, ids_full, use_ue8m0=True
            )
            y_ep_inf = glm5_fp8_ep_all2all_moe(
                x_local,
                w13_local_base,
                w2_local_base,
                w_local,
                ids_local,
                ep_group,
                use_ue8m0=True,
                use_symm_p2p=use_symm_p2p,
            )
        assert y_ep_inf.shape == (m_local, H), f"{name} rank={rank} shape mismatch"
        if m_local > 0:
            db_inf = diff_bits(y_ep_inf, y_ref_inf[lo:hi].contiguous())
            assert db_inf == 0, f"{name} (no_grad, rank={rank}) diff_bits={db_inf}"

        # 2. Training forward (0-ULP) + backward gradient parity vs EP=1 BF16 STE & FP8 autograd.
        x_ref = x_full.detach().clone().requires_grad_(True)
        w13_ref = w13_full.detach().clone().requires_grad_(True)
        w2_ref = w2_full.detach().clone().requires_grad_(True)
        rw_ref = w_full.detach().clone().requires_grad_(True)
        y_ref = sm100_fp8_swiglu_moe_autograd(
            x_ref, w13_ref, w2_ref, rw_ref, ids_full, use_ue8m0=True
        )
        y_ref.backward(dy_full)

        # Exact EP=1 BF16 STE backward reference (matching EP>1 BF16 fc1 recomputation).
        if m_total > 0:
            dx_ste, dw13_ste, dw2_ste, dr_ste = sm100_swiglu_moe_backward(
                x_full,
                w13_full,
                w2_full,
                w_full,
                dy_full,
                ids_full,
                needs=(True, True, True, True),
                dw13_dtype=torch.bfloat16,
                dw2_dtype=torch.bfloat16,
                direct_accumulation=True,
            )
        else:
            dx_ste = torch.empty_like(x_full)
            dw13_ste = torch.zeros_like(w13_full)
            dw2_ste = torch.zeros_like(w2_full)
            dr_ste = torch.empty_like(w_full)

        x_ep = x_local.detach().clone().requires_grad_(True)
        w13_ep = w13_local_base.detach().clone().requires_grad_(True)
        w2_ep = w2_local_base.detach().clone().requires_grad_(True)
        rw_ep = w_local.detach().clone().requires_grad_(True)
        y_ep = glm5_fp8_ep_all2all_moe(
            x_ep,
            w13_ep,
            w2_ep,
            rw_ep,
            ids_local,
            ep_group,
            use_ue8m0=True,
            use_symm_p2p=use_symm_p2p,
        )
        if m_local > 0:
            db_trn = diff_bits(y_ep.detach(), y_ref.detach()[lo:hi].contiguous())
            assert db_trn == 0, f"{name} (train, rank={rank}) diff_bits={db_trn}"

        y_ep.backward(dy_local)
        assert x_ep.grad is not None and w13_ep.grad is not None
        assert w2_ep.grad is not None and rw_ep.grad is not None
        assert x_ref.grad is not None and w13_ref.grad is not None
        assert w2_ref.grad is not None and rw_ref.grad is not None
        assert dx_ste is not None and dw13_ste is not None and dw2_ste is not None and dr_ste is not None

        # Bounded parity against EP=1 BF16 STE backward (glm5_fp8_ep_all2all_moe executes the
        # pure-FP8 5-GEMM backward path with E4M3 activations, weights, and upstream gradients ->
        # cos>=0.995, rel_l2<=0.12 vs BF16 STE across both SymmP2P and NCCL fallback).
        ste_cos = 0.995
        ste_rel = 0.12
        _assert_grad_close(
            f"{name}/ste_dx[r{rank}]", x_ep.grad, dx_ste[lo:hi].contiguous(), cos_min=ste_cos, rel_l2_max=ste_rel
        )
        _assert_grad_close(
            f"{name}/ste_dw13[r{rank}]", w13_ep.grad, dw13_ste[elo:ehi].contiguous(), cos_min=ste_cos, rel_l2_max=ste_rel
        )
        _assert_grad_close(
            f"{name}/ste_dw2[r{rank}]", w2_ep.grad, dw2_ste[elo:ehi].contiguous(), cos_min=ste_cos, rel_l2_max=ste_rel
        )
        _assert_grad_close(
            f"{name}/ste_droute[r{rank}]", rw_ep.grad, dr_ste[lo:hi].contiguous(), cos_min=ste_cos, rel_l2_max=ste_rel
        )

        # Bounded agreement against EP=1 FP8 autograd (whose saved fc1 has E4M3 quantization).
        _assert_grad_close(
            f"{name}/fp8_dx[r{rank}]", x_ep.grad, x_ref.grad[lo:hi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )
        _assert_grad_close(
            f"{name}/fp8_dw13[r{rank}]", w13_ep.grad, w13_ref.grad[elo:ehi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )
        _assert_grad_close(
            f"{name}/fp8_dw2[r{rank}]", w2_ep.grad, w2_ref.grad[elo:ehi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )
        _assert_grad_close(
            f"{name}/fp8_droute[r{rank}]", rw_ep.grad, rw_ref.grad[lo:hi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )

        del x_ref, w13_ref, w2_ref, rw_ref, y_ref, dx_ste, dw13_ste, dw2_ste, dr_ste
        del x_ep, w13_ep, w2_ep, rw_ep, y_ep

    # 3. FP32 master weights + partial requires_grad check on SymmP2P.
    if use_symm_p2p:
        torch.cuda.empty_cache()
        m_f32 = 17
        gen_f = torch.Generator(device=dev).manual_seed(9999)
        x_full = torch.randn((2 * m_f32, H), generator=gen_f, device=dev, dtype=torch.bfloat16) * 0.25
        dy_full = torch.randn((2 * m_f32, H), generator=gen_f, device=dev, dtype=torch.bfloat16) * 0.1
        w_full, ids_full = _make_routing(
            2 * m_f32, E, K, E_local, mode="uniform", seed=9998, device=dev
        )
        lo, hi = rank * m_f32, (rank + 1) * m_f32

        w13_f32_full = w13_full.float().detach().clone().requires_grad_(True)
        w2_f32_full = w2_full.float().detach().clone().requires_grad_(True)
        y_ref_f32 = sm100_fp8_swiglu_moe_autograd(
            x_full, w13_f32_full, w2_f32_full, w_full, ids_full, use_ue8m0=True
        )
        y_ref_f32.backward(dy_full)

        w13_f32_ep = w13_local_base.float().detach().clone().requires_grad_(True)
        w2_f32_ep = w2_local_base.float().detach().clone().requires_grad_(True)
        y_ep_f32 = glm5_fp8_ep_all2all_moe(
            x_full[lo:hi].contiguous(),
            w13_f32_ep,
            w2_f32_ep,
            w_full[lo:hi].contiguous(),
            ids_full[lo:hi].contiguous(),
            ep_group,
            use_ue8m0=True,
            use_symm_p2p=True,
        )
        assert diff_bits(y_ep_f32.detach(), y_ref_f32.detach()[lo:hi].contiguous()) == 0
        y_ep_f32.backward(dy_full[lo:hi].contiguous())
        assert w13_f32_ep.grad is not None and w13_f32_ep.grad.dtype is torch.float32
        assert w2_f32_ep.grad is not None and w2_f32_ep.grad.dtype is torch.float32
        assert w13_f32_full.grad is not None and w2_f32_full.grad is not None
        _assert_grad_close(
            f"fp32_dw13[r{rank}]", w13_f32_ep.grad, w13_f32_full.grad[elo:ehi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )
        _assert_grad_close(
            f"fp32_dw2[r{rank}]", w2_f32_ep.grad, w2_f32_full.grad[elo:ehi].contiguous(), cos_min=0.985, rel_l2_max=0.15
        )
        del w13_f32_full, w2_f32_full, y_ref_f32, w13_f32_ep, w2_f32_ep, y_ep_f32
        del x_full, dy_full, w_full, ids_full
        torch.cuda.empty_cache()

    # 4. Canonical ep_tree_leaves in (2, 4, 8) (combine_fn=glm5_combine_k8_ep_tree) 0-ULP check.
    torch.cuda.empty_cache()
    m_tree = 33
    gen_t = torch.Generator(device=dev).manual_seed(12345)
    x_tree = torch.randn((2 * m_tree, H), generator=gen_t, device=dev, dtype=torch.bfloat16) * 0.25
    dy_tree = torch.randn((2 * m_tree, H), generator=gen_t, device=dev, dtype=torch.bfloat16) * 0.1
    w_tree, ids_tree = _make_routing(
        2 * m_tree, E, K, E_local, mode="uniform", seed=12346, device=dev
    )
    lo_t, hi_t = rank * m_tree, (rank + 1) * m_tree
    with torch.no_grad():
        (w13_fp8_ref, w13_s_ref), (w2_fp8_ref, w2_s_ref) = fp8_moe_prepare_expert_weights(
            w13_full, w2_full, use_ue8m0=True
        )
        routed_tree_ref = sm100_fp8_swiglu_moe_forward_routed(
            x_tree, w13_fp8_ref, w13_s_ref, w2_fp8_ref, w2_s_ref, ids_tree,
            use_ue8m0=True, mask_invalid=False,
        ).view(-1, H)
        del w13_fp8_ref, w13_s_ref, w2_fp8_ref, w2_s_ref
        for ep_leaves in (2, 4, 8):
            y_ref_tree = glm5_combine_k8_ep_tree(
                routed_tree_ref, None, ids_tree, w_tree, num_experts=E, ep_tree_leaves=ep_leaves
            )
            y_ep_tree = glm5_fp8_ep_all2all_moe(
                x_tree[lo_t:hi_t].contiguous(),
                w13_local_base,
                w2_local_base,
                w_tree[lo_t:hi_t].contiguous(),
                ids_tree[lo_t:hi_t].contiguous(),
                ep_group,
                use_ue8m0=True,
                use_symm_p2p=use_symm_p2p,
                ep_tree_leaves=ep_leaves,
            )
            db_tree = diff_bits(y_ep_tree, y_ref_tree[lo_t:hi_t].contiguous())
            assert db_tree == 0, f"ep_tree_leaves={ep_leaves} (symm={use_symm_p2p}, r{rank}) diff_bits={db_tree}"
        del routed_tree_ref

    # 5. Additive shared_mlp_fn overlap (FP8 shared + ep_tree_leaves=8 + down_tp_tree_leaves=2)
    #    exact 0-ULP forward + backward gradient parity.
    gen_sh = torch.Generator(device=dev).manual_seed(54321)
    sg_base = torch.randn((I, H), generator=gen_sh, device=dev, dtype=torch.bfloat16) * 0.02
    su_base = torch.randn((I, H), generator=gen_sh, device=dev, dtype=torch.bfloat16) * 0.02
    sd_base = torch.randn((H, I), generator=gen_sh, device=dev, dtype=torch.bfloat16) * 0.02

    x_sh_ref = x_tree[lo_t:hi_t].detach().clone().requires_grad_(True)
    sg_ref = sg_base.detach().clone().requires_grad_(True)
    su_ref = su_base.detach().clone().requires_grad_(True)
    sd_ref = sd_base.detach().clone().requires_grad_(True)
    y_sh_only_ref = _Glm5SwiGLUMlpFn.apply(x_sh_ref, sg_ref, su_ref, sd_ref, True, True, 2)
    y_sh_only_ref.backward(dy_tree[lo_t:hi_t].contiguous())

    with torch.no_grad():
        y_routed_only = glm5_fp8_ep_all2all_moe(
            x_tree[lo_t:hi_t].contiguous(),
            w13_local_base,
            w2_local_base,
            w_tree[lo_t:hi_t].contiguous(),
            ids_tree[lo_t:hi_t].contiguous(),
            ep_group,
            use_ue8m0=True,
            use_symm_p2p=use_symm_p2p,
            ep_tree_leaves=8,
        )
        y_comb_ref = y_routed_only + y_sh_only_ref.detach()

    x_sh_ep = x_tree[lo_t:hi_t].detach().clone().requires_grad_(True)
    w13_sh_ep = w13_local_base.detach().clone().requires_grad_(True)
    w2_sh_ep = w2_local_base.detach().clone().requires_grad_(True)
    rw_sh_ep = w_tree[lo_t:hi_t].detach().clone().requires_grad_(True)
    sg_ep = sg_base.detach().clone().requires_grad_(True)
    su_ep = su_base.detach().clone().requires_grad_(True)
    sd_ep = sd_base.detach().clone().requires_grad_(True)

    y_sh_ep = glm5_fp8_ep_all2all_moe(
        x_sh_ep,
        w13_sh_ep,
        w2_sh_ep,
        rw_sh_ep,
        ids_tree[lo_t:hi_t].contiguous(),
        ep_group,
        use_ue8m0=True,
        use_symm_p2p=use_symm_p2p,
        shared_gate_w=sg_ep,
        shared_up_w=su_ep,
        shared_down_w=sd_ep,
        shared_use_fp8=True,
        ep_tree_leaves=8,
        shared_down_tp_tree_leaves=2,
    )
    assert diff_bits(y_sh_ep.detach(), y_comb_ref) == 0, f"shared overlap 0-ULP failed on r{rank}"
    y_sh_ep.backward(dy_tree[lo_t:hi_t].contiguous())
    assert sg_ep.grad is not None and su_ep.grad is not None and sd_ep.grad is not None
    assert x_sh_ep.grad is not None and w13_sh_ep.grad is not None and w2_sh_ep.grad is not None
    _assert_grad_close(f"shared_dw_sg[r{rank}]", sg_ep.grad, sg_ref.grad)
    _assert_grad_close(f"shared_dw_su[r{rank}]", su_ep.grad, su_ref.grad)
    _assert_grad_close(f"shared_dw_sd[r{rank}]", sd_ep.grad, sd_ref.grad)
    del x_sh_ep, w13_sh_ep, w2_sh_ep, rw_sh_ep, sg_ep, su_ep, sd_ep, y_sh_ep

    # 6. Frozen routed experts (not any(needs)) with trainable shared experts: routed bwd skipped!
    sg_frz = sg_base.detach().clone().requires_grad_(True)
    su_frz = su_base.detach().clone().requires_grad_(True)
    sd_frz = sd_base.detach().clone().requires_grad_(True)
    y_frz = glm5_fp8_ep_all2all_moe(
        x_tree[lo_t:hi_t].detach().contiguous(),
        w13_local_base.detach(),
        w2_local_base.detach(),
        w_tree[lo_t:hi_t].detach().contiguous(),
        ids_tree[lo_t:hi_t].contiguous(),
        ep_group,
        use_ue8m0=True,
        use_symm_p2p=use_symm_p2p,
        shared_gate_w=sg_frz,
        shared_up_w=su_frz,
        shared_down_w=sd_frz,
        shared_use_fp8=True,
        ep_tree_leaves=8,
        shared_down_tp_tree_leaves=2,
    )
    assert diff_bits(y_frz.detach(), y_comb_ref) == 0
    y_frz.backward(dy_tree[lo_t:hi_t].contiguous())
    assert sg_frz.grad is not None and su_frz.grad is not None and sd_frz.grad is not None
    _assert_grad_close(f"frozen_routed_dw_sg[r{rank}]", sg_frz.grad, sg_ref.grad)
    _assert_grad_close(f"frozen_routed_dw_su[r{rank}]", su_frz.grad, su_ref.grad)
    _assert_grad_close(f"frozen_routed_dw_sd[r{rank}]", sd_frz.grad, sd_ref.grad)
    del sg_frz, su_frz, sd_frz, y_frz, y_comb_ref, y_routed_only, y_sh_only_ref
    del x_sh_ref, sg_ref, su_ref, sd_ref, x_tree, dy_tree, w_tree, ids_tree

    if use_symm_p2p:
        # 7. Multi-wave (4-wave forced via temporary _STREAM_WAVE_MAX_SLOTS=1200) exact 0-ULP forward
        #    and warm comm-overlap backward across uniform, skewed_heavy_rank0, skewed_rank0_only,
        #    ep_tree_leaves in (2, 4, 8) (K=8 remote leaf reduce LPR=1/LPR=2 + fallback), and shared_mlp_fn.
        torch.cuda.empty_cache()
        orig_wave_slots = _ep_all2all._STREAM_WAVE_MAX_SLOTS
        _ep_all2all._STREAM_WAVE_MAX_SLOTS = 1200
        try:
            m_mw = 257
            lo_mw, hi_mw = rank * m_mw, (rank + 1) * m_mw
            gen_mw = torch.Generator(device=dev).manual_seed(202607)
            x_mw_full = torch.randn((2 * m_mw, H), generator=gen_mw, device=dev, dtype=torch.bfloat16) * 0.25
            dy_mw_full = torch.randn((2 * m_mw, H), generator=gen_mw, device=dev, dtype=torch.bfloat16) * 0.1
            with torch.no_grad():
                (w13_q_full, w13_s_full), (w2_q_full, w2_s_full) = fp8_moe_prepare_expert_weights(
                    w13_full, w2_full, use_ue8m0=True
                )
            for mw_idx, mw_mode in enumerate(("uniform", "skewed_heavy_rank0", "skewed_rank0_only")):
                w_mw_full, ids_mw_full = _make_routing(
                    2 * m_mw, E, K, E_local, mode=mw_mode, seed=202608 + mw_idx * 17, device=dev
                )
                with torch.no_grad():
                    routed_mw_ref = sm100_fp8_swiglu_moe_forward_routed(
                        x_mw_full, w13_q_full, w13_s_full, w2_q_full, w2_s_full, ids_mw_full,
                        use_ue8m0=True, mask_invalid=False,
                    ).view(-1, H)
                for ep_leaves in (2, 4, 8):
                    with torch.no_grad():
                        y_mw_ref = glm5_combine_k8_ep_tree(
                            routed_mw_ref, None, ids_mw_full, w_mw_full, num_experts=E, ep_tree_leaves=ep_leaves
                        )
                    # Run twice so pass 1 warms cold keys and pass 2 exercises multi-wave comm_overlap!
                    for _rep in range(2):
                        x_mw_ep = x_mw_full[lo_mw:hi_mw].detach().clone().requires_grad_(True)
                        w13_mw_ep = w13_local_base.detach().clone().requires_grad_(True)
                        w2_mw_ep = w2_local_base.detach().clone().requires_grad_(True)
                        rw_mw_ep = w_mw_full[lo_mw:hi_mw].detach().clone().requires_grad_(True)
                        y_mw_ep = glm5_fp8_ep_all2all_moe(
                            x_mw_ep,
                            w13_mw_ep,
                            w2_mw_ep,
                            rw_mw_ep,
                            ids_mw_full[lo_mw:hi_mw].contiguous(),
                            ep_group,
                            use_ue8m0=True,
                            use_symm_p2p=True,
                            shared_gate_w=sg_base if ep_leaves == 2 and mw_mode == "uniform" else None,
                            shared_up_w=su_base if ep_leaves == 2 and mw_mode == "uniform" else None,
                            shared_down_w=sd_base if ep_leaves == 2 and mw_mode == "uniform" else None,
                            shared_use_fp8=True,
                            ep_tree_leaves=ep_leaves,
                            shared_down_tp_tree_leaves=2,
                        )
                        if ep_leaves == 2 and mw_mode == "uniform":
                            with torch.no_grad():
                                y_sh_mw = _Glm5SwiGLUMlpFn.apply(
                                    x_mw_full[lo_mw:hi_mw].contiguous(), sg_base, su_base, sd_base, True, True, 2
                                )
                                ref_slice = y_mw_ref[lo_mw:hi_mw].contiguous() + y_sh_mw
                        else:
                            ref_slice = y_mw_ref[lo_mw:hi_mw].contiguous()
                        db_mw = diff_bits(y_mw_ep.detach(), ref_slice)
                        assert db_mw == 0, (
                            f"multiwave {mw_mode} ep_tree_leaves={ep_leaves} rep={_rep} r{rank} diff_bits={db_mw}"
                        )
                        if _rep == 1 and ep_leaves in (2, 4):
                            y_mw_ep.backward(dy_mw_full[lo_mw:hi_mw].contiguous())
                            assert x_mw_ep.grad is not None and torch.isfinite(x_mw_ep.grad).all()
                            assert w13_mw_ep.grad is not None and torch.isfinite(w13_mw_ep.grad).all()
                            assert w2_mw_ep.grad is not None and torch.isfinite(w2_mw_ep.grad).all()
                            assert rw_mw_ep.grad is not None and torch.isfinite(rw_mw_ep.grad).all()
                        del x_mw_ep, w13_mw_ep, w2_mw_ep, rw_mw_ep, y_mw_ep
                del routed_mw_ref
            del w13_q_full, w13_s_full, w2_q_full, w2_s_full

            # 8. End-to-end 2-GPU fp8_backward=True + FP8 dy pre-dispatch + FP8ExpertWeight wrapper test
            #    (cold pass + warm multi-wave comm-overlap pass + skewed_rank0_only empty recv rank).
            (w13_q_loc, w13_s_loc), (w2_q_loc, w2_s_loc) = fp8_moe_prepare_expert_weights(
                w13_local_base, w2_local_base, use_ue8m0=True
            )
            hook_calls: list[dict[str, object]] = []
            row_bytes_expected = _ep_all2all._fp8_packed_row_layout(H)[1]

            def _ref_fp8_moe_backward_dedup(
                x_uniq_box,
                dy_uniq_box,
                gate_up_weight,
                down_weight,
                cu,
                rows,
                inverse,
                sorted_scores,
                tok_bounds,
                recv_totals,
                *,
                n_recv_tok_buf,
                n_recv_slot_buf,
                ep_size,
                top_k,
                needs,
                dw13_acc=None,
                dw2_acc=None,
                overwrite_acc=False,
                dw13_dtype=torch.bfloat16,
                dw2_dtype=torch.bfloat16,
                wait_before_epi_ev=None,
                on_dscore_ready=None,
                on_dx_ready=None,
                hidden=None,
                x_uniq_prequant_packed=False,
                dy_uniq_prequant_packed=False,
                x_uniq_fp8=None,
                dy_uniq_fp8=None,
                overlap_dg_sms=0,
                overlap_dg_dw13_sms=0,
                dx_dtype=torch.bfloat16,
                use_ue8m0=True,
                precomputed_fc1_box=None,
                t_pad_cap_override=None,
                wt_cache=None,
                overlap_dg_dact_sms=0,
                overlap_x_col_before_dy=False,
            ):
                del x_uniq_fp8, dy_uniq_fp8, wt_cache, overlap_dg_dact_sms, overlap_x_col_before_dy
                if precomputed_fc1_box is not None:
                    precomputed_fc1_box[0] = None
                del t_pad_cap_override
                assert hidden == H
                assert x_uniq_prequant_packed is True
                assert dy_uniq_prequant_packed is True
                assert dx_dtype is torch.bfloat16
                assert use_ue8m0 is True
                x_u = x_uniq_box[0]
                dy_u = dy_uniq_box[0]
                assert x_u is not None and x_u.dtype is torch.uint8 and x_u.shape[1] == row_bytes_expected
                assert dy_u is not None and dy_u.dtype is torch.uint8 and dy_u.shape[1] == row_bytes_expected
                hook_calls.append(
                    {
                        "has_wait_ev": wait_before_epi_ev is not None,
                        "has_dx_cb": on_dx_ready is not None,
                        "has_dscore_cb": on_dscore_ready is not None,
                        "ovl_dg_sms": overlap_dg_sms,
                        "ovl_dg_dw13_sms": overlap_dg_dw13_sms,
                        "is_fp8_w": _ep_all2all._is_fp8_weight_wrapper(gate_up_weight),
                    }
                )
                if wait_before_epi_ev is not None:
                    torch.cuda.current_stream(dev).wait_event(wait_before_epi_ev)
                x_bf16 = _ep_all2all._dequant_packed_fp8_to_bf16(
                    x_u, recv_totals, n_recv_tok_buf=n_recv_tok_buf, hidden=H
                )
                dy_bf16 = _ep_all2all._dequant_packed_fp8_to_bf16(
                    dy_u, recv_totals, n_recv_tok_buf=n_recv_tok_buf, hidden=H
                )
                x_uniq_box[0] = None
                dy_uniq_box[0] = None
                w13_b = gate_up_weight.bf16_ref if hasattr(gate_up_weight, "bf16_ref") else gate_up_weight
                w2_b = down_weight.bf16_ref if hasattr(down_weight, "bf16_ref") else down_weight
                return _ep_all2all._stream_local_moe_backward_dedup(
                    [x_bf16],
                    [dy_bf16],
                    w13_b,
                    w2_b,
                    cu,
                    rows,
                    inverse,
                    sorted_scores,
                    tok_bounds,
                    recv_totals,
                    n_recv_tok_buf=n_recv_tok_buf,
                    n_recv_slot_buf=n_recv_slot_buf,
                    ep_size=ep_size,
                    top_k=top_k,
                    needs=needs,
                    dw13_acc=dw13_acc,
                    dw2_acc=dw2_acc,
                    overwrite_acc=overwrite_acc,
                    dw13_dtype=dw13_dtype,
                    dw2_dtype=dw2_dtype,
                    wait_before_epi_ev=None,
                    on_dscore_ready=on_dscore_ready,
                    on_dx_ready=on_dx_ready,
                )

            orig_fp8_bwd_fn = _ep_all2all._FP8_MOE_BWD_DEDUP_FN
            _ep_all2all._FP8_MOE_BWD_DEDUP_FN = _ref_fp8_moe_backward_dedup
            try:
                for bwd_mode in ("uniform", "skewed_rank0_only"):
                    w_fb_full, ids_fb_full = _make_routing(
                        2 * m_mw, E, K, E_local, mode=bwd_mode, seed=30303 + (0 if bwd_mode == "uniform" else 1), device=dev
                    )
                    dx_fb_ref, dw13_fb_ref, dw2_fb_ref, dr_fb_ref = sm100_swiglu_moe_backward(
                        x_mw_full, w13_full, w2_full, w_fb_full, dy_mw_full, ids_fb_full,
                        needs=(True, True, True, True),
                        dw13_dtype=torch.bfloat16,
                        dw2_dtype=torch.bfloat16,
                        direct_accumulation=True,
                    )
                    with torch.no_grad():
                        y_fb_ref = sm100_fp8_swiglu_moe_autograd(
                            x_mw_full, w13_full, w2_full, w_fb_full, ids_fb_full, use_ue8m0=True
                        )
                    # Run 2 iterations on uniform (cold pass + warm overlap pass) and 1 on skewed_rank0_only
                    n_reps = 2 if bwd_mode == "uniform" else 1
                    for rep in range(n_reps):
                        hook_calls.clear()
                        x_fb = x_mw_full[lo_mw:hi_mw].detach().clone().requires_grad_(True)
                        w13_wrap = _MockFp8ExpertWeight(
                            w13_q_loc, w13_s_loc, bf16_ref=w13_local_base
                        ).requires_grad_(True)
                        w2_wrap = _MockFp8ExpertWeight(
                            w2_q_loc, w2_s_loc, bf16_ref=w2_local_base
                        ).requires_grad_(True)
                        rw_fb = w_fb_full[lo_mw:hi_mw].detach().clone().requires_grad_(True)
                        y_fb = _ep_all2all.ep_all2all_moe(
                            x_fb,
                            w13_wrap,
                            w2_wrap,
                            rw_fb,
                            ids_fb_full[lo_mw:hi_mw].contiguous(),
                            ep_group=ep_group,
                            use_symm_p2p=True,
                            fp8_w8a8=True,
                            fp8_use_ue8m0=True,
                            fp8_backward=True,
                        )
                        db_fb = diff_bits(y_fb.detach(), y_fb_ref[lo_mw:hi_mw].contiguous())
                        assert db_fb == 0, f"fp8_backward wrapper {bwd_mode} rep={rep} r{rank} diff_bits={db_fb}"
                        y_fb.backward(dy_mw_full[lo_mw:hi_mw].contiguous())
                        assert x_fb.grad is not None and w13_wrap.grad is not None
                        assert w2_wrap.grad is not None and rw_fb.grad is not None
                        assert type(w13_wrap.grad) is torch.Tensor and w13_wrap.grad.dtype is torch.bfloat16
                        assert type(w2_wrap.grad) is torch.Tensor and w2_wrap.grad.dtype is torch.bfloat16
                        assert len(hook_calls) > 0
                        assert all(c["is_fp8_w"] for c in hook_calls)
                        if bwd_mode == "uniform" and rep == 1:
                            # Warm multi-wave overlap pass must wire events, callbacks, and SM budgets!
                            assert all(c["has_wait_ev"] and c["has_dx_cb"] and c["has_dscore_cb"] for c in hook_calls)
                            assert all(int(c["ovl_dg_sms"]) > 0 and int(c["ovl_dg_dw13_sms"]) > 0 for c in hook_calls)
                        # Both x and dy are E4M3-quantized -> cos>=0.995, rel_l2<=0.10 vs BF16 STE.
                        _assert_grad_close(
                            f"fp8bwd_{bwd_mode}_r{rep}_dx[r{rank}]",
                            x_fb.grad, dx_fb_ref[lo_mw:hi_mw].contiguous(), cos_min=0.995, rel_l2_max=0.10,
                        )
                        _assert_grad_close(
                            f"fp8bwd_{bwd_mode}_r{rep}_dw13[r{rank}]",
                            w13_wrap.grad, dw13_fb_ref[elo:ehi].contiguous(), cos_min=0.995, rel_l2_max=0.10,
                        )
                        _assert_grad_close(
                            f"fp8bwd_{bwd_mode}_r{rep}_dw2[r{rank}]",
                            w2_wrap.grad, dw2_fb_ref[elo:ehi].contiguous(), cos_min=0.995, rel_l2_max=0.10,
                        )
                        _assert_grad_close(
                            f"fp8bwd_{bwd_mode}_r{rep}_dr[r{rank}]",
                            rw_fb.grad, dr_fb_ref[lo_mw:hi_mw].contiguous(), cos_min=0.995, rel_l2_max=0.10,
                        )
                        del x_fb, w13_wrap, w2_wrap, rw_fb, y_fb
            finally:
                _ep_all2all._FP8_MOE_BWD_DEDUP_FN = orig_fp8_bwd_fn

            # 9. Real sm100_fp8_moe_backward_dedup end-to-end fc1-reuse verification under
            #    grad_ckpt=True (non-reentrant & reentrant), grad_ckpt=False, multi-wave,
            #    uniform, skewed, empty recv rank, and skew-overflow fallback (align == 128!).
            torch.cuda.empty_cache()
            E_c, E_loc_c, H_c, I_c, K_c, m_c = 16, 8, 1024, 512, 4, 256
            elo_c, ehi_c = rank * E_loc_c, (rank + 1) * E_loc_c
            lo_c, hi_c = rank * m_c, (rank + 1) * m_c
            gen_c = torch.Generator(device=dev).manual_seed(40404)
            w13_c_full = torch.randn((E_c, 2 * I_c, H_c), generator=gen_c, device=dev, dtype=torch.bfloat16) * 0.02
            w2_c_full = torch.randn((E_c, H_c, I_c), generator=gen_c, device=dev, dtype=torch.bfloat16) * 0.02
            x_c_full = torch.randn((2 * m_c, H_c), generator=gen_c, device=dev, dtype=torch.bfloat16) * 0.25
            dy_c_full = torch.randn((2 * m_c, H_c), generator=gen_c, device=dev, dtype=torch.bfloat16) * 0.1

            real_bwd_fn = _ep_all2all._get_fp8_moe_backward_dedup()
            spy_records: list[dict[str, object]] = []

            def _spy_real_fp8_bwd(*args, **kwargs):
                pbox = kwargs.get("precomputed_fc1_box")
                spy_records.append(
                    {
                        "has_pre_fc1": bool(pbox is not None and pbox[0] is not None),
                        "t_pad_override": kwargs.get("t_pad_cap_override"),
                        "has_wt_cache": kwargs.get("wt_cache") is not None,
                    }
                )
                return real_bwd_fn(*args, **kwargs)

            m_c = 384
            lo_c, hi_c = rank * m_c, (rank + 1) * m_c
            x_c_full = torch.randn((2 * m_c, H_c), generator=gen_c, device=dev, dtype=torch.bfloat16) * 0.25
            dy_c_full = torch.randn((2 * m_c, H_c), generator=gen_c, device=dev, dtype=torch.bfloat16) * 0.1
            # _STREAM_WAVE_MAX_SLOTS is total recv capacity across EP=2 ranks -> 1536/2 = 768 slots/rank/wave
            # (2 waves per rank, avg_per_expert = 768/8 = 96 > 72 -> exact align=128 fc1-reuse path!).
            _ep_all2all._STREAM_WAVE_MAX_SLOTS = 1536

            _ep_all2all._FP8_MOE_BWD_DEDUP_FN = _spy_real_fp8_bwd
            try:
                ckpt_cases = [
                    ("uniform_ckpt_nonreent", "uniform", "non_reentrant", False),
                    ("uniform_ckpt_reent", "uniform", "reentrant", False),
                    ("uniform_no_ckpt", "uniform", "none", False),
                    ("skewed_ckpt_nonreent", "skewed_heavy_rank0", "non_reentrant", False),
                    ("empty_recv_ckpt_nonreent", "skewed_rank0_only", "non_reentrant", False),
                    ("overflow_fallback_ckpt", "uniform", "non_reentrant", True),
                ]
                for c_idx, (cname, rmode, ckpt_mode, force_overflow) in enumerate(ckpt_cases):
                    w_c_full, ids_c_full = _make_routing(
                        2 * m_c, E_c, K_c, E_loc_c, mode=rmode, seed=50500 + c_idx * 13, device=dev
                    )
                    with torch.no_grad():
                        y_c_ref = sm100_fp8_swiglu_moe_autograd(
                            x_c_full, w13_c_full, w2_c_full, w_c_full, ids_c_full, use_ue8m0=True
                        )
                    dx_c_ref, dw13_c_ref, dw2_c_ref, dr_c_ref = sm100_swiglu_moe_backward(
                        x_c_full, w13_c_full, w2_c_full, w_c_full, dy_c_full, ids_c_full,
                        needs=(True, True, True, True),
                        dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16, direct_accumulation=True,
                    )

                    orig_cap_fn = _ep_all2all._compute_fc1_save_cap
                    if force_overflow:
                        # Force compact cap smaller than actual padded rows to exercise recompute fallback.
                        _ep_all2all._compute_fc1_save_cap = lambda *_a, **_kw: 128
                    try:
                        for rep in range(2):
                            spy_records.clear()
                            x_t = x_c_full[lo_c:hi_c].detach().clone().requires_grad_(True)
                            w13_t = w13_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                            w2_t = w2_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                            rw_t = w_c_full[lo_c:hi_c].detach().clone().requires_grad_(True)

                            def _fwd_c(xi, w13i, w2i, rwi):
                                return _ep_all2all.ep_all2all_moe(
                                    xi, w13i, w2i, rwi, ids_c_full[lo_c:hi_c].contiguous(),
                                    ep_group=ep_group, use_symm_p2p=True,
                                    fp8_w8a8=True, fp8_use_ue8m0=True, fp8_backward=True,
                                )

                            if ckpt_mode == "non_reentrant":
                                y_t = checkpoint(_fwd_c, x_t, w13_t, w2_t, rw_t, use_reentrant=False)
                            elif ckpt_mode == "reentrant":
                                y_t = checkpoint(_fwd_c, x_t, w13_t, w2_t, rw_t, use_reentrant=True)
                            else:
                                y_t = _fwd_c(x_t, w13_t, w2_t, rw_t)

                            # 0-ULP forward invariance MUST remain untouched in all modes!
                            db_c = diff_bits(y_t.detach(), y_c_ref[lo_c:hi_c].contiguous())
                            assert db_c == 0, f"{cname} rep={rep} r{rank} diff_bits={db_c}"

                            y_t.backward(dy_c_full[lo_c:hi_c].contiguous())
                            assert x_t.grad is not None and w13_t.grad is not None
                            assert w2_t.grad is not None and rw_t.grad is not None

                            if rep == 1:
                                assert len(spy_records) == 2, f"{cname} expected 2 waves, got {len(spy_records)}"
                                assert all(r["t_pad_override"] is not None for r in spy_records)
                                if ckpt_mode != "none" and not force_overflow:
                                    # Under grad_ckpt (non-reentrant & reentrant), fc1 MUST be reused on every wave!
                                    if rmode != "skewed_rank0_only" or rank == 0:
                                        assert all(r["has_pre_fc1"] for r in spy_records), (
                                            f"{cname} r{rank} expected fc1 reuse, got {spy_records}"
                                        )
                                else:
                                    # Under grad_ckpt=False (no multi-layer HBM bloat) or skew overflow, fallback cleanly!
                                    assert all(not r["has_pre_fc1"] for r in spy_records), (
                                        f"{cname} r{rank} expected no pre_fc1, got {spy_records}"
                                    )
                                _assert_grad_close(
                                    f"{cname}_dx[r{rank}]", x_t.grad, dx_c_ref[lo_c:hi_c].contiguous(),
                                    cos_min=0.997, rel_l2_max=0.07,
                                )
                                _assert_grad_close(
                                    f"{cname}_dw13[r{rank}]", w13_t.grad, dw13_c_ref[elo_c:ehi_c].contiguous(),
                                    cos_min=0.997, rel_l2_max=0.07,
                                )
                                _assert_grad_close(
                                    f"{cname}_dw2[r{rank}]", w2_t.grad, dw2_c_ref[elo_c:ehi_c].contiguous(),
                                    cos_min=0.997, rel_l2_max=0.07,
                                )
                                _assert_grad_close(
                                    f"{cname}_dr[r{rank}]", rw_t.grad, dr_c_ref[lo_c:hi_c].contiguous(),
                                    cos_min=0.997, rel_l2_max=0.075,
                                )
                            del x_t, w13_t, w2_t, rw_t, y_t
                    finally:
                        _ep_all2all._compute_fc1_save_cap = orig_cap_fn

                # 10. Anti-regression verification for R3 EP P2P optimizations:
                #     (a) 4-wave Pass-2 recompute P2P call reduction (36 -> 29 calls: 0 Pass-2 combines,
                #         4 1B dx combines, 1 fused droute) + 0-ULP forward + cos>=0.997 backward;
                #     (b) tiny gradient (1e-5) 1B dx combine anti-underflow parity;
                #     (c) post-MLP nonlinear op (silu(x + moe(h))) inside checkpoint MUST NOT elide Pass-2 output.
                _ep_all2all._STREAM_WAVE_MAX_SLOTS = 768  # 4 waves on m_c=384, K_c=4, EP=2
                w_r3_full, ids_r3_full = _make_routing(
                    2 * m_c, E_c, K_c, E_loc_c, mode="uniform", seed=60601, device=dev
                )
                with torch.no_grad():
                    y_r3_ref = sm100_fp8_swiglu_moe_autograd(
                        x_c_full, w13_c_full, w2_c_full, w_r3_full, ids_r3_full, use_ue8m0=True
                    )
                dx_r3_ref, dw13_r3_ref, dw2_r3_ref, dr_r3_ref = sm100_swiglu_moe_backward(
                    x_c_full, w13_c_full, w2_c_full, w_r3_full, dy_c_full, ids_r3_full,
                    needs=(True, True, True, True),
                    dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16, direct_accumulation=True,
                )
                p2p_events_r3: list[tuple[str, int, bool]] = []
                phase_r3 = ["pass1"]
                orig_p2p_launch = _ep_all2all._launch_p2p_stream_transfer

                def _spy_p2p_r3(ws, src, dst, sc, ss, rc, rs, *, row_bytes, src_idx=None, overlap_mode=False, record_admit=False):
                    p2p_events_r3.append((phase_r3[0], int(row_bytes), src_idx is not None))
                    return orig_p2p_launch(
                        ws, src, dst, sc, ss, rc, rs,
                        row_bytes=row_bytes, src_idx=src_idx, overlap_mode=overlap_mode, record_admit=record_admit,
                    )

                expected_x_rb = _ep_all2all._fp8_packed_row_layout(H_c)[1]
                expected_dx_rb = _ep_all2all._fp8_dx_packed_row_layout(H_c)[1]
                _ep_all2all._launch_p2p_stream_transfer = _spy_p2p_r3
                try:
                    # (a) 4-wave checkpoint(use_reentrant=False): 36 -> 29 P2P calls!
                    for rep in range(2):
                        p2p_events_r3.clear()
                        x_r3 = x_c_full[lo_c:hi_c].detach().clone().requires_grad_(True)
                        w13_r3 = w13_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                        w2_r3 = w2_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                        rw_r3 = w_r3_full[lo_c:hi_c].detach().clone().requires_grad_(True)

                        def _block_r3(xi, w13i, w2i, rwi):
                            return _ep_all2all.ep_all2all_moe(
                                xi, w13i, w2i, rwi, ids_r3_full[lo_c:hi_c].contiguous(),
                                ep_group=ep_group, use_symm_p2p=True,
                                fp8_w8a8=True, fp8_use_ue8m0=True, fp8_backward=True,
                            )

                        phase_r3[0] = "pass1"
                        y_r3 = checkpoint(_block_r3, x_r3, w13_r3, w2_r3, rw_r3, use_reentrant=False)
                        assert diff_bits(y_r3.detach(), y_r3_ref[lo_c:hi_c].contiguous()) == 0
                        phase_r3[0] = "pass2_bwd"
                        y_r3.backward(dy_c_full[lo_c:hi_c].contiguous())
                        if rep == 1:
                            p1_evts = [(rb, g) for ph, rb, g in p2p_events_r3 if ph == "pass1"]
                            p2_evts = [(rb, g) for ph, rb, g in p2p_events_r3 if ph == "pass2_bwd"]
                            # Pass 1: 4 waves x (meta 16B + x_fp8 + y_bf16) = 12 calls.
                            assert len(p1_evts) == 12, f"Expected 12 Pass-1 P2P calls, got {len(p1_evts)}: {p1_evts}"
                            # Pass 2 + Backward: 8 Pass-2 dispatch (0 combines!) + 4 dy + 4 1B dx + 1 fused droute = 17 calls!
                            assert len(p2_evts) == 17, f"Expected 17 Pass-2+Bwd P2P calls, got {len(p2_evts)}: {p2_evts}"
                            assert sum(1 for rb, _ in p2_evts if rb == H_c * 2) == 0, (
                                f"Unexpected BF16 P2P in Pass-2+Bwd: {p2_evts}"
                            )
                            assert p2_evts.count((expected_x_rb, True)) == 8, (
                                f"Expected 4 Pass-2 x_fp8 + 4 Bwd dy_fp8 gather calls: {p2_evts}"
                            )
                            assert p2_evts.count((expected_dx_rb, False)) == 4, (
                                f"Expected 4 1B dx non-gather P2P calls ({expected_dx_rb}B): {p2_evts}"
                            )
                            assert p2_evts.count((4, False)) == 1, (
                                f"Expected 1 fused droute P2P call, got {p2_evts}"
                            )
                            assert x_r3.grad is not None and w13_r3.grad is not None
                            assert w2_r3.grad is not None and rw_r3.grad is not None
                            _assert_grad_close(
                                f"r3_4wave_dx[r{rank}]", x_r3.grad, dx_r3_ref[lo_c:hi_c].contiguous(),
                                cos_min=0.997, rel_l2_max=0.07,
                            )
                            _assert_grad_close(
                                f"r3_4wave_dw13[r{rank}]", w13_r3.grad, dw13_r3_ref[elo_c:ehi_c].contiguous(),
                                cos_min=0.997, rel_l2_max=0.07,
                            )
                            _assert_grad_close(
                                f"r3_4wave_dw2[r{rank}]", w2_r3.grad, dw2_r3_ref[elo_c:ehi_c].contiguous(),
                                cos_min=0.997, rel_l2_max=0.07,
                            )
                            _assert_grad_close(
                                f"r3_4wave_dr[r{rank}]", rw_r3.grad, dr_r3_ref[lo_c:hi_c].contiguous(),
                                cos_min=0.997, rel_l2_max=0.075,
                            )
                        del x_r3, w13_r3, w2_r3, rw_r3, y_r3

                    # (b) Tiny upstream gradient (1e-5) anti-underflow check for 1B dx combine.
                    x_tiny = x_c_full[lo_c:hi_c].detach().clone().requires_grad_(True)
                    w13_tiny = w13_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                    w2_tiny = w2_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                    rw_tiny = w_r3_full[lo_c:hi_c].detach().clone().requires_grad_(True)
                    y_tiny = checkpoint(
                        lambda xi, w13i, w2i, rwi: _ep_all2all.ep_all2all_moe(
                            xi, w13i, w2i, rwi, ids_r3_full[lo_c:hi_c].contiguous(),
                            ep_group=ep_group, use_symm_p2p=True,
                            fp8_w8a8=True, fp8_use_ue8m0=True, fp8_backward=True,
                        ),
                        x_tiny, w13_tiny, w2_tiny, rw_tiny, use_reentrant=False,
                    )
                    y_tiny.backward((dy_c_full[lo_c:hi_c] * 1e-5).contiguous())
                    assert x_tiny.grad is not None
                    _assert_grad_close(
                        f"r3_tiny_dx[r{rank}]",
                        x_tiny.grad.float(),
                        (dx_r3_ref[lo_c:hi_c] * 1e-5).float().contiguous(),
                        cos_min=0.997,
                        rel_l2_max=0.07,
                    )
                    del x_tiny, w13_tiny, w2_tiny, rw_tiny, y_tiny

                    # (c) Post-MLP nonlinear op inside checkpoint: Pass-2 MUST NOT elide output!
                    _ep_all2all._STREAM_WAVE_MAX_SLOTS = 1536  # 2 waves
                    p2p_events_r3.clear()
                    x_nl = x_c_full[lo_c:hi_c].detach().clone().requires_grad_(True)
                    w13_nl = w13_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                    w2_nl = w2_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                    rw_nl = w_r3_full[lo_c:hi_c].detach().clone().requires_grad_(True)
                    phase_r3[0] = "pass1"
                    y_nl = checkpoint(
                        lambda xi, w13i, w2i, rwi: torch.nn.functional.silu(
                            xi + _ep_all2all.ep_all2all_moe(
                                xi, w13i, w2i, rwi, ids_r3_full[lo_c:hi_c].contiguous(),
                                ep_group=ep_group, use_symm_p2p=True,
                                fp8_w8a8=True, fp8_use_ue8m0=True, fp8_backward=True,
                            )
                        ),
                        x_nl, w13_nl, w2_nl, rw_nl, use_reentrant=False,
                    )
                    y_nl_ref = torch.nn.functional.silu(x_c_full[lo_c:hi_c] + y_r3_ref[lo_c:hi_c])
                    assert diff_bits(y_nl.detach(), y_nl_ref.contiguous()) == 0
                    phase_r3[0] = "pass2_bwd"
                    y_nl.backward(dy_c_full[lo_c:hi_c].contiguous())
                    p2_nl_evts = [rb for ph, rb, _ in p2p_events_r3 if ph == "pass2_bwd"]
                    # Must include the 2 BF16 Pass-2 combine P2P calls so silu's backward gets real y!
                    assert p2_nl_evts.count(H_c * 2) == 2, (
                        f"Post-MLP silu must keep Pass-2 BF16 combines, got {p2_nl_evts}"
                    )
                    # Reference gradient through silu(x + y) using BF16 STE dy_post = d(silu)/dz * dy!
                    z_ref = (x_c_full + y_r3_ref).detach().clone().requires_grad_(True)
                    torch.nn.functional.silu(z_ref).backward(dy_c_full)
                    assert z_ref.grad is not None
                    dy_post_full = z_ref.grad.detach().to(torch.bfloat16).contiguous()
                    dx_nl_ref, dw13_nl_ref, dw2_nl_ref, dr_nl_ref = sm100_swiglu_moe_backward(
                        x_c_full, w13_c_full, w2_c_full, w_r3_full, dy_post_full, ids_r3_full,
                        needs=(True, True, True, True),
                        dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16, direct_accumulation=True,
                    )
                    assert x_nl.grad is not None and w13_nl.grad is not None
                    assert w2_nl.grad is not None and rw_nl.grad is not None
                    _assert_grad_close(
                        f"r3_post_silu_dx[r{rank}]",
                        x_nl.grad,
                        (dx_nl_ref[lo_c:hi_c] + dy_post_full[lo_c:hi_c]).contiguous(),
                        cos_min=0.997,
                        rel_l2_max=0.07,
                    )
                    _assert_grad_close(
                        f"r3_post_silu_dw13[r{rank}]",
                        w13_nl.grad,
                        dw13_nl_ref[elo_c:ehi_c].contiguous(),
                        cos_min=0.997,
                        rel_l2_max=0.07,
                    )
                    _assert_grad_close(
                        f"r3_post_silu_dw2[r{rank}]",
                        w2_nl.grad,
                        dw2_nl_ref[elo_c:ehi_c].contiguous(),
                        cos_min=0.997,
                        rel_l2_max=0.07,
                    )
                    _assert_grad_close(
                        f"r3_post_silu_dr[r{rank}]",
                        rw_nl.grad,
                        dr_nl_ref[lo_c:hi_c].contiguous(),
                        cos_min=0.997,
                        rel_l2_max=0.075,
                    )
                    del x_nl, w13_nl, w2_nl, rw_nl, y_nl, z_ref, dy_post_full

                    # (d) R5 4-wave remote-leaf-combine (K=8, ep_tree_leaves=2 -> leaves_per_rank=1)
                    #     verifying 29 P2P calls/L, pooled alias_gu_in_out2 + a1_pool_box across all 4 waves,
                    #     NCCL-safe SM budgets (overlapped W2 = ovl_dg_sms [102 on EP=8 B200], admitted <= 124),
                    #     nanosleep backoff, exact 0-ULP forward vs EP=1, and cos>=0.997 backward.
                    m_d, K_d = 320, 8
                    lo_d, hi_d = rank * m_d, (rank + 1) * m_d
                    x_d_full = x_c_full[: 2 * m_d].contiguous()
                    dy_d_full = dy_c_full[: 2 * m_d].contiguous()
                    w_4w_full, ids_4w_full = _make_routing(
                        2 * m_d, E_c, K_d, E_loc_c, mode="uniform", seed=60609, device=dev
                    )
                    with torch.no_grad():
                        (w13_fp8_4w, w13_s_4w), (w2_fp8_4w, w2_s_4w) = fp8_moe_prepare_expert_weights(
                            w13_c_full, w2_c_full, use_ue8m0=True
                        )
                        routed_4w_ref = sm100_fp8_swiglu_moe_forward_routed(
                            x_d_full, w13_fp8_4w, w13_s_4w, w2_fp8_4w, w2_s_4w, ids_4w_full,
                            use_ue8m0=True, mask_invalid=False,
                        ).view(-1, H_c)
                        y_4w_ref = glm5_combine_k8_ep_tree(
                            routed_4w_ref, None, ids_4w_full, w_4w_full, num_experts=E_c, ep_tree_leaves=2
                        )
                        del w13_fp8_4w, w13_s_4w, w2_fp8_4w, w2_s_4w, routed_4w_ref
                    dx_4w_ref, dw13_4w_ref, dw2_4w_ref, dr_4w_ref = sm100_swiglu_moe_backward(
                        x_d_full, w13_c_full, w2_c_full, w_4w_full, dy_d_full, ids_4w_full,
                        needs=(True, True, True, True),
                        dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16, direct_accumulation=True,
                    )
                    n_sms_dev = int(_ep_all2all.sm_count(dev))
                    expected_ovl_ep2 = _ep_all2all._compute_overlap_dg_sms(2, dev, expected_x_rb)
                    assert not hasattr(_ep_all2all, "_compute_admitted_overlap_dg_sms")
                    if n_sms_dev == 148:
                        assert _ep_all2all._compute_overlap_dg_sms(8, dev, 6336) == 118
                        assert _ep_all2all._compute_overlap_dg_sms(8, dev, 12288) == 102

                    fwd_wave_sms_r5: list[tuple[str, int, int, bool, bool]] = []
                    orig_local_fwd = _ep_all2all._stream_local_moe_forward_sorted

                    def _spy_local_fwd_r5(*args, **kwargs):
                        fwd_wave_sms_r5.append(
                            (
                                phase_r3[0],
                                int(kwargs.get("overlap_dg_sms", 0)),
                                int(kwargs.get("overlap_dg_w2_sms", 0)),
                                kwargs.get("a1_pool_box") is not None,
                                kwargs.get("wait_before_w2_ev") is None,
                            )
                        )
                        return orig_local_fwd(*args, **kwargs)

                    _ep_all2all._STREAM_WAVE_MAX_SLOTS = 1280  # exact 4 waves on m_d=320, K_d=8, EP=2 (align=128)
                    _ep_all2all._stream_local_moe_forward_sorted = _spy_local_fwd_r5
                    try:
                        for rep in range(2):
                            p2p_events_r3.clear()
                            fwd_wave_sms_r5.clear()
                            x_4w = x_d_full[lo_d:hi_d].detach().clone().requires_grad_(True)
                            w13_4w = w13_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                            w2_4w = w2_c_full[elo_c:ehi_c].detach().clone().requires_grad_(True)
                            rw_4w = w_4w_full[lo_d:hi_d].detach().clone().requires_grad_(True)

                            def _block_4w(xi, w13i, w2i, rwi):
                                return glm5_fp8_ep_all2all_moe(
                                    xi, w13i, w2i, rwi, ids_4w_full[lo_d:hi_d].contiguous(),
                                    ep_group, use_ue8m0=True, use_symm_p2p=True, ep_tree_leaves=2,
                                )

                            phase_r3[0] = "pass1"
                            y_4w = checkpoint(_block_4w, x_4w, w13_4w, w2_4w, rw_4w, use_reentrant=False)
                            assert diff_bits(y_4w.detach(), y_4w_ref[lo_d:hi_d].contiguous()) == 0
                            phase_r3[0] = "pass2_bwd"
                            y_4w.backward(dy_d_full[lo_d:hi_d].contiguous())
                            if rep == 1:
                                p1_4w = [(rb, g) for ph, rb, g in p2p_events_r3 if ph == "pass1"]
                                p2_4w = [(rb, g) for ph, rb, g in p2p_events_r3 if ph == "pass2_bwd"]
                                # Pass 1: 4 waves x (meta + x_fp8 + y_leaf) = 12 calls!
                                assert len(p1_4w) == 12, f"Expected 12 Pass-1 P2P calls (4w), got {len(p1_4w)}: {p1_4w}"
                                # Pass 2 + Bwd: 8 Pass-2 disp (0 combines) + 4 dy + 4 1B dx + 1 droute = 17 calls (29 total)!
                                assert len(p2_4w) == 17, f"Expected 17 Pass-2+Bwd P2P calls (4w), got {len(p2_4w)}: {p2_4w}"
                                assert p2_4w.count((expected_dx_rb, False)) == 4
                                assert p2_4w.count((4, False)) == 1
                                # Verify NCCL-safe SM budgets and pooled alias_gu_in_out2 + a1_pool_box on all 4 waves!
                                p1_sms = [row[1:] for row in fwd_wave_sms_r5 if row[0] == "pass1"]
                                p2_sms = [row[1:] for row in fwd_wave_sms_r5 if row[0] == "pass2_bwd"]
                                assert len(p1_sms) == 4 and len(p2_sms) == 4, (
                                    f"Expected 4 Pass-1 and 4 Pass-2 waves, got {p1_sms} / {p2_sms}"
                                )
                                for w_i in range(4):
                                    w13_s, w2_s, has_a1_pool, no_w2_wait = p1_sms[w_i]
                                    exp_w2_s = 0 if w_i in (0, 3) else expected_ovl_ep2
                                    assert w13_s == expected_ovl_ep2, f"w{w_i} w13_s={w13_s} != {expected_ovl_ep2}"
                                    assert w2_s == exp_w2_s, f"w{w_i} w2_s={w2_s} != {exp_w2_s}"
                                    assert has_a1_pool and no_w2_wait
                                for w_i in range(3):
                                    assert p2_sms[w_i][:2] == (expected_ovl_ep2, 0)
                                assert p2_sms[3][:2] == (0, 0)
                                assert x_4w.grad is not None and w13_4w.grad is not None
                                assert w2_4w.grad is not None and rw_4w.grad is not None
                                _assert_grad_close(
                                    f"r5_4wave_dx[r{rank}]", x_4w.grad, dx_4w_ref[lo_d:hi_d].contiguous(),
                                    cos_min=0.997, rel_l2_max=0.07,
                                )
                                _assert_grad_close(
                                    f"r5_4wave_dw13[r{rank}]", w13_4w.grad, dw13_4w_ref[elo_c:ehi_c].contiguous(),
                                    cos_min=0.997, rel_l2_max=0.07,
                                )
                                _assert_grad_close(
                                    f"r5_4wave_dw2[r{rank}]", w2_4w.grad, dw2_4w_ref[elo_c:ehi_c].contiguous(),
                                    cos_min=0.997, rel_l2_max=0.07,
                                )
                                _assert_grad_close(
                                    f"r5_4wave_dr[r{rank}]", rw_4w.grad, dr_4w_ref[lo_d:hi_d].contiguous(),
                                    cos_min=0.997, rel_l2_max=0.075,
                                )
                            del x_4w, w13_4w, w2_4w, rw_4w, y_4w
                    finally:
                        _ep_all2all._stream_local_moe_forward_sorted = orig_local_fwd
                    del x_d_full, dy_d_full, w_4w_full, ids_4w_full, y_4w_ref
                    del dx_4w_ref, dw13_4w_ref, dw2_4w_ref, dr_4w_ref
                finally:
                    _ep_all2all._launch_p2p_stream_transfer = orig_p2p_launch
            finally:
                _ep_all2all._FP8_MOE_BWD_DEDUP_FN = orig_fp8_bwd_fn
        finally:
            _ep_all2all._STREAM_WAVE_MAX_SLOTS = orig_wave_slots

    dist.barrier(group=ep_group)


@pytest.mark.trainer
@pytest.mark.contract
def test_dist_p2p_vmm_attrs_cleanup_and_asymmetric_failure_non_deadlock_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard CUDA Driver VMM attribute enums (102/103), cleanup device/u64 flags, and Phase-1/3 non-deadlock."""
    import ast
    import contextlib
    import ctypes
    import socket
    import textwrap
    import threading
    from types import SimpleNamespace

    import invariant_kernel.kernels.common.dist_p2p as dp

    # 1. Exact CUDA Driver attribute enum values from cuda.h (NOT 113!).
    assert dp._VMM_ATTR_VMM_SUPPORTED == 102
    assert dp._VMM_ATTR_POSIX_FD_SUPPORTED == 103

    class _BlockingMockStore:
        """Minimal thread-safe blocking TCPStore stub with short timeout to catch deadlocks fast."""

        def __init__(self, timeout_s: float = 2.0) -> None:
            self._timeout_s = timeout_s
            self._cv = threading.Condition()
            self._kv: dict[str, bytes] = {}
            self.set_keys: list[str] = []
            self.get_keys: list[str] = []

        def set(self, key: str, val: bytes) -> None:
            with self._cv:
                self._kv[key] = bytes(val)
                self.set_keys.append(key)
                self._cv.notify_all()

        def get(self, key: str) -> bytes:
            with self._cv:
                self.get_keys.append(key)
                if not self._cv.wait_for(lambda: key in self._kv, timeout=self._timeout_s):
                    raise TimeoutError(f"Mock TCPStore deadlock waiting for key {key!r}")
                return self._kv[key]

    # 2. Phase-1 asymmetric failure: rank 0 passes VMM/POSIX-FD probe (102 & 103), rank 1 fails.
    #    _collective_all_ok MUST run BEFORE any store.set/store.get -> zero hang and zero store touches!
    for fail_attr in (102, 103):
        store_p1 = _BlockingMockStore(timeout_s=2.0)
        barrier_p1 = threading.Barrier(2, timeout=2.0)
        shared_flags: list[bool] = [True, True]
        attrs_probed: dict[int, list[int]] = {0: [], 1: []}
        results_p1: dict[int, tuple[object, object]] = {}
        errors_p1: list[BaseException] = []
        tls = threading.local()

        class _FakeLibCudaP1:
            def cuDeviceGetAttribute(self, out_ptr, attr: int, _dev_idx: int) -> int:
                r = tls.rank
                attrs_probed[r].append(int(attr))
                val = 0 if (r == 1 and int(attr) == fail_attr) else 1
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_int))[0] = val
                return 0

            def cuDeviceGetUuid(self, out_ptr, _dev_idx: int) -> int:
                buf = ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_ubyte * 16)).contents
                for i in range(16):
                    buf[i] = (tls.rank + 1) * 16 + i
                return 0

            def cuMemGetAllocationGranularity(self, out_ptr, _prop_ptr, _opt: int) -> int:
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_size_t))[0] = 2 * 1024 * 1024
                return 0

        def _fake_all_ok_p1(_pg, _dev, local_ok: bool) -> bool:
            shared_flags[tls.rank] = bool(local_ok)
            barrier_p1.wait()
            res = all(shared_flags)
            barrier_p1.wait()
            return res

        monkeypatch.setattr(dp, "_get_libcuda", lambda: _FakeLibCudaP1())
        monkeypatch.setattr(dp, "_collective_all_ok", _fake_all_ok_p1)
        monkeypatch.setattr(torch.cuda, "device", lambda _dev: contextlib.nullcontext())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: None)
        monkeypatch.setattr(dp.dist, "get_rank", lambda _pg: tls.rank)
        monkeypatch.setattr(dp.dist, "get_global_rank", lambda _pg, r: int(r))
        monkeypatch.setattr(
            dp.dist,
            "distributed_c10d",
            SimpleNamespace(_get_process_group_store=lambda _pg: store_p1),
        )

        def _worker_p1(rank: int) -> None:
            tls.rank = rank
            try:
                results_p1[rank] = dp._PosixVmmSymmHandle.create(
                    pg="mock_pg",
                    device=torch.device("cuda", 0),
                    alloc_bytes=4096,
                    world_size=2,
                    group_key="ep",
                    tag="test",
                    generation=0,
                )
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors_p1.append(exc)

        threads = [threading.Thread(target=_worker_p1, args=(r,)) for r in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3.0)
            assert not t.is_alive(), f"Phase-1 worker hung for fail_attr={fail_attr}"
        assert not errors_p1, f"Phase-1 errors: {errors_p1}"
        assert results_p1 == {0: (None, None), 1: (None, None)}
        assert attrs_probed[0] == [102, 103]
        assert attrs_probed[1] == [102, 103]
        assert store_p1.set_keys == [] and store_p1.get_keys == []

    # 3. Phase-3 asymmetric failure: rank 0 fails socket.bind() before publishing sock token.
    #    Rank 0 MUST publish empty sentinel b"" so rank 1 unblocks immediately and returns None!
    store_p3 = _BlockingMockStore(timeout_s=2.0)
    orig_socket_cls = socket.socket
    connect_called: list[bool] = []

    class _FailBindSocket:
        def __init__(self, *_a, **_kw) -> None:
            self.closed = False

        def settimeout(self, _t: float) -> None:
            pass

        def bind(self, _addr: str) -> None:
            raise OSError("simulated bind failure")

        def connect(self, _addr: str) -> None:
            connect_called.append(True)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(dp.socket, "socket", _FailBindSocket)
    res_p3: dict[int, list[int] | None] = {}
    errs_p3: list[BaseException] = []

    def _worker_p3(rank: int) -> None:
        try:
            res_p3[rank] = dp._exchange_vmm_fds_star(
                store_p3, "invrl_vmm/0/ep/test/0", rank, 2, local_fd=10 + rank
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errs_p3.append(exc)

    t_p3 = [threading.Thread(target=_worker_p3, args=(r,)) for r in (0, 1)]
    for t in t_p3:
        t.start()
    for t in t_p3:
        t.join(timeout=3.0)
        assert not t.is_alive(), "Phase-3 _exchange_vmm_fds_star hung on rank-0 bind failure"
    monkeypatch.setattr(dp.socket, "socket", orig_socket_cls)
    assert not errs_p3, f"Phase-3 errors: {errs_p3}"
    assert res_p3 == {0: None, 1: None}
    assert store_p3._kv.get("invrl_vmm/0/ep/test/0/sock") == b""
    assert not connect_called

    # 4. _PosixVmmSymmHandle.close() enters torch.cuda.device(self.device) and releases VAs & handles;
    #    64-bit flags in cuMemCreate/Export/AddressReserve/Map use ctypes.c_uint64(0).
    entered_devs: list[torch.device] = []

    @contextlib.contextmanager
    def _track_device(dev: torch.device):
        entered_devs.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "device", _track_device)
    driver_calls: list[tuple[str, int]] = []

    class _TrackCleanupLib:
        def cuMemUnmap(self, va, _sz) -> int:
            assert len(entered_devs) == 1
            driver_calls.append(("unmap", int(va.value)))
            return 0

        def cuMemAddressFree(self, va, _sz) -> int:
            assert len(entered_devs) == 1
            driver_calls.append(("free", int(va.value)))
            return 0

        def cuMemRelease(self, h) -> int:
            assert len(entered_devs) == 1
            driver_calls.append(("release", int(h.value)))
            return 0

    hdl = object.__new__(dp._PosixVmmSymmHandle)
    hdl._closed = False
    hdl._libcuda = _TrackCleanupLib()
    hdl.device = torch.device("cuda", 0)
    hdl.vmm_bytes = 2 * 1024 * 1024
    hdl._peer_u8 = ()
    hdl._vas = [0x1000, 0x2000]
    hdl._handles = [11, 22]
    hdl._dlpack_pins = ["pin"]
    hdl.close()
    assert entered_devs == [torch.device("cuda", 0)]
    assert driver_calls == [
        ("unmap", 0x1000),
        ("free", 0x1000),
        ("unmap", 0x2000),
        ("free", 0x2000),
        ("release", 11),
        ("release", 22),
    ]
    assert hdl._vas == [] and hdl._handles == [] and hdl._dlpack_pins == []

    create_tree = ast.parse(textwrap.dedent(inspect.getsource(dp._PosixVmmSymmHandle.create)))
    u64_flag_calls = {"cuMemCreate", "cuMemExportToShareableHandle", "cuMemAddressReserve", "cuMemMap"}
    checked_calls: set[str] = set()
    for node in ast.walk(create_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in u64_flag_calls:
            checked_calls.add(node.func.attr)
            assert node.args, f"{node.func.attr} missing args"
            assert ast.unparse(node.args[-1]) == "ctypes.c_uint64(0)", (
                f"{node.func.attr} must pass ctypes.c_uint64(0) for 64-bit flags, got {ast.unparse(node.args[-1])}"
            )
    assert checked_calls == u64_flag_calls


@pytest.mark.gpu
@pytest.mark.sm100
def test_ep_quant_pack_dy_1e12_fwd_1e4_and_dx_nonfinite_guard_sm100() -> None:
    """Verify EP backward dy 1e-12 floor, Pass-1 fwd 1e-4 invariance, and 1x64 INT8 dx non-finite guard."""
    if not (torch.cuda.is_available() and is_sm100(torch.device("cuda"))):
        pytest.skip("SM100 CUDA required")
    from types import SimpleNamespace

    device = torch.device("cuda")
    torch.manual_seed(808)
    hidden = 512
    a1_s_cols, row_bytes_fp8, row_i32_fp8 = _ep_all2all._fp8_packed_row_layout(hidden)
    ws = SimpleNamespace(dummy_u8=torch.empty((1,), dtype=torch.uint8, device=device))

    def _cos_tiny(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(
            torch.nn.functional.cosine_similarity(
                a.double().reshape(-1), b.double().reshape(-1), dim=0, eps=1e-300
            ).item()
        )

    # 1. Local packed FP8 row quantizer: Pass-1 forward stays 1e-4 (0x69=105); backward dy uses 1e-12.
    m_rows = 32
    recv_totals = torch.tensor([m_rows, m_rows], dtype=torch.int32, device=device)
    for mag in (1e-8, 1e-9):
        src = (torch.randn((m_rows, hidden), dtype=torch.float32, device=device) * mag).to(torch.bfloat16)
        # Test both SM100 CuTe fast path (32B-aligned) and Triton fallback path (offset +16B -> non-32B-aligned).
        src_pad = torch.empty((m_rows + 1, hidden), dtype=torch.bfloat16, device=device)
        src_pad_unaligned = src_pad.view(-1)[8 : 8 + m_rows * hidden].view(m_rows, hidden)
        src_pad_unaligned.copy_(src)
        assert (src_pad_unaligned.data_ptr() % 32) != 0

        for label, src_in in (("cute", src), ("triton", src_pad_unaligned)):
            dst_fwd = torch.empty((m_rows, row_bytes_fp8), dtype=torch.uint8, device=device)
            _ep_all2all._quant_pack_local_fp8_rows(
                ws,
                src_in,
                dst_fwd,
                m_w=m_rows,
                hidden=hidden,
                row_bytes_fp8=row_bytes_fp8,
                row_i32_fp8=row_i32_fp8,
                a1_s_cols_fp8=a1_s_cols,
                cold_sync=False,
                is_capturing=False,
            )
            sc_fwd = dst_fwd[:, hidden : hidden + a1_s_cols * 4].view(torch.int32)
            assert torch.equal(sc_fwd, torch.full_like(sc_fwd, 0x69696969)), (
                f"{label} Pass-1 fwd floor drifted at mag={mag}: {sc_fwd[:2]}"
            )

            dst_bwd = torch.empty((m_rows, row_bytes_fp8), dtype=torch.uint8, device=device)
            _ep_all2all._quant_pack_local_fp8_rows(
                ws,
                src_in,
                dst_bwd,
                m_w=m_rows,
                hidden=hidden,
                row_bytes_fp8=row_bytes_fp8,
                row_i32_fp8=row_i32_fp8,
                a1_s_cols_fp8=a1_s_cols,
                cold_sync=False,
                is_capturing=False,
                amax_floor=_ep_all2all._FP8_EP_BWD_AMAX_FLOOR,
            )
            sc_bwd = dst_bwd[:, hidden : hidden + a1_s_cols * 4].view(torch.int32)
            assert ((sc_bwd & 0xFF) < 105).all(), f"{label} bwd scale stayed at 1e-4 floor!"
            deq_bwd = _ep_all2all._dequant_packed_fp8_to_bf16(
                dst_bwd, recv_totals, n_recv_tok_buf=m_rows, hidden=hidden
            )
            assert torch.isfinite(deq_bwd).all() and deq_bwd.abs().max().item() > 0.0
            cos_v = _cos_tiny(deq_bwd, src_in)
            assert cos_v >= 0.995, f"{label} EP bwd dy tiny mag={mag} cos={cos_v:.6f}"

    # 2. _fp8_ep_quant_pack_dx_active_kernel + _combine_home_dx_dedup_fp8 finite & non-finite guards.
    n_dx = 8
    dx_in = torch.zeros((n_dx, hidden), dtype=torch.bfloat16, device=device)
    dx_in[0] = (torch.randn((hidden,), device=device) * 0.1).to(torch.bfloat16)
    dx_in[1] = (torch.randn((hidden,), device=device) * 1e-8).to(torch.bfloat16)
    dx_in[2] = (torch.randn((hidden,), device=device) * 1e-9).to(torch.bfloat16)
    dx_in[3] = (torch.randn((hidden,), device=device) * 1e-32).to(torch.bfloat16)
    dx_in[4].zero_()
    dx_in[5].fill_(1e-37)
    dx_in[6] = (torch.randn((hidden,), device=device) * 0.1).to(torch.bfloat16)
    dx_in[6, 0] = float("inf")
    dx_in[6, 1] = float("-inf")
    dx_in[7] = (torch.randn((hidden,), device=device) * 0.1).to(torch.bfloat16)
    dx_in[7, 0] = float("nan")
    dx_in[7, 64:128].zero_()
    dx_in[7, 65] = float("nan")

    rt_dx = torch.tensor([n_dx, n_dx], dtype=torch.int32, device=device)
    dx_packed = _ep_all2all._quant_pack_dx_fp8_active(
        dx_in, rt_dx, n_recv_tok_buf=n_dx, hidden=hidden
    )
    tok_inv = torch.arange(n_dx, dtype=torch.int32, device=device).unsqueeze(1).contiguous()
    dx_out = torch.empty((n_dx, hidden), dtype=torch.bfloat16, device=device)
    _ep_all2all._combine_home_dx_dedup_fp8(
        dx_packed, tok_inv, dx_out, m_wi=n_dx, hidden=hidden, ep_size=1
    )

    # Normal & tiny finite rows (down to raw_f32 > 1e-35) stay accurate and finite.
    for r_i in (0, 1, 2, 3):
        assert torch.isfinite(dx_out[r_i]).all(), f"finite row {r_i} became non-finite!"
        assert dx_out[r_i].abs().max().item() > 0.0, f"finite row {r_i} flushed to 0!"
        cos_v = _cos_tiny(dx_out[r_i], dx_in[r_i])
        assert cos_v >= 0.999, f"1x64 INT8 dx row {r_i} cos={cos_v:.6f}"
    # Zero and sub-1e-35 finite rows map cleanly to exact 0 with zero NaNs.
    for r_i in (4, 5):
        assert torch.isfinite(dx_out[r_i]).all() and torch.equal(
            dx_out[r_i], torch.zeros_like(dx_out[r_i])
        )
    # Inf block propagates signed +-Inf with ZERO 0*Inf->NaN; clean sibling blocks stay finite!
    assert torch.isinf(dx_out[6, :64]).all() and not torch.isnan(dx_out[6, :64]).any()
    assert dx_out[6, 0].item() == float("inf") and dx_out[6, 1].item() == float("-inf")
    assert torch.isfinite(dx_out[6, 64:]).all()
    assert _cos_tiny(dx_out[6, 64:], dx_in[6, 64:]) >= 0.999
    # NaN blocks (both mixed-finite and mixed-zero) propagate NaN (NEVER silently zeroed!); clean blocks stay finite!
    assert torch.isnan(dx_out[7, :64]).all()
    assert torch.isnan(dx_out[7, 64:128]).all()
    assert torch.isfinite(dx_out[7, 128:]).all()
    assert _cos_tiny(dx_out[7, 128:], dx_in[7, 128:]) >= 0.999


def _has_sm100_cuda() -> bool:
    return bool(torch.cuda.is_available() and is_sm100(torch.device("cuda")))


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.skipif(not _has_sm100_cuda(), reason="SM100 CUDA required")
def test_ep_unsaved_bwd_uses_actual_recv_tpad_cap_and_matches_saved_sm100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unsaved/ring-wrapped FP8 EP backward derives tight ``t_pad_cap_override`` and matches saved grads."""
    dev = torch.device("cuda")
    ep_size = 8
    local_experts = 8
    hidden = 1024
    inter = 512
    top_k = 8
    m_local = 128
    m_wave_total = m_local * ep_size  # 1024 tokens across EP=8
    n_recv_tok_buf = m_wave_total  # 1024
    n_recv_slot_buf = m_wave_total * top_k  # 8192 worst-case buffer

    # Construct an EP=8-sharded wave with 256 active unique tokens x 4 local slots = 1024 actual slots
    # (counts=[129]*6 + [125]*2 -> exact_end_row=1792). Note that _fp8_padded_rows_bound(n_tok=256)=1280
    # < exact_end_row=1792 <= expected_tight_cap=2048 < n_recv_slot_buf=8192 < worst_case_cap=9216,
    # proving recv_totals[1] (slots, NOT recv_totals[0] tokens) is read and tightly bounds allocation.
    n_tok = 256
    actual_slots = 1024
    counts = [129, 129, 129, 129, 129, 129, 125, 125]
    assert sum(counts) == actual_slots
    exact_end_row = sum(((c + 127) // 128) * 128 for c in counts)
    expected_tight_cap = _ep_all2all._fp8_padded_rows_bound(actual_slots, local_experts, 128)
    wrong_tok_cap = _ep_all2all._fp8_padded_rows_bound(n_tok, local_experts, 128)
    worst_case_cap = _ep_all2all._fp8_padded_rows_bound(n_recv_slot_buf, local_experts, 128)
    assert wrong_tok_cap < exact_end_row <= expected_tight_cap < n_recv_slot_buf < worst_case_cap

    gen_cpu = torch.Generator().manual_seed(9091)
    orig_tok = torch.arange(n_tok, dtype=torch.int32).repeat_interleave(actual_slots // n_tok)
    eid_flat = torch.tensor([e for e, c in enumerate(counts) for _ in range(c)], dtype=torch.int32)
    orig_eid = eid_flat[torch.randperm(actual_slots, generator=gen_cpu)]
    orig_score = torch.rand((actual_slots,), generator=gen_cpu, dtype=torch.float32) * 0.25 + 0.05
    perm = torch.argsort(orig_eid, stable=True)

    cu_list = [0]
    for c in counts:
        cu_list.append(cu_list[-1] + c)
    cu = torch.tensor(cu_list, dtype=torch.int32, device=dev)
    rows = torch.zeros((n_recv_slot_buf,), dtype=torch.int32)
    rows[:actual_slots] = orig_tok[perm]
    rows = rows.to(dev)
    sorted_scores = torch.zeros((n_recv_slot_buf,), dtype=torch.float32)
    sorted_scores[:actual_slots] = orig_score[perm]
    sorted_scores = sorted_scores.to(dev)
    inverse = torch.full((n_recv_slot_buf,), -1, dtype=torch.int32)
    inverse[perm] = torch.arange(actual_slots, dtype=torch.int32)
    inverse = inverse.to(dev)
    tok_bounds = torch.zeros((n_recv_tok_buf, 2), dtype=torch.int32)
    tok_bounds[:n_tok, 0] = torch.arange(n_tok, dtype=torch.int32) * (actual_slots // n_tok)
    tok_bounds[:n_tok, 1] = tok_bounds[:n_tok, 0] + (actual_slots // n_tok)
    tok_bounds = tok_bounds.to(dev)

    gen_gpu = torch.Generator(device=dev).manual_seed(9092)
    x_uniq = torch.randn((n_recv_tok_buf, hidden), generator=gen_gpu, device=dev, dtype=torch.bfloat16) * 0.25
    dy_uniq_bf16 = torch.randn((n_recv_tok_buf, hidden), generator=gen_gpu, device=dev, dtype=torch.bfloat16) * 0.1
    w13 = torch.randn((local_experts, 2 * inter, hidden), generator=gen_gpu, device=dev, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn((local_experts, hidden, inter), generator=gen_gpu, device=dev, dtype=torch.bfloat16) * 0.02
    grad_output = torch.randn((m_local, hidden), generator=gen_gpu, device=dev, dtype=torch.bfloat16) * 0.1

    meta_buf = torch.zeros((8 * ep_size + 2,), dtype=torch.int32, device=dev)
    meta_buf[8 * ep_size + 0] = n_tok
    meta_buf[8 * ep_size + 1] = actual_slots
    send_tok_ids = torch.arange(m_local, dtype=torch.int32, device=dev)
    inv_perm = torch.zeros((m_local * top_k,), dtype=torch.int32, device=dev)
    tok_inv_perm = torch.full((m_local, ep_size), -1, dtype=torch.int32, device=dev)

    ws = object.__new__(_ep_all2all._SymmEPWorkspace)
    ws.ep_size = ep_size
    ws.rank = 0
    ws.device = dev
    ws.ensure_mode = lambda _m: None  # type: ignore[method-assign]
    ws.cold_bwd_fp8_synced = True
    ws.comm_stream = None
    ws.comm_start_ev = None
    ws.comm_done_ev = None
    ws.comm_ev_pool = []
    ws.admit_dev = None
    ws.dummy_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)
    ws.bwd_meta_host_ring = None
    ws.bwd_meta_events = []
    ws.bwd_meta_gens = []
    ws.bwd_meta_ring_cursor = 0
    ws.bwd_meta_gen_counter = 0

    a1_s_cols_bwd, row_bytes_fp8_bwd, row_i32_fp8_bwd = _ep_all2all._fp8_packed_row_layout(hidden)
    dy_fp8_ref_uniq = torch.empty((n_recv_tok_buf, row_bytes_fp8_bwd), dtype=torch.uint8, device=dev)
    _ep_all2all._quant_pack_local_fp8_rows(
        ws,
        dy_uniq_bf16,
        dy_fp8_ref_uniq,
        m_w=n_recv_tok_buf,
        hidden=hidden,
        row_bytes_fp8=row_bytes_fp8_bwd,
        row_i32_fp8=row_i32_fp8_bwd,
        a1_s_cols_fp8=a1_s_cols_bwd,
        cold_sync=False,
        is_capturing=False,
        amax_floor=_ep_all2all._FP8_EP_BWD_AMAX_FLOOR,
    )

    real_bwd_fn = _ep_all2all._get_fp8_moe_backward_dedup()
    spy_calls: list[dict[str, object]] = []

    def _spy_bwd(*args, **kwargs):
        orig_on_dx = kwargs.get("on_dx_ready")
        orig_on_dscore = kwargs.get("on_dscore_ready")
        rec: dict[str, object] = {
            "t_pad_cap_override": kwargs.get("t_pad_cap_override"),
            "has_pre_fc1": bool(
                kwargs.get("precomputed_fc1_box") is not None and kwargs["precomputed_fc1_box"][0] is not None
            ),
            "dx_uniq": None,
            "dscore_sorted": None,
        }
        if orig_on_dx is not None:
            def _wrap_dx(dx_u_t: torch.Tensor) -> None:
                rec["dx_uniq"] = dx_u_t.detach().clone()
                orig_on_dx(dx_u_t)

            kwargs["on_dx_ready"] = _wrap_dx
        if orig_on_dscore is not None:
            def _wrap_dscore(ds_t: torch.Tensor) -> None:
                rec["dscore_sorted"] = ds_t.detach().clone()
                orig_on_dscore(ds_t)

            kwargs["on_dscore_ready"] = _wrap_dscore
        dx_u, dw13_o, dw2_o, ds_o = real_bwd_fn(*args, **kwargs)
        if dx_u is not None:
            rec["dx_uniq"] = dx_u.detach().clone()
        if ds_o is not None:
            rec["dscore_sorted"] = ds_o.detach().clone()
        rec["dw13"] = None if dw13_o is None else dw13_o.detach().clone()
        rec["dw2"] = None if dw2_o is None else dw2_o.detach().clone()
        spy_calls.append(rec)
        return dx_u, dw13_o, dw2_o, ds_o

    def _mock_p2p(
        _ws,
        _src,
        dst,
        _sc,
        _ss,
        _rc,
        _rs,
        *,
        row_bytes,
        src_idx=None,
        overlap_mode=False,
        record_admit=False,
    ):
        del _ws, _src, _sc, _ss, _rc, _rs, src_idx, overlap_mode, record_admit
        if int(row_bytes) == row_bytes_fp8_bwd:
            dy_fp8_ref_uniq.record_stream(torch.cuda.current_stream(dev))
            dst.copy_(dy_fp8_ref_uniq)
        else:
            dst.zero_()
        return None

    def _mock_dispatch_wave(*_args, **_kwargs):
        return (
            x_uniq,
            torch.empty((1, 4), dtype=torch.int32, device=dev),
            meta_buf,
            meta_buf[8 * ep_size : 8 * ep_size + 2],
            send_tok_ids,
            meta_buf[0 * ep_size : 1 * ep_size],
            meta_buf[2 * ep_size : 3 * ep_size],
            meta_buf[1 * ep_size : 2 * ep_size],
            meta_buf[3 * ep_size : 4 * ep_size],
            meta_buf[4 * ep_size : 5 * ep_size],
            meta_buf[5 * ep_size : 6 * ep_size],
            meta_buf[6 * ep_size : 7 * ep_size],
            meta_buf[7 * ep_size : 8 * ep_size],
            inv_perm,
            tok_inv_perm,
            n_recv_tok_buf,
            n_recv_slot_buf,
            -1,
        )

    monkeypatch.setattr(_ep_all2all, "_FP8_MOE_BWD_DEDUP_FN", _spy_bwd)
    monkeypatch.setattr(_ep_all2all, "_launch_p2p_stream_transfer", _mock_p2p)
    monkeypatch.setattr(_ep_all2all, "_can_use_direct_quack_dedup", lambda *_a, **_kw: True)
    monkeypatch.setattr(_ep_all2all, "_stream_dedup_dispatch_wave", _mock_dispatch_wave)
    monkeypatch.setattr(
        _ep_all2all,
        "_stream_sort_recv_slots",
        lambda *_a, **_kw: (cu, rows, inverse, sorted_scores, tok_bounds),
    )

    def _make_wave(
        fc1_save_arg: torch.Tensor | None,
        fc1_end_arg: torch.Tensor | None,
        *,
        mbuf: torch.Tensor = meta_buf,
        cu_arg: torch.Tensor = cu,
    ) -> list[tuple[object, ...]]:
        return [
            (
                0,
                m_local,
                m_wave_total,
                True,
                n_recv_tok_buf,
                n_recv_slot_buf,
                -1,
                x_uniq,
                inverse,
                (cu_arg, rows, sorted_scores, tok_bounds),
                mbuf,
                send_tok_ids,
                inv_perm,
                tok_inv_perm,
                fc1_save_arg,
                fc1_end_arg,
            )
        ]

    bwd_common = dict(
        m_local=m_local,
        top_k=top_k,
        hidden=hidden,
        weights_shape=(m_local, top_k),
        weights_dtype=torch.float32,
        hidden_shape=(m_local, hidden),
        needs=(True, True, True, True),
        fp8_backward=True,
        fp8_use_ue8m0=True,
    )

    # 1. Reference saved-wave backward with valid async fc1_end_w token -> exact_end_row.
    view0, ev0, tok_saved = ws.alloc_bwd_meta_slot()
    view0[0] = exact_end_row
    ev0.record(torch.cuda.current_stream(dev))
    _ep_all2all._p2p_stream_backward_waves(
        ws,
        grad_output,
        w13,
        w2,
        saved_waves=_make_wave(None, tok_saved),
        recompute_inputs=None,
        **bwd_common,
    )
    assert len(spy_calls) == 1
    ref_rec = spy_calls[-1]
    assert ref_rec["t_pad_cap_override"] == exact_end_row

    # 2. Unsaved save_x_uniq=False recompute path (saved_waves=None, fc1_end_w=None, actual_recv_slot=-1):
    #    must resolve tight t_pad_cap_override from recv_totals[1] and match saved grads!
    dummy_x = torch.zeros((m_local, hidden), dtype=torch.bfloat16, device=dev)
    dummy_w = torch.zeros((m_local, top_k), dtype=torch.float32, device=dev)
    dummy_ids = torch.zeros((m_local, top_k), dtype=torch.int32, device=dev)
    _ep_all2all._p2p_stream_backward_waves(
        ws,
        grad_output,
        w13,
        w2,
        saved_waves=None,
        recompute_inputs=(dummy_x, dummy_w, dummy_ids, (m_local,) * ep_size),
        **bwd_common,
    )
    assert len(spy_calls) == 2
    unsaved_rec = spy_calls[-1]
    assert unsaved_rec["t_pad_cap_override"] == expected_tight_cap
    assert int(unsaved_rec["t_pad_cap_override"]) < n_recv_slot_buf  # type: ignore[arg-type]

    # 3. Pipelined overlap path (comm_stream != None) with ring-wrapped stale fc1_end_w + dummy fc1_save:
    #    must reject stale fc1_save (has_pre_fc1=False), resolve tight t_pad_cap_override, and match saved grads!
    for _ in range(1024):
        ws.alloc_bwd_meta_slot()
    assert ws.resolve_bwd_meta_end(tok_saved) is None
    ws.comm_stream = torch.cuda.Stream(device=dev)
    ws.comm_start_ev = torch.cuda.Event()
    ws.comm_done_ev = torch.cuda.Event()
    dummy_fc1_save = torch.zeros((expected_tight_cap, 2 * inter), dtype=torch.bfloat16, device=dev)
    _ep_all2all._p2p_stream_backward_waves(
        ws,
        grad_output,
        w13,
        w2,
        saved_waves=_make_wave(dummy_fc1_save, tok_saved),
        recompute_inputs=None,
        **bwd_common,
    )
    assert len(spy_calls) == 3
    ovl_rec = spy_calls[-1]
    assert ovl_rec["t_pad_cap_override"] == expected_tight_cap
    assert ovl_rec["has_pre_fc1"] is False

    for label, cand in (("unsaved_recompute", unsaved_rec), ("pipelined_ring_wrap", ovl_rec)):
        assert isinstance(ref_rec["dx_uniq"], torch.Tensor) and isinstance(cand["dx_uniq"], torch.Tensor)
        assert isinstance(ref_rec["dw13"], torch.Tensor) and isinstance(cand["dw13"], torch.Tensor)
        assert isinstance(ref_rec["dw2"], torch.Tensor) and isinstance(cand["dw2"], torch.Tensor)
        assert isinstance(ref_rec["dscore_sorted"], torch.Tensor) and isinstance(cand["dscore_sorted"], torch.Tensor)
        _assert_grad_close(f"{label}_dx_uniq", cand["dx_uniq"][:n_tok], ref_rec["dx_uniq"][:n_tok], cos_min=0.9999, rel_l2_max=0.01)
        _assert_grad_close(f"{label}_dw13", cand["dw13"], ref_rec["dw13"], cos_min=0.9999, rel_l2_max=0.01)
        _assert_grad_close(f"{label}_dw2", cand["dw2"], ref_rec["dw2"], cos_min=0.9999, rel_l2_max=0.01)
        _assert_grad_close(
            f"{label}_dscore",
            cand["dscore_sorted"][:actual_slots],
            ref_rec["dscore_sorted"][:actual_slots],
            cos_min=0.9999,
            rel_l2_max=0.01,
        )

    # 4. Unsaved empty-recv wave (recv_totals=[0, 0], fc1_end_w=None, actual_recv_slot=-1):
    #    must resolve t_pad_cap_override == 0 and take the zero-work fast path cleanly.
    ws.comm_stream = None
    meta_buf_empty = torch.zeros((8 * ep_size + 2,), dtype=torch.int32, device=dev)
    cu_empty = torch.zeros((local_experts + 1,), dtype=torch.int32, device=dev)
    _ep_all2all._p2p_stream_backward_waves(
        ws,
        grad_output,
        w13,
        w2,
        saved_waves=_make_wave(None, None, mbuf=meta_buf_empty, cu_arg=cu_empty),
        recompute_inputs=None,
        **bwd_common,
    )
    assert len(spy_calls) == 4
    empty_rec = spy_calls[-1]
    assert empty_rec["t_pad_cap_override"] == 0
    for key in ("dx_uniq", "dw13", "dw2", "dscore_sorted"):
        t_val = empty_rec[key]
        assert isinstance(t_val, torch.Tensor) and torch.equal(t_val, torch.zeros_like(t_val))


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_glm5_fp8_ep2_symm_p2p_0ulp_and_backward_sm100() -> None:
    if not (has_sm100_multi_gpu(2) and _sm100_moe._HAS_QUACK_SM100):
        pytest.skip("Requires 2x SM100 GPUs and QuACK")
    run_nccl_mp(_glm5_fp8_ep2_worker, 2, True, timeout_s=240)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_glm5_fp8_ep2_nccl_fallback_0ulp_and_backward_sm100() -> None:
    if not (has_sm100_multi_gpu(2) and _sm100_moe._HAS_QUACK_SM100):
        pytest.skip("Requires 2x SM100 GPUs and QuACK")
    run_nccl_mp(_glm5_fp8_ep2_worker, 2, False, timeout_s=240)
