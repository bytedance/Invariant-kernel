# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 0-ULP, P==D==F, 320K int64, and CUDA Graph tests for Qwen3.5 scalar gate."""
from __future__ import annotations

import pytest
import torch

from _shared.cuda import require_sm100
from _shared.numerics import (
    assert_cuda_graph_changed_input_0ulp,
    assert_zero_host_sync,
)
from invariant_kernel.kernels.qwen35 import moe as q35_moe
from invariant_kernel.kernels.qwen35 import moe_cute as q35_cute

SKIP_REASON_SM100 = "Qwen3.5 SM100 scalar gate tests require SM100/B200"


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.view(torch.uint16) != b.view(torch.uint16)).sum().item())


def _triton_ref_scalar_gate(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.shape[0], 1), dtype=torch.bfloat16, device=x.device)
    q35_moe._run_scalar_gate_triton_into(x, w, out)
    return out


def test_qwen35_scalar_gate_sm100_schedule_and_validation_contracts() -> None:
    """CPU contract: SM100 schedule tables, validation guards, and moe_cute fusion wiring."""
    import inspect

    for fuse_mul, table in (
        (False, q35_moe._SCALAR_GATE_SM100_SCHEDULE),
        (True, q35_moe._SCALAR_GATE_MUL_SM100_SCHEDULE),
    ):
        assert table[-1][0] >= q35_moe.QWEN35_MOE_STRUCTURAL_MAX_TOKENS
        prev = 0
        for m_max, (warps, bm, bk, stages, prefetch, epi_batch, _cs) in table:
            assert m_max > prev
            prev = m_max
            assert bm in (1, 2, 4, 8, 16, 32, 64)
            assert q35_moe.QWEN35_MOE_HIDDEN_SIZE % bk == 0 and bk % 16 == 0
            assert stages >= 1 and warps >= (1 if bm <= 8 else bm // 16)
            assert epi_batch >= 1
            if prefetch:
                assert fuse_mul and stages == 1 and warps > (1 if bm <= 8 else bm // 16)
        for m in (1, 8, 16, 32, 64, 96, 128, 256, 512, 513, 1024, 2048, 2049, 4096, 327680):
            cfg = q35_moe._select_scalar_gate_sm100_cfg(m, fuse_mul=fuse_mul)
            assert len(cfg) == 7

    # Validation guards reject wrong shapes/dtypes/CPU tensors cleanly on CPU.
    x_cpu = torch.zeros((4, 2048), dtype=torch.bfloat16)
    w_cpu = torch.zeros((1, 2048), dtype=torch.bfloat16)
    s_cpu = torch.zeros((4, 2048), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="CUDA"):
        q35_moe.qwen35_fused_scalar_gate_mul_into(x_cpu, w_cpu, s_cpu, s_cpu)
    with pytest.raises(RuntimeError, match="BF16"):
        q35_moe.qwen35_fused_scalar_gate_mul_into(
            x_cpu.float(), w_cpu, s_cpu, s_cpu
        )
    with pytest.raises(RuntimeError, match="shared"):
        q35_moe.qwen35_fused_scalar_gate_mul_into(
            x_cpu, w_cpu, torch.zeros((3, 2048), dtype=torch.bfloat16), s_cpu
        )

    # Confirm canonical Qwen3.5 MoE wires shared_forward onto fused scalar_gate_mul_into.
    cute_src = inspect.getsource(q35_cute._qwen35_canonical_moe_parts_impl)
    assert "qwen35_fused_scalar_gate_mul_into(" in cute_src


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_scalar_gate_exhaustive_bf16_sigmoid_0ulp() -> None:
    """Verify exact 0-ULP match against Triton over all 65,536 BF16 accumulator values."""
    require_sm100(SKIP_REASON_SM100)
    all_u16 = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.uint16)
    x = torch.zeros((65536, 2048), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = all_u16.view(torch.bfloat16)
    w = torch.zeros((1, 2048), dtype=torch.bfloat16, device="cuda")
    w[0, 0] = 1.0

    ref = _triton_ref_scalar_gate(x, w)
    cand = torch.empty_like(ref)
    q35_moe.qwen35_fused_scalar_gate_into(x, w, cand)
    torch.cuda.synchronize()
    assert _diff_bits(cand, ref) == 0


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_scalar_gate_and_fused_mul_0ulp_pdf_and_adversarial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0-ULP vs Triton+ATen, P==D==F across M, native SM100 dispatch, and cancellations."""
    require_sm100(SKIP_REASON_SM100)
    torch.manual_seed(3501)
    w = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda")

    # 1. Cross-M exact parity against Triton + ATen reference (out-of-place & in-place).
    test_ms = (
        0,
        1,
        2,
        7,
        8,
        15,
        16,
        17,
        31,
        32,
        33,
        64,
        96,
        128,
        193,
        256,
        257,
        512,
        513,
        1024,
        1025,
        2048,
        2049,
        4096,
        8193,
    )
    for m in test_ms:
        x = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda")
        shared = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda")
        if m == 16:
            # Exercise non-FTZ BF16 subnormals, signed zeros, and extremes.
            shared[0, :64] = torch.tensor(
                [0.0, -0.0, 1e-40, -1e-40, 1e-38, -1e-38, 65504.0, -65504.0] * 8,
                dtype=torch.bfloat16,
                device="cuda",
            )
        ref_sc = _triton_ref_scalar_gate(x, w)
        ref_mul = shared * ref_sc

        # Ensure native SM100 CuTe executes (never silently falling back to Triton).
        with monkeypatch.context() as mp:
            mp.setattr(
                q35_moe,
                "_run_scalar_gate_triton_into",
                lambda *a, **kw: (_ for _ in ()).throw(
                    AssertionError("unexpected Triton fallback on SM100")
                ),
            )
            cand_sc = torch.empty((m, 1), dtype=torch.bfloat16, device="cuda")
            q35_moe.qwen35_fused_scalar_gate_into(x, w, cand_sc)
            cand_oop = q35_moe.qwen35_fused_scalar_gate_mul(x, w, shared)
            cand_ip = shared.clone()
            q35_moe.qwen35_fused_scalar_gate_mul_into(x, w, cand_ip, cand_ip)

        torch.cuda.synchronize()
        assert _diff_bits(cand_sc, ref_sc) == 0, f"scalar_gate mismatch at M={m}"
        assert _diff_bits(cand_oop, ref_mul) == 0, f"fused_mul oop mismatch at M={m}"
        assert _diff_bits(cand_ip, ref_mul) == 0, f"fused_mul inplace mismatch at M={m}"

    # 2. P == D == F batch-invariance across schedule buckets (M=1 vs 32 vs 256 vs 4096).
    x_full = torch.randn((4096, 2048), dtype=torch.bfloat16, device="cuda")
    sh_full = torch.randn((4096, 2048), dtype=torch.bfloat16, device="cuda")
    sc_4096 = torch.empty((4096, 1), dtype=torch.bfloat16, device="cuda")
    q35_moe.qwen35_fused_scalar_gate_into(x_full, w, sc_4096)
    mul_4096 = q35_moe.qwen35_fused_scalar_gate_mul(x_full, w, sh_full)
    for m_sub in (1, 32, 256, 1024):
        sc_sub = torch.empty((m_sub, 1), dtype=torch.bfloat16, device="cuda")
        q35_moe.qwen35_fused_scalar_gate_into(x_full[:m_sub].contiguous(), w, sc_sub)
        mul_sub = q35_moe.qwen35_fused_scalar_gate_mul(
            x_full[:m_sub].contiguous(), w, sh_full[:m_sub].contiguous()
        )
        torch.cuda.synchronize()
        assert _diff_bits(sc_sub, sc_4096[:m_sub]) == 0, f"P==D==F scalar mismatch M={m_sub}"
        assert _diff_bits(mul_sub, mul_4096[:m_sub]) == 0, f"P==D==F mul mismatch M={m_sub}"

    # 3. Adversarial K-reduction cancellation order preservation across K=2048.
    rows = []
    for dist in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536):
        row = torch.full((2048,), 1e-4, dtype=torch.bfloat16, device="cuda")
        row[0] = 65504.0
        row[dist] = -65504.0
        rows.append(row)
    x_adv = torch.stack(rows)
    sh_adv = torch.randn_like(x_adv)
    for w_adv in (torch.ones((1, 2048), dtype=torch.bfloat16, device="cuda"), w):
        ref_sc = _triton_ref_scalar_gate(x_adv, w_adv)
        ref_mul = sh_adv * ref_sc
        cand_sc = torch.empty_like(ref_sc)
        q35_moe.qwen35_fused_scalar_gate_into(x_adv, w_adv, cand_sc)
        cand_mul = q35_moe.qwen35_fused_scalar_gate_mul(x_adv, w_adv, sh_adv)
        torch.cuda.synchronize()
        assert _diff_bits(cand_sc, ref_sc) == 0
        assert _diff_bits(cand_mul, ref_mul) == 0


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_scalar_gate_zero_host_sync_and_cudagraph_0ulp() -> None:
    """Verify zero host sync and changed-input CUDA Graph 0-ULP across all schedule buckets."""
    require_sm100(SKIP_REASON_SM100)
    gen = torch.Generator(device="cuda").manual_seed(3502)

    for m in (1, 32, 1024, 4096):
        x_a = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda", generator=gen)
        w_a = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda", generator=gen)
        s_a = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda", generator=gen)
        x_b = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda", generator=gen)
        w_b = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda", generator=gen)
        s_b = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda", generator=gen)

        def _sc_wrapper(x_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
            out = torch.empty((x_in.shape[0], 1), dtype=torch.bfloat16, device=x_in.device)
            q35_moe.qwen35_fused_scalar_gate_into(x_in, w_in, out)
            return out

        def _ip_wrapper(
            x_in: torch.Tensor, w_in: torch.Tensor, s_in: torch.Tensor
        ) -> torch.Tensor:
            buf = s_in.clone()
            q35_moe.qwen35_fused_scalar_gate_mul_into(x_in, w_in, buf, buf)
            return buf

        assert_zero_host_sync(_sc_wrapper, x_a, w_a)
        assert_zero_host_sync(q35_moe.qwen35_fused_scalar_gate_mul, x_a, w_a, s_a)
        assert_zero_host_sync(_ip_wrapper, x_a, w_a, s_a)

        assert_cuda_graph_changed_input_0ulp(
            _sc_wrapper,
            (x_a, w_a),
            (x_b, w_b),
            label=f"qwen35_scalar_gate_m{m}",
        )
        assert_cuda_graph_changed_input_0ulp(
            q35_moe.qwen35_fused_scalar_gate_mul,
            (x_a, w_a, s_a),
            (x_b, w_b, s_b),
            label=f"qwen35_scalar_gate_mul_oop_m{m}",
        )
        assert_cuda_graph_changed_input_0ulp(
            _ip_wrapper,
            (x_a, w_a, s_a),
            (x_b, w_b, s_b),
            label=f"qwen35_scalar_gate_mul_ip_m{m}",
        )


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_scalar_gate_int64_327680_addressing() -> None:
    """Verify 64-bit row addressing at 320K tokens (327,680) without int32 overflow."""
    require_sm100(SKIP_REASON_SM100)
    torch.manual_seed(3503)
    m = 327680
    x = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda")
    shared = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda")

    ref_head_sc = _triton_ref_scalar_gate(x[:64].contiguous(), w)
    ref_tail_sc = _triton_ref_scalar_gate(x[-64:].contiguous(), w)
    ref_head_mul = shared[:64].contiguous() * ref_head_sc
    ref_tail_mul = shared[-64:].contiguous() * ref_tail_sc

    cand_sc = torch.empty((m, 1), dtype=torch.bfloat16, device="cuda")
    q35_moe.qwen35_fused_scalar_gate_into(x, w, cand_sc)
    q35_moe.qwen35_fused_scalar_gate_mul_into(x, w, shared, shared)
    torch.cuda.synchronize()

    assert _diff_bits(cand_sc[:64], ref_head_sc) == 0
    assert _diff_bits(cand_sc[-64:], ref_tail_sc) == 0
    assert _diff_bits(shared[:64], ref_head_mul) == 0
    assert _diff_bits(shared[-64:], ref_tail_mul) == 0
    del x, w, shared, cand_sc
    torch.cuda.empty_cache()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_complete_moe_rollout_vs_training_0ulp_and_vjp() -> None:
    """Verify rollout (aux stream) == training (forward & with_state) at 0-ULP + valid VJP."""
    require_sm100(SKIP_REASON_SM100)
    from invariant_kernel.integrations.transformers.moe_backward import (
        dispatch_qwen_moe_vjp,
    )

    torch.manual_seed(3504)
    scale = 0.02
    router = (torch.randn((256, 2048), dtype=torch.bfloat16, device="cuda") * scale).contiguous()
    w13 = (torch.randn((256, 1024, 2048), dtype=torch.bfloat16, device="cuda") * scale).contiguous()
    w2 = (torch.randn((256, 2048, 512), dtype=torch.bfloat16, device="cuda") * scale).contiguous()
    sg = (torch.randn((512, 2048), dtype=torch.bfloat16, device="cuda") * scale).contiguous()
    su = (torch.randn((512, 2048), dtype=torch.bfloat16, device="cuda") * scale).contiguous()
    sd = (torch.randn((2048, 512), dtype=torch.bfloat16, device="cuda") * scale).contiguous()
    sc_w = (torch.randn((1, 2048), dtype=torch.bfloat16, device="cuda") * scale).contiguous()

    x_big = (torch.randn((256, 2048), dtype=torch.bfloat16, device="cuda") * 0.5).contiguous()
    aux_stream = torch.cuda.Stream()

    # Rollout parts (aux stream) vs training forward vs training forward_with_state.
    routed_r, shared_r, _, _, _ = q35_cute.qwen35_canonical_moe_parts(
        x_big, router, w13, w2, sg, su, sd, sc_w, shared_expert_stream=aux_stream
    )
    out_rollout = routed_r + shared_r
    out_train, _, _, _ = q35_cute.qwen35_canonical_moe_forward(
        x_big, router, w13, w2, sg, su, sd, sc_w
    )
    out_state, _, _, ids, state = q35_cute.qwen35_canonical_moe_forward_with_state(
        x_big, router, w13, w2, sg, su, sd, sc_w
    )
    torch.cuda.synchronize()
    assert _diff_bits(out_rollout, out_train) == 0
    assert _diff_bits(out_state, out_train) == 0

    # P == D == F batch-invariance: M=1 and M=32 slices match M=256 bit-for-bit.
    for m_sub in (1, 32):
        routed_s, shared_s, _, _, _ = q35_cute.qwen35_canonical_moe_parts(
            x_big[:m_sub].contiguous(),
            router,
            w13,
            w2,
            sg,
            su,
            sd,
            sc_w,
            shared_expert_stream=aux_stream,
        )
        torch.cuda.synchronize()
        assert _diff_bits(routed_s + shared_s, out_train[:m_sub]) == 0

    # Verify training backward VJP runs cleanly and produces finite gradients for all 8 inputs.
    dy = torch.randn_like(out_state)
    saved = (x_big, router, w13, w2, sg, su, sd, sc_w)
    grads = dispatch_qwen_moe_vjp(saved, (True,) * 8, dy, ids, routed_state=state)
    torch.cuda.synchronize()
    assert len(grads) == 8
    for idx, (g, t) in enumerate(zip(grads, saved, strict=True)):
        assert g is not None and g.shape == t.shape and torch.isfinite(g).all(), (
            f"invalid gradient at index {idx}"
        )
