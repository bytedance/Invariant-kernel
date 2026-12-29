# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Contract, 0-ULP multi-GPU NCCL forward invariance, and backward tests for All-to-All EP MoE."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from invariant_kernel.kernels.common.moe import (
    ep_all2all as _ep_all2all,
    sm100_swiglu as _sm100_moe,
)
from _shared.dist import (
    assert_p2p_vs_single_gpu_0ulp,
    has_sm100_multi_gpu,
    run_nccl_mp,
)
from _shared.numerics import (
    assert_zero_host_sync,
    cosine_f64 as _cosine_f64,
    diff_bits as _diff_bits,
)

ROOT = Path(__file__).resolve().parents[2]


def _require_ep_sm100_multi_gpu(min_gpus: int = 2) -> None:
    if not (has_sm100_multi_gpu(min_gpus) and _sm100_moe._HAS_QUACK_SM100):
        pytest.skip("SM100 multi-GPU B200 and QuACK required")


def _make_routing(
    kind: str,
    tokens: int,
    experts: int,
    top_k: int,
    *,
    seed: int = 42,
    pad_frac: float = 0.0,
    all_pad_rows: tuple[int, ...] = (),
    only_rank0_experts: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    if tokens == 0:
        return (
            torch.empty((0, top_k), dtype=torch.int32),
            torch.empty((0, top_k), dtype=torch.float32),
        )
    eff_e = experts if only_rank0_experts is None else only_rank0_experts
    logp = torch.zeros(eff_e, dtype=torch.float32)
    if kind == "skewed":
        ranks = 1 + torch.randperm(eff_e, generator=g)
        logp = -1.2 * torch.log(ranks.to(torch.float32))
    u = torch.rand((tokens, eff_e), generator=g).clamp_(1e-12, 1.0 - 1e-7)
    ids = (logp - torch.log(-torch.log(u))).topk(top_k, dim=-1).indices.to(torch.int32)
    logits = torch.sort(torch.randn((tokens, top_k), generator=g), dim=-1, descending=True).values
    wts = torch.softmax(logits, dim=-1)
    if pad_frac > 0.0:
        mask = torch.rand((tokens, top_k), generator=g) < pad_frac
        ids[mask] = -1
    for r in all_pad_rows:
        if 0 <= r < tokens:
            ids[r, :] = -1
    return ids, wts


# ---------------------------------------------------------------------------
# CPU Contract Tests
# ---------------------------------------------------------------------------


def test_ep_all2all_validation_and_exports_cpu() -> None:
    assert "ep_all2all_moe" in _ep_all2all.__all__
    assert "ep_all2all_moe_forward" in _ep_all2all.__all__
    assert "sm100_swiglu_moe_forward_routed" in _sm100_moe.__all__
    assert "sm100_swiglu_moe_combine_slots" in _sm100_moe.__all__

    x = torch.empty((2, 2048), dtype=torch.bfloat16)
    w13 = torch.empty((64, 1024, 2048), dtype=torch.bfloat16)
    w2 = torch.empty((64, 2048, 512), dtype=torch.bfloat16)
    wts = torch.empty((2, 8), dtype=torch.float32)
    ids = torch.empty((2, 8), dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous CUDA BF16"):
        _ep_all2all.ep_all2all_moe_forward(x, w13, w2, wts, ids)
    with pytest.raises(ValueError, match="matching \\[M, K\\] routes"):
        _ep_all2all.ep_all2all_moe_forward(x, w13, w2, wts, torch.empty((2, 7), dtype=torch.int32))
    with pytest.raises(ValueError, match="weight geometry mismatch"):
        _ep_all2all.ep_all2all_moe_forward(
            x, torch.empty((64, 1024, 1024), dtype=torch.bfloat16), w2, wts, ids,
        )


def test_ep_all2all_decision_0011_and_no_topology_hardcode_cpu() -> None:
    ep_path = ROOT / "src/invariant_kernel/kernels/common/moe/ep_all2all.py"
    src = ep_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ep_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os":
            assert node.attr not in {"environ", "getenv"}, f"ep_all2all.py:{node.lineno} reads os.{node.attr}"
    assert "ep4_tree" not in src
    assert "ep_tree_leaves: int = 0" in src
    assert "_ep_p2p_combine_k10_ep_tree_kernel" in src
    assert "tbik_nvshmem" not in src
    assert "_MAX_P2P_HIDDEN" not in src
    assert "all_to_all_single" in src
    assert "SymmP2PPool" in src
    assert "SymmSlotRing" in src
    assert "_Sm100EpStreamP2pKernel" in src
    assert "_EP_SYMM_MAX_BYTES" in src

    sm100_src = (ROOT / "src/invariant_kernel/kernels/common/moe/sm100_swiglu.py").read_text(encoding="utf-8")
    assert "ep4_tree" not in sm100_src
    assert "_wcomb_k10_ep_tree_1d_kernel" in sm100_src
    assert "_ep8_k10_compact_reduce" in sm100_src
    assert "VIRTUAL_EP: tl.constexpr" in sm100_src


def test_ep_all2all_symm_vram_budget_and_wave_plan_cpu() -> None:
    """Verify <=128 MiB bounded static EP symmetric VRAM cap (while TP stays 40 MiB) and wave-plan determinism."""
    from invariant_kernel.kernels.common.dist_p2p import DEFAULT_SYMM_MAX_BYTES

    assert DEFAULT_SYMM_MAX_BYTES == 40 * 1024 * 1024
    assert _ep_all2all._EP_SYMM_MAX_BYTES == 128 * 1024 * 1024
    assert _ep_all2all._STREAM_PAYLOAD_BYTES + _ep_all2all._EP_SIG_BYTES <= _ep_all2all._EP_SYMM_MAX_BYTES
    assert _ep_all2all._max_single_shot_slots(2560) > 0
    assert _ep_all2all._max_single_shot_slots(2048) > 0

    # Verify streaming CTA layout invariants on synthetic SM100 (148 SMs) across EP sizes and row widths:
    # (peer_stride, cta_stride, half_slot_bytes) must stay invariant across row_bytes so every
    # (src, dst, k_idx) link owns a permanently disjoint mailbox slice across heterogeneous transfers.
    orig_sm_count = _ep_all2all.sm_count
    try:
        _ep_all2all.sm_count = lambda _dev: 148
        cpu_dev = torch.device("cpu")
        for ep_size in (2, 4, 8, 16):
            ref_geom = None
            for rb in (4, 16, 4096, 5120, 6144):
                k_act, l_act, p_str, c_str, half_s, c_rows, mb_rb = (
                    _ep_all2all._compute_stream_cta_layout(ep_size, cpu_dev, rb)
                )
                geom = (p_str, c_str, half_s)
                if ref_geom is None:
                    ref_geom = geom
                else:
                    assert geom == ref_geom, f"Mailbox geometry drifted for ep={ep_size}, rb={rb}: {geom} != {ref_geom}"
                assert (ep_size - 1) * p_str <= _ep_all2all._STREAM_PAYLOAD_BYTES
                assert k_act * c_str <= p_str
                assert 2 * half_s <= c_str
                assert 1 <= k_act <= _ep_all2all._STREAM_MAX_CTAS_PER_PEER
                assert c_rows >= 1 and c_rows * mb_rb <= half_s
                if rb == 4:
                    assert mb_rb == 4
                if rb <= 16:
                    assert k_act <= 4 and l_act <= 4
                else:
                    grid_ctas = 2 * (ep_size - 1) * k_act + l_act
                    if ep_size == 2:
                        assert l_act >= 32
                        assert grid_ctas <= 148
                    else:
                        assert grid_ctas <= 296
    finally:
        _ep_all2all.sm_count = orig_sm_count

    with pytest.raises(ValueError, match="Pass at most one of shared_leaves and shared_leaves_fn"):
        _ep_all2all.ep_all2all_moe_forward(
            torch.empty((2, 2048), dtype=torch.bfloat16),
            torch.empty((64, 1024, 2048), dtype=torch.bfloat16),
            torch.empty((64, 2048, 512), dtype=torch.bfloat16),
            torch.empty((2, 8), dtype=torch.float32),
            torch.empty((2, 8), dtype=torch.int32),
            shared_leaves=torch.empty((4, 2, 2048), dtype=torch.bfloat16),
            shared_leaves_fn=lambda: torch.empty((4, 2, 2048), dtype=torch.bfloat16),
        )

    for m_per_rank in (
        (0, 0, 0, 0),
        (0, 45000, 100, 13529),
        (1024, 4096, 13529, 27058),
        (81920, 81920, 81920, 81920),  # 320K total tokens
        (0, 327680, 0, 0),  # 320K concentrated on 1 rank
        (0, 0, 13529, 0, 45000, 1, 27058, 0),  # EP=8 extreme skew
    ):
        ep_size = len(m_per_rank)
        plans = [_ep_all2all._stream_wave_plan(m_per_rank, r, top_k=10) for r in range(ep_size)]
        num_waves = len(plans[0])
        assert all(len(p) == num_waves for p in plans), f"Wave count mismatch for {m_per_rank}"
        if sum(m_per_rank) == 0:
            assert num_waves == 0
            continue
        for w in range(num_waves):
            m_wave_totals = {plans[r][w][2] for r in range(ep_size)}
            assert len(m_wave_totals) == 1, f"m_wave_total mismatch at wave {w} for {m_per_rank}"
            m_wave_total = next(iter(m_wave_totals))
            assert m_wave_total == sum(plans[r][w][1] - plans[r][w][0] for r in range(ep_size))
        for r, m_r in enumerate(m_per_rank):
            covered = 0
            prev_hi = 0
            for lo, hi, _ in plans[r]:
                assert lo == prev_hi and lo <= hi <= m_r
                covered += hi - lo
                prev_hi = hi
            assert covered == m_r


def test_ep_all2all_sm100_cluster2_layout_and_admit_contracts_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard SM100 2-CTA cluster packing, complementary DeepGEMM SM budgets, and admit wraparound."""
    cpu_dev = torch.device("cpu")
    for n_sms in (148, 132, 108):
        monkeypatch.setattr(_ep_all2all, "sm_count", lambda _d, _n=n_sms: _n)
        for ep_size in (2, 4, 8, 16):
            for overlap in (False, True):
                for rb in (4, 16, 4096, 5120, 6144, 12288):
                    k_act, l_act, _ps, _cs, half_s, c_rows, _mbrb = (
                        _ep_all2all._compute_stream_cta_layout(
                            ep_size, cpu_dev, rb, overlap_mode=overlap,
                        )
                    )
                    grid_ctas = 2 * (ep_size - 1) * k_act + l_act
                    assert l_act >= 2 and l_act % 2 == 0, (
                        f"Odd local_ctas={l_act} breaks cluster=(2,1,1) for ep={ep_size}, rb={rb}, ovl={overlap}"
                    )
                    assert grid_ctas >= 2 and grid_ctas % 2 == 0, (
                        f"Odd grid_ctas={grid_ctas} breaks cluster=(2,1,1) for ep={ep_size}, rb={rb}, ovl={overlap}"
                    )
                    if rb <= 16:
                        assert k_act == 1 and l_act == 2
                    if n_sms == 148 and ep_size == 8 and rb == 12288:
                        assert half_s >= 1_500_000 and c_rows >= 128
                        if overlap:
                            assert (k_act, l_act, grid_ctas) == (3, 4, 46)
                        else:
                            assert (k_act, l_act, grid_ctas) == (6, 10, 94)

    monkeypatch.setattr(_ep_all2all, "sm_count", lambda _d: 148)
    monkeypatch.setattr(_ep_all2all, "is_sm100", lambda _d: True)
    assert _ep_all2all._compute_overlap_dg_sms(1, cpu_dev, 12288) == 0
    for ep_size in (2, 4, 8):
        k_ovl, l_ovl, *_ = _ep_all2all._compute_stream_cta_layout(
            ep_size, cpu_dev, 12288, overlap_mode=True,
        )
        grid_comm = 2 * (ep_size - 1) * k_ovl + l_ovl
        dg_sms = _ep_all2all._compute_overlap_dg_sms(ep_size, cpu_dev, 12288)
        assert dg_sms > 0 and dg_sms % 2 == 0
        assert grid_comm + dg_sms <= 148
    assert _ep_all2all._compute_overlap_dg_sms(8, cpu_dev, 12288) == 102

    monkeypatch.setattr(_ep_all2all, "is_sm100", lambda _d: False)
    assert _ep_all2all._compute_overlap_dg_sms(8, cpu_dev, 12288) == 0

    # Verify signed int32 wraparound arithmetic on _SymmEPWorkspace.next_admit_target.
    ws_dummy = SimpleNamespace(admit_seq=0x7FFFFFF0)
    t1 = _ep_all2all._SymmEPWorkspace.next_admit_target(ws_dummy, 46)  # type: ignore[arg-type]
    assert ws_dummy.admit_seq == 0x8000001E
    assert t1 == -0x7FFFFFE2
    ws_dummy.admit_seq = 0xFFFFFFE0
    t2 = _ep_all2all._SymmEPWorkspace.next_admit_target(ws_dummy, 46)  # type: ignore[arg-type]
    assert ws_dummy.admit_seq == 0x0000000E
    assert t2 == 14

    ep_src = (ROOT / "src/invariant_kernel/kernels/common/moe/ep_all2all.py").read_text(encoding="utf-8")
    assert "cluster=(2, 1, 1)" in ep_src
    assert '"sm100_ep_stream_p2p_v6"' in ep_src
    assert '"sm100_ep_wait_admit_v1"' in ep_src
    assert "_launch_comm_stream_droute" not in ep_src


def test_ep_all2all_auto_nccl_fallback_when_symm_unavailable_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When SymmP2PPool cannot rendezvous (e.g. multi-node EP), fall back automatically to NCCL."""
    import contextlib

    called: list[str] = []

    monkeypatch.setattr(_ep_all2all, "_get_or_init_symm_workspace", lambda *a, **k: None)
    monkeypatch.setattr(_ep_all2all, "_resolve_ep_rank_world", lambda _g: (0, 4))
    monkeypatch.setattr(_ep_all2all, "_validate_ep_inputs", lambda x, w13, w2, wts, ids: (2, 2560, 640, 128, 10, ids))
    monkeypatch.setattr(_ep_all2all, "_validate_ep_tree_args", lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())

    def _fake_dispatch(*args, **kwargs):
        called.append("nccl_dispatch")
        raise RuntimeError("reached_nccl_fallback")

    monkeypatch.setattr(_ep_all2all, "_dispatch_slots", _fake_dispatch)
    dummy = torch.empty((2, 2560), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="reached_nccl_fallback"):
        _ep_all2all.ep_all2all_moe_forward(
            dummy,
            torch.empty((128, 1280, 2560), dtype=torch.bfloat16),
            torch.empty((128, 2560, 640), dtype=torch.bfloat16),
            torch.empty((2, 10), dtype=torch.float32),
            torch.zeros((2, 10), dtype=torch.int32),
            ep_group=object(),  # type: ignore[arg-type]
            use_symm_p2p=True,
        )
    assert called == ["nccl_dispatch"]


def test_launch_triton_cached_preserves_constexpr_slots_before_trailing_runtime_args_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anti-regression (Triton 3.8 CudaLauncher): cache hits pass all kernel.params slots in order."""
    monkeypatch.setattr(_ep_all2all, "_TRITON_FAST_LAUNCH_CACHE", {})

    real_params = _ep_all2all._ep_combine_home_dx_dedup_fp8_kernel.params
    assert [p.name for p in real_params] == [
        "dx_i8_ptr",
        "dx_bf16_ptr",
        "tok_inv_perm_ptr",
        "dx_out_ptr",
        "H",
        "ROW_BYTES",
        "ROW_BF16",
        "EP_SIZE",
        "max_dx_rows",
    ]
    assert [p.is_constexpr for p in real_params] == [
        False, False, False, False, True, True, True, True, False,
    ]
    assert real_params[-1].default == -1

    cold_calls: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []
    fast_calls: list[tuple[object, ...]] = []

    class _FakeCompiled:
        function = "fake_cu_func"
        packed_metadata = "fake_pmeta"

        def _init_handles(self) -> None:
            pass

        def run(
            self,
            gx,
            gy,
            gz,
            stream,
            fn_h,
            pmeta,
            launch_meta,
            enter_hook,
            exit_hook,
            *run_args,
        ) -> None:
            fast_calls.append((gx, gy, gz, stream, fn_h, pmeta, run_args))

    class _FakeKernel:
        def __init__(self, params):
            self.params = params

        def __getitem__(self, grid):
            def _invoke(*args, **kwargs):
                cold_calls.append((grid, args, dict(kwargs)))
                return _FakeCompiled()

            return _invoke

    dev = torch.device("cuda", 0)
    fake_kernel = _FakeKernel(real_params)
    cache_key = ("test_ep_combine_home_dx_dedup_fp8", 256, 4)

    # 1. Cold miss compiles and populates cache.
    _ep_all2all._launch_triton_cached(
        fake_kernel,
        cache_key,
        (8,),
        dev,
        ("p0", "p1", "p2", "p3"),
        {"H": 256, "ROW_BYTES": 512, "ROW_BF16": 256, "EP_SIZE": 4, "max_dx_rows": 64},
        stream_ptr=12345,
    )
    assert len(cold_calls) == 1 and len(fast_calls) == 0

    # 2. Cache hit with explicit trailing runtime arg passes ALL 9 kernel.params slots
    #    (including the 4 intermediate tl.constexpr slots) so max_dx_rows lands at index 8.
    _ep_all2all._launch_triton_cached(
        fake_kernel,
        cache_key,
        (16,),
        dev,
        ("q0", "q1", "q2", "q3"),
        {"H": 256, "ROW_BYTES": 512, "ROW_BF16": 256, "EP_SIZE": 4, "max_dx_rows": 128},
        stream_ptr=12345,
    )
    assert len(cold_calls) == 1 and len(fast_calls) == 1
    gx, gy, gz, stream, fn_h, pmeta, run_args = fast_calls[-1]
    assert (gx, gy, gz, stream, fn_h, pmeta) == (16, 1, 1, 12345, "fake_cu_func", "fake_pmeta")
    assert len(run_args) == len(real_params)
    assert run_args[:4] == ("q0", "q1", "q2", "q3")
    assert run_args[4:8] == (256, 512, 256, 4)
    assert run_args[8] == 128

    # 3. Cache hit omitting trailing runtime arg falls back to its default (-1) at index 8.
    _ep_all2all._launch_triton_cached(
        fake_kernel,
        cache_key,
        (4, 2),
        dev,
        ("r0", "r1", "r2", "r3"),
        {"H": 256, "ROW_BYTES": 512, "ROW_BF16": 256, "EP_SIZE": 4},
        stream_ptr=67890,
    )
    assert len(cold_calls) == 1 and len(fast_calls) == 2
    gx, gy, gz, stream, _, _, run_args = fast_calls[-1]
    assert (gx, gy, gz, stream) == (4, 2, 1, 67890)
    assert len(run_args) == len(real_params)
    assert run_args[:4] == ("r0", "r1", "r2", "r3")
    assert run_args[4:8] == (256, 512, 256, 4)
    assert run_args[8] == -1

    # 4. Also cover a defaulted intermediate tl.constexpr omitted from kwargs before a trailing runtime arg.
    synth_params = (
        SimpleNamespace(name="a_ptr", is_constexpr=False, default=inspect._empty),
        SimpleNamespace(name="BLOCK", is_constexpr=True, default=64),
        SimpleNamespace(name="max_rows", is_constexpr=False, default=-1),
    )
    synth_kernel = _FakeKernel(synth_params)
    synth_key = ("test_synth_default_constexpr",)
    _ep_all2all._launch_triton_cached(
        synth_kernel, synth_key, (2,), dev, ("x0",), {"max_rows": 10}, stream_ptr=111,
    )
    _ep_all2all._launch_triton_cached(
        synth_kernel, synth_key, (3,), dev, ("x1",), {"max_rows": 20}, stream_ptr=111,
    )
    assert len(fast_calls) == 3
    run_args = fast_calls[-1][-1]
    assert len(run_args) == 3
    assert run_args == ("x1", 64, 20)


def test_ep_tree_leaves_validation_cpu() -> None:
    x = torch.empty((3, 2560), dtype=torch.bfloat16)
    routed = torch.empty((3, 10, 2560), dtype=torch.bfloat16)
    wts = torch.empty((3, 10), dtype=torch.float32)
    ids = torch.empty((3, 10), dtype=torch.int32)
    sh4 = torch.empty((4, 3, 2560), dtype=torch.bfloat16)
    sh8 = torch.empty((8, 3, 2560), dtype=torch.bfloat16)

    # Valid ep_tree_leaves in (0, 4, 8).
    assert _ep_all2all._validate_ep_tree_args(
        0, None, m_local=3, hidden=2560, top_k=10, e_total=512, device=x.device, dtype=x.dtype,
    ) == 0
    assert _ep_all2all._validate_ep_tree_args(
        4, sh4, m_local=3, hidden=2560, top_k=10, e_total=512, device=x.device, dtype=x.dtype,
    ) == 4
    assert _ep_all2all._validate_ep_tree_args(
        8, sh8, m_local=3, hidden=2560, top_k=10, e_total=512, device=x.device, dtype=x.dtype,
    ) == 8
    assert _ep_all2all._validate_ep_tree_args(
        8, None, m_local=3, hidden=2560, top_k=10, e_total=256, device=x.device, dtype=x.dtype,
    ) == 8

    # Invalid ep_tree_leaves values (including bools) must fail closed.
    for bad in (True, False, -4, -1, 1, 2, 3, 6, 12, 16):
        with pytest.raises(ValueError, match="ep_tree_leaves must be in"):
            _sm100_moe.sm100_swiglu_moe_combine_slots(
                routed, wts, ids, 512, ep_tree_leaves=bad,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="ep_tree_leaves must be in"):
            _ep_all2all._validate_ep_tree_args(
                bad, None, m_local=3, hidden=2560, top_k=10, e_total=512,  # type: ignore[arg-type]
                device=x.device, dtype=x.dtype,
            )

    # num_experts divisibility checks for 4 and 8 leaves.
    with pytest.raises(ValueError, match="divisible by 4"):
        _sm100_moe.sm100_swiglu_moe_combine_slots(routed, wts, ids, 510, ep_tree_leaves=4)
    with pytest.raises(ValueError, match="divisible by 8"):
        _sm100_moe.sm100_swiglu_moe_combine_slots(routed, wts, ids, 508, ep_tree_leaves=8)
    with pytest.raises(ValueError, match="divisible by 8"):
        _ep_all2all._validate_ep_tree_args(
            8, None, m_local=3, hidden=2560, top_k=10, e_total=508, device=x.device, dtype=x.dtype,
        )

    # shared_leaves shape, top_k & mode mismatches fail closed.
    with pytest.raises(ValueError, match="shared_leaves requires ep_tree_leaves"):
        _sm100_moe.sm100_swiglu_moe_combine_slots(
            routed, wts, ids, 512, ep_tree_leaves=0, shared_leaves=sh4,
        )
    with pytest.raises(ValueError, match="shared_leaves requires ep_tree_leaves"):
        _ep_all2all._validate_ep_tree_args(
            0, sh4, m_local=3, hidden=2560, top_k=10, e_total=512, device=x.device, dtype=x.dtype,
        )
    assert _ep_all2all._validate_ep_tree_args(
        4, None, m_local=3, hidden=2560, top_k=8, e_total=512, device=x.device, dtype=x.dtype,
    ) == 4
    assert _ep_all2all._validate_ep_tree_args(
        8, None, m_local=3, hidden=4608, top_k=8, e_total=384, device=x.device, dtype=x.dtype,
    ) == 8
    assert _ep_all2all._validate_ep_tree_args(
        8, None, m_local=3, hidden=5120, top_k=6, e_total=384, device=x.device, dtype=x.dtype,
    ) == 8
    with pytest.raises(ValueError, match="ep_tree_leaves must be in"):
        _ep_all2all._validate_ep_tree_args(
            2, None, m_local=3, hidden=2560, top_k=8, e_total=256, device=x.device, dtype=x.dtype,
        )
    with pytest.raises(ValueError, match="shared_leaves is only supported for top_k=10"):
        _ep_all2all._validate_ep_tree_args(
            4, sh4, m_local=3, hidden=2560, top_k=8, e_total=256, device=x.device, dtype=x.dtype,
        )
    with pytest.raises(ValueError, match="top_k"):
        _ep_all2all._validate_ep_tree_args(
            4, None, m_local=3, hidden=2560, top_k=4, e_total=512, device=x.device, dtype=x.dtype,
        )
    with pytest.raises(ValueError, match="contiguous \\[8, M, H\\]"):
        _sm100_moe.sm100_swiglu_moe_combine_slots(
            routed, wts, ids, 512, ep_tree_leaves=8, shared_leaves=sh4,
        )
    with pytest.raises(ValueError, match="contiguous \\[4, M, H\\]"):
        _sm100_moe.sm100_swiglu_moe_combine_slots(
            routed, wts, ids, 512, ep_tree_leaves=4, shared_leaves=sh8,
        )


def _reference_ep_tree_combine_cpu(
    slot_outputs: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    num_experts: int,
    ep_tree_leaves: int,
    shared_leaves: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU reference for 4-leaf (2-level) and 8-leaf (3-level) BF16 binary tree."""
    m, k, h = slot_outputs.shape
    assert k == 10 and ep_tree_leaves in (4, 8) and num_experts % ep_tree_leaves == 0
    experts_per_leaf = num_experts // ep_tree_leaves
    leaves: list[torch.Tensor] = []
    for r in range(ep_tree_leaves):
        vals = []
        for s in range(10):
            eid = ids[:, s]
            in_bucket = (eid >= 0) & (eid < num_experts) & ((eid // experts_per_leaf) == r)
            v = torch.where(
                in_bucket.unsqueeze(-1),
                slot_outputs[:, s, :].to(torch.float32) * weights[:, s].to(torch.float32).unsqueeze(-1),
                torch.zeros((m, h), dtype=torch.float32),
            )
            vals.append(v)
        s_r = (
            (((vals[0] + vals[4]) + (vals[1] + vals[5])) + ((vals[2] + vals[6]) + (vals[3] + vals[7])))
            + (vals[8] + vals[9])
        )
        l_r = torch.where(s_r == 0, torch.zeros_like(s_r), s_r).to(torch.bfloat16)
        if shared_leaves is not None:
            l_r = (l_r.to(torch.float32) + shared_leaves[r].to(torch.float32)).to(torch.bfloat16)
        leaves.append(l_r)

    p01 = (leaves[0].to(torch.float32) + leaves[1].to(torch.float32)).to(torch.bfloat16)
    p23 = (leaves[2].to(torch.float32) + leaves[3].to(torch.float32)).to(torch.bfloat16)
    q03 = (p01.to(torch.float32) + p23.to(torch.float32)).to(torch.bfloat16)
    if ep_tree_leaves == 4:
        return q03
    p45 = (leaves[4].to(torch.float32) + leaves[5].to(torch.float32)).to(torch.bfloat16)
    p67 = (leaves[6].to(torch.float32) + leaves[7].to(torch.float32)).to(torch.bfloat16)
    q47 = (p45.to(torch.float32) + p67.to(torch.float32)).to(torch.bfloat16)
    return (q03.to(torch.float32) + q47.to(torch.float32)).to(torch.bfloat16)


def _compile_triton_helper_for_cpu(jit_fn):
    """Execute a pure Triton `@triton.jit` reduction helper verbatim on CPU tensors."""
    class _Ptr:
        def __init__(self, flat: torch.Tensor, offset: int | torch.Tensor = 0) -> None:
            self.flat = flat
            self.offset = offset

        def __add__(self, delta):
            return _Ptr(self.flat, self.offset + delta)

    def _tl_where(cond, a, b):
        if isinstance(cond, torch.Tensor):
            a_t = a if isinstance(a, torch.Tensor) else torch.as_tensor(a, dtype=b.dtype if isinstance(b, torch.Tensor) else torch.float32)
            b_t = b if isinstance(b, torch.Tensor) else torch.as_tensor(b, dtype=a_t.dtype)
            return torch.where(cond, a_t, b_t)
        return a if cond else b

    def _tl_load(ptr: _Ptr, mask=None, other=0.0):
        idx = ptr.offset
        if mask is None:
            return ptr.flat[idx]
        safe_idx = torch.where(mask, idx, torch.zeros_like(idx))
        vals = ptr.flat[safe_idx]
        return torch.where(mask, vals, torch.full_like(vals, other))

    cpu_tl = SimpleNamespace(
        constexpr=int,
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        int64=torch.int64,
        zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype),
        where=_tl_where,
        full=lambda shape, val, dtype: int(val) if shape == () else torch.full(shape, val, dtype=dtype),
        load=_tl_load,
    )
    src_lines = inspect.getsource(jit_fn.fn).splitlines()
    while src_lines and src_lines[0].lstrip().startswith("@"):
        src_lines.pop(0)
    ns: dict[str, object] = {"tl": cpu_tl}
    exec("\n".join(src_lines), ns)
    return ns[jit_fn.fn.__name__], _Ptr


@pytest.mark.parametrize("ep_tree_leaves", [4, 8])
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("unmasked_h", [False, True])
def test_ep_tree_compact_reduce_exact_0ulp_vs_reference_cpu(
    ep_tree_leaves: int,
    has_shared: bool,
    unmasked_h: bool,
) -> None:
    """Verify actual `_ep4/_ep8_k10_compact_reduce` source matches exact leaf tree to 0-ULP on CPU."""
    jit_helper = (
        _sm100_moe._ep4_k10_compact_reduce
        if ep_tree_leaves == 4
        else _sm100_moe._ep8_k10_compact_reduce
    )
    cpu_fn, ptr_cls = _compile_triton_helper_for_cpu(jit_helper)

    num_experts = 512
    experts_per_leaf = num_experts // ep_tree_leaves
    h = 32 if unmasked_h else 27
    block_h = 32

    # Craft adversarial owner-collision patterns covering every scalar branch path, plus random rows.
    adversarial_owners: list[list[int]] = [
        [-1] * 10,
        [0] * 10,
        [ep_tree_leaves - 1] * 10,
        [0, 1, 2, 3, 0, 1, 2, 3, 0, 1],
        [r % ep_tree_leaves for r in range(10)],
        [0, 0, 1, 1, 0, 0, 2, 2, 3, 3],
        [-1, 2, -1, 2, 2, -1, 2, -1, -1, 2],
        [3, 3, 3, 3, 3, 3, 3, 3, 3, -1],
        [0, 1, 2, 3, 4 % ep_tree_leaves, 5 % ep_tree_leaves, 6 % ep_tree_leaves, 7 % ep_tree_leaves, 2, 2],
        [7 % ep_tree_leaves, 6 % ep_tree_leaves, 5 % ep_tree_leaves, 4 % ep_tree_leaves,
         5 % ep_tree_leaves, 4 % ep_tree_leaves, 7 % ep_tree_leaves, 6 % ep_tree_leaves,
         7 % ep_tree_leaves, 6 % ep_tree_leaves],
    ]
    g = torch.Generator(device="cpu").manual_seed(202600 + ep_tree_leaves * 100 + int(has_shared) * 10 + int(unmasked_h))
    n_rand = 48
    m = len(adversarial_owners) + n_rand

    ids = torch.empty((m, 10), dtype=torch.int32)
    for row_i, owners in enumerate(adversarial_owners):
        for s, own in enumerate(owners):
            ids[row_i, s] = -1 if own < 0 else (own * experts_per_leaf + (s % experts_per_leaf))
    rand_ids = torch.randint(-64, num_experts + 16, (n_rand, 10), generator=g, dtype=torch.int32)
    ids[len(adversarial_owners) :] = rand_ids

    # Wide dynamic range (1e-3 .. 1e2) ensures non-associative FP32/BF16 ordering bugs trigger immediately.
    exps = torch.randint(-10, 8, (m, 10, h), generator=g).to(torch.float32)
    slot_outputs = (torch.randn((m, 10, h), generator=g, dtype=torch.float32) * (2.0 ** exps)).to(torch.bfloat16)
    # Also inject exact cancellation rows for -0.0 canonicalization checks.
    slot_outputs[1, 0] = -slot_outputs[1, 4]
    slot_outputs[1, 1:] = 0
    slot_outputs[1, 4] = -slot_outputs[1, 0]
    weights = torch.softmax(torch.randn((m, 10), generator=g, dtype=torch.float32), dim=-1)
    weights[1, :] = 0.5
    shared_leaves = (
        torch.randn((ep_tree_leaves, m, h), generator=g, dtype=torch.bfloat16)
        if has_shared
        else None
    )

    ref = _reference_ep_tree_combine_cpu(
        slot_outputs, weights, ids, num_experts, ep_tree_leaves, shared_leaves=shared_leaves,
    )

    # For 8-leaf, verify 3-level tree is distinct from 4-leaf when shared/routed span all 8 buckets.
    if ep_tree_leaves == 8 and not has_shared:
        ref4 = _reference_ep_tree_combine_cpu(slot_outputs, weights, ids, num_experts, 4, shared_leaves=None)
        assert _diff_bits(ref, ref4) > 0, "Expected 8-leaf 3-level BF16 tree to differ from 4-leaf on wide-range inputs"

    col = torch.arange(0, block_h, dtype=torch.int64)
    mask = col < h
    shared_ptr = ptr_cls(shared_leaves.reshape(-1)) if shared_leaves is not None else ptr_cls(torch.zeros((1,), dtype=torch.bfloat16))
    cand_rows = []
    for tok in range(m):
        o = [
            int(ids[tok, s].item()) // experts_per_leaf
            if (0 <= int(ids[tok, s].item()) < num_experts)
            else -1
            for s in range(10)
        ]
        xs = []
        for s in range(10):
            vec = torch.zeros((block_h,), dtype=torch.bfloat16)
            if o[s] >= 0:
                vec[:h] = slot_outputs[tok, s]
            xs.append(vec)
        ws = [float(weights[tok, s].item()) for s in range(10)]
        same_04 = (o[0] == o[4]) and (o[0] >= 0)
        same_15 = (o[1] == o[5]) and (o[1] >= 0)
        same_26 = (o[2] == o[6]) and (o[2] >= 0)
        same_37 = (o[3] == o[7]) and (o[3] >= 0)
        same_89 = (o[8] == o[9]) and (o[8] >= 0)
        a_own = o[2]
        b_own = -1 if same_26 else o[6]
        row_off = tok * h + col
        out_vec = cpu_fn(
            xs[0], xs[4], xs[1], xs[5], xs[2], xs[6], xs[3], xs[7], xs[8], xs[9],
            ws[0], ws[4], ws[1], ws[5], ws[2], ws[6], ws[3], ws[7], ws[8], ws[9],
            o[0], o[4], o[1], o[5], o[2], o[6], o[3], o[7], o[8], o[9],
            same_04, same_15, same_26, same_37, same_89, a_own, b_own,
            shared_ptr, row_off, mask, m, h, block_h, has_shared, unmasked_h,
        )
        cand_rows.append(out_vec[:h])
    cand = torch.stack(cand_rows, dim=0)
    assert _diff_bits(cand, ref) == 0, (
        f"CPU compact_reduce mismatch for ep_tree_leaves={ep_tree_leaves}, "
        f"has_shared={has_shared}, unmasked_h={unmasked_h}: diff_bits={_diff_bits(cand, ref)}"
    )


# ---------------------------------------------------------------------------
# Multi-GPU NCCL Workers
# ---------------------------------------------------------------------------


def _fwd_parity_worker(
    rank: int,
    world_size: int,
    model_specs: list[tuple[str, int, int, int, int]],
    scenarios: list[tuple[str, list[int], str, float, bool]],
) -> None:
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD

    for model_name, E, K, H, I in model_specs:
        g = torch.Generator(device="cpu").manual_seed(20260 + E + H)
        w13_full = (torch.randn((E, 2 * I, H), generator=g, dtype=torch.bfloat16) * (H ** -0.5)).to(dev)
        w2_full = (torch.randn((E, H, I), generator=g, dtype=torch.bfloat16) * (I ** -0.5)).to(dev)
        E_local = E // world_size
        w13_local = w13_full[rank * E_local : (rank + 1) * E_local].contiguous()
        w2_local = w2_full[rank * E_local : (rank + 1) * E_local].contiguous()

        for scen_name, m_per_rank, routing_kind, pad_frac, only_r0 in scenarios:
            m_local = m_per_rank[rank]
            m_total = sum(m_per_rank)
            g_x = torch.Generator(device="cpu").manual_seed(9000 + E + H + sum(m_per_rank) + len(scen_name))
            x_full = torch.randn((m_total, H), generator=g_x, dtype=torch.bfloat16).to(dev)
            ids_full, wts_full = _make_routing(
                routing_kind,
                m_total,
                E,
                K,
                seed=777 + E + H + m_total + len(scen_name),
                pad_frac=pad_frac,
                all_pad_rows=(0,) if (pad_frac > 0.0 and m_total > 0) else (),
                only_rank0_experts=E_local if only_r0 else None,
            )
            ids_full_dev = ids_full.to(dev)
            wts_full_dev = wts_full.to(dev)

            start = sum(m_per_rank[:rank])
            end = start + m_local
            x_local = x_full[start:end].contiguous()
            ids_local = ids_full_dev[start:end].contiguous()
            wts_local = wts_full_dev[start:end].contiguous()

            # EP=1 exact reference computed independently on local slice
            y_ref_sm100 = _sm100_moe.sm100_swiglu_moe_forward(
                x_local, w13_full, w2_full, wts_local, ids_local, ep_tree_leaves=0,
            ) if K in (8, 10) else _ep_all2all.ep_all2all_moe_forward(
                x_local, w13_full, w2_full, wts_local, ids_local, ep_group=None,
            )
            y_ref_ep1 = _ep_all2all.ep_all2all_moe_forward(
                x_local, w13_full, w2_full, wts_local, ids_local, ep_group=None,
            )
            y_ep = _ep_all2all.ep_all2all_moe_forward(
                x_local, w13_local, w2_local, wts_local, ids_local, ep_group=ep_group,
            )
            y_ep_nccl = _ep_all2all.ep_all2all_moe_forward(
                x_local, w13_local, w2_local, wts_local, ids_local,
                ep_group=ep_group, use_symm_p2p=False,
            )

            ws = _ep_all2all._get_or_init_symm_workspace(ep_group, dev, world_size, rank, hidden=H)
            assert ws is not None and not ws.pool.unsupported, (
                f"Expected active SymmP2PPool for {model_name} H={H} on rank={rank}"
            )
            assert ws.pool.capacity_bytes <= _ep_all2all._EP_SYMM_MAX_BYTES, (
                f"SymmP2PPool exceeded EP cap ({_ep_all2all._EP_SYMM_MAX_BYTES}): {ws.pool.capacity_bytes} bytes"
            )

            assert_p2p_vs_single_gpu_0ulp(
                y_ep,
                y_ref_sm100,
                label=f"{model_name} {scen_name} vs_sm100",
                rank=rank,
                world_size=world_size,
                pool=ws.pool,
            )
            assert_p2p_vs_single_gpu_0ulp(
                y_ep,
                y_ref_ep1,
                label=f"{model_name} {scen_name} vs_ep1",
                rank=rank,
                world_size=world_size,
                pool=ws.pool,
            )
            assert_p2p_vs_single_gpu_0ulp(
                y_ep_nccl,
                y_ref_sm100,
                label=f"{model_name} {scen_name} nccl_vs_sm100",
                rank=rank,
                world_size=world_size,
            )
            if pad_frac > 0.0 and rank == 0 and m_local > 0:
                if int((y_ep[0].view(torch.int16) != 0).sum().item()) != 0:
                    raise AssertionError(f"Non-zero all-padded row on rank 0 {model_name} {scen_name}")

        # Verify zero host sync on warm P2P path for single-shot AND ragged/m_local=0 streaming!
        if model_name == "qwen38":
            for sync_m in (16, 0 if rank == 0 else (1025 if rank == 1 else 257)):
                x_sync = torch.randn((sync_m, H), dtype=torch.bfloat16, device=dev)
                ids_sync, wts_sync = _make_routing("uniform", sync_m, E, K, seed=4242 + rank + sync_m)
                y_sync = assert_zero_host_sync(
                    _ep_all2all.ep_all2all_moe_forward,
                    x_sync,
                    w13_local,
                    w2_local,
                    wts_sync.to(dev),
                    ids_sync.to(dev),
                    ep_group=ep_group,
                    warmup=1,
                )
                assert y_sync.shape == (sync_m, H)
    dist.barrier()


def _bwd_parity_worker(
    rank: int,
    world_size: int,
    model_specs: list[tuple[str, int, int, int, int]],
    cases: list[tuple[str, list[int], str, float, bool]],
) -> None:
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD

    for model_name, E, K, H, I in model_specs:
        g = torch.Generator(device="cpu").manual_seed(30360 + E)
        w13_full = (torch.randn((E, 2 * I, H), generator=g, dtype=torch.bfloat16) * (H ** -0.5)).to(dev)
        w2_full = (torch.randn((E, H, I), generator=g, dtype=torch.bfloat16) * (I ** -0.5)).to(dev)
        E_local = E // world_size

        for case_name, m_per_rank, routing_kind, pad_frac, only_r0 in cases:
            m_local = m_per_rank[rank]
            m_total = sum(m_per_rank)
            g_x = torch.Generator(device="cpu").manual_seed(4000 + E + m_total + len(case_name))
            x_full = torch.randn((m_total, H), generator=g_x, dtype=torch.bfloat16).to(dev)
            dy_full = torch.randn((m_total, H), generator=g_x, dtype=torch.bfloat16).to(dev)
            ids_full, wts_full = _make_routing(
                routing_kind,
                m_total,
                E,
                K,
                seed=888 + E + m_total + len(case_name),
                pad_frac=pad_frac,
                all_pad_rows=(0,) if (pad_frac > 0.0 and m_total > 0) else (),
                only_rank0_experts=E_local if only_r0 else None,
            )
            ids_full_dev = ids_full.to(dev)
            wts_full_dev = wts_full.to(dev)

            # EP=1 reference forward + backward on full batch
            x_ref = x_full.clone().requires_grad_(True)
            w13_ref = w13_full.clone().requires_grad_(True)
            w2_ref = w2_full.clone().requires_grad_(True)
            wts_ref = wts_full_dev.clone().requires_grad_(True)
            y_ref = _ep_all2all.ep_all2all_moe(
                x_ref, w13_ref, w2_ref, wts_ref, ids_full_dev, ep_group=None,
            )
            y_ref.backward(dy_full)

            # Distributed EP forward + backward
            start = sum(m_per_rank[:rank])
            end = start + m_local
            x_loc = x_full[start:end].contiguous().clone().requires_grad_(True)
            w13_loc = w13_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
            w2_loc = w2_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
            wts_loc = wts_full_dev[start:end].contiguous().clone().requires_grad_(True)
            ids_loc = ids_full_dev[start:end].contiguous()
            dy_loc = dy_full[start:end].contiguous()

            y_ep = _ep_all2all.ep_all2all_moe(
                x_loc, w13_loc, w2_loc, wts_loc, ids_loc, ep_group=ep_group,
            )
            assert_p2p_vs_single_gpu_0ulp(
                y_ep,
                y_ref.detach()[start:end],
                label=f"Autograd fwd {model_name} {case_name}",
                rank=rank,
                world_size=world_size,
            )
            y_ep.backward(dy_loc)

            assert x_loc.grad is not None and w13_loc.grad is not None
            assert w2_loc.grad is not None and wts_loc.grad is not None
            for g_name, g_tensor in [
                ("dx", x_loc.grad),
                ("dw13", w13_loc.grad),
                ("dw2", w2_loc.grad),
                ("droute", wts_loc.grad),
            ]:
                if not torch.isfinite(g_tensor).all():
                    raise AssertionError(f"Non-finite {g_name} rank={rank} {model_name} {case_name}")

            if m_local > 0:
                dx_ref_s = x_ref.grad.detach()[start:end]
                dr_ref_s = wts_ref.grad.detach()[start:end]
                if _cosine_f64(x_loc.grad, dx_ref_s) < 0.9999:
                    raise AssertionError(f"Low dx cosine rank={rank} {model_name} {case_name}")
                if _cosine_f64(wts_loc.grad, dr_ref_s) < 0.9999:
                    raise AssertionError(f"Low droute cosine rank={rank} {model_name} {case_name}")
                if pad_frac > 0.0 and rank == 0:
                    if int((x_loc.grad[0].view(torch.int16) != 0).sum().item()) != 0:
                        raise AssertionError(f"Non-zero padded dx rank=0 {model_name} {case_name}")
                    if float(wts_loc.grad[ids_loc == -1].abs().max().item()) != 0.0:
                        raise AssertionError(f"Non-zero padded droute rank=0 {model_name} {case_name}")

            dw13_ref_s = w13_ref.grad.detach()[rank * E_local : (rank + 1) * E_local]
            dw2_ref_s = w2_ref.grad.detach()[rank * E_local : (rank + 1) * E_local]
            if float(dw13_ref_s.abs().max().item()) > 0.0 and _cosine_f64(w13_loc.grad, dw13_ref_s) < 0.9999:
                raise AssertionError(f"Low dw13 cosine rank={rank} {model_name} {case_name}")
            if float(dw2_ref_s.abs().max().item()) > 0.0 and _cosine_f64(w2_loc.grad, dw2_ref_s) < 0.9999:
                raise AssertionError(f"Low dw2 cosine rank={rank} {model_name} {case_name}")
            if only_r0 and rank > 0:
                if float(w13_loc.grad.abs().max().item()) != 0.0 or float(w2_loc.grad.abs().max().item()) != 0.0:
                    raise AssertionError(f"Empty-recv rank {rank} got non-zero weight grads!")

        # Exercise streaming saved_tensors_hooks (CPU offload) + recompute-in-backward + zero host sync on qwen38.
        if model_name == "qwen38":
            m_stream = 0 if rank == 0 else (1025 if rank == 1 else 257)
            m_stream_list = [0 if r == 0 else (1025 if r == 1 else 257) for r in range(world_size)]
            m_stream_total = sum(m_stream_list)
            g_s = torch.Generator(device="cpu").manual_seed(9876 + world_size)
            xs_full = torch.randn((m_stream_total, H), generator=g_s, dtype=torch.bfloat16).to(dev)
            dys_full = torch.randn((m_stream_total, H), generator=g_s, dtype=torch.bfloat16).to(dev)
            ids_s_full, wts_s_full = _make_routing("skewed", m_stream_total, E, K, seed=6543 + world_size)
            ids_s_full = ids_s_full.to(dev)
            wts_s_full = wts_s_full.to(dev)
            s_lo = sum(m_stream_list[:rank])
            s_hi = s_lo + m_stream

            # Reference via NCCL
            xr_n = xs_full[s_lo:s_hi].contiguous().clone().requires_grad_(True)
            w13_n = w13_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
            w2_n = w2_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
            wr_n = wts_s_full[s_lo:s_hi].contiguous().clone().requires_grad_(True)
            y_n = _ep_all2all.ep_all2all_moe(
                xr_n, w13_n, w2_n, wr_n, ids_s_full[s_lo:s_hi].contiguous(),
                ep_group=ep_group, use_symm_p2p=False,
            )
            y_n.backward(dys_full[s_lo:s_hi].contiguous())

            # 1. saved_tensors_hooks (CPU offload round-trip) + streaming saved-wave backward
            packed_count = [0]

            def _pack_cpu(t: torch.Tensor):
                packed_count[0] += 1
                return t.cpu() if t.is_cuda else t

            def _unpack_dev(t: torch.Tensor):
                return t.to(dev) if not t.is_cuda else t

            xr_h = xs_full[s_lo:s_hi].contiguous().clone().requires_grad_(True)
            w13_h = w13_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
            w2_h = w2_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
            wr_h = wts_s_full[s_lo:s_hi].contiguous().clone().requires_grad_(True)
            with torch.autograd.graph.saved_tensors_hooks(_pack_cpu, _unpack_dev):
                y_h = _ep_all2all.ep_all2all_moe(
                    xr_h, w13_h, w2_h, wr_h, ids_s_full[s_lo:s_hi].contiguous(),
                    ep_group=ep_group, use_symm_p2p=True,
                )
            assert packed_count[0] > 2, "Expected streaming saved wave tensors to pass through saved_tensors_hooks"
            assert _diff_bits(y_h.detach(), y_n.detach()) == 0
            y_h.backward(dys_full[s_lo:s_hi].contiguous())
            if m_stream > 0:
                assert _cosine_f64(xr_h.grad, xr_n.grad) >= 0.9999
                assert _cosine_f64(wr_h.grad, wr_n.grad) >= 0.9999
            if float(w13_n.grad.abs().max().item()) > 0.0:
                assert _cosine_f64(w13_h.grad, w13_n.grad) >= 0.9999
                assert _cosine_f64(w2_h.grad, w2_n.grad) >= 0.9999

            # 2. Multi-wave recompute-in-backward path (large-M > _STREAM_MAX_SAVE_UNIQ_TOKENS)
            orig_cap = _ep_all2all._STREAM_MAX_SAVE_UNIQ_TOKENS
            orig_wmax = _ep_all2all._STREAM_WAVE_MAX_SLOTS
            try:
                _ep_all2all._STREAM_MAX_SAVE_UNIQ_TOKENS = 64
                _ep_all2all._STREAM_WAVE_MAX_SLOTS = 6000
                xr_r = xs_full[s_lo:s_hi].contiguous().clone().requires_grad_(True)
                w13_r = w13_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
                w2_r = w2_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
                wr_r = wts_s_full[s_lo:s_hi].contiguous().clone().requires_grad_(True)
                y_r = _ep_all2all.ep_all2all_moe(
                    xr_r, w13_r, w2_r, wr_r, ids_s_full[s_lo:s_hi].contiguous(),
                    ep_group=ep_group, use_symm_p2p=True,
                )
                assert _diff_bits(y_r.detach(), y_n.detach()) == 0
                y_r.backward(dys_full[s_lo:s_hi].contiguous())
                if m_stream > 0:
                    assert _cosine_f64(xr_r.grad, xr_n.grad) >= 0.9999
                    assert _cosine_f64(wr_r.grad, wr_n.grad) >= 0.9999
                if float(w13_n.grad.abs().max().item()) > 0.0:
                    assert _cosine_f64(w13_r.grad, w13_n.grad) >= 0.9999
                    assert _cosine_f64(w2_r.grad, w2_n.grad) >= 0.9999
            finally:
                _ep_all2all._STREAM_MAX_SAVE_UNIQ_TOKENS = orig_cap
                _ep_all2all._STREAM_WAVE_MAX_SLOTS = orig_wmax

            # 3. Zero host sync on warm streaming forward + backward (including m_local == 0 on rank 0!)
            def _warm_stream_fb():
                xf = xs_full[s_lo:s_hi].contiguous().clone().requires_grad_(True)
                w13f = w13_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
                w2f = w2_full[rank * E_local : (rank + 1) * E_local].contiguous().clone().requires_grad_(True)
                wf = wts_s_full[s_lo:s_hi].contiguous().clone().requires_grad_(True)
                yf = _ep_all2all.ep_all2all_moe(
                    xf, w13f, w2f, wf, ids_s_full[s_lo:s_hi].contiguous(),
                    ep_group=ep_group, use_symm_p2p=True,
                )
                yf.backward(dys_full[s_lo:s_hi].contiguous())

            assert_zero_host_sync(_warm_stream_fb, warmup=1)
    dist.barrier()


def _cudagraph_parity_worker(
    rank: int,
    world_size: int,
    model_specs: list[tuple[str, int, int, int, int]],
) -> None:
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    stream = torch.cuda.Stream(device=dev)

    for model_name, E, K, H, I in model_specs:
        g = torch.Generator(device="cpu").manual_seed(40460 + E + H)
        w13_full = (torch.randn((E, 2 * I, H), generator=g, dtype=torch.bfloat16) * (H ** -0.5)).to(dev)
        w2_full = (torch.randn((E, H, I), generator=g, dtype=torch.bfloat16) * (I ** -0.5)).to(dev)
        E_local = E // world_size
        w13_local = w13_full[rank * E_local : (rank + 1) * E_local].contiguous()
        w2_local = w2_full[rank * E_local : (rank + 1) * E_local].contiguous()

        for m_local in (1, 32):
            x_buf = torch.empty((m_local, H), dtype=torch.bfloat16, device=dev)
            ids_buf = torch.empty((m_local, K), dtype=torch.int32, device=dev)
            wts_buf = torch.empty((m_local, K), dtype=torch.float32, device=dev)
            out_buf = torch.empty((m_local, H), dtype=torch.bfloat16, device=dev)

            ids_init, wts_init = _make_routing("uniform", m_local, E, K, seed=100 + rank + m_local)
            x_buf.copy_(torch.randn((m_local, H), dtype=torch.bfloat16, device=dev))
            ids_buf.copy_(ids_init.to(dev))
            wts_buf.copy_(wts_init.to(dev))

            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    _ep_all2all.ep_all2all_moe_forward(
                        x_buf, w13_local, w2_local, wts_buf, ids_buf,
                        ep_group=ep_group, out=out_buf,
                    )
            torch.cuda.current_stream().wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                _ep_all2all.ep_all2all_moe_forward(
                    x_buf, w13_local, w2_local, wts_buf, ids_buf,
                    ep_group=ep_group, out=out_buf,
                )

            for step in range(4):
                gx = torch.Generator(device="cpu").manual_seed(5000 + E + m_local * 10 + step + rank)
                x_new = torch.randn((m_local, H), generator=gx, dtype=torch.bfloat16).to(dev)
                ids_new, wts_new = _make_routing(
                    "skewed" if step % 2 else "uniform",
                    m_local, E, K, seed=6000 + E + step + rank,
                    pad_frac=0.25 if step == 2 else 0.0,
                )
                x_buf.copy_(x_new)
                ids_buf.copy_(ids_new.to(dev))
                wts_buf.copy_(wts_new.to(dev))
                graph.replay()
                torch.cuda.synchronize()
                y_ref = _sm100_moe.sm100_swiglu_moe_forward(
                    x_buf, w13_full, w2_full, wts_buf, ids_buf, ep_tree_leaves=0,
                )
                assert_p2p_vs_single_gpu_0ulp(
                    out_buf,
                    y_ref,
                    label=f"CUDA Graph replay {model_name} M={m_local} step={step}",
                    rank=rank,
                    world_size=world_size,
                )
    dist.barrier()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("ep_size", [2, 4])
def test_ep_all2all_forward_zero_ulp_qwen35_and_qwen38(ep_size: int) -> None:
    _require_ep_sm100_multi_gpu(ep_size)

    model_specs = [
        ("qwen35", 256, 8, 2048, 512),
        ("qwen38", 512, 10, 2560, 640),
        ("wide_h3072", 64, 8, 3072, 768),
    ]
    scenarios = [
        ("plus1_m1_uniform", [1] * ep_size, "uniform", 0.0, False),
        ("plus1_m17_skewed", [17] * ep_size, "skewed", 0.0, False),
        ("plus1_m129_uniform", [129] * ep_size, "uniform", 0.0, False),
        ("m256_uniform", [256] * ep_size, "uniform", 0.0, False),
        ("m256_skewed", [256] * ep_size, "skewed", 0.0, False),
        ("plus1_m1025_skewed", [1025] * ep_size, "skewed", 0.0, False),
        ("padded_neg1", [33] * ep_size, "uniform", 0.25, False),
        ("empty_recv_ranks", [19] * ep_size, "uniform", 0.0, True),
        (
            "empty_token_rank",
            [65 if r != 1 else 0 for r in range(ep_size)],
            "skewed",
            0.0,
            False,
        ),
        (
            "stream_ragged_m0",
            [0] + [1025 if r == 1 else 17 + 19 * r for r in range(1, ep_size)],
            "skewed",
            0.1,
            False,
        ),
    ]
    run_nccl_mp(_fwd_parity_worker, ep_size, model_specs, scenarios)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("ep_size", [2, 4])
def test_ep_all2all_backward_parity_qwen35_and_qwen38(ep_size: int) -> None:
    _require_ep_sm100_multi_gpu(ep_size)

    model_specs = [
        ("qwen35", 256, 8, 2048, 512),
        ("qwen38", 512, 10, 2560, 640),
    ]
    cases = [
        ("m17_uniform", [17] * ep_size, "uniform", 0.0, False),
        ("m129_skewed", [129] * ep_size, "skewed", 0.0, False),
        ("padded_neg1", [33] * ep_size, "uniform", 0.25, False),
        ("empty_recv_ranks", [17] * ep_size, "uniform", 0.0, True),
        (
            "empty_token_rank",
            [33 if r != 1 else 0 for r in range(ep_size)],
            "skewed",
            0.0,
            False,
        ),
        (
            "stream_ragged_m0",
            [0] + [1025 if r == 1 else 17 + 19 * r for r in range(1, ep_size)],
            "skewed",
            0.1,
            False,
        ),
    ]
    run_nccl_mp(_bwd_parity_worker, ep_size, model_specs, cases)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("ep_size", [2, 4])
def test_ep_all2all_cudagraph_zero_ulp_qwen35_and_qwen38(ep_size: int) -> None:
    _require_ep_sm100_multi_gpu(ep_size)

    model_specs = [
        ("qwen35", 256, 8, 2048, 512),
        ("qwen38", 512, 10, 2560, 640),
    ]
    run_nccl_mp(_cudagraph_parity_worker, ep_size, model_specs)


def _ep8_tree_parity_worker(rank: int, world_size: int) -> None:
    from invariant_kernel.kernels.common.dist_p2p import canonical_bf16_tree_reduce

    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    E, K, H, I = 512, 10, 2560, 640
    E_local = E // world_size

    g = torch.Generator(device="cpu").manual_seed(80880 + E)
    w13_full = (torch.randn((E, 2 * I, H), generator=g, dtype=torch.bfloat16) * (H ** -0.5)).to(dev)
    w2_full = (torch.randn((E, H, I), generator=g, dtype=torch.bfloat16) * (I ** -0.5)).to(dev)
    w13_local = w13_full[rank * E_local : (rank + 1) * E_local].contiguous()
    w2_local = w2_full[rank * E_local : (rank + 1) * E_local].contiguous()

    scenarios = [
        ("uniform_32", [32] * world_size, "uniform", 0.0),
        ("ragged_skewed", [17 + 7 * r for r in range(world_size)], "skewed", 0.1),
        ("empty_rank0", [0] + [19 + 5 * r for r in range(1, world_size)], "uniform", 0.0),
        ("stream_ragged_m0", [0] + [1025 if r == 1 else 257 + 19 * r for r in range(1, world_size)], "skewed", 0.05),
    ]
    for scen_name, m_per_rank, routing_kind, pad_frac in scenarios:
        m_local = m_per_rank[rank]
        m_total = sum(m_per_rank)
        g_in = torch.Generator(device="cpu").manual_seed(9100 + m_total + len(scen_name))
        x_full = torch.randn((m_total, H), generator=g_in, dtype=torch.bfloat16).to(dev)
        dy_full = torch.randn((m_total, H), generator=g_in, dtype=torch.bfloat16).to(dev)
        shared_full = torch.randn((8, m_total, H), generator=g_in, dtype=torch.bfloat16).to(dev)
        ids_full, wts_full = _make_routing(
            routing_kind, m_total, E, K, seed=7100 + m_total + len(scen_name), pad_frac=pad_frac,
        )
        ids_full_dev = ids_full.to(dev)
        wts_full_dev = wts_full.to(dev)

        start = sum(m_per_rank[:rank])
        end = start + m_local
        x_local = x_full[start:end].contiguous()
        ids_local = ids_full_dev[start:end].contiguous()
        wts_local = wts_full_dev[start:end].contiguous()
        shared_local = shared_full[:, start:end, :].contiguous()

        # 1. Exact 8-leaf rollout oracle (8 separate 64E slices + canonical 8-leaf BF16 binary tree).
        if m_local > 0:
            routed_leaves8 = torch.stack(
                [
                    _sm100_moe.sm100_swiglu_moe_forward(
                        x_local,
                        w13_full[o * 64 : (o + 1) * 64],
                        w2_full[o * 64 : (o + 1) * 64],
                        wts_local,
                        ids_local,
                        expert_offset=o * 64,
                        ep_tree_leaves=0,
                    )
                    for o in range(8)
                ],
                dim=0,
            )
            y_rollout_routed = canonical_bf16_tree_reduce(routed_leaves8)
            y_rollout_shared = canonical_bf16_tree_reduce(
                (routed_leaves8.float() + shared_local.float()).to(torch.bfloat16)
            )
        else:
            y_rollout_routed = torch.empty((0, H), dtype=torch.bfloat16, device=dev)
            y_rollout_shared = torch.empty((0, H), dtype=torch.bfloat16, device=dev)

        # 2. Forward 0-ULP parity across EP=1, EP=world_size P2P, and EP=world_size NCCL (with & without shared).
        for label, sh in (("routed_only", None), ("with_shared8", shared_local)):
            y_ep1 = _ep_all2all.ep_all2all_moe_forward(
                x_local, w13_full, w2_full, wts_local, ids_local,
                ep_group=None, ep_tree_leaves=8, shared_leaves=sh,
            )
            y_p2p = _ep_all2all.ep_all2all_moe_forward(
                x_local, w13_local, w2_local, wts_local, ids_local,
                ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=8, shared_leaves=sh,
            )
            y_nccl = _ep_all2all.ep_all2all_moe_forward(
                x_local, w13_local, w2_local, wts_local, ids_local,
                ep_group=ep_group, use_symm_p2p=False, ep_tree_leaves=8, shared_leaves=sh,
            )
            y_oracle = y_rollout_routed if sh is None else y_rollout_shared
            assert _diff_bits(y_ep1, y_oracle) == 0, f"EP=1 ep_tree_leaves=8 mismatch ({scen_name}, {label})"
            assert _diff_bits(y_p2p, y_ep1) == 0, f"EP={world_size} P2P ep_tree_leaves=8 mismatch ({scen_name}, {label})"
            assert _diff_bits(y_nccl, y_ep1) == 0, f"EP={world_size} NCCL ep_tree_leaves=8 mismatch ({scen_name}, {label})"

        # 3. Differentiable forward (0-ULP) + backward parity (including shared_leaves [8, M, H] grad).
        x_ref = x_full.clone().requires_grad_(True)
        w13_ref = w13_full.clone().requires_grad_(True)
        w2_ref = w2_full.clone().requires_grad_(True)
        wts_ref = wts_full_dev.clone().requires_grad_(True)
        sh_ref = shared_full.clone().requires_grad_(True)
        y_ref = _ep_all2all.ep_all2all_moe(
            x_ref, w13_ref, w2_ref, wts_ref, ids_full_dev,
            ep_group=None, ep_tree_leaves=8, shared_leaves=sh_ref,
        )
        y_ref.backward(dy_full)

        x_loc = x_local.clone().requires_grad_(True)
        w13_loc = w13_local.clone().requires_grad_(True)
        w2_loc = w2_local.clone().requires_grad_(True)
        wts_loc = wts_local.clone().requires_grad_(True)
        sh_loc = shared_local.clone().requires_grad_(True)
        dy_loc = dy_full[start:end].contiguous()
        y_ep = _ep_all2all.ep_all2all_moe(
            x_loc, w13_loc, w2_loc, wts_loc, ids_local,
            ep_group=ep_group, ep_tree_leaves=8, shared_leaves=sh_loc,
        )
        assert _diff_bits(y_ep, y_ref.detach()[start:end]) == 0, (
            f"EP={world_size} autograd ep_tree_leaves=8 fwd mismatch ({scen_name}, rank={rank})"
        )
        y_ep.backward(dy_loc)

        assert sh_loc.grad is not None and sh_loc.grad.shape == (8, m_local, H)
        assert _diff_bits(sh_loc.grad, dy_loc.unsqueeze(0).expand(8, -1, -1).contiguous()) == 0
        if m_local > 0:
            assert _cosine_f64(x_loc.grad, x_ref.grad.detach()[start:end]) >= 0.9999
            assert _cosine_f64(wts_loc.grad, wts_ref.grad.detach()[start:end]) >= 0.9999
        dw13_ref_s = w13_ref.grad.detach()[rank * E_local : (rank + 1) * E_local]
        dw2_ref_s = w2_ref.grad.detach()[rank * E_local : (rank + 1) * E_local]
        if float(dw13_ref_s.abs().max().item()) > 0.0:
            assert _cosine_f64(w13_loc.grad, dw13_ref_s) >= 0.9999
        if float(dw2_ref_s.abs().max().item()) > 0.0:
            assert _cosine_f64(w2_loc.grad, dw2_ref_s) >= 0.9999
    dist.barrier()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("ep_size", [4, 8])
def test_ep_all2all_ep8_tree_0ulp_forward_and_backward_parity(ep_size: int) -> None:
    _require_ep_sm100_multi_gpu(ep_size)
    run_nccl_mp(_ep8_tree_parity_worker, ep_size)


def _large_m_ep4_worker(rank: int, world_size: int) -> None:
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    E, H, I, K = 512, 2560, 512, 10
    E_local = E // world_size

    g_w = torch.Generator(device="cpu").manual_seed(70701)
    w13_full = (torch.randn((E, 2 * I, H), generator=g_w, dtype=torch.bfloat16) * (H ** -0.5)).to(dev)
    w2_full = (torch.randn((E, H, I), generator=g_w, dtype=torch.bfloat16) * (I ** -0.5)).to(dev)
    w13_local = w13_full[rank * E_local : (rank + 1) * E_local].contiguous()
    w2_local = w2_full[rank * E_local : (rank + 1) * E_local].contiguous()

    # 1. Exact 0-ULP forward parity (EP=1 == EP=4 SymmP2P) across large-M and ragged uneven ranks
    #    (including M_local=0 on rank 0) for ep_tree_leaves in (0, 4, 8).
    fwd_cases: list[tuple[str, list[int], str]] = [
        ("m4096", [4096] * world_size, "uniform"),
        ("m16384", [16384] * world_size, "skewed"),
        ("m32768", [32768] * world_size, "uniform"),
        ("m65536_2wave", [65536] * world_size, "uniform"),
        ("ragged_m0", [0, 4097, 16385, 32769][:world_size], "skewed"),
    ]
    for cname, m_per_rank, rkind in fwd_cases:
        m_local = m_per_rank[rank]
        gx = torch.Generator(device="cpu").manual_seed(81000 + rank + len(cname) + m_local)
        x_loc = torch.randn((m_local, H), generator=gx, dtype=torch.bfloat16).to(dev)
        ids_cpu, wts_cpu = _make_routing(rkind, m_local, E, K, seed=82000 + rank + m_local)
        ids_loc = ids_cpu.to(dev)
        wts_loc = wts_cpu.to(dev)

        for leaves in (0, 4, 8):
            sh_loc = (
                torch.randn((leaves, m_local, H), generator=gx, dtype=torch.bfloat16).to(dev)
                if leaves > 0
                else None
            )
            y_ep1 = _ep_all2all.ep_all2all_moe_forward(
                x_loc, w13_full, w2_full, wts_loc, ids_loc,
                ep_group=None, ep_tree_leaves=leaves, shared_leaves=sh_loc,
            )
            y_p2p = _ep_all2all.ep_all2all_moe_forward(
                x_loc, w13_local, w2_local, wts_loc, ids_loc,
                ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=leaves, shared_leaves=sh_loc,
            )
            assert _diff_bits(y_p2p, y_ep1) == 0, (
                f"Large-M 0-ULP mismatch ({cname}, leaves={leaves}, rank={rank}, m_local={m_local})"
            )
            del y_ep1, y_p2p, sh_loc
        del x_loc, ids_loc, wts_loc

    # Release full weights before 64K backward parity (compares EP=4 SymmP2P vs EP=4 NCCL on exact same batch).
    del w13_full, w2_full
    torch.cuda.empty_cache()

    # 2. Gate 2 backward parity (dx, dw13, dw2, droute, dshared) at 4K, 32K (1-wave), 64K (2-wave), and ragged m0.
    bwd_cases: list[tuple[str, list[int], str, int]] = [
        ("bwd_m4096_l8", [4096] * world_size, "uniform", 8),
        ("bwd_m32768_l8", [32768] * world_size, "uniform", 8),
        ("bwd_m65536_2wave_l8", [65536] * world_size, "uniform", 8),
        ("bwd_ragged_m0_l4", [0, 4097, 8193, 16385][:world_size], "skewed", 4),
    ]
    for cname, m_per_rank, rkind, leaves in bwd_cases:
        m_local = m_per_rank[rank]
        gx = torch.Generator(device="cpu").manual_seed(85000 + rank + m_local + leaves)
        x_base = torch.randn((m_local, H), generator=gx, dtype=torch.bfloat16).to(dev)
        dy_base = torch.randn((m_local, H), generator=gx, dtype=torch.bfloat16).to(dev)
        sh_base = torch.randn((leaves, m_local, H), generator=gx, dtype=torch.bfloat16).to(dev)
        ids_cpu, wts_cpu = _make_routing(rkind, m_local, E, K, seed=86000 + rank + m_local)
        ids_loc = ids_cpu.to(dev)
        wts_base = wts_cpu.to(dev)

        x_n = x_base.clone().requires_grad_(True)
        w13_n = w13_local.clone().requires_grad_(True)
        w2_n = w2_local.clone().requires_grad_(True)
        wts_n = wts_base.clone().requires_grad_(True)
        sh_n = sh_base.clone().requires_grad_(True)
        y_n = _ep_all2all.ep_all2all_moe(
            x_n, w13_n, w2_n, wts_n, ids_loc,
            ep_group=ep_group, use_symm_p2p=False, ep_tree_leaves=leaves, shared_leaves=sh_n,
        )
        y_n.backward(dy_base)

        x_p = x_base.clone().requires_grad_(True)
        w13_p = w13_local.clone().requires_grad_(True)
        w2_p = w2_local.clone().requires_grad_(True)
        wts_p = wts_base.clone().requires_grad_(True)
        sh_p = sh_base.clone().requires_grad_(True)
        y_p = _ep_all2all.ep_all2all_moe(
            x_p, w13_p, w2_p, wts_p, ids_loc,
            ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=leaves, shared_leaves=sh_p,
        )
        assert _diff_bits(y_p.detach(), y_n.detach()) == 0, f"Fwd SymmP2P!=NCCL ({cname}, rank={rank})"
        y_p.backward(dy_base)

        assert _diff_bits(sh_p.grad, dy_base.unsqueeze(0).expand(leaves, -1, -1).contiguous()) == 0
        if m_local > 0:
            assert _cosine_f64(x_p.grad, x_n.grad) >= 0.9999, f"dx parity fail ({cname}, rank={rank})"
            assert _cosine_f64(wts_p.grad, wts_n.grad) >= 0.9999, f"droute parity fail ({cname}, rank={rank})"
        if float(w13_n.grad.abs().max().item()) > 0.0:
            assert _cosine_f64(w13_p.grad, w13_n.grad) >= 0.9999, f"dw13 parity fail ({cname}, rank={rank})"
        if float(w2_n.grad.abs().max().item()) > 0.0:
            assert _cosine_f64(w2_p.grad, w2_n.grad) >= 0.9999, f"dw2 parity fail ({cname}, rank={rank})"

        # 3. Zero host sync & zero VRAM leak across repeated steps on M_local=32768.
        if cname == "bwd_m32768_l8":
            def _warm_fb():
                xf = x_base.detach().requires_grad_(True)
                w13f = w13_local.detach().requires_grad_(True)
                w2f = w2_local.detach().requires_grad_(True)
                wf = wts_base.detach().requires_grad_(True)
                shf = sh_base.detach().requires_grad_(True)
                yf = _ep_all2all.ep_all2all_moe(
                    xf, w13f, w2f, wf, ids_loc,
                    ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=leaves, shared_leaves=shf,
                )
                yf.backward(dy_base)

            assert_zero_host_sync(_warm_fb, warmup=1)
            ws = _ep_all2all._get_or_init_symm_workspace(ep_group, dev, world_size, rank, hidden=H)
            assert ws is not None
            assert ws.pool.capacity_bytes <= _ep_all2all._EP_SYMM_MAX_BYTES
            torch.cuda.synchronize()
            base_alloc = torch.cuda.memory_allocated(dev)
            for _ in range(4):
                _warm_fb()
            torch.cuda.synchronize()
            end_alloc = torch.cuda.memory_allocated(dev)
            assert end_alloc == base_alloc, f"Per-step VRAM leak detected: {end_alloc - base_alloc} bytes"

        del x_base, dy_base, sh_base, ids_loc, wts_base
        del x_n, w13_n, w2_n, wts_n, sh_n, y_n, x_p, w13_p, w2_p, wts_p, sh_p, y_p
    dist.barrier()


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
def test_ep_all2all_large_m_0ulp_bwd_and_static_vram_ep4() -> None:
    _require_ep_sm100_multi_gpu(4)
    run_nccl_mp(_large_m_ep4_worker, 4)


def test_symm_p2p_pool_rejects_cross_node_group_without_rendezvous(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from invariant_kernel.kernels.common import dist_p2p

    rendezvous_calls = 0

    def _forbidden_rendezvous(*_args, **_kwargs):
        nonlocal rendezvous_calls
        rendezvous_calls += 1
        raise AssertionError("_symm_mem.rendezvous must not be called for cross-node PG")

    fake_symm = SimpleNamespace(
        get_backend=lambda _dev: "CUDA",
        empty=lambda *_a, **_kw: _forbidden_rendezvous(),
        rendezvous=_forbidden_rendezvous,
    )
    monkeypatch.setattr(dist_p2p, "_symm_mem", fake_symm)
    monkeypatch.setattr(dist_p2p, "_HAS_SYMM_MEM", True)
    monkeypatch.setattr(dist_p2p, "is_sm100", lambda *_a, **_kw: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    pg_cross = SimpleNamespace(group_name="ep16_cross_node_test")
    monkeypatch.setattr(dist, "get_backend", lambda _group=None: "nccl")
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 16 if group is pg_cross else 32)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)

    intra_results: list[bool] = []
    orig_check = dist_p2p._is_intra_node_process_group

    def _spy_check(pg, device, world_size):
        res = orig_check(pg, device, world_size)
        intra_results.append(res)
        return res

    monkeypatch.setattr(dist_p2p, "_is_intra_node_process_group", _spy_check)

    pool = dist_p2p.SymmP2PPool.get_or_create(
        pg_cross,
        torch.device("cuda", 0),
        4096,
        expected_world_size=16,
        tag="ep_all2all",
    )
    assert pool is None
    assert rendezvous_calls == 0
    assert intra_results == [False]

    # Case 2: world_size <= dev_cnt, but global world_size > dev_cnt and PG spans two nodes via TCPStore.
    class _FakeStore:
        def __init__(self, initial: dict[str, bytes] | None = None) -> None:
            self.data: dict[str, bytes] = dict(initial or {})

        def set(self, key: str, val: bytes) -> None:
            self.data[key] = val.encode("utf-8") if isinstance(val, str) else bytes(val)

        def get(self, key: str) -> bytes:
            return self.data[key]

    pg_strided = SimpleNamespace(group_name="ep4_strided_test")
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4 if group is pg_strided else 16)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_global_rank", lambda _pg, r: [0, 8, 9, 10][r])
    monkeypatch.setattr(dist_p2p, "_local_host_identity", lambda: b"host-a")

    store_two_hosts = _FakeStore(
        {
            "invrl_symm_host_id/8": b"host-b",
            "invrl_symm_host_id/9": b"host-b",
            "invrl_symm_host_id/10": b"host-b",
        }
    )
    monkeypatch.setattr(dist.distributed_c10d, "_get_process_group_store", lambda _pg: store_two_hosts)
    assert orig_check(pg_strided, torch.device("cuda", 0), 4) is False

    # Case 3: fail closed when store is unavailable while global world_size > dev_cnt.
    monkeypatch.setattr(dist.distributed_c10d, "_get_process_group_store", lambda _pg: None)
    assert orig_check(pg_strided, torch.device("cuda", 0), 4) is False

    # Case 4: all PG ranks share the same host identity -> allow SymmMem even on 16-GPU job.
    store_one_host = _FakeStore(
        {
            "invrl_symm_host_id/8": b"host-a",
            "invrl_symm_host_id/9": b"host-a",
            "invrl_symm_host_id/10": b"host-a",
        }
    )
    monkeypatch.setattr(dist.distributed_c10d, "_get_process_group_store", lambda _pg: store_one_host)
    assert orig_check(pg_strided, torch.device("cuda", 0), 4) is True

    # Case 4b: Ray per-worker `CUDA_VISIBLE_DEVICES=<1 GPU>` (`dev_cnt == 1 < world_size == 8`):
    # MUST NOT reject early before checking TCPStore host identity!
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    pg_ray_ep8 = SimpleNamespace(group_name="ray_ep8_test")
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 8 if group is pg_ray_ep8 else 32)
    monkeypatch.setattr(dist, "get_global_rank", lambda _pg, r: r)
    store_ray_same_node = _FakeStore({f"invrl_symm_host_id/{r}": b"host-a" for r in range(8)})
    monkeypatch.setattr(dist.distributed_c10d, "_get_process_group_store", lambda _pg: store_ray_same_node)
    assert orig_check(pg_ray_ep8, torch.device("cuda", 0), 8) is True

    store_ray_two_nodes = _FakeStore(
        {f"invrl_symm_host_id/{r}": (b"host-a" if r < 4 else b"host-b") for r in range(8)}
    )
    monkeypatch.setattr(dist.distributed_c10d, "_get_process_group_store", lambda _pg: store_ray_two_nodes)
    assert orig_check(pg_ray_ep8, torch.device("cuda", 0), 8) is False

    monkeypatch.setattr(dist.distributed_c10d, "_get_process_group_store", lambda _pg: None)
    assert orig_check(pg_ray_ep8, torch.device("cuda", 0), 8) is False
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)

    # Case 5: NVSHMEM backend enables cross-node SymmMem even when world_size > dev_cnt.
    fake_nvshmem = SimpleNamespace(get_backend=lambda _dev: "NVSHMEM")
    monkeypatch.setattr(dist_p2p, "_symm_mem", fake_nvshmem)
    assert orig_check(pg_cross, torch.device("cuda", 0), 16) is True

    # Case 6: Hybrid CUDA-NCCL backend parsing (`cpu:gloo,cuda:nccl` from VeRL Ray WorkerDict).
    for ok_backend in (
        "nccl",
        "NCCL",
        "cpu:gloo,cuda:nccl",
        "CUDA:NCCL,CPU:GLOO",
        "cpu:gloo, cuda:nccl",
        "cuda:nccl",
    ):
        assert dist_p2p._is_cuda_nccl_backend(ok_backend) is True, ok_backend
    for bad_backend in (
        "gloo",
        "cpu:gloo",
        "cpu:gloo,cuda:gloo",
        "cpu:nccl",
        "notcuda:nccl",
        "cuda:nccl2",
        "",
        None,
    ):
        assert dist_p2p._is_cuda_nccl_backend(bad_backend) is False, bad_backend

    # Verify SymmP2PPool.get_or_create accepts `cpu:gloo,cuda:nccl` into _is_intra_node_process_group
    # and rejects pure `cpu:gloo` before reaching _is_intra_node_process_group.
    monkeypatch.setattr(dist_p2p, "_symm_mem", fake_symm)
    pg_hybrid = SimpleNamespace(group_name="ep16_hybrid_backend_test")
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 16 if group is pg_hybrid else 32)
    monkeypatch.setattr(dist, "get_backend", lambda _group=None: "cpu:gloo,cuda:nccl")
    intra_results.clear()
    assert (
        dist_p2p.SymmP2PPool.get_or_create(
            pg_hybrid,
            torch.device("cuda", 0),
            4096,
            expected_world_size=16,
            tag="ep_all2all",
        )
        is None
    )
    assert intra_results == [False]

    pg_gloo = SimpleNamespace(group_name="ep16_cpu_gloo_only_test")
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 16 if group is pg_gloo else 32)
    monkeypatch.setattr(dist, "get_backend", lambda _group=None: "cpu:gloo")
    intra_results.clear()
    assert (
        dist_p2p.SymmP2PPool.get_or_create(
            pg_gloo,
            torch.device("cuda", 0),
            4096,
            expected_world_size=16,
            tag="ep_all2all",
        )
        is None
    )
    assert intra_results == []


def test_ep_all2all_stream_max_save_uniq_tokens_covers_glm5_rl_budget() -> None:
    """Guard `_STREAM_MAX_SAVE_UNIQ_TOKENS >= 655360` (`81920 * 8`) matching `configs/rl/models/glm5.yaml`."""
    from pathlib import Path
    import re
    from invariant_kernel.kernels.common.moe import ep_all2all as _ep_mod

    assert _ep_mod._STREAM_MAX_SAVE_UNIQ_TOKENS >= 655360
    glm5_cfg = (
        Path(__file__).resolve().parents[2] / "configs" / "rl" / "models" / "glm5.yaml"
    ).read_text(encoding="utf-8")
    m = re.search(r"ppo_max_token_len_per_gpu:\s*(\d+)", glm5_cfg)
    assert m is not None, "Expected ppo_max_token_len_per_gpu in configs/rl/models/glm5.yaml"
    ppo_max_tok = int(m.group(1))
    assert _ep_mod._STREAM_MAX_SAVE_UNIQ_TOKENS >= ppo_max_tok * 8, (
        f"_STREAM_MAX_SAVE_UNIQ_TOKENS={_ep_mod._STREAM_MAX_SAVE_UNIQ_TOKENS} < "
        f"glm5.yaml ppo_max_token_len_per_gpu ({ppo_max_tok}) * EP=8"
    )


def test_cpu_shm_exchange_uses_symm_pool_without_nccl(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import threading
    from invariant_kernel.kernels.common.moe import ep_all2all as _ep_mod

    def _forbidden_collective(*_args, **_kwargs):
        raise AssertionError("NCCL/Gloo object collective must not be called in _CpuShmMExchange.create")

    monkeypatch.setattr(dist, "broadcast_object_list", _forbidden_collective)
    monkeypatch.setattr(dist, "all_gather_object", _forbidden_collective)

    ep_size = 4
    shared_peer_u8 = [torch.full((2048,), 0xA5, dtype=torch.uint8) for _ in range(ep_size)]
    cpu_barriers = {
        0: threading.Barrier(ep_size, timeout=10.0),
        1: threading.Barrier(ep_size, timeout=10.0),
    }

    class _FakeSymmPool:
        def __init__(self, rank: int) -> None:
            self.rank = rank
            self.world_size = ep_size
            self.peer_u8 = shared_peer_u8
            self.barrier_channels: list[int] = []

        def ensure_capacity(self, min_bytes: int) -> bool:
            assert min_bytes <= shared_peer_u8[0].numel()
            return True

        def barrier(self, channel: int = 0) -> None:
            assert channel in (0, 1)
            self.barrier_channels.append(channel)
            cpu_barriers[channel].wait()

    pools = [_FakeSymmPool(r) for r in range(ep_size)]

    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    before_shm = set(os.listdir(shm_dir)) if shm_dir is not None else set()

    results: list[object] = [None] * ep_size
    errors: list[BaseException] = []

    def _worker(r: int) -> None:
        try:
            results[r] = _ep_mod._CpuShmMExchange.create(pools[r], ep_size, r)
        except BaseException as exc:  # pragma: no cover - test failure path
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(ep_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    try:
        assert not errors
        assert all(isinstance(ex, _ep_mod._CpuShmMExchange) for ex in results)
        for p in pools:
            assert p.barrier_channels == [0, 1, 0, 1]
        for buf in shared_peer_u8:
            assert bool((buf[:1024] == 0).all().item())
        if shm_dir is not None:
            after_shm = set(os.listdir(shm_dir))
            leaked = [name for name in (after_shm - before_shm) if name.startswith("invrl_ep_m_")]
            assert not leaked
    finally:
        for ex in results:
            if isinstance(ex, _ep_mod._CpuShmMExchange):
                if hasattr(ex, "close"):
                    ex.close()
                elif getattr(ex, "_mm", None) is not None:
                    _ep_mod._close_shm_mmap(ex._mm)


def test_symm_p2p_pool_rotates_eager_barrier_channels_and_isolates_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    from invariant_kernel.kernels.common import dist_p2p

    barrier_calls: list[int] = []
    events: list[str] = []
    capturing_flag = [False]
    world_size = 4

    class _FakeHdl:
        def __init__(self) -> None:
            self.world_size = world_size
            self.rank = 0
            self.buffer_ptrs = [0x1000 + 0x100 * r for r in range(world_size)]
            self._bufs = [torch.zeros((4096,), dtype=torch.uint8) for _ in range(world_size)]

        def get_buffer(self, r: int, shape, dtype, storage_offset: int = 0):
            del storage_offset
            return self._bufs[r][: shape[0]].view(dtype)

        def barrier(self, channel: int = 0, timeout_ms: int = 0) -> None:
            del timeout_ms
            barrier_calls.append(int(channel))

    fake_hdl = _FakeHdl()

    def _fake_rendezvous(_buf, _pg):
        events.append("rendezvous")
        return fake_hdl

    fake_symm = SimpleNamespace(
        get_backend=lambda _dev: "CUDA",
        empty=lambda shape, dtype=torch.uint8, device=None: torch.zeros(shape, dtype=dtype),
        rendezvous=_fake_rendezvous,
    )
    orig_tensor = torch.tensor

    def _cpu_tensor(data, *args, **kwargs):
        if "device" in kwargs:
            kwargs = dict(kwargs, device="cpu")
        return orig_tensor(data, *args, **kwargs)

    default_stream_obj = SimpleNamespace(synchronize=lambda: events.append("sync_default"))
    cur_stream_obj = SimpleNamespace(synchronize=lambda: events.append("sync_cur"))

    monkeypatch.setattr(dist_p2p, "_symm_mem", fake_symm)
    monkeypatch.setattr(dist_p2p, "_HAS_SYMM_MEM", True)
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_kw: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "default_stream", lambda *_a, **_kw: default_stream_obj)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_kw: cur_stream_obj)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing_flag[0])
    monkeypatch.setattr(torch, "tensor", _cpu_tensor)

    class _FakePG:
        group_name = "ep4_rotate_test"

    pg = _FakePG()
    pool = dist_p2p.SymmP2PPool(pg, "ep4_rotate_test", torch.device("cuda", 0), world_size, tag="rotate")
    assert pool.ensure_capacity(4096) is True
    assert "sync_default" in events and "sync_cur" in events and "rendezvous" in events
    assert events.index("sync_default") < events.index("rendezvous")
    assert events.index("sync_cur") < events.index("rendezvous")
    assert barrier_calls == [0]

    for _ in range(9):
        pool.barrier(channel=0)
    assert barrier_calls == [0, 1, 2, 3, 4, 5, 6, 7, 0, 1]
    assert all(a != b for a, b in zip(barrier_calls, barrier_calls[1:]))

    # CUDA Graph capture/replay uses disjoint channels [8..15] without disturbing eager rotation.
    capturing_flag[0] = True
    for ch in (0, 1, 2, 0):
        pool.barrier(channel=ch)
    assert barrier_calls[-4:] == [8, 9, 10, 8]

    capturing_flag[0] = False
    pool.barrier(channel=0)
    assert barrier_calls[-1] == 2


@pytest.mark.gpu
@pytest.mark.sm100
def test_hier_leaf_kernels_zero_ulp_single_gpu() -> None:
    """Verify _wcomb_k10_multi_leaf_kernel + _hier_home_leaf_tree_combine_kernel 0-ULP vs EP=1."""
    _require_ep_sm100_multi_gpu(1)
    from invariant_kernel.kernels.common.moe import ep_hier_all2all as _hier

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    E, H, K = 512, 2560, 10
    M = 137

    g = torch.Generator(device="cpu").manual_seed(77331)
    ids_cpu, wts_cpu = _make_routing("skewed", M, E, K, seed=77332, pad_frac=0.2, all_pad_rows=(0, 17, 136))
    ids = ids_cpu.to(dev)
    wts = wts_cpu.to(dev)
    routed_slots = torch.randn((M * K, H), generator=g, dtype=torch.bfloat16).to(dev)
    inv_all = torch.arange(M * K, dtype=torch.int32, device=dev)
    inv_all = torch.where(ids.view(-1) >= 0, inv_all, -1)

    for num_nodes in (2, 4):
        e_node = E // num_nodes
        for leaves in (4, 8):
            leaves_per_node = leaves // num_nodes
            for use_shared in (False, True):
                sh = (
                    torch.randn((leaves, M, H), generator=g, dtype=torch.bfloat16).to(dev)
                    if use_shared
                    else None
                )
                ref = _sm100_moe.sm100_swiglu_moe_combine_slots(
                    routed_slots, wts, ids, E, inverse=inv_all, ep_tree_leaves=leaves, shared_leaves=sh,
                )

                node_leaves_list = []
                node_inv = torch.arange(M, dtype=torch.int32, device=dev).unsqueeze(1).expand(M, num_nodes).contiguous()
                for n in range(num_nodes):
                    mask_n = (ids >= n * e_node) & (ids < (n + 1) * e_node)
                    ids_n = torch.where(mask_n, ids - n * e_node, -1).contiguous()
                    wts_n = torch.where(mask_n, wts, 0.0).contiguous()
                    inv_n = torch.where(mask_n.view(-1), inv_all, -1).contiguous()
                    if leaves_per_node == 1:
                        y_n = _sm100_moe.sm100_swiglu_moe_combine_slots(
                            routed_slots, wts_n, ids_n, e_node, inverse=inv_n, ep_tree_leaves=0,
                        ).view(M, 1, H)
                    else:
                        y_n = torch.empty((M, leaves_per_node, H), dtype=torch.bfloat16, device=dev)
                        _ep_all2all._wcomb_k10_multi_leaf_kernel[(M,)](
                            routed_slots, wts_n.view(-1), ids_n.view(-1), inv_n, y_n,
                            H=H, E_node=e_node, NUM_LEAVES=leaves_per_node,
                            BLOCK_H=512, UNMASKED_H=True, num_warps=2, enable_fp_fusion=False,
                        )
                    node_leaves_list.append(y_n)

                # Merge with node 0 as MY_NODE and nodes 1..N-1 as remote.
                y_self = node_leaves_list[0]
                y_rem = torch.stack(node_leaves_list[1:], dim=1).transpose(0, 1).reshape(-1, leaves_per_node, H).contiguous()
                # Remap node_inv for remote nodes to index [r_node * M + tok] inside y_rem
                inv_mapped = node_inv.clone()
                for n in range(1, num_nodes):
                    inv_mapped[:, n] = (n - 1) * M + torch.arange(M, dtype=torch.int32, device=dev)
                out_hier = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
                dummy_y = torch.empty((1,), dtype=torch.bfloat16, device=dev)
                _hier._hier_home_leaf_tree_combine_kernel[(M,)](
                    y_self.view(-1), y_rem.view(-1), inv_mapped.view(-1),
                    sh if sh is not None else dummy_y, out_hier, M,
                    H=H, MY_NODE=0, NUM_NODES=num_nodes, LEAVES_PER_NODE=leaves_per_node,
                    NUM_LEAVES=leaves, HAS_SHARED=use_shared, BLOCK_H=512, UNMASKED_H=True,
                    num_warps=2, enable_fp_fusion=False,
                )
                assert _diff_bits(out_hier, ref) == 0, (
                    f"Single-GPU kernel 0-ULP mismatch N={num_nodes} leaves={leaves} shared={use_shared}"
                )


def _hier_virtual_multinode_worker(
    rank: int,
    world_size: int,
    num_nodes: int,
    local_ep_size: int,
) -> None:
    from invariant_kernel.kernels.common.moe import ep_hier_all2all as _hier

    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    node_id = rank // local_ep_size
    local_rank = rank % local_ep_size

    intra_pgs = [
        dist.new_group(list(range(n * local_ep_size, (n + 1) * local_ep_size)))
        for n in range(num_nodes)
    ]
    rail_pgs = [
        dist.new_group([n * local_ep_size + lr for n in range(num_nodes)])
        for lr in range(local_ep_size)
    ]
    intra_pg = intra_pgs[node_id]
    rail_pg = rail_pgs[local_rank]

    for E, K, H, I, leaf_modes in [
        (512, 10, 2560, 640, (4, 8, 0)),
        (256, 8, 2048, 512, (0,)),
    ]:
        hctx = _hier.get_or_init_hier_context(
            ep_group,
            dev,
            world_size,
            rank,
            hidden=H,
            explicit_groups=(num_nodes, local_ep_size, node_id, local_rank, intra_pg, rail_pg),
        )
        assert hctx is not None

        g_w = torch.Generator(device="cpu").manual_seed(81000 + world_size + E + H)
        w13_full = (torch.randn((E, 2 * I, H), generator=g_w, dtype=torch.bfloat16) * (H ** -0.5)).to(dev)
        w2_full = (torch.randn((E, H, I), generator=g_w, dtype=torch.bfloat16) * (I ** -0.5)).to(dev)
        e_local = E // world_size
        w13_part = w13_full[rank * e_local : (rank + 1) * e_local].contiguous().requires_grad_(True)
        w2_part = w2_full[rank * e_local : (rank + 1) * e_local].contiguous().requires_grad_(True)

        # Cover uniform, padded, ragged m_local=0 on rank 0, and single-node skew.
        scenarios = [
            ("uniform_m65", [65] * world_size, "uniform", 0.0, False),
            ("ragged_m0_skew", [0 if r == 0 else (513 if r == 3 else 19 + 7 * r) for r in range(world_size)], "skewed", 0.2, True),
        ]
        for s_name, m_list, kind, pad_frac, only_node0 in scenarios:
            xs, dys, idss, wtss = [], [], [], []
            for rr in range(world_size):
                m_r = m_list[rr]
                gx = torch.Generator(device="cpu").manual_seed(82000 + E + rr * 37 + m_r)
                xs.append(torch.randn((m_r, H), generator=gx, dtype=torch.bfloat16).to(dev))
                dys.append(torch.randn((m_r, H), generator=gx, dtype=torch.bfloat16).to(dev))
                ir, wr = _make_routing(
                    kind, m_r, E, K, seed=83000 + E + rr * 41 + m_r, pad_frac=pad_frac,
                    only_rank0_experts=(E // num_nodes if only_node0 else None),
                )
                idss.append(ir.to(dev))
                wtss.append(wr.to(dev))

            x_loc = xs[rank].clone().requires_grad_(True)
            dy_loc = dys[rank]
            ids_loc = idss[rank]
            wts_loc = wtss[rank].clone().requires_grad_(True)

            x_cat = torch.cat(xs, dim=0).requires_grad_(True)
            dy_cat = torch.cat(dys, dim=0)
            ids_cat = torch.cat(idss, dim=0)
            wts_cat = torch.cat(wtss, dim=0).requires_grad_(True)
            offs = [sum(m_list[:rr]) for rr in range(world_size + 1)]
            sl = slice(offs[rank], offs[rank + 1])

            for leaves in leaf_modes:
                for use_shared in ((False, True) if leaves > 0 else (False,)):
                    shs = []
                    for rr in range(world_size):
                        if use_shared:
                            gs = torch.Generator(device="cpu").manual_seed(84000 + rr + leaves)
                            shs.append(torch.randn((leaves, m_list[rr], H), generator=gs, dtype=torch.bfloat16).to(dev))
                    sh_loc = shs[rank].clone().requires_grad_(True) if use_shared else None
                    sh_cat = torch.cat(shs, dim=1).requires_grad_(True) if use_shared else None

                    w13_r = w13_full.clone().requires_grad_(True)
                    w2_r = w2_full.clone().requires_grad_(True)
                    x_c = x_cat.detach().clone().requires_grad_(True)
                    w_c = wts_cat.detach().clone().requires_grad_(True)
                    sh_c = sh_cat.detach().clone().requires_grad_(True) if sh_cat is not None else None

                    if w13_part.grad is not None:
                        w13_part.grad.zero_()
                    if w2_part.grad is not None:
                        w2_part.grad.zero_()
                    if x_loc.grad is not None:
                        x_loc.grad.zero_()
                    if wts_loc.grad is not None:
                        wts_loc.grad.zero_()
                    if sh_loc is not None and sh_loc.grad is not None:
                        sh_loc.grad.zero_()

                    y_hier = _ep_all2all.ep_all2all_moe(
                        x_loc, w13_part, w2_part, wts_loc, ids_loc,
                        ep_group=ep_group, use_symm_p2p=True,
                        ep_tree_leaves=leaves, shared_leaves=sh_loc,
                    )
                    y_hier.backward(dy_loc)

                    y_ref = _ep_all2all.ep_all2all_moe(
                        x_c, w13_r, w2_r, w_c, ids_cat,
                        ep_group=None, ep_tree_leaves=leaves, shared_leaves=sh_c,
                    )
                    y_ref.backward(dy_cat)

                    assert_p2p_vs_single_gpu_0ulp(
                        y_hier, y_ref[sl],
                        label=f"Hier N={num_nodes}xL={local_ep_size} E={E} leaves={leaves} shared={use_shared} {s_name}",
                        rank=rank, world_size=world_size,
                    )
                    if use_shared:
                        assert sh_loc is not None and sh_loc.grad is not None and sh_c is not None and sh_c.grad is not None
                        assert_p2p_vs_single_gpu_0ulp(
                            sh_loc.grad, sh_c.grad[:, sl],
                            label=f"Hier dshared N={num_nodes}xL={local_ep_size} leaves={leaves} {s_name}",
                            rank=rank, world_size=world_size,
                        )
                    if m_list[rank] > 0:
                        assert _cosine_f64(x_loc.grad, x_c.grad[sl]) >= 0.9999
                        assert _cosine_f64(wts_loc.grad, w_c.grad[sl]) >= 0.9999
                    assert _cosine_f64(w13_part.grad, w13_r.grad[rank * e_local : (rank + 1) * e_local]) >= 0.9999
                    assert _cosine_f64(w2_part.grad, w2_r.grad[rank * e_local : (rank + 1) * e_local]) >= 0.9999
    dist.barrier()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.parametrize("num_nodes,local_ep_size", [(2, 4), (4, 2)])
def test_hier_ep_all2all_virtual_multinode_zero_ulp_and_backward(
    num_nodes: int, local_ep_size: int,
) -> None:
    _require_ep_sm100_multi_gpu(num_nodes * local_ep_size)
    run_nccl_mp(_hier_virtual_multinode_worker, num_nodes * local_ep_size, num_nodes, local_ep_size)


def _deferred_shared_overlap_worker(rank: int, world_size: int) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD

    e_total, e_local, k_top, hidden, inter = 64, 64 // world_size, 10, 2560, 640
    g_w = torch.Generator(device="cpu").manual_seed(9101)
    w13_full = (torch.randn((e_total, 2 * inter, hidden), generator=g_w) * 0.02).to(torch.bfloat16).to(dev)
    w2_full = (torch.randn((e_total, hidden, inter), generator=g_w) * 0.02).to(torch.bfloat16).to(dev)
    w13_loc = w13_full[rank * e_local : (rank + 1) * e_local].contiguous()
    w2_loc = w2_full[rank * e_local : (rank + 1) * e_local].contiguous()

    sh_stream = torch.cuda.Stream(device=dev)
    overlap_ctx = (sh_stream, torch.cuda.Event(), torch.cuda.Event())

    # Test both single-shot (M=32) and streaming (M=1024) regimes with deferred stream-overlapped shared_leaves_fn.
    for m_loc in (32, 1024):
        g_in = torch.Generator(device="cpu").manual_seed(9200 + m_loc + rank)
        x_loc = (torch.randn((m_loc, hidden), generator=g_in) * 0.5).to(torch.bfloat16).to(dev)
        ids_loc, wts_loc = _make_routing("skewed", m_loc, e_total, k_top, seed=9300 + m_loc + rank)
        ids_loc = ids_loc.to(dev)
        wts_loc = wts_loc.to(dev)
        sh_src = (torch.randn((4, m_loc, hidden), generator=g_in) * 0.25).to(torch.bfloat16).to(dev)
        sh_src.record_stream(sh_stream)

        y_ep1 = _ep_all2all.ep_all2all_moe_forward(
            x_loc, w13_full, w2_full, wts_loc, ids_loc,
            ep_group=None, ep_tree_leaves=4, shared_leaves=sh_src,
        )
        y_eager = _ep_all2all.ep_all2all_moe_forward(
            x_loc, w13_loc, w2_loc, wts_loc, ids_loc,
            ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=4, shared_leaves=sh_src,
        )
        y_ovl = _ep_all2all.ep_all2all_moe_forward(
            x_loc, w13_loc, w2_loc, wts_loc, ids_loc,
            ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=4,
            shared_leaves_fn=lambda s=sh_src: s.clone(),
            shared_overlap_ctx=overlap_ctx,
        )
        assert_p2p_vs_single_gpu_0ulp(
            y_ovl, y_ep1, label=f"DeferredSharedFwd EP2==EP1 M={m_loc}", rank=rank, world_size=world_size,
        )
        assert _diff_bits(y_ovl, y_eager) == 0

        # Autograd forward + backward with deferred shared_leaves_fn
        dy = (torch.randn((m_loc, hidden), generator=g_in) * 0.25).to(torch.bfloat16).to(dev)
        x_a = x_loc.clone().requires_grad_(True)
        w13_a = w13_loc.clone().requires_grad_(True)
        w2_a = w2_loc.clone().requires_grad_(True)
        wts_a = wts_loc.clone().requires_grad_(True)
        y_a = _ep_all2all.ep_all2all_moe(
            x_a, w13_a, w2_a, wts_a, ids_loc,
            ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=4,
            shared_leaves_fn=lambda s=sh_src: s.clone(),
            shared_overlap_ctx=overlap_ctx,
        )
        assert _diff_bits(y_a.detach(), y_ep1) == 0
        y_a.backward(dy)

        x_b = x_loc.clone().requires_grad_(True)
        w13_b = w13_loc.clone().requires_grad_(True)
        w2_b = w2_loc.clone().requires_grad_(True)
        wts_b = wts_loc.clone().requires_grad_(True)
        y_b = _ep_all2all.ep_all2all_moe(
            x_b, w13_b, w2_b, wts_b, ids_loc,
            ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=4,
            shared_leaves=sh_src,
        )
        y_b.backward(dy)
        assert _diff_bits(x_a.grad, x_b.grad) == 0
        assert _diff_bits(w13_a.grad, w13_b.grad) == 0
        assert _diff_bits(w2_a.grad, w2_b.grad) == 0
        assert _diff_bits(wts_a.grad, wts_b.grad) == 0

        # CUDA Graph capture + changed-input replay
        x_g = x_loc.clone()
        ids_g = ids_loc.clone()
        wts_g = wts_loc.clone()
        sh_g = sh_src.clone()
        sh_g.record_stream(sh_stream)
        out_g = torch.empty_like(x_g)
        for _ in range(2):
            _ep_all2all.ep_all2all_moe_forward(
                x_g, w13_loc, w2_loc, wts_g, ids_g, out=out_g,
                ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=4,
                shared_leaves_fn=lambda s=sh_g: s * 1.0,
                shared_overlap_ctx=overlap_ctx,
            )
        torch.cuda.synchronize(dev)
        dist.barrier(group=ep_group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _ep_all2all.ep_all2all_moe_forward(
                x_g, w13_loc, w2_loc, wts_g, ids_g, out=out_g,
                ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=4,
                shared_leaves_fn=lambda s=sh_g: s * 1.0,
                shared_overlap_ctx=overlap_ctx,
            )
        x_alt = (torch.randn((m_loc, hidden), generator=g_in) * 0.5).to(torch.bfloat16).to(dev)
        ids_alt, wts_alt = _make_routing("uniform", m_loc, e_total, k_top, seed=9400 + m_loc + rank)
        ids_alt, wts_alt = ids_alt.to(dev), wts_alt.to(dev)
        sh_alt = (torch.randn((4, m_loc, hidden), generator=g_in) * 0.25).to(torch.bfloat16).to(dev)
        x_g.copy_(x_alt)
        ids_g.copy_(ids_alt)
        wts_g.copy_(wts_alt)
        sh_g.copy_(sh_alt)
        graph.replay()
        y_cg_ref = _ep_all2all.ep_all2all_moe_forward(
            x_alt, w13_full, w2_full, wts_alt, ids_alt,
            ep_group=None, ep_tree_leaves=4, shared_leaves=sh_alt,
        )
        torch.cuda.synchronize(dev)
        assert_p2p_vs_single_gpu_0ulp(
            out_g, y_cg_ref, label=f"DeferredSharedGraph M={m_loc}", rank=rank, world_size=world_size,
        )

    # Non-QuACK streaming backward fallback with sparse/leading -1 invalid routes (slot 0 preserved!).
    orig_max_single = _ep_all2all._max_single_shot_slots
    try:
        _ep_all2all._max_single_shot_slots = lambda _h: 1  # force streaming path on tiny H=256 geometry
        e_sm, k_sm, h_sm, i_sm, m_sm = 16, 4, 256, 128, 24
        e_sm_loc = e_sm // world_size
        g_sm = torch.Generator(device="cpu").manual_seed(9501)
        w13_sm_full = (torch.randn((e_sm, 2 * i_sm, h_sm), generator=g_sm) * 0.05).to(torch.bfloat16).to(dev)
        w2_sm_full = (torch.randn((e_sm, h_sm, i_sm), generator=g_sm) * 0.05).to(torch.bfloat16).to(dev)
        xs_sm, dys_sm, idss_sm, wtss_sm = [], [], [], []
        for rr in range(world_size):
            gr = torch.Generator(device="cpu").manual_seed(9600 + rr)
            xs_sm.append((torch.randn((m_sm, h_sm), generator=gr) * 0.5).to(torch.bfloat16).to(dev))
            dys_sm.append((torch.randn((m_sm, h_sm), generator=gr) * 0.25).to(torch.bfloat16).to(dev))
            ir, wr = _make_routing("skewed", m_sm, e_sm, k_sm, seed=9700 + rr, pad_frac=0.35, all_pad_rows=(0, 7))
            idss_sm.append(ir.to(dev))
            wtss_sm.append(wr.to(dev))

        x_sm_loc = xs_sm[rank].clone().requires_grad_(True)
        w13_sm_loc = w13_sm_full[rank * e_sm_loc : (rank + 1) * e_sm_loc].contiguous().clone().requires_grad_(True)
        w2_sm_loc = w2_sm_full[rank * e_sm_loc : (rank + 1) * e_sm_loc].contiguous().clone().requires_grad_(True)
        wts_sm_loc = wtss_sm[rank].clone().requires_grad_(True)
        y_sm_ep = _ep_all2all.ep_all2all_moe(
            x_sm_loc, w13_sm_loc, w2_sm_loc, wts_sm_loc, idss_sm[rank],
            ep_group=ep_group, use_symm_p2p=True,
        )
        y_sm_ep.backward(dys_sm[rank])

        x_sm_cat = torch.cat(xs_sm, dim=0).clone().requires_grad_(True)
        w13_sm_ref = w13_sm_full.clone().requires_grad_(True)
        w2_sm_ref = w2_sm_full.clone().requires_grad_(True)
        wts_sm_cat = torch.cat(wtss_sm, dim=0).clone().requires_grad_(True)
        ids_sm_cat = torch.cat(idss_sm, dim=0)
        dy_sm_cat = torch.cat(dys_sm, dim=0)
        y_sm_ref = _ep_all2all.ep_all2all_moe(
            x_sm_cat, w13_sm_ref, w2_sm_ref, wts_sm_cat, ids_sm_cat, ep_group=None,
        )
        y_sm_ref.backward(dy_sm_cat)

        sl_sm = slice(rank * m_sm, (rank + 1) * m_sm)
        assert_p2p_vs_single_gpu_0ulp(
            y_sm_ep.detach(), y_sm_ref.detach()[sl_sm],
            label="NonQuackStreamFallbackFwd", rank=rank, world_size=world_size,
        )
        assert _cosine_f64(x_sm_loc.grad, x_sm_cat.grad[sl_sm]) >= 0.9999
        assert _cosine_f64(wts_sm_loc.grad, wts_sm_cat.grad[sl_sm]) >= 0.9999
        assert _cosine_f64(w13_sm_loc.grad, w13_sm_ref.grad[rank * e_sm_loc : (rank + 1) * e_sm_loc]) >= 0.9999
        assert _cosine_f64(w2_sm_loc.grad, w2_sm_ref.grad[rank * e_sm_loc : (rank + 1) * e_sm_loc]) >= 0.9999
    finally:
        _ep_all2all._max_single_shot_slots = orig_max_single
    dist.barrier(group=ep_group)


@pytest.mark.gpu
@pytest.mark.sm100
def test_ep_all2all_deferred_shared_overlap_zero_ulp_ep2() -> None:
    _require_ep_sm100_multi_gpu(2)
    run_nccl_mp(_deferred_shared_overlap_worker, 2)


def test_stream_dedup_dispatch_wave_cold_syncs_unseen_mode_transition_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify train -> eval dedup mode change triggers cold sync once on unseen (need_weights, need_bwd_meta)."""
    events: list[str] = []
    ep_size = 2
    sig_dummy = torch.zeros((2048,), dtype=torch.int32)
    z = torch.zeros((ep_size,), dtype=torch.int32)

    class _FakeKernel:
        def __init__(self, fn) -> None:
            self._fn = fn

        def __getitem__(self, _grid):
            return self._fn

    class _FakePool:
        def barrier(self, channel: int = 0) -> None:
            events.append(f"barrier:{channel}")

    class _FakeShm:
        def exchange(self, _val: int):
            events.append("shm")
            return [0, 0]

    ws = SimpleNamespace(
        ep_size=ep_size,
        rank=0,
        pool=_FakePool(),
        shm=_FakeShm(),
        sig_ptrs_dev=sig_dummy,
        stream_meta_send_tok_counts=(z.clone(), z.clone()),
        stream_meta_send_slot_counts=(z.clone(), z.clone()),
        stream_meta_send_tok_starts=(z.clone(), z.clone()),
        stream_meta_send_slot_starts=(z.clone(), z.clone()),
        dummy_i32=torch.zeros((1,), dtype=torch.int32),
        cold_fwd_synced=True,
        cold_fwd_bwdmeta_synced=True,
        cold_bwd_synced=True,
        cold_dedup_modes={(True, True)},
        _slot=0,
    )

    def _next_meta_slot(*, is_capturing: bool) -> int:
        if is_capturing:
            return 0
        s = ws._slot
        ws._slot ^= 1
        return s

    ws.next_stream_meta_slot = _next_meta_slot

    monkeypatch.setattr(_ep_all2all, "_ep_stream_zero_meta_kernel", _FakeKernel(lambda *_a, **_kw: None))
    monkeypatch.setattr(
        _ep_all2all,
        "_ep_stream_compute_recv_meta_kernel",
        _FakeKernel(lambda _sig, meta_buf, **_kw: meta_buf.zero_()),
    )
    monkeypatch.setattr(
        _ep_all2all,
        "_launch_p2p_stream_transfer",
        lambda *_a, **_kw: events.append("xfer"),
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *_a, **_kw: SimpleNamespace(synchronize=lambda: events.append("sync")),
    )

    x_w = torch.empty((0, 16), dtype=torch.bfloat16)
    wts_w = torch.empty((0, 2), dtype=torch.float32)
    ids_w = torch.empty((0, 2), dtype=torch.int32)

    # 1. Unseen eval mode (False, False) after train mode (True, True): must cold sync before barrier & transfers.
    _ep_all2all._stream_dedup_dispatch_wave(
        ws, x_w, wts_w, ids_w, m_wave_total=0, local_experts=4,
        need_weights=False, need_bwd_meta=False, is_capturing=False,
    )
    assert events == ["sync", "shm", "barrier:0", "sync", "shm", "xfer", "xfer", "sync", "shm"]
    assert (False, False) in ws.cold_dedup_modes

    # 2. Repeated call in warmed (False, False) mode: zero host sync or shm barriers.
    events.clear()
    _ep_all2all._stream_dedup_dispatch_wave(
        ws, x_w, wts_w, ids_w, m_wave_total=0, local_experts=4,
        need_weights=False, need_bwd_meta=False, is_capturing=False,
    )
    assert events == ["barrier:1", "xfer", "xfer"]

    # 3. Unseen (True, False) mode during CUDA Graph capture: must never host-sync or mutate cold_dedup_modes.
    events.clear()
    _ep_all2all._stream_dedup_dispatch_wave(
        ws, x_w, wts_w, ids_w, m_wave_total=0, local_experts=4,
        need_weights=True, need_bwd_meta=False, is_capturing=True,
    )
    assert events == ["barrier:0", "xfer", "xfer"]
    assert (True, False) not in ws.cold_dedup_modes


def test_hier_run_level2_forward_dedup_save_threshold_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unified _hier_run_level2_forward enforces max_save_uniq_tokens and m_node_total == 0 fast path."""
    from invariant_kernel.kernels.common.moe import ep_hier_all2all as _hier

    calls: list[dict[str, object]] = []

    def _fake_p2p_fwd(*args, **kwargs):
        calls.append({"save_state_for_bwd": kwargs["save_state_for_bwd"], "multi_leaf_count": kwargs["multi_leaf_count"]})
        m_node = int(args[1].shape[0])
        hidden = int(args[1].shape[1])
        ml = int(kwargs["multi_leaf_count"])
        y = torch.zeros((m_node, ml, hidden), dtype=torch.bfloat16) if ml else torch.zeros((m_node, hidden), dtype=torch.bfloat16)
        return y, ([("wave",)] if kwargs["save_state_for_bwd"] else None)

    monkeypatch.setattr(_ep_all2all, "_p2p_stream_forward_waves", _fake_p2p_fwd)

    hidden = 16
    w13 = torch.empty((4, 32, hidden), dtype=torch.bfloat16)
    w2 = torch.empty((4, hidden, 16), dtype=torch.bfloat16)
    ctx = SimpleNamespace(intra_ws=SimpleNamespace(shm=SimpleNamespace(exchange=lambda v: [v, v])))

    # m_node_total == 0 returns empty leaf buffer without launching Level-2 waves.
    info_zero = {
        "m_node": 0,
        "node_valid_slots": 0,
        "x_node": torch.empty((0, hidden), dtype=torch.bfloat16),
        "wts_node": torch.empty((0, 10), dtype=torch.float32),
        "ids_node": torch.empty((0, 10), dtype=torch.int32),
    }
    y0, sw0, mpr0, vs0, tot0, did0 = _hier._hier_run_level2_forward(
        ctx, info_zero, w13, w2, use_leaf_tree=True, leaves_per_node=2,
        save_state_for_bwd=True, is_capturing=False, max_save_uniq_tokens=10,
    )
    assert y0.shape == (0, 2, hidden)
    assert sw0 is None and mpr0 == [0, 0] and vs0 == [0, 0] and tot0 == 0 and did0 is False
    assert calls == []

    # m_node_total = 4 + 4 = 8 <= 10 saves waves.
    info_ok = {
        "m_node": 4,
        "node_valid_slots": 8,
        "x_node": torch.empty((4, hidden), dtype=torch.bfloat16),
        "wts_node": torch.empty((4, 10), dtype=torch.float32),
        "ids_node": torch.empty((4, 10), dtype=torch.int32),
    }
    y1, sw1, _, _, tot1, did1 = _hier._hier_run_level2_forward(
        ctx, info_ok, w13, w2, use_leaf_tree=True, leaves_per_node=2,
        save_state_for_bwd=True, is_capturing=False, max_save_uniq_tokens=10,
    )
    assert y1.shape == (4, 2, hidden) and tot1 == 8 and did1 is True and sw1 is not None
    assert calls[-1]["save_state_for_bwd"] is True

    # m_node_total = 6 + 6 = 12 > 10 skips saving waves while keeping forward output.
    info_big = {
        "m_node": 6,
        "node_valid_slots": 12,
        "x_node": torch.empty((6, hidden), dtype=torch.bfloat16),
        "wts_node": torch.empty((6, 10), dtype=torch.float32),
        "ids_node": torch.empty((6, 10), dtype=torch.int32),
    }
    _, sw2, _, _, tot2, did2 = _hier._hier_run_level2_forward(
        ctx, info_big, w13, w2, use_leaf_tree=True, leaves_per_node=2,
        save_state_for_bwd=True, is_capturing=False, max_save_uniq_tokens=10,
    )
    assert tot2 == 12 and did2 is False and sw2 is None
    assert calls[-1]["save_state_for_bwd"] is False


def test_compute_stream_cta_layout_overlap_mode_mailbox_invariance_cpu() -> None:
    """overlap_mode=True must share the exact mailbox geometry (peer/cta/half_slot strides) as solo."""
    orig_sm_count = _ep_all2all.sm_count
    try:
        _ep_all2all.sm_count = lambda _dev: 148
        cpu_dev = torch.device("cpu")
        for ep_size in (2, 4, 8, 16):
            for rb in (4, 16, 4096, 5120, 6144):
                solo = _ep_all2all._compute_stream_cta_layout(ep_size, cpu_dev, rb, overlap_mode=False)
                ovl = _ep_all2all._compute_stream_cta_layout(ep_size, cpu_dev, rb, overlap_mode=True)
                # (peer_stride, cta_stride, half_slot_bytes, chunk_rows, mb_row_bytes) MUST be identical.
                assert solo[2:] == ovl[2:], f"Mailbox geometry mismatch ep={ep_size} rb={rb}: {solo} vs {ovl}"
                k_solo, l_solo = solo[0], solo[1]
                k_ovl, l_ovl = ovl[0], ovl[1]
                assert 1 <= k_ovl <= k_solo
                assert 1 <= l_ovl <= l_solo
                if rb <= 16:
                    assert k_ovl <= 4 and l_ovl <= 4
                else:
                    grid_solo = 2 * (ep_size - 1) * k_solo + l_solo
                    grid_ovl = 2 * (ep_size - 1) * k_ovl + l_ovl
                    assert grid_ovl < grid_solo <= 148
    finally:
        _ep_all2all.sm_count = orig_sm_count


@pytest.mark.gpu
@pytest.mark.sm100
def test_ep_dedup_recv_sort_bounded_scan_exact_parity_gpu() -> None:
    """Bounded recv_totals[1] scan kernels (1-CTA & multi-CTA cols) match CPU exact sort with zero host sync."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("SM100 multi-GPU B200 and QuACK required")
    dev = torch.device("cuda:0")
    for n_recv_slot, n_recv_slot_buf, local_experts in (
        (0, 65536, 128),       # all-empty over-provisioned (multi-CTA cols path)
        (1, 65536, 128),       # 1 active slot over-provisioned (multi-CTA cols path)
        (16384, 65536, 128),   # 4x over-provisioned (multi-CTA cols path)
        (0, 4096, 16),         # all-empty (1-CTA scan path)
        (1537, 4096, 16),      # non-aligned active slots (1-CTA scan path)
    ):
        ep_size = 4
        n_recv_tok_buf = max(1, n_recv_slot_buf // 4)
        g = torch.Generator(device="cpu").manual_seed(7700 + n_recv_slot + local_experts)
        recv_slot_meta_i32 = torch.full((n_recv_slot_buf, 4), -1, dtype=torch.int32)
        if n_recv_slot > 0:
            eids = torch.randint(0, local_experts, (n_recv_slot,), generator=g, dtype=torch.int32)
            # Contiguous per-peer tok_rel runs
            tok_rel = torch.arange(n_recv_slot, dtype=torch.int32) // 4
            wts = torch.rand((n_recv_slot,), generator=g, dtype=torch.float32)
            recv_slot_meta_i32[:n_recv_slot, 0] = eids
            recv_slot_meta_i32[:n_recv_slot, 1] = tok_rel
            recv_slot_meta_i32[:n_recv_slot, 2] = wts.view(torch.int32)
            recv_slot_meta_i32[:n_recv_slot, 3] = 0
        recv_slot_meta_gpu = recv_slot_meta_i32.to(dev)
        recv_slot_counts = torch.tensor([n_recv_slot, 0, 0, 0], dtype=torch.int32, device=dev)
        recv_slot_starts = torch.tensor([0, n_recv_slot, n_recv_slot, n_recv_slot], dtype=torch.int32, device=dev)
        recv_tok_starts = torch.zeros((ep_size,), dtype=torch.int32, device=dev)
        recv_totals = torch.tensor([max(0, (n_recv_slot + 3) // 4), n_recv_slot], dtype=torch.int32, device=dev)

        cu, rows, inverse, sorted_scores, _tok_bounds = assert_zero_host_sync(
            _ep_all2all._stream_sort_recv_slots,
            recv_slot_meta_gpu, recv_totals, recv_slot_counts, recv_slot_starts, recv_tok_starts,
            n_recv_tok_buf=n_recv_tok_buf, n_recv_slot_buf=n_recv_slot_buf,
            local_experts=local_experts, ep_size=ep_size, store_scores=True,
            warmup=1,
        )
        torch.cuda.synchronize(dev)

        # Verify cu_seqlens exact expert histogram
        cu_cpu = cu.cpu()
        assert int(cu_cpu[0]) == 0
        assert int(cu_cpu[-1]) == n_recv_slot
        if n_recv_slot > 0:
            exp_hist = torch.bincount(recv_slot_meta_i32[:n_recv_slot, 0].to(torch.int64), minlength=local_experts)
            exp_cu = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(exp_hist, dim=0)])
            assert torch.equal(cu_cpu.to(torch.int64), exp_cu)
            inv_cpu = inverse[:n_recv_slot].cpu().to(torch.int64)
            rows_cpu = rows[:n_recv_slot].cpu()
            scores_cpu = sorted_scores[:n_recv_slot].cpu()
            assert torch.equal(rows_cpu[inv_cpu], recv_slot_meta_i32[:n_recv_slot, 1])
            assert torch.equal(
                scores_cpu[inv_cpu].view(torch.int32),
                recv_slot_meta_i32[:n_recv_slot, 2],
            )


def _comm_overlap_multiwave_and_ragged_m0_worker(rank: int, world_size: int) -> None:
    """Verify warm 1-wave bwd dx||dw13, 2-wave/4-wave comm-compute overlap, and ragged m_local=0 + shared_leaves_fn."""
    dev = torch.device(f"cuda:{rank}")
    ep_group = dist.group.WORLD
    e_total, hidden, inter, k_top, leaves = 512, 2560, 640, 10, 4
    e_local = e_total // world_size

    g_w = torch.Generator(device="cpu").manual_seed(9801)
    w13_full = (torch.randn((e_total, 2 * inter, hidden), generator=g_w) * 0.02).to(torch.bfloat16).to(dev)
    w2_full = (torch.randn((e_total, hidden, inter), generator=g_w) * 0.02).to(torch.bfloat16).to(dev)
    w13_loc_b = w13_full[rank * e_local : (rank + 1) * e_local].contiguous()
    w2_loc_b = w2_full[rank * e_local : (rank + 1) * e_local].contiguous()
    sh_stream = torch.cuda.Stream(device=dev)
    overlap_ctx = (sh_stream, torch.cuda.Event(), torch.cuda.Event())

    # 1. Warm 1-wave backward dx_back||dw13 + droute||dw2 (>200K total slots -> triggers backward comm_stream)
    m_1w = 6144  # 6144 * 4 * 10 = 245,760 > 200,000 slots (1 wave, warm bwd comm overlap!)
    xs_1w, dys_1w, idss_1w, wtss_1w, shs_1w = [], [], [], [], []
    for r in range(world_size):
        gr = torch.Generator(device="cpu").manual_seed(9810 + r)
        xs_1w.append((torch.randn((m_1w, hidden), generator=gr) * 0.3).to(torch.bfloat16).to(dev))
        dys_1w.append((torch.randn((m_1w, hidden), generator=gr) * 0.2).to(torch.bfloat16).to(dev))
        ir, wr = _make_routing("skewed", m_1w, e_total, k_top, seed=9820 + r)
        idss_1w.append(ir.to(dev))
        wtss_1w.append(wr.to(dev))
        shs_1w.append((torch.randn((leaves, m_1w, hidden), generator=gr) * 0.1).to(torch.bfloat16).to(dev))

    def _run_1w_step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = xs_1w[rank].clone().requires_grad_(True)
        w13_1 = w13_loc_b.clone().requires_grad_(True)
        w2_1 = w2_loc_b.clone().requires_grad_(True)
        wts_1 = wtss_1w[rank].clone().requires_grad_(True)
        sh_1 = shs_1w[rank].clone().requires_grad_(True)
        y1 = _ep_all2all.ep_all2all_moe(
            x1, w13_1, w2_1, wts_1, idss_1w[rank],
            ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=leaves, shared_leaves=sh_1,
        )
        y1.backward(dys_1w[rank])
        return y1, x1.grad, w13_1.grad, w2_1.grad, wts_1.grad, sh_1.grad

    # Zero-host-sync + 0-ULP + Gate 2 check on warm 1-wave (warmup=2 ensures cold_fwd/bwd_synced)
    y1, dx1, dw13_1, dw2_1, dwts_1, dsh_1 = assert_zero_host_sync(_run_1w_step, warmup=2)
    torch.cuda.synchronize(dev)

    # Compare against single-GPU EP=1 reference
    x_cat = torch.cat(xs_1w, dim=0).clone().requires_grad_(True)
    w13_ref = w13_full.clone().requires_grad_(True)
    w2_ref = w2_full.clone().requires_grad_(True)
    wts_cat = torch.cat(wtss_1w, dim=0).clone().requires_grad_(True)
    ids_cat = torch.cat(idss_1w, dim=0)
    sh_cat = torch.cat(shs_1w, dim=1).clone().requires_grad_(True)
    dy_cat = torch.cat(dys_1w, dim=0)
    y_ref = _ep_all2all.ep_all2all_moe(
        x_cat, w13_ref, w2_ref, wts_cat, ids_cat,
        ep_group=None, ep_tree_leaves=leaves, shared_leaves=sh_cat,
    )
    y_ref.backward(dy_cat)
    torch.cuda.synchronize(dev)

    sl = slice(rank * m_1w, (rank + 1) * m_1w)
    e_sl = slice(rank * e_local, (rank + 1) * e_local)
    assert_p2p_vs_single_gpu_0ulp(y1.detach(), y_ref.detach()[sl], label="Warm1WBwdOvlFwd", rank=rank, world_size=world_size)
    assert _diff_bits(dsh_1, sh_cat.grad[:, sl, :]) == 0
    assert _cosine_f64(dx1, x_cat.grad[sl]) >= 0.9999
    assert _cosine_f64(dw13_1, w13_ref.grad[e_sl]) >= 0.9999
    assert _cosine_f64(dw2_1, w2_ref.grad[e_sl]) >= 0.9999
    assert _cosine_f64(dwts_1, wts_cat.grad[sl]) >= 0.9999

    # 2. Warm 2-wave AND 4-wave pipelined forward+backward (exercises sorted_out_pool/y_back_pool/BF16 dw)
    orig_wave_cap = _ep_all2all._STREAM_WAVE_MAX_SLOTS
    try:
        for cap_slots, tag in ((122880, "2wave"), (61440, "4wave")):
            _ep_all2all._STREAM_WAVE_MAX_SLOTS = cap_slots
            ym, dxm, dw13m, dw2m, dwtsm, dshm = assert_zero_host_sync(_run_1w_step, warmup=1)
            torch.cuda.synchronize(dev)
            assert_p2p_vs_single_gpu_0ulp(ym.detach(), y_ref.detach()[sl], label=f"Warm{tag}Fwd", rank=rank, world_size=world_size)
            assert _diff_bits(dshm, sh_cat.grad[:, sl, :]) == 0
            assert _cosine_f64(dxm, x_cat.grad[sl]) >= 0.9999
            assert _cosine_f64(dw13m, w13_ref.grad[e_sl]) >= 0.9999
            assert _cosine_f64(dw2m, w2_ref.grad[e_sl]) >= 0.9999
            assert _cosine_f64(dwtsm, wts_cat.grad[sl]) >= 0.9999

        # 3. Ragged m_local==0 on rank 0 with deferred shared_leaves_fn ONLY on non-empty ranks 1..3
        #    (guards against rank-asymmetric overlap_mode CTA grid deadlock!)
        _ep_all2all._STREAM_WAVE_MAX_SLOTS = 65536
        m_rag_list = [0, 2048, 4096, 6144]
        xs_r, dys_r, idss_r, wtss_r, shs_r = [], [], [], [], []
        for r, mr in enumerate(m_rag_list):
            gr = torch.Generator(device="cpu").manual_seed(9860 + r)
            xs_r.append((torch.randn((mr, hidden), generator=gr) * 0.3).to(torch.bfloat16).to(dev))
            dys_r.append((torch.randn((mr, hidden), generator=gr) * 0.2).to(torch.bfloat16).to(dev))
            if mr > 0:
                ir, wr = _make_routing("uniform", mr, e_total, k_top, seed=9870 + r)
            else:
                ir = torch.empty((0, k_top), dtype=torch.int32)
                wr = torch.empty((0, k_top), dtype=torch.float32)
            idss_r.append(ir.to(dev))
            wtss_r.append(wr.to(dev))
            shs_r.append((torch.randn((leaves, mr, hidden), generator=gr) * 0.1).to(torch.bfloat16).to(dev))

        sh_loc_r = shs_r[rank]
        if m_rag_list[rank] > 0:
            sh_loc_r.record_stream(sh_stream)
        sh_kw_r: dict[str, object] = (
            {
                "shared_leaves": None,
                "shared_leaves_fn": lambda s=sh_loc_r: s.clone(),
                "shared_overlap_ctx": overlap_ctx,
            }
            if m_rag_list[rank] > 0
            else {"shared_leaves": sh_loc_r}
        )

        def _run_rag_step() -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None]:
            xr = xs_r[rank].clone().requires_grad_(True)
            w13r = w13_loc_b.clone().requires_grad_(True)
            w2r = w2_loc_b.clone().requires_grad_(True)
            wtsr = wtss_r[rank].clone().requires_grad_(True)
            yr = _ep_all2all.ep_all2all_moe(
                xr, w13r, w2r, wtsr, idss_r[rank],
                ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=leaves, **sh_kw_r,
            )
            yr.backward(dys_r[rank])
            return yr, xr.grad, w13r.grad, w2r.grad, wtsr.grad

        yr, dxr, dw13r, dw2r, dwtsr = assert_zero_host_sync(_run_rag_step, warmup=1)
        torch.cuda.synchronize(dev)

        x_rcat = torch.cat(xs_r, dim=0).clone().requires_grad_(True)
        w13_rref = w13_full.clone().requires_grad_(True)
        w2_rref = w2_full.clone().requires_grad_(True)
        wts_rcat = torch.cat(wtss_r, dim=0).clone().requires_grad_(True)
        ids_rcat = torch.cat(idss_r, dim=0)
        sh_rcat = torch.cat(shs_r, dim=1)
        dy_rcat = torch.cat(dys_r, dim=0)
        y_rref = _ep_all2all.ep_all2all_moe(
            x_rcat, w13_rref, w2_rref, wts_rcat, ids_rcat,
            ep_group=None, ep_tree_leaves=leaves, shared_leaves=sh_rcat,
        )
        y_rref.backward(dy_rcat)
        torch.cuda.synchronize(dev)

        r_off = sum(m_rag_list[:rank])
        r_sl = slice(r_off, r_off + m_rag_list[rank])
        assert_p2p_vs_single_gpu_0ulp(yr.detach(), y_rref.detach()[r_sl], label="RaggedM0Shared2WaveFwd", rank=rank, world_size=world_size)
        assert _cosine_f64(dw13r, w13_rref.grad[e_sl]) >= 0.9999
        assert _cosine_f64(dw2r, w2_rref.grad[e_sl]) >= 0.9999
        if m_rag_list[rank] > 0:
            assert _cosine_f64(dxr, x_rcat.grad[r_sl]) >= 0.9999
            assert _cosine_f64(dwtsr, wts_rcat.grad[r_sl]) >= 0.9999

        # 4. Non-divisible (+1) multi-wave case where Wave 0 has fewer slots than Wave N-1
        #    (guards against cross-stream UAF when waves[0][2] < max_w[2]!).
        m_p1 = 6145
        xs_p1, dys_p1, idss_p1, wtss_p1, shs_p1 = [], [], [], [], []
        for r in range(world_size):
            gp = torch.Generator(device="cpu").manual_seed(9910 + r)
            xs_p1.append((torch.randn((m_p1, hidden), generator=gp) * 0.3).to(torch.bfloat16).to(dev))
            dys_p1.append((torch.randn((m_p1, hidden), generator=gp) * 0.2).to(torch.bfloat16).to(dev))
            ir, wr = _make_routing("skewed", m_p1, e_total, k_top, seed=9920 + r)
            idss_p1.append(ir.to(dev))
            wtss_p1.append(wr.to(dev))
            shs_p1.append((torch.randn((leaves, m_p1, hidden), generator=gp) * 0.1).to(torch.bfloat16).to(dev))

        def _run_p1_step() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            xp = xs_p1[rank].clone().requires_grad_(True)
            w13p = w13_loc_b.clone().requires_grad_(True)
            w2p = w2_loc_b.clone().requires_grad_(True)
            wtsp = wtss_p1[rank].clone().requires_grad_(True)
            shp = shs_p1[rank].clone().requires_grad_(True)
            yp = _ep_all2all.ep_all2all_moe(
                xp, w13p, w2p, wtsp, idss_p1[rank],
                ep_group=ep_group, use_symm_p2p=True, ep_tree_leaves=leaves, shared_leaves=shp,
            )
            yp.backward(dys_p1[rank])
            return yp, xp.grad, w13p.grad, w2p.grad, wtsp.grad, shp.grad

        xp_cat = torch.cat(xs_p1, dim=0).clone().requires_grad_(True)
        w13_pref = w13_full.clone().requires_grad_(True)
        w2_pref = w2_full.clone().requires_grad_(True)
        wtsp_cat = torch.cat(wtss_p1, dim=0).clone().requires_grad_(True)
        idsp_cat = torch.cat(idss_p1, dim=0)
        shp_cat = torch.cat(shs_p1, dim=1).clone().requires_grad_(True)
        dyp_cat = torch.cat(dys_p1, dim=0)
        yp_ref = _ep_all2all.ep_all2all_moe(
            xp_cat, w13_pref, w2_pref, wtsp_cat, idsp_cat,
            ep_group=None, ep_tree_leaves=leaves, shared_leaves=shp_cat,
        )
        yp_ref.backward(dyp_cat)
        torch.cuda.synchronize(dev)

        p1_sl = slice(rank * m_p1, (rank + 1) * m_p1)
        for cap_slots, tag in ((122880, "plus1_3wave"), (81920, "plus1_4wave")):
            _ep_all2all._STREAM_WAVE_MAX_SLOTS = cap_slots
            yp, dxp, dw13p, dw2p, dwtsp, dshp = assert_zero_host_sync(_run_p1_step, warmup=1)
            torch.cuda.synchronize(dev)
            assert_p2p_vs_single_gpu_0ulp(yp.detach(), yp_ref.detach()[p1_sl], label=f"Warm{tag}Fwd", rank=rank, world_size=world_size)
            assert _diff_bits(dshp, shp_cat.grad[:, p1_sl, :]) == 0
            assert _cosine_f64(dxp, xp_cat.grad[p1_sl]) >= 0.9999
            assert _cosine_f64(dw13p, w13_pref.grad[e_sl]) >= 0.9999
            assert _cosine_f64(dw2p, w2_pref.grad[e_sl]) >= 0.9999
            assert _cosine_f64(dwtsp, wtsp_cat.grad[p1_sl]) >= 0.9999
    finally:
        _ep_all2all._STREAM_WAVE_MAX_SLOTS = orig_wave_cap
    dist.barrier(group=ep_group)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
def test_ep_all2all_comm_overlap_multiwave_and_ragged_m0_shared_ep4() -> None:
    _require_ep_sm100_multi_gpu(4)
    run_nccl_mp(_comm_overlap_multiwave_and_ragged_m0_worker, 4)


def _run_ep_all2all_fp8_ray_single_gpu_cvd_symm_p2p_0ulp(
    *,
    backend: str,
    expected_ep_backend: str,
) -> None:
    """Spawn 2 Ray-style single-GPU-CVD workers and prove `_PosixVmmSymmHandle` 0-ULP activation."""
    import os
    import socket
    import subprocess
    import sys

    _require_ep_sm100_multi_gpu(2)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_ids = [tok.strip() for tok in visible.split(",") if tok.strip()] if visible else ["0", "1"]
    assert len(gpu_ids) >= 2

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    worker_src = """
import os, sys
import torch
import torch.distributed as dist
from invariant_kernel.kernels.common import dist_p2p
from invariant_kernel.kernels.common.fp8.moe import sm100_fp8_swiglu_moe_autograd
from invariant_kernel.kernels.common.moe import ep_all2all as ep_mod
from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
backend = sys.argv[1]
expected_ep_backend = sys.argv[2]
assert torch.cuda.device_count() == 1, f"expected 1 GPU, got {torch.cuda.device_count()}"
torch.cuda.set_device(0)
dev = torch.device("cuda", 0)
dist.init_process_group(
    backend=backend,
    init_method=f"tcp://127.0.0.1:{os.environ['MASTER_PORT']}",
    rank=rank,
    world_size=world_size,
)
ep_pg = dist.new_group([0, 1])
actual_backend = str(dist.get_backend(ep_pg)).lower()
assert actual_backend == expected_ep_backend, (
    f"rank {rank}: expected ep_pg backend={expected_ep_backend!r}, got {actual_backend!r}"
)

torch.manual_seed(1234)
E, H, I, T, K = 16, 1024, 512, 129, 4
w13_full = (torch.randn((E, 2 * I, H), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
w2_full = (torch.randn((E, H, I), device=dev, dtype=torch.bfloat16) * 0.02).contiguous()
torch.manual_seed(5678 + rank)
x = (torch.randn((T, H), device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
logits = torch.randn((T, E), device=dev, dtype=torch.float32)
vals, topk_ids = torch.topk(logits, K, dim=-1)
topk_w = torch.softmax(vals, dim=-1).float().requires_grad_(True)
topk_ids = topk_ids.to(torch.int32)

y_ref = sm100_fp8_swiglu_moe_autograd(
    x.detach(), w13_full, w2_full, topk_w.detach(), topk_ids, use_ue8m0=True, fp8_backward=True
)
e_loc = E // world_size
w13_loc = w13_full[rank * e_loc : (rank + 1) * e_loc].detach().clone().requires_grad_(True)
w2_loc = w2_full[rank * e_loc : (rank + 1) * e_loc].detach().clone().requires_grad_(True)
y_ep = ep_all2all_moe(
    x, w13_loc, w2_loc, topk_w, topk_ids,
    ep_group=ep_pg, use_symm_p2p=True, fp8_w8a8=True, fp8_use_ue8m0=True, fp8_backward=True,
)
diff_bits = int((y_ep.detach().view(torch.uint16) != y_ref.detach().view(torch.uint16)).sum().item())
assert diff_bits == 0, f"rank {rank}: 0-ULP mismatch diff_bits={diff_bits}"
y_ep.float().sum().backward()
torch.cuda.synchronize(dev)

assert len(ep_mod._EP_WS_CACHE) == 1, f"expected SymmP2PPool active, cache={len(ep_mod._EP_WS_CACHE)}"
ws_obj = next(iter(ep_mod._EP_WS_CACHE.values()))
assert isinstance(ws_obj.pool.hdl, dist_p2p._PosixVmmSymmHandle)
assert x.grad is not None and torch.isfinite(x.grad).all()
assert w13_loc.grad is not None and torch.isfinite(w13_loc.grad).all()
assert w2_loc.grad is not None and torch.isfinite(w2_loc.grad).all()
assert topk_w.grad is not None and torch.isfinite(topk_w.grad).all()
dist.destroy_process_group()
"""

    from pathlib import Path
    from invariant_kernel.kernels.common import dist_p2p as _dp

    src_root = str(Path(_dp.__file__).resolve().parents[3])
    procs = []
    for r in range(2):
        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_root}:{prev_pp}" if prev_pp else src_root
        env["CUDA_VISIBLE_DEVICES"] = gpu_ids[r]
        env["NCCL_NET"] = "Socket"
        env["NCCL_DEBUG"] = "WARN"
        env["RANK"] = str(r)
        env["WORLD_SIZE"] = "2"
        env["MASTER_PORT"] = str(port)
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", worker_src, backend, expected_ep_backend],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    outputs = [p.communicate(timeout=120) for p in procs]
    rcs = [p.returncode for p in procs]
    assert all(rc == 0 for rc in rcs), f"Ray CVD ({backend}) workers failed: rcs={rcs} out={outputs}"


@pytest.mark.gpu
@pytest.mark.sm100
def test_ep_all2all_fp8_ray_single_gpu_cvd_symm_p2p_0ulp() -> None:
    """Verify Ray-style per-worker `CUDA_VISIBLE_DEVICES=<1 GPU>` activates SymmP2PPool 0-ULP."""
    _run_ep_all2all_fp8_ray_single_gpu_cvd_symm_p2p_0ulp(
        backend="nccl",
        expected_ep_backend="nccl",
    )


@pytest.mark.gpu
@pytest.mark.sm100
def test_ep_all2all_fp8_ray_single_gpu_cvd_hybrid_gloo_nccl_symm_p2p_0ulp() -> None:
    """Verify VeRL's hybrid `cpu:gloo,cuda:nccl` backend + Ray single-GPU CVD activates `_PosixVmmSymmHandle` 0-ULP."""
    _run_ep_all2all_fp8_ray_single_gpu_cvd_symm_p2p_0ulp(
        backend="cpu:gloo,cuda:nccl",
        expected_ep_backend="cpu:gloo,cuda:nccl",
    )
