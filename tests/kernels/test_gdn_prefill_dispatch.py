# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU dispatch/extraction guards; numerical evidence comes from the GPU probe."""
import ast
import hashlib
from pathlib import Path
import sys
from types import ModuleType

import pytest


KERNELS = Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels/gdn"


@pytest.mark.parametrize("prefill", [False, True])
def test_sequence_boundaries_select_prefill_without_changing_decode(monkeypatch, prefill):
    tree = ast.parse((KERNELS / "cute_recurrent.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "maybe_cute_recurrent")
    calls = []
    package = "gdn_dispatch_test"
    parent = ModuleType(package)
    parent.__path__ = []
    child = ModuleType(package + ".cute_prefill")
    child._compile_and_run = lambda *args: calls.append("prefill") or "P"
    monkeypatch.setitem(sys.modules, package, parent)
    monkeypatch.setitem(sys.modules, child.__name__, child)
    stats = {"prefill_served": 0, "decode_served": 0, "declined": 0}
    namespace = {"__package__": package, "_eligible": lambda *args: True,
                 "_compile_and_run": lambda *args: calls.append("decode") or "D", "_STATS": stats}
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), fn], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "dispatch", "exec"), namespace)
    result = namespace["maybe_cute_recurrent"](*([None] * 7), ssm_state=None,
                                             state_indices=None, cu_seqlens=object() if prefill else None)
    assert calls == ["prefill" if prefill else "decode"]
    assert result == ("P" if prefill else "D")
    assert stats["prefill_served" if prefill else "decode_served"] == 1
    assert stats["declined"] == 0


@pytest.mark.parametrize("file,name,digest", [
    ("cute_prefill.py", "_kernel", "7a1ef532c3dc0143ec280b30787310f331c580f8263b0c18a091e4c59872f516"),
    ("cute_recurrent.py", "_kernel", "82f44006d8ab9a0a61be638d62a6a475e84be1f36a918b86b1cb1971454542fc"),
    ("cute_prefill.py", "_launch", "7eabd2a48f3a91f324be007a4c1c72fb156885fd45b9e31549d365d68fd0d975"),
    ("cute_recurrent.py", "_launch", "31df41fd60a1bec3e947ea37501640087e5d6c0f2bbf98e793cc9bb4a7bd2179"),
])
def test_device_program_matches_qualified_arithmetic(file, name, digest):
    tree = ast.parse((KERNELS / file).read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    # Normalize Python 3.12's empty PEP-695 `type_params=[]` field so the
    # frozen qualified AST digest remains identical across Python 3.11 and 3.12.
    dumped = ast.dump(fn, include_attributes=False).replace(", type_params=[]", "")
    assert hashlib.sha256(dumped.encode()).hexdigest() == digest


def test_bf16_entry_state_wrapper_delegates_to_unified_prefill_kernel():
    prefill_tree = ast.parse((KERNELS / "cute_prefill.py").read_text())
    kernel_fn = next(n for n in ast.walk(prefill_tree) if isinstance(n, ast.FunctionDef) and n.name == "_kernel")
    arg_names = [a.arg for a in kernel_fn.args.args]
    assert "bf16_entry_state_c" in arg_names
    assert any(
        isinstance(n, ast.FunctionDef) and n.name == "cute_prefill_bf16_state"
        for n in prefill_tree.body
    )
    assert not (KERNELS / "gdn_cute_prefill_bf16_state.py").exists()


@pytest.mark.parametrize("value,expected", [(None, "bf16"), ("", "bf16"), ("bf16", "bf16"), ("pool", "pool")])
def test_shared_state_mode(value, expected):
    from invariant_kernel.kernels.gdn import chunk_synced as shared

    assert shared.prefill_state_mode(value) == expected


@pytest.mark.parametrize("bad_mode", ["pc", "unknown"])
def test_bad_state_mode_fails_before_preparation(bad_mode):
    from invariant_kernel.kernels.gdn import chunk_synced as shared

    with pytest.raises(RuntimeError, match="must be"):
        shared.gdn_native_chunk_synced_fwd(*([None] * 7), cu_seqlens=None, chunk_size=64, state_mode=bad_mode)


def test_shared_wy_preparation_keeps_stage_order_and_state_arguments(monkeypatch):
    from types import SimpleNamespace
    import torch
    from invariant_kernel.kernels.gdn import (
        batch_invariant as gdn_batch_invariant,
        chunk_synced as shared,
    )

    stages = []
    sentinels = {name: object() for name in ("g_cs", "A", "solved", "w", "u", "h", "final")}

    def stage(name, result):
        def call(**kwargs):
            stages.append((name, kwargs))
            return result
        return call

    def cumsum(g, **kwargs):
        stages.append(("cumsum", dict(g=g, **kwargs)))
        return sentinels["g_cs"]

    package = "invariant_kernel.kernels.gdn.fla."
    overrides = {
        "cumsum": dict(chunk_local_cumsum=cumsum),
        "chunk_scaled_dot_kkt": dict(chunk_scaled_dot_kkt_fwd=stage("kkt", sentinels["A"])),
        "solve_tril": dict(solve_tril=stage("solve", sentinels["solved"])),
        "wy_fast": dict(recompute_w_u_fwd=stage("wy", (sentinels["w"], sentinels["u"]))),
        "chunk_delta_h": dict(chunk_gated_delta_rule_fwd_h=stage("h", (sentinels["h"], None, sentinels["final"]))),
        "index": dict(prepare_chunk_indices=lambda *a: None, prepare_chunk_offsets=lambda *a: None),
    }
    for name, values in overrides.items():
        monkeypatch.setitem(sys.modules, package + name, SimpleNamespace(**values))
    monkeypatch.setattr(gdn_batch_invariant, "pin_fla_autotune_configs", lambda: None)
    monkeypatch.setattr(shared, "host_meta_enabled", lambda: True)
    cu = torch.tensor([0, 1, 66], dtype=torch.int32)
    k = torch.zeros(1, 66, 16, 128, dtype=torch.bfloat16)
    v, g, beta, initial = (object() for _ in range(4))
    result = shared.chunk_boundary_states(
        None, k, v, g, beta, cu, 64,
        initial_state=initial, output_final_state=True, lens=[1, 65], cu_fla=cu,
    )
    assert [name for name, _ in stages] == ["cumsum", "kkt", "solve", "wy", "h"]
    assert all(kwargs["cu_seqlens"] is cu for _, kwargs in stages)
    assert stages[1][1]["g"] is sentinels["g_cs"]
    assert stages[2][1]["A"] is sentinels["A"]
    assert stages[3][1]["A"] is sentinels["solved"]
    state = stages[-1][1]
    assert state["w"] is sentinels["w"] and state["u"] is sentinels["u"]
    assert state["initial_state"] is initial and state["output_final_state"] is True
    assert state["save_new_value"] is False
    assert state["chunk_indices"].tolist() == [[0, 0], [1, 0], [1, 1]]
    assert state["chunk_offsets"].dtype == torch.int64
    assert state["chunk_offsets"].tolist() == [0, 1, 3]
    assert result[:2] == (sentinels["h"], sentinels["final"])


def test_training_kernel_views_detach_without_losing_saved_autograd_inputs(monkeypatch):
    import torch

    tree = ast.parse((KERNELS / "ops.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_GdnNativeChunkSyncedAutograd")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    fn.decorator_list = []
    values = tuple(torch.randn(4, requires_grad=True) for _ in range(7))
    seen = []
    package = "gdn_autograd_export_test"
    parent = ModuleType(package)
    parent.__path__ = []
    child = ModuleType(package + ".chunk_synced")

    def core(*args, **kwargs):
        assert not any(x.requires_grad for x in args)
        for original, view in zip(values, args):
            assert original.data_ptr() == view.data_ptr()
            assert original.stride() == view.stride()
        seen.append(args)
        return args[0]

    child.gdn_native_chunk_synced_fwd = core
    monkeypatch.setitem(sys.modules, package, parent)
    monkeypatch.setitem(sys.modules, child.__name__, child)
    namespace = {"__package__": package, "torch": torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), "autograd-export", "exec"), namespace)
    ctx = type("Context", (), {"save_for_backward": lambda self, *args: setattr(self, "saved", args)})()
    namespace["forward"](ctx, *values, None, 64)
    assert len(seen) == 1
    assert all(a is b for a, b in zip(ctx.saved, values))
    assert all(x.requires_grad for x in ctx.saved)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
def test_single_seq_fused_prefill_0ulp_and_cudagraph(monkeypatch):
    """Single-launch SM100 prefill_bf16_single_seq matches fallback 0-ULP across +1 tails, pitched states, and CUDA Graphs."""
    import torch
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.gdn import (
        chunk_synced,
        cute_prefill,
        native_prefill_glue,
        ops as gdn_ops,
    )

    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("requires SM100 GPU")

    dev = torch.device("cuda")
    torch.manual_seed(202611)

    def _run_case(H: int, HV: int, L: int, *, pitched: bool = False):
        from types import SimpleNamespace

        q = torch.randn(1, L, H, 128, device=dev, dtype=torch.bfloat16) * 0.25
        k = torch.randn(1, L, H, 128, device=dev, dtype=torch.bfloat16) * 0.25
        v = torch.randn(1, L, HV, 128, device=dev, dtype=torch.bfloat16) * 0.25
        a = torch.randn(L, HV, device=dev, dtype=torch.bfloat16) * 0.25
        b = torch.randn(L, HV, device=dev, dtype=torch.bfloat16) * 0.25
        A_log = torch.log(torch.empty(HV, device=dev, dtype=torch.float32).uniform_(1.0, 8.0))
        dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.1
        seq_m = L // 64
        span = seq_m * 64
        cu_closed = torch.arange(0, span + 1, 64, device=dev, dtype=torch.int32)
        if seq_m > 0:
            cu_f = torch.tensor([0, span], device=dev, dtype=torch.int32)
            kn, g_raw, beta = chunk_synced.native_matched_prep(
                k[:, :span], a[:span], b[:span], A_log, dt_bias
            )
            h_full, final_state, _ = chunk_synced.chunk_boundary_states(
                None,
                kn,
                v[:, :span],
                g_raw.reshape(1, span, HV),
                beta.reshape(1, span, HV),
                cu_f,
                64,
                initial_state=None,
                output_final_state=True,
                lens=[span],
                cu_fla=cu_f,
            )
            h_state = h_full.reshape(-1, HV, 128, 128)
            final_state = final_state.float()
        else:
            h_state = None
            final_state = None

        def _make_state():
            if pitched:
                raw_ssm = torch.randn(4, HV + 4, 128, 128, device=dev, dtype=torch.float32)
                ssm = raw_ssm[:, :HV]
                raw_ent = torch.randn(4, HV + 2, 128, 128, device=dev, dtype=torch.float32)
                ent = raw_ent[:, :HV]
            else:
                ssm = torch.randn(4, HV, 128, 128, device=dev, dtype=torch.float32)
                ent = torch.randn(4, HV, 128, 128, device=dev, dtype=torch.float32)
            pos = torch.full((4,), 77, device=dev, dtype=torch.int64)
            return SimpleNamespace(ssm_state=ssm, entry_state=ent, pos=pos)

        st_ref = _make_state()
        st_got = SimpleNamespace(
            ssm_state=st_ref.ssm_state.clone(),
            entry_state=st_ref.entry_state.clone(),
            pos=st_ref.pos.clone(),
        )
        row_t = torch.tensor([3], device=dev, dtype=torch.int64)
        pos_new = torch.tensor([L], device=dev, dtype=torch.int64)
        tail = L - span
        cu_tail = torch.tensor([0, tail], device=dev, dtype=torch.int32) if tail > 0 else None
        tail_idx = torch.tensor([1], device=dev, dtype=torch.int32) if tail > 0 else None
        tail_pool = (
            torch.zeros(2, HV, 128, 128, device=dev, dtype=torch.float32) if tail > 0 else None
        )

        # Reference via forced fallback path (disable single_seq fast path)
        with monkeypatch.context() as mp:
            mp.setattr(cute_prefill, "cute_prefill_bf16_single_seq", lambda *_a, **_kw: None)
            out_ref = native_prefill_glue.prefill_bf16_single_seq(
                q, k, v, a, b, A_log, dt_bias, st_ref, row_t, h_state, final_state,
                seq_m=seq_m, span=span, cu_closed=cu_closed, pos_new=pos_new,
                cu_tail=cu_tail, tail_idx=tail_idx, tail_pool=tail_pool,
            )

        # Candidate via single-launch SM100 fused CuTe path (forbid fallback gdn_native_core_kernel)
        with monkeypatch.context() as mp:
            def _forbid(*_a, **_kw):
                raise AssertionError(f"prefill_bf16_single_seq fell back at H={H}, HV={HV}, L={L}")

            mp.setattr(gdn_ops, "gdn_native_core_kernel", _forbid)
            out_got = native_prefill_glue.prefill_bf16_single_seq(
                q, k, v, a, b, A_log, dt_bias, st_got, row_t, h_state, final_state,
                seq_m=seq_m, span=span, cu_closed=cu_closed, pos_new=pos_new,
                cu_tail=cu_tail, tail_idx=tail_idx, tail_pool=tail_pool,
            )

        torch.cuda.synchronize()
        assert out_got is not None and out_ref is not None
        assert torch.equal(out_got.view(torch.uint16), out_ref.view(torch.uint16))
        assert torch.equal(st_got.ssm_state.contiguous().view(torch.uint32), st_ref.ssm_state.contiguous().view(torch.uint32))
        assert torch.equal(st_got.entry_state.contiguous().view(torch.uint32), st_ref.entry_state.contiguous().view(torch.uint32))
        assert torch.equal(st_got.pos, st_ref.pos)

    for H, HV, pitched in ((16, 32, False), (16, 32, True), (4, 12, False), (16, 48, False)):
        for L in (1, 37, 64, 65, 1024, 1025):
            _run_case(H, HV, L, pitched=pitched)

    # Changed-input CUDA Graph 0-ULP replay at L=1025
    from types import SimpleNamespace

    H, HV, L = 16, 32, 1025
    q = torch.randn(1, L, H, 128, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn(1, L, H, 128, device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn(1, L, HV, 128, device=dev, dtype=torch.bfloat16) * 0.25
    a = torch.randn(L, HV, device=dev, dtype=torch.bfloat16) * 0.25
    b = torch.randn(L, HV, device=dev, dtype=torch.bfloat16) * 0.25
    A_log = torch.log(torch.empty(HV, device=dev, dtype=torch.float32).uniform_(1.0, 8.0))
    dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.1
    h_state = torch.randn(16, HV, 128, 128, device=dev, dtype=torch.bfloat16) * 0.1
    final_state = torch.randn(1, HV, 128, 128, device=dev, dtype=torch.float32) * 0.1
    cu_closed = torch.arange(0, 1025, 64, device=dev, dtype=torch.int32)
    row_t = torch.tensor([2], device=dev, dtype=torch.int64)
    pos_new = torch.tensor([L], device=dev, dtype=torch.int64)
    st_g = SimpleNamespace(
        ssm_state=torch.zeros(4, HV, 128, 128, device=dev, dtype=torch.float32),
        entry_state=torch.zeros(4, HV, 128, 128, device=dev, dtype=torch.float32),
        pos=torch.zeros(4, device=dev, dtype=torch.int64),
    )

    _ = native_prefill_glue.prefill_bf16_single_seq(
        q, k, v, a, b, A_log, dt_bias, st_g, row_t, h_state, final_state,
        seq_m=16, span=1024, cu_closed=cu_closed, pos_new=pos_new,
    )
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = native_prefill_glue.prefill_bf16_single_seq(
                q, k, v, a, b, A_log, dt_bias, st_g, row_t, h_state, final_state,
                seq_m=16, span=1024, cu_closed=cu_closed, pos_new=pos_new,
            )
    torch.cuda.current_stream().wait_stream(s)

    q.copy_(torch.randn_like(q) * 0.25)
    k.copy_(torch.randn_like(k) * 0.25)
    v.copy_(torch.randn_like(v) * 0.25)
    h_state.copy_(torch.randn_like(h_state) * 0.1)
    final_state.copy_(torch.randn_like(final_state) * 0.1)
    graph.replay()
    torch.cuda.synchronize()

    st_e = SimpleNamespace(
        ssm_state=torch.zeros_like(st_g.ssm_state),
        entry_state=torch.zeros_like(st_g.entry_state),
        pos=torch.zeros_like(st_g.pos),
    )
    out_e = native_prefill_glue.prefill_bf16_single_seq(
        q, k, v, a, b, A_log, dt_bias, st_e, row_t, h_state, final_state,
        seq_m=16, span=1024, cu_closed=cu_closed, pos_new=pos_new,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_g.view(torch.uint16), out_e.view(torch.uint16))
    assert torch.equal(st_g.ssm_state.view(torch.uint32), st_e.ssm_state.view(torch.uint32))
    assert torch.equal(st_g.entry_state.view(torch.uint32), st_e.entry_state.view(torch.uint32))
    assert torch.equal(st_g.pos, st_e.pos)
