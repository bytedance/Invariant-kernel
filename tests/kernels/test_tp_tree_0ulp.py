# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gate 1 0-ULP parity, backward, bounded-memory, and L0 benchmark tests for
topology-invariant hybrid TP row-parallel linear (``kernels/common/linear/tp_tree.py``).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from invariant_kernel.kernels.common import dist_p2p
from invariant_kernel.kernels.common.dist_p2p import (
    SYMM_GRAPH_SLOT,
    SymmP2PPool,
    align_up,
    pad8,
)
from invariant_kernel.kernels.common.linear import tp_tree
from invariant_kernel.kernels.common.linear.tp_tree import (
    DEFAULT_MAX_COMM_BYTES,
    DEFAULT_SYMM_MAX_BYTES,
    SMALL_M_THRESHOLD,
    canonical_bf16_tree_reduce,
    compute_bounded_comm_chunk_rows,
    compute_symm_chunk_rows,
    resolve_tp_tree_geometry,
    tp_row_parallel_linear,
    tp_row_parallel_linear_forward,
    tp_row_parallel_linear_local_forward,
)
from _shared.dist import (
    assert_p2p_vs_single_gpu_0ulp,
    init_nccl_worker,
    require_sm100_multi_gpu,
    run_nccl_mp,
)
from _shared.loaders import free_port
from _shared.numerics import assert_zero_ulp


REPO_ROOT = Path(__file__).resolve().parents[2]
TP_TREE_PATH = REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "common" / "linear" / "tp_tree.py"
DIST_P2P_PATH = REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "common" / "dist_p2p.py"


# ---------------------------------------------------------------------------
# CPU Contract Tests (zero skips under pytest --contract)
# ---------------------------------------------------------------------------


def test_tp_tree_geometry_and_validation_cpu() -> None:
    assert resolve_tp_tree_geometry(6144, num_leaves=8, tp_size=1) == (1, 8, 768)
    assert resolve_tp_tree_geometry(3072, num_leaves=8, tp_size=2) == (2, 4, 768)
    assert resolve_tp_tree_geometry(1536, num_leaves=8, tp_size=4) == (4, 2, 768)
    assert resolve_tp_tree_geometry(768, num_leaves=8, tp_size=8) == (8, 1, 768)

    assert resolve_tp_tree_geometry(10240, num_leaves=4, tp_size=1) == (1, 4, 2560)
    assert resolve_tp_tree_geometry(5120, num_leaves=4, tp_size=2) == (2, 2, 2560)
    assert resolve_tp_tree_geometry(2560, num_leaves=4, tp_size=4) == (4, 1, 2560)

    with pytest.raises(ValueError, match="num_leaves"):
        resolve_tp_tree_geometry(6144, num_leaves=6, tp_size=1)
    with pytest.raises(ValueError, match="tp_size"):
        resolve_tp_tree_geometry(2048, num_leaves=8, tp_size=3)
    with pytest.raises(ValueError, match="divisible"):
        resolve_tp_tree_geometry(768, num_leaves=4, tp_size=8)
    with pytest.raises(ValueError, match="divisible"):
        resolve_tp_tree_geometry(1004, num_leaves=8, tp_size=1)
    with pytest.raises(ValueError, match="multiple of 16"):
        resolve_tp_tree_geometry(1000, num_leaves=8, tp_size=1)


def test_tp_tree_bounded_comm_chunk_rows_cpu() -> None:
    # Small M uses a single unchunked all_gather.
    for m in (1, 17, 129, SMALL_M_THRESHOLD):
        assert compute_bounded_comm_chunk_rows(m, 2560, 4) == m

    # Large M bounds comm buffer <= DEFAULT_MAX_COMM_BYTES (~20 MiB) up to 262K.
    for tp_size in (2, 4, 8):
        for m in (1025, 4096, 32768, 262144):
            rows = compute_bounded_comm_chunk_rows(m, 2560, tp_size)
            buf_bytes = tp_size * rows * 2560 * 2
            assert 1 <= rows <= m
            assert buf_bytes <= DEFAULT_MAX_COMM_BYTES, (
                f"tp={tp_size} m={m} rows={rows} exceeded 20 MiB: {buf_bytes}"
            )

    # SymmetricMemory 3-slot staging buffer stays strictly <= DEFAULT_SYMM_MAX_BYTES (40 MiB).
    assert compute_symm_chunk_rows(2560) == 1024
    for n in (1280, 2560, 5120, 10240):
        rows = compute_symm_chunk_rows(n)
        assert rows >= 1
        total_bytes = 3 * align_up(rows * n * 2, 256) + 4096
        assert total_bytes <= DEFAULT_SYMM_MAX_BYTES, (
            f"symm N={n} rows={rows} exceeded 40 MiB: {total_bytes}"
        )


def test_tp_tree_fallback_dispatch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []
    out_buf = torch.zeros((4, 16), dtype=torch.bfloat16)

    def _fake_ag(dst: torch.Tensor, src: torch.Tensor, group: Any = None) -> None:
        calls.append((int(dst.shape[0]), int(src.shape[0])))
        dst.copy_(src.unsqueeze(0).expand_as(dst))

    def _fake_reduce(leaves: torch.Tensor, output: torch.Tensor) -> None:
        output.copy_(leaves.float().sum(dim=0).bfloat16())

    monkeypatch.setattr(tp_tree, "_ALL_GATHER_FN", _fake_ag)
    monkeypatch.setattr(tp_tree, "_launch_tree_reduce", _fake_reduce)
    tp_tree._all_gather_fallback(out_buf, m=4, n=16, tp_size=4, group=None, chunk_rows=None)
    assert calls == [(4, 4)]

    # Verify SymmP2PPool and tp ring return None cleanly when dist is uninitialized on CPU.
    assert SymmP2PPool.get_or_create(None, torch.device("cpu"), 4096, expected_world_size=4, tag="tp_tree") is None
    assert tp_tree._get_tp_symm_ring(None, torch.device("cpu"), 4, 4096) is None
    assert pad8(["a", "b"]) == ("a", "b", "a", "a", "a", "a", "a", "a")
    assert align_up(257, 256) == 512


def test_tp_tree_cpu_fail_closed_and_no_env_knobs() -> None:
    for path in (TP_TREE_PATH, DIST_P2P_PATH):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"environ", "getenv"}:
                raise AssertionError(f"Decision 0011 violation: found {node.attr} in {path.name}")

    x_cpu = torch.zeros((4, 1536), dtype=torch.bfloat16)
    w_cpu = torch.zeros((2560, 1536), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="one CUDA device"):
        tp_row_parallel_linear_forward(x_cpu, w_cpu, tp_size=4, num_leaves=8)

    assert set(tp_tree.__all__) >= {
        "canonical_bf16_tree_reduce",
        "tp_row_parallel_linear",
        "tp_row_parallel_linear_forward",
        "tp_row_parallel_linear_local_forward",
    }
    assert set(dist_p2p.__all__) >= {
        "SymmP2PPool",
        "SymmSlotRing",
        "bounded_all_gather_fallback",
        "canonical_bf16_tree_reduce",
        "p2p_sys_barrier",
    }

    # Collective-invariant SM100 P2P protocol selection
    # (0=1stage push, 1=2stage RS+AG, 2=1stage pull, 3=in-kernel 3-slot pipelined prefill).
    full_slot = ((dist_p2p.DEFAULT_SYMM_MAX_BYTES - dist_p2p.SYMM_SIG_BYTES) // (3 * 256)) * 256
    assert dist_p2p._select_sm100_p2p_protocol(2, 64 * 2560, full_slot) == 0
    assert dist_p2p._select_sm100_p2p_protocol(2, 1024 * 2560, full_slot) == 0
    assert dist_p2p._select_sm100_p2p_protocol(2, 4096 * 2560, full_slot) == 3
    assert dist_p2p._select_sm100_p2p_protocol(2, 16384 * 2560 + 5, full_slot) == 3
    assert dist_p2p._select_sm100_p2p_protocol(2, 64 * 2560, 64 * 2560 * 2) == 2
    assert dist_p2p._select_sm100_p2p_protocol(4, 64 * 2560, full_slot) == 0
    assert dist_p2p._select_sm100_p2p_protocol(4, 512 * 2560, full_slot) == 0
    assert dist_p2p._select_sm100_p2p_protocol(4, 1024 * 2560, full_slot) == 1
    assert dist_p2p._select_sm100_p2p_protocol(4, 1024 * 2560 + 5, full_slot) == 1
    assert dist_p2p._select_sm100_p2p_protocol(4, 2048 * 2560, full_slot) == 3
    assert dist_p2p._select_sm100_p2p_protocol(4, 16384 * 2560 + 3, full_slot) == 3
    assert dist_p2p._select_sm100_p2p_protocol(4, 32768 * 2560, full_slot) == 3
    assert dist_p2p._select_sm100_p2p_protocol(4, 64 * 2560, 64 * 2560 * 2) == 2
    assert dist_p2p._select_sm100_p2p_protocol(8, 128 * 2560, full_slot) == 0
    assert dist_p2p._select_sm100_p2p_protocol(8, 512 * 2560, full_slot) == 1
    assert dist_p2p._select_sm100_p2p_protocol(8, 4096 * 2560, full_slot) == 3

    # AST guard: _Sm100P2pAllReduceKernel launches with use_pdl=True, preloads immutable
    # metadata before griddepcontrol_wait(), waits strictly before reading epoch/input/residual,
    # and emits griddepcontrol_launch_dependents() across all specialized protocols.
    dist_src = DIST_P2P_PATH.read_text(encoding="utf-8")
    dist_tree = ast.parse(dist_src)
    ar_cls = next(
        n for n in ast.walk(dist_tree) if isinstance(n, ast.ClassDef) and n.name == "_Sm100P2pAllReduceKernel"
    )
    call_fn = next(n for n in ar_cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    kern_fn = next(n for n in ar_cls.body if isinstance(n, ast.FunctionDef) and n.name == "kernel")
    launch_calls = [
        n
        for n in ast.walk(call_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "launch"
    ]
    assert launch_calls and any(
        kw.arg == "use_pdl" and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for c in launch_calls
        for kw in c.keywords
    ), "_Sm100P2pAllReduceKernel.__call__ must launch with use_pdl=True"

    wait_lines = [
        n.lineno
        for n in ast.walk(kern_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "griddepcontrol_wait"
    ]
    launch_dep_lines = [
        n.lineno
        for n in ast.walk(kern_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "griddepcontrol_launch_dependents"
    ]
    assert len(wait_lines) == 1
    assert len(launch_dep_lines) >= 5, "Expected griddepcontrol_launch_dependents() in every protocol path"
    wait_line = wait_lines[0]
    meta_ld_lines = [
        n.lineno
        for n in ast.walk(kern_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_p2p_ld_u64"
    ]
    data_ld_lines = [
        n.lineno
        for n in ast.walk(kern_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in ("_p2p_ld_cg_u32", "_p2p_ld_v4_u32", "_p2p_ld_u16")
    ]
    assert meta_ld_lines and max(meta_ld_lines) < wait_line, (
        "Immutable metadata preloads must precede griddepcontrol_wait()"
    )
    assert data_ld_lines and min(data_ld_lines) > wait_line, (
        "Epoch and input/residual loads must occur strictly after griddepcontrol_wait()"
    )

    # Custom op fake-tensor shape and fullgraph torch.compile traceability for shared vLLM RowParallel.
    from invariant_kernel.integrations.vllm.symm_p2p import (
        symm_row_parallel_linear,
    )

    with torch.device("meta"):
        x_meta = torch.empty((16, 1536), dtype=torch.bfloat16)
        w_meta = torch.empty((2560, 1536), dtype=torch.bfloat16)
        y_meta = symm_row_parallel_linear(x_meta, w_meta, 4)
        assert y_meta.shape == (16, 2560) and y_meta.dtype is torch.bfloat16

    # Fail-closed residual validation on CPU (dtype mismatch and insufficient elements).
    from types import SimpleNamespace

    fake_ring = SimpleNamespace(pool=SimpleNamespace(world_size=4))
    bf16_1d = torch.zeros((16,), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="residual"):
        dist_p2p.p2p_allreduce_into(
            fake_ring,  # type: ignore[arg-type]
            bf16_1d,
            bf16_1d,
            16,
            is_capturing=False,
            residual=torch.zeros((16,), dtype=torch.float32),
        )
    with pytest.raises(RuntimeError, match="residual"):
        dist_p2p.p2p_allreduce_into(
            fake_ring,  # type: ignore[arg-type]
            bf16_1d,
            bf16_1d,
            16,
            is_capturing=False,
            residual=torch.zeros((8,), dtype=torch.bfloat16),
        )


# ---------------------------------------------------------------------------
# Multi-GPU NCCL Workers (GPUs 0, 1, 2, 3)
# ---------------------------------------------------------------------------


def _make_full_inputs(
    m: int,
    k_full: int,
    n: int,
    *,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_cpu = torch.randn((m, k_full), generator=gen, dtype=torch.bfloat16) * 0.25
    w_cpu = torch.randn((n, k_full), generator=gen, dtype=torch.bfloat16) * 0.25
    return x_cpu.to(device=device), w_cpu.to(device=device)


@pytest.mark.parametrize("sm100", [False, True])
def test_tp_tree_local_dispatch_cpu(monkeypatch: pytest.MonkeyPatch, sm100: bool) -> None:
    calls = []

    def gemm(x, w, output, **kwargs):
        calls.append("spec" in kwargs)
        output.copy_(x.float() @ w.float().T)

    def reduce(leaves, output):
        while len(leaves) > 1:
            leaves = (leaves[::2].float() + leaves[1::2].float()).bfloat16()
        output.copy_(leaves[0])

    monkeypatch.setattr(tp_tree, "is_sm100", lambda device: sm100)
    monkeypatch.setattr(tp_tree, "_fixed_matmul", gemm)
    monkeypatch.setattr(tp_tree, "run_sm100_spec_into", gemm)
    monkeypatch.setattr(tp_tree, "_launch_tree_reduce", reduce)
    monkeypatch.setattr(tp_tree, "_get_local_leaf_scratch", lambda d, n: torch.empty(n, dtype=torch.bfloat16))
    monkeypatch.setattr(tp_tree, "compute_local_leaf_chunk_rows", lambda *args: 2)
    x = torch.zeros(3, 64, dtype=torch.bfloat16)
    x[:, ::16] = torch.tensor([256, 1, -256, 0], dtype=x.dtype)
    x[:, 49] = torch.arange(3, dtype=x.dtype)
    w = torch.ones(8, 64, dtype=x.dtype)
    for leaves in (1, 4):
        out = torch.empty(3, 8, dtype=x.dtype)
        tp_tree._run_local_forward_unchecked(
            x, w, out, m=3, n=8, leaves_per_rank=leaves, k_leaf=64 // leaves,
            dg_loader=lambda: pytest.fail("unexpected DeepGEMM load"),
        )
        # Each subtree rounds before the last add, unlike a single FP32 reduction.
        expected = [1, 2, 3] if leaves == 1 else [0, 1, 2]
        assert_zero_ulp(out, torch.tensor(expected, dtype=x.dtype)[:, None].expand_as(out))
    assert calls == [sm100] * 9


@pytest.mark.parametrize(
    "rows,k_leaf,paired",
    [(1, 768, True), (16, 64, True), (17, 768, True), (32, 64, True), (33, 64, False), (1, 80, False)],
)
def test_sm90_two_leaf_dispatch_cpu(monkeypatch, rows, k_leaf, paired):
    launches = []

    def gemm(x, w, *, output, **kwargs):
        launches.append((x.shape[1], kwargs.get("sm90_pair", False)))

    monkeypatch.setattr(tp_tree, "is_sm100", lambda device: False)
    monkeypatch.setattr(tp_tree, "_fixed_matmul", gemm)
    monkeypatch.setattr(tp_tree, "_launch_tree_reduce", lambda *args: launches.append("reduce"))
    x = torch.empty(rows, 2 * k_leaf, dtype=torch.bfloat16)
    tp_tree._run_local_forward_unchecked(
        x, x.new_empty((24, 2 * k_leaf)), x.new_empty((rows, 24)),
        m=rows, n=24, leaves_per_rank=2, k_leaf=k_leaf, dg_loader=lambda: None,
    )
    assert launches == ([(2 * k_leaf, True)] if paired else [(k_leaf, False)] * 2 + ["reduce"])


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_sm90_topology_and_collective_cpu(monkeypatch: pytest.MonkeyPatch, tp: int) -> None:
    monkeypatch.setattr(tp_tree, "is_sm100", lambda device: False)
    monkeypatch.setattr(tp_tree, "is_sm90", lambda device: True)
    monkeypatch.setattr(tp_tree, "_validate_local_inputs", lambda x, w, out: (3, 8, 64))
    monkeypatch.setattr(tp_tree, "_ensure_cuda_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: tp)
    monkeypatch.setattr(tp_tree, "_get_tp_symm_ring", lambda *args: pytest.fail("SM100 ring on SM90"))
    monkeypatch.setattr(tp_tree, "_run_local_forward_unchecked", lambda x, w, out, **kw: out.fill_(1))

    def gather(out, **kw):
        assert kw["tp_size"] == tp
        out.mul_(tp)

    monkeypatch.setattr(tp_tree, "_all_gather_fallback", gather)
    x = torch.ones(3, 64, dtype=torch.bfloat16)
    w = torch.ones(8, 64, dtype=x.dtype)
    residual = torch.ones(3, 8, dtype=x.dtype)
    local = tp_row_parallel_linear_local_forward(x, w, tp_size=tp)
    assert_zero_ulp(local, residual)
    y = tp_row_parallel_linear_forward(x, w, tp_size=tp, residual=residual)
    assert_zero_ulp(y, (tp + 1) * residual)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    with pytest.raises(ValueError, match="matching process group"):
        tp_row_parallel_linear_forward(x, w, tp_size=tp)


@pytest.mark.parametrize("tp", [4, 8])
def test_sm90_sharded_tree_cpu(monkeypatch: pytest.MonkeyPatch, tp: int) -> None:
    # A flat chunk can end inside a row. Simulate each rank owning a different
    # stripe, including a short final one, and preserve every BF16 rounding.
    x = torch.arange(1031 * 24).remainder(127).bfloat16().view(1031, 24)
    parts = torch.zeros(tp, x.numel(), dtype=x.dtype)
    parts[0].fill_(256)
    parts[1].fill_(1)
    parts[2].fill_(-256)
    parts[3].copy_(x.flatten())
    budget = (tp + 1) * 512 * x.element_size()
    monkeypatch.setattr(tp_tree, "DEFAULT_MAX_COMM_BYTES", budget)

    def reduce(leaves, output):
        while len(leaves) > 1:
            leaves = (leaves[::2].float() + leaves[1::2].float()).bfloat16()
        output.copy_(leaves[0])

    def exchange(dst, src, group):
        assert group is sentinel
        if offset == 0:
            assert src.numel() % x.size(1) != 0
        assert dst.untyped_storage().nbytes() <= budget
        assert_zero_ulp(src, parts[rank, offset:offset + src.numel()])
        block = parts[:, offset:offset + src.numel()].view(tp, tp, -1)
        dst.view(tp, -1).copy_(block[:, rank])

    def gather(dst, src, group):
        nonlocal offset
        assert group is sentinel
        expected = x.flatten()[offset:offset + dst.numel()].view(tp, -1)
        assert_zero_ulp(src.flatten(), expected[rank])
        dst.copy_(expected.view_as(dst))
        offset += dst.numel()

    sentinel = object()
    monkeypatch.setattr(dist, "all_to_all_single", exchange)
    monkeypatch.setattr(tp_tree, "_ALL_GATHER_FN", gather)
    monkeypatch.setattr(tp_tree, "_launch_tree_reduce", reduce)
    for rank in range(tp):
        offset = 0
        out = parts[rank].clone().view_as(x)
        tp_tree._sm90_sharded_tree(out, tp, sentinel)
        assert offset == x.numel()
        assert_zero_ulp(out, x)


def _sm90_tp_worker(rank: int, world_size: int, k: int, leaves: int) -> None:
    from invariant_kernel import ops

    device = torch.device("cuda", rank)
    group = dist.group.WORLD
    x, w = _make_full_inputs(1025, k, 5120, seed=k + leaves, device=device)
    x_local = x.chunk(world_size, dim=1)[rank]
    w_local = w.chunk(world_size, dim=1)[rank]
    ref = ops.tp_row_parallel_linear(x, w, tp_size=1, num_leaves=leaves)
    assert torch.isfinite(ref).all()
    expected = x[:17].float() @ w.float().T
    assert (ref[:17].float() - expected).norm() < 0.01 * expected.norm()
    assert not torch.equal(ref[:17], ref[17:34])
    for m in (0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 256, 257, 941, 1024, 1025):
        y = tp_row_parallel_linear_forward(
            x_local[:m], w_local, group=group, num_leaves=leaves, chunk_rows=128
        )
        assert_zero_ulp(y, ref[:m], label=f"strided TP{world_size} K={k} M={m}")
    residual = torch.ones_like(ref)
    y = tp_row_parallel_linear_forward(x_local, w_local, group=group, num_leaves=leaves, residual=residual)
    assert_zero_ulp(y, ref + residual, label=f"TP{world_size} residual")
    for rows in ((1, 17) if leaves == 2 * world_size else (17,)):
        a = x_local[:rows].contiguous().requires_grad_()
        b = w_local.contiguous().requires_grad_()
        y = ops.tp_row_parallel_linear(a, b, group=group, num_leaves=leaves)
        assert_zero_ulp(y, ref[:rows], label=f"public TP{world_size}")
        grad = torch.ones_like(y)
        dx, dw = torch.autograd.grad(y, (a, b), grad)
        torch.testing.assert_close(dx, grad @ b.detach())
        torch.testing.assert_close(dw, grad.T @ a.detach())

    _check_sm90_graph(x_local, w_local, group, leaves, ref, 17)
    if leaves == 2 * world_size:
        y = tp_row_parallel_linear_forward(
            x_local[:1], w_local, group=group, num_leaves=leaves, residual=residual[:1]
        )
        assert_zero_ulp(y, ref[:1] + residual[:1], label="SM90 two-leaf residual")
        _check_sm90_graph(x_local, w_local, group, leaves, ref, 1)
        # Rounding 257 to BF16 before adding -256 must yield zero, not one.
        t = x.new_zeros((1, 128))
        t[0, 0], t[0, 1], t[0, 64] = 256, 1, -256
        pair = tp_row_parallel_linear_local_forward(t, t.new_ones((24, 128)), num_leaves=2)
        assert_zero_ulp(pair, torch.zeros_like(pair))
    if world_size >= 4:
        _check_sm90_graph(x_local, w_local, group, leaves, ref, 1025)


def _check_sm90_graph(x_local, w_local, group, leaves, ref, rows):
    # Preallocate and warm on a side stream before capturing NCCL collectives.
    # A one-row shard is already contiguous and would alias the replay oracle.
    static = x_local[:rows].clone(memory_format=torch.contiguous_format)
    out = torch.empty_like(ref[:rows])

    def forward():
        tp_row_parallel_linear_forward(static, w_local, group=group, num_leaves=leaves, output=out)

    stream = torch.cuda.Stream(device=x_local.device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        forward()
    for shift in (0, 7, 0):
        static.copy_(x_local.roll(shift, 0)[:rows])
        graph.replay()
        assert_zero_ulp(out, ref.roll(shift, 0)[:rows], label="SM90 graph replay")


@pytest.mark.gpu
@pytest.mark.gate1
@pytest.mark.parametrize("k", [6144, 17408])
@pytest.mark.parametrize("tp,leaves", [(2, 2), (2, 4), (2, 8), (4, 4), (4, 8), (8, 8)])
def test_tp_tree_sm90_nccl(tp: int, k: int, leaves: int) -> None:
    if (not dist.is_nccl_available() or torch.cuda.device_count() < tp
            or any(torch.cuda.get_device_capability(i) != (9, 0) for i in range(tp))):
        pytest.skip(f"{tp} SM90 GPUs and NCCL required")
    run_nccl_mp(_sm90_tp_worker, tp, k, leaves)


def _parity_and_backward_worker(rank: int, world_size: int) -> None:
    device = torch.device(f"cuda:{rank}")
    shapes = (
        ("o_proj", 6144, 2560),
        ("down_proj", 10240, 2560),
    )
    test_ms = (1, 17, 129, 256, 1025, 4096)

    for num_leaves in (8, 4):
        for op_name, k_full, n in shapes:
            k_local = k_full // world_size
            w_full = _make_full_inputs(1, k_full, n, seed=1000 + k_full, device=device)[1]
            w_local = w_full[:, rank * k_local : (rank + 1) * k_local].contiguous()

            for m in test_ms:
                x_full, _ = _make_full_inputs(m, k_full, n, seed=2000 + m + k_full, device=device)
                x_local = x_full[:, rank * k_local : (rank + 1) * k_local].contiguous()

                # TP=1 canonical reference computed locally on each rank's GPU.
                ref_tp1 = tp_row_parallel_linear_forward(
                    x_full,
                    w_full,
                    tp_size=1,
                    num_leaves=num_leaves,
                )
                # Real NCCL TP=world_size output.
                out_tp = tp_row_parallel_linear_forward(
                    x_local,
                    w_local,
                    group=dist.group.WORLD,
                    num_leaves=num_leaves,
                )
                assert_p2p_vs_single_gpu_0ulp(
                    out_tp,
                    ref_tp1,
                    label=f"TP={world_size} vs TP=1 ({op_name}, L={num_leaves}, M={m})",
                    rank=rank,
                    world_size=world_size,
                )

                # Also verify strided K-views on rank-local inputs match 0-ULP.
                if m in (17, 1025):
                    x_strided = x_full[:, rank * k_local : (rank + 1) * k_local]
                    w_strided = w_full[:, rank * k_local : (rank + 1) * k_local]
                    out_strided = tp_row_parallel_linear_forward(
                        x_strided,
                        w_strided,
                        group=dist.group.WORLD,
                        num_leaves=num_leaves,
                    )
                    assert_zero_ulp(
                        out_strided,
                        ref_tp1,
                        label=f"strided TP={world_size} ({op_name}, L={num_leaves}, M={m})",
                    )

                # Simulated TP=8 on rank 0 when num_leaves == 8 and world_size == 4.
                if rank == 0 and world_size == 4 and num_leaves == 8 and m in (1, 17, 256, 1025):
                    k_leaf = k_full // 8
                    tp8_partials = torch.stack(
                        [
                            tp_row_parallel_linear_local_forward(
                                x_full[:, r8 * k_leaf : (r8 + 1) * k_leaf].contiguous(),
                                w_full[:, r8 * k_leaf : (r8 + 1) * k_leaf].contiguous(),
                                num_leaves=8,
                                tp_size=8,
                            )
                            for r8 in range(8)
                        ],
                        dim=0,
                    )
                    out_tp8 = canonical_bf16_tree_reduce(tp8_partials)
                    assert_zero_ulp(
                        out_tp8,
                        ref_tp1,
                        label=f"sim-TP=8 vs TP=1 ({op_name}, L=8, M={m})",
                    )

    # Verify SymmP2PPool + SymmSlotRing NVLink P2P workspace is active on SM100 multi-GPU.
    ring_check = tp_tree._get_tp_symm_ring(
        dist.group.WORLD, device, world_size, 1024 * 2560
    )
    assert ring_check is not None and not ring_check.pool.unsupported, (
        f"Expected active SymmetricMemory NVLink P2P pool on rank {rank}"
    )
    assert tuple(ring_check.pool.ptrs_dev.shape) == (world_size,)
    assert ring_check.pool.ptrs_dev.dtype is torch.int64
    assert len(ring_check.pool.peer_ptrs_8) == 8
    assert ring_check.meta_ptrs_dev is not None and tuple(ring_check.meta_ptrs_dev.shape) == (24,)
    assert ring_check.epoch_dev is not None and tuple(ring_check.epoch_dev.shape) == (
        dist_p2p.SYMM_SM100_AR_CTAS,
    )
    assert ring_check.next_slot(is_capturing=True) == SYMM_GRAPH_SLOT

    # Mixed dynamic M transitions across 1-shot, barrier+reduce, and chunked paths.
    k_full, n = 6144, 2560
    k_local = k_full // world_size
    w_full = _make_full_inputs(1, k_full, n, seed=9000, device=device)[1]
    w_local = w_full[:, rank * k_local : (rank + 1) * k_local].contiguous()
    for idx_m, m in enumerate((1, 129, 17, 1025, 1, 256, 32)):
        x_full, _ = _make_full_inputs(m, k_full, n, seed=9100 + idx_m * 13 + m, device=device)
        x_local = x_full[:, rank * k_local : (rank + 1) * k_local].contiguous()
        ref_tp1 = tp_row_parallel_linear_forward(x_full, w_full, tp_size=1, num_leaves=8)
        out_tp = tp_row_parallel_linear_forward(
            x_local, w_local, group=dist.group.WORLD, num_leaves=8
        )
        assert_p2p_vs_single_gpu_0ulp(
            out_tp,
            ref_tp1,
            label=f"dynamic-M (step={idx_m}, M={m})",
            rank=rank,
            world_size=world_size,
            pool=ring_check.pool,
        )

    # CUDA Graph capture + multi-replay 0-ULP stability with in-place input mutation.
    for m_graph in (1, 129):
        x_full_0, _ = _make_full_inputs(m_graph, k_full, n, seed=9500 + m_graph, device=device)
        x_full_1, _ = _make_full_inputs(m_graph, k_full, n, seed=9600 + m_graph, device=device)
        ref_0 = tp_row_parallel_linear_forward(x_full_0, w_full, tp_size=1, num_leaves=8)
        ref_1 = tp_row_parallel_linear_forward(x_full_1, w_full, tp_size=1, num_leaves=8)

        x_static = x_full_0[:, rank * k_local : (rank + 1) * k_local].detach().clone()
        x_mut = x_full_1[:, rank * k_local : (rank + 1) * k_local].detach().clone()
        out_graph = torch.empty((m_graph, n), dtype=torch.bfloat16, device=device)

        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(cap_stream):
            for _ in range(3):
                tp_row_parallel_linear_forward(
                    x_static, w_local, group=dist.group.WORLD, num_leaves=8, output=out_graph
                )
        torch.cuda.current_stream(device).wait_stream(cap_stream)
        torch.cuda.synchronize(device)
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tp_row_parallel_linear_forward(
                x_static, w_local, group=dist.group.WORLD, num_leaves=8, output=out_graph
            )

        for r_iter in range(5):
            graph.replay()
            torch.cuda.synchronize(device)
            assert_p2p_vs_single_gpu_0ulp(
                out_graph,
                ref_0,
                label=f"cudagraph initial M={m_graph} iter={r_iter}",
                rank=rank,
                world_size=world_size,
                pool=ring_check.pool,
            )

        x_static.copy_(x_mut)
        dist.barrier()
        for r_iter in range(5):
            graph.replay()
            torch.cuda.synchronize(device)
            assert_p2p_vs_single_gpu_0ulp(
                out_graph,
                ref_1,
                label=f"cudagraph mutated M={m_graph} iter={r_iter}",
                rank=rank,
                world_size=world_size,
                pool=ring_check.pool,
            )

    # Autograd backward check (world_size == 4, num_leaves == 8) on o_proj and down_proj.
    if world_size == 4:
        for op_name, k_full, n in shapes:
            k_local = k_full // world_size
            for m in (17, 1025):
                x_full, w_full = _make_full_inputs(
                    m, k_full, n, seed=5000 + m + k_full, device=device
                )
                gen_g = torch.Generator(device="cpu").manual_seed(7000 + m)
                grad_y = (torch.randn((m, n), generator=gen_g, dtype=torch.bfloat16) * 0.25).to(
                    device=device
                )

                x_ref = x_full.detach().clone().requires_grad_(True)
                w_ref = w_full.detach().clone().requires_grad_(True)
                y_ref = tp_row_parallel_linear(x_ref, w_ref, tp_size=1, num_leaves=8)
                y_ref.backward(grad_y)

                x_loc = (
                    x_full[:, rank * k_local : (rank + 1) * k_local]
                    .detach()
                    .clone()
                    .requires_grad_(True)
                )
                w_loc = (
                    w_full[:, rank * k_local : (rank + 1) * k_local]
                    .detach()
                    .clone()
                    .requires_grad_(True)
                )
                y_loc = tp_row_parallel_linear(
                    x_loc, w_loc, group=dist.group.WORLD, num_leaves=8
                )
                assert_zero_ulp(y_loc.detach(), y_ref.detach(), label=f"autograd fwd {op_name} M={m}")
                y_loc.backward(grad_y)

                assert x_loc.grad is not None and torch.isfinite(x_loc.grad).all()
                assert w_loc.grad is not None and torch.isfinite(w_loc.grad).all()
                ref_gx = x_ref.grad[:, rank * k_local : (rank + 1) * k_local]
                ref_gw = w_ref.grad[:, rank * k_local : (rank + 1) * k_local]
                torch.testing.assert_close(x_loc.grad, ref_gx, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(w_loc.grad, ref_gw, rtol=1e-2, atol=1e-2)

        # Bounded peak memory check at M = 32768 (TP=4, num_leaves=8, o_proj K=6144, N=2560).
        m_big, k_full, n = 32768, 6144, 2560
        k_local = k_full // world_size
        x_big = torch.randn((m_big, k_local), dtype=torch.bfloat16, device=device)
        w_big = torch.randn((n, k_local), dtype=torch.bfloat16, device=device)
        out_big = torch.empty((m_big, n), dtype=torch.bfloat16, device=device)
        tp_row_parallel_linear_forward(
            x_big, w_big, group=dist.group.WORLD, num_leaves=8, output=out_big
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
        tp_row_parallel_linear_forward(
            x_big, w_big, group=dist.group.WORLD, num_leaves=8, output=out_big
        )
        torch.cuda.synchronize()
        peak_delta_mib = (torch.cuda.max_memory_allocated(device) - base_alloc) / (1024.0 * 1024.0)
        assert peak_delta_mib <= 64.0, (
            f"M=32768 peak scratch/comm delta {peak_delta_mib:.2f} MiB exceeded 64 MiB bound"
        )
        del x_big, w_big, out_big

    dist.barrier()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_tp_tree_nccl_tp2_zero_ulp_parity() -> None:
    require_sm100_multi_gpu(2, reason="SM100 CUDA required")
    run_nccl_mp(_parity_and_backward_worker, 2)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_tp_tree_nccl_tp4_zero_ulp_backward_and_bounded_mem() -> None:
    require_sm100_multi_gpu(4, reason="SM100 CUDA required")
    run_nccl_mp(_parity_and_backward_worker, 4)


def _p2p_allreduce_stress_worker(rank: int, world_size: int) -> None:
    device = torch.device(f"cuda:{rank}")
    payload_budget = dist_p2p.DEFAULT_SYMM_MAX_BYTES - dist_p2p.SYMM_SIG_BYTES
    slot_bytes = (
        payload_budget // (dist_p2p.SYMM_NUM_SLOTS * dist_p2p.SYMM_SLOT_ALIGN_BYTES)
    ) * dist_p2p.SYMM_SLOT_ALIGN_BYTES
    total_bytes = dist_p2p.SYMM_NUM_SLOTS * slot_bytes + dist_p2p.SYMM_SIG_BYTES
    pool = SymmP2PPool.get_or_create(
        dist.group.WORLD,
        device,
        total_bytes,
        expected_world_size=world_size,
        tag="p2p_ar_stress",
        max_bytes=dist_p2p.DEFAULT_SYMM_MAX_BYTES,
    )
    assert pool is not None and not pool.unsupported
    ring = dist_p2p.SymmSlotRing(
        pool,
        slot_bytes=slot_bytes,
        sig_bytes=dist_p2p.SYMM_SIG_BYTES,
        num_slots=dist_p2p.SYMM_NUM_SLOTS,
        max_bytes=dist_p2p.DEFAULT_SYMM_MAX_BYTES,
    )

    # 1. Arbitrary elem_count including scalar tails (< 8 and non-8-multiples),
    #    both out-of-place and in-place, across protocol=0 (1x/2x reg-cache + loop)
    #    and protocol=1 (2-stage RS+AG at world_size >= 4).
    elem_cases = (
        1,
        3,
        7,
        8,
        9,
        17,
        1027,
        64 * 2560,
        96 * 2560,
        128 * 2560 + 3,
        256 * 2560,
        512 * 2560,
        513 * 2560,
        1024 * 2560,
        1024 * 2560 + 5,
        2048 * 2560,
        4096 * 2560 + 5,
        8192 * 2560,
        16384 * 2560 + 3,
        32768 * 2560,
    )
    for elem_count in elem_cases:
        gen = torch.Generator(device="cpu").manual_seed(11000 + elem_count)
        all_parts = (
            torch.randn((world_size, 1, elem_count), generator=gen, dtype=torch.bfloat16) * 0.25
        ).to(device)
        ref = canonical_bf16_tree_reduce(all_parts).view(-1)
        inp = all_parts[rank, 0].contiguous()
        out = torch.empty_like(inp)
        dist_p2p.p2p_allreduce_into(ring, inp, out, elem_count, is_capturing=False)
        assert_p2p_vs_single_gpu_0ulp(
            out,
            ref,
            label=f"p2p_allreduce_into out-of-place N={elem_count}",
            rank=rank,
            world_size=world_size,
            pool=pool,
        )
        inplace = inp.clone()
        dist_p2p.p2p_allreduce_into(ring, inplace, inplace, elem_count, is_capturing=False)
        assert_p2p_vs_single_gpu_0ulp(
            inplace,
            ref,
            label=f"p2p_allreduce_into in-place N={elem_count}",
            rank=rank,
            world_size=world_size,
            pool=pool,
        )

    # 1b. Verify exact -0.0 (0x8000) preservation (no Lamport -0.0 corruption).
    neg_zero = torch.full((64 * 2560 + 3,), -0.0, dtype=torch.bfloat16, device=device)
    out_nz = torch.empty_like(neg_zero)
    dist_p2p.p2p_allreduce_into(ring, neg_zero, out_nz, neg_zero.numel(), is_capturing=False)
    assert torch.equal(out_nz.view(torch.uint16), torch.full_like(out_nz.view(torch.uint16), 0x8000))

    # 1c. Mixed dynamic protocol 0 <-> 1 <-> 3 transitions on the SAME ring (3-slot + sig1/sig2 epoch safety).
    for step_i, elem_count in enumerate(
        (
            1,
            1024 * 2560,
            4096 * 2560 + 5,
            64 * 2560,
            16384 * 2560,
            1024 * 2560 + 5,
            8192 * 2560 + 3,
            96 * 2560,
            128 * 2560 + 3,
            17,
            4096 * 2560,
            1024 * 2560,
        )
    ):
        gen = torch.Generator(device="cpu").manual_seed(11500 + step_i * 31 + elem_count)
        all_parts = (
            torch.randn((world_size, 1, elem_count), generator=gen, dtype=torch.bfloat16) * 0.25
        ).to(device)
        ref = canonical_bf16_tree_reduce(all_parts).view(-1)
        out = torch.empty((elem_count,), dtype=torch.bfloat16, device=device)
        dist_p2p.p2p_allreduce_into(ring, all_parts[rank, 0].contiguous(), out, elem_count, is_capturing=False)
        assert_p2p_vs_single_gpu_0ulp(
            out,
            ref,
            label=f"p2p_allreduce_into mixed-proto step={step_i} N={elem_count}",
            rank=rank,
            world_size=world_size,
            pool=pool,
        )

    # 1d. Protocol 2 (1-stage pull fallback) on a tight slot_bytes ring, including scalar tails.
    tight_slot = dist_p2p.align_up(64 * 2560 * 2, dist_p2p.SYMM_SLOT_ALIGN_BYTES)
    tight_total = dist_p2p.SYMM_NUM_SLOTS * tight_slot + dist_p2p.SYMM_SIG_BYTES
    pool_tight = SymmP2PPool.get_or_create(
        dist.group.WORLD,
        device,
        tight_total,
        expected_world_size=world_size,
        tag="p2p_ar_tight",
        max_bytes=dist_p2p.DEFAULT_SYMM_MAX_BYTES,
    )
    assert pool_tight is not None and not pool_tight.unsupported
    ring_tight = dist_p2p.SymmSlotRing(
        pool_tight,
        slot_bytes=tight_slot,
        sig_bytes=dist_p2p.SYMM_SIG_BYTES,
        num_slots=dist_p2p.SYMM_NUM_SLOTS,
        max_bytes=dist_p2p.DEFAULT_SYMM_MAX_BYTES,
    )
    for elem_count in (64 * 2560, 64 * 2560 - 3):
        assert dist_p2p._select_sm100_p2p_protocol(world_size, elem_count, ring_tight.slot_bytes) == 2
        gen_t = torch.Generator(device="cpu").manual_seed(11800 + elem_count)
        parts_t = (
            torch.randn((world_size, 1, elem_count), generator=gen_t, dtype=torch.bfloat16) * 0.25
        ).to(device)
        res_t = (
            torch.randn((elem_count,), generator=gen_t, dtype=torch.bfloat16) * 0.25
        ).to(device)
        ref_t = canonical_bf16_tree_reduce(parts_t).view(-1)
        out_t = torch.empty_like(ref_t)
        dist_p2p.p2p_allreduce_into(ring_tight, parts_t[rank, 0].contiguous(), out_t, elem_count, is_capturing=False)
        assert_p2p_vs_single_gpu_0ulp(
            out_t, ref_t, label=f"protocol=2 pull N={elem_count}", rank=rank, world_size=world_size, pool=pool_tight
        )
        out_tr = torch.empty_like(ref_t)
        dist_p2p.p2p_allreduce_into(
            ring_tight, parts_t[rank, 0].contiguous(), out_tr, elem_count, is_capturing=False, residual=res_t
        )
        assert_p2p_vs_single_gpu_0ulp(
            out_tr,
            torch.add(ref_t, res_t),
            label=f"protocol=2 pull+res N={elem_count}",
            rank=rank,
            world_size=world_size,
            pool=pool_tight,
        )
        out_tp = torch.empty_like(ref_t)
        dist_p2p.p2p_allreduce_into(
            ring_tight, parts_t[rank, 0].contiguous(), out_tp, elem_count, is_capturing=False, pre_addend=res_t
        )
        assert_p2p_vs_single_gpu_0ulp(
            out_tp,
            canonical_bf16_tree_reduce(torch.add(parts_t, res_t.view(1, 1, elem_count))).view(-1),
            label=f"protocol=2 pull+pre_addend N={elem_count}",
            rank=rank,
            world_size=world_size,
            pool=pool_tight,
        )

    # 1e. Fused residual-add & pre_addend epilogue/prologue (0-ULP across protocol=0, 1, 3, scalar tails,
    #     in-place aliasing, asymmetric unaligned residual/pre_addend on rank 1, and tp_tree TP=1 parity).
    for elem_count in (1, 3, 7, 17, 64 * 2560, 96 * 2560, 128 * 2560 + 3, 1024 * 2560 + 5, 4096 * 2560, 16384 * 2560 + 5):
        gen_r = torch.Generator(device="cpu").manual_seed(11900 + elem_count)
        parts_r = (
            torch.randn((world_size, 1, elem_count), generator=gen_r, dtype=torch.bfloat16) * 0.25
        ).to(device)
        res_r = (
            torch.randn((elem_count,), generator=gen_r, dtype=torch.bfloat16) * 0.25
        ).to(device)
        ref_r = torch.add(canonical_bf16_tree_reduce(parts_r).view(-1), res_r)
        ref_pre_r = canonical_bf16_tree_reduce(
            torch.add(parts_r, res_r.view(1, 1, elem_count))
        ).view(-1)
        inp_r = parts_r[rank, 0].contiguous()

        # Out-of-place with asymmetric unaligned residual/pre_addend on rank 1 (collective-invariant guard).
        if rank == 1:
            res_pad = torch.empty((elem_count + 1,), dtype=torch.bfloat16, device=device)
            res_pad[1:].copy_(res_r)
            res_use = res_pad[1:]
            assert (res_use.data_ptr() & 15) != 0
        else:
            res_use = res_r
        out_r = torch.empty_like(inp_r)
        dist_p2p.p2p_allreduce_into(
            ring, inp_r, out_r, elem_count, is_capturing=False, residual=res_use
        )
        assert_p2p_vs_single_gpu_0ulp(
            out_r, ref_r, label=f"fused residual oop N={elem_count}", rank=rank, world_size=world_size, pool=pool
        )
        out_pre = torch.empty_like(inp_r)
        dist_p2p.p2p_allreduce_into(
            ring, inp_r, out_pre, elem_count, is_capturing=False, pre_addend=res_use
        )
        assert_p2p_vs_single_gpu_0ulp(
            out_pre, ref_pre_r, label=f"fused pre_addend oop N={elem_count}", rank=rank, world_size=world_size, pool=pool
        )

        # In-place inp==out and res==out aliasing.
        io_r = inp_r.clone()
        dist_p2p.p2p_allreduce_into(
            ring, io_r, io_r, elem_count, is_capturing=False, residual=res_r
        )
        assert_p2p_vs_single_gpu_0ulp(
            io_r, ref_r, label=f"fused residual inp==out N={elem_count}", rank=rank, world_size=world_size, pool=pool
        )
        ro_r = res_r.clone()
        dist_p2p.p2p_allreduce_into(
            ring, inp_r, ro_r, elem_count, is_capturing=False, residual=ro_r
        )
        assert_p2p_vs_single_gpu_0ulp(
            ro_r, ref_r, label=f"fused residual res==out N={elem_count}", rank=rank, world_size=world_size, pool=pool
        )

    # tp_row_parallel_linear_forward(..., residual=...) 0-ULP parity vs TP=1.
    k_full, n_out = 6144, 2560
    k_loc = k_full // world_size
    x_f, w_f = _make_full_inputs(96, k_full, n_out, seed=11990, device=device)
    res_f = (
        torch.randn((96, n_out), generator=torch.Generator(device="cpu").manual_seed(11991), dtype=torch.bfloat16)
        * 0.25
    ).to(device)
    ref_tp1_res = tp_row_parallel_linear_forward(x_f, w_f, tp_size=1, num_leaves=4, residual=res_f)
    out_tp_res = tp_row_parallel_linear_forward(
        x_f[:, rank * k_loc : (rank + 1) * k_loc].contiguous(),
        w_f[:, rank * k_loc : (rank + 1) * k_loc].contiguous(),
        group=dist.group.WORLD,
        num_leaves=4,
        residual=res_f,
    )
    assert_p2p_vs_single_gpu_0ulp(
        out_tp_res, ref_tp1_res, label="tp_row_parallel_linear_forward fused residual TP parity", rank=rank, world_size=world_size, pool=pool
    )

    # 2. Asymmetric rank-skew stress test across 32 consecutive epochs (both slots alternating).
    elem_skew = 96 * 2560 + 5
    gen_s = torch.Generator(device="cpu").manual_seed(12000)
    parts_s = (
        torch.randn((world_size, 1, elem_skew), generator=gen_s, dtype=torch.bfloat16) * 0.25
    ).to(device)
    ref_s = canonical_bf16_tree_reduce(parts_s).view(-1)
    inp_s = parts_s[rank, 0].contiguous()
    out_s = torch.empty_like(inp_s)
    for it in range(32):
        if (it + rank) % world_size == 0:
            torch.cuda._sleep(50_000)
        dist_p2p.p2p_allreduce_into(ring, inp_s, out_s, elem_skew, is_capturing=False)
    torch.cuda.synchronize(device)
    assert_p2p_vs_single_gpu_0ulp(
        out_s,
        ref_s,
        label="p2p_allreduce_into skew stress",
        rank=rank,
        world_size=world_size,
        pool=pool,
    )

    # 3. 1-call CUDA Graph replayed 50x back-to-back (proving race-free dynamic 2-slot ping-pong
    #    with zero post-barrier) + input mutation.
    elem_g = 64 * 2560
    g0 = torch.Generator(device="cpu").manual_seed(13000)
    g1 = torch.Generator(device="cpu").manual_seed(13001)
    p0 = (torch.randn((world_size, 1, elem_g), generator=g0, dtype=torch.bfloat16) * 0.25).to(device)
    p1 = (torch.randn((world_size, 1, elem_g), generator=g1, dtype=torch.bfloat16) * 0.25).to(device)
    ref0 = canonical_bf16_tree_reduce(p0).view(-1)
    ref1 = canonical_bf16_tree_reduce(p1).view(-1)
    x_buf = p0[rank, 0].clone()
    y_buf = torch.empty_like(x_buf)

    cs = torch.cuda.Stream(device=device)
    cs.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(cs):
        for _ in range(4):
            dist_p2p.p2p_allreduce_into(ring, x_buf, y_buf, elem_g, is_capturing=False)
    torch.cuda.current_stream(device).wait_stream(cs)
    torch.cuda.synchronize(device)
    dist.barrier()

    g1call = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1call):
        dist_p2p.p2p_allreduce_into(ring, x_buf, y_buf, elem_g, is_capturing=True)

    for _ in range(50):
        g1call.replay()
    torch.cuda.synchronize(device)
    assert_p2p_vs_single_gpu_0ulp(
        y_buf,
        ref0,
        label="p2p_allreduce_into 1-call graph 50x replay",
        rank=rank,
        world_size=world_size,
        pool=pool,
    )
    x_buf.copy_(p1[rank, 0])
    dist.barrier()
    for _ in range(50):
        g1call.replay()
    torch.cuda.synchronize(device)
    assert_p2p_vs_single_gpu_0ulp(
        y_buf,
        ref1,
        label="p2p_allreduce_into 1-call graph mutated 50x replay",
        rank=rank,
        world_size=world_size,
        pool=pool,
    )

    # 4. 97-call CUDA Graph (Qwen3.8 decode workload) + rebuilt SymmSlotRing over reused pool.
    g97 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g97):
        for _ in range(97):
            dist_p2p.p2p_allreduce_into(ring, x_buf, y_buf, elem_g, is_capturing=True)
    for _ in range(10):
        g97.replay()
    torch.cuda.synchronize(device)
    assert_p2p_vs_single_gpu_0ulp(
        y_buf,
        ref1,
        label="p2p_allreduce_into 97-call graph replay",
        rank=rank,
        world_size=world_size,
        pool=pool,
    )
    # 4b. Fused residual-add CUDA Graph capture + replay + mutated input/residual.
    r0 = (torch.randn((elem_g,), generator=g0, dtype=torch.bfloat16) * 0.25).to(device)
    r1 = (torch.randn((elem_g,), generator=g1, dtype=torch.bfloat16) * 0.25).to(device)
    res_buf = r0.clone()
    x_buf.copy_(p0[rank, 0])
    dist.barrier()
    with torch.cuda.stream(cs):
        for _ in range(3):
            dist_p2p.p2p_allreduce_into(ring, x_buf, y_buf, elem_g, is_capturing=False, residual=res_buf)
    torch.cuda.current_stream(device).wait_stream(cs)
    torch.cuda.synchronize(device)
    dist.barrier()
    gres = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gres):
        dist_p2p.p2p_allreduce_into(ring, x_buf, y_buf, elem_g, is_capturing=True, residual=res_buf)
    for _ in range(10):
        gres.replay()
    torch.cuda.synchronize(device)
    assert_p2p_vs_single_gpu_0ulp(
        y_buf,
        torch.add(ref0, r0),
        label="p2p_allreduce_into fused-res graph replay",
        rank=rank,
        world_size=world_size,
        pool=pool,
    )
    x_buf.copy_(p1[rank, 0])
    res_buf.copy_(r1)
    dist.barrier()
    for _ in range(10):
        gres.replay()
    torch.cuda.synchronize(device)
    assert_p2p_vs_single_gpu_0ulp(
        y_buf,
        torch.add(ref1, r1),
        label="p2p_allreduce_into fused-res graph mutated replay",
        rank=rank,
        world_size=world_size,
        pool=pool,
    )

    # 4c. Fused pre_addend CUDA Graph capture + replay + mutated input/pre_addend.
    pa0_all = (torch.randn((world_size, 1, elem_g), generator=g0, dtype=torch.bfloat16) * 0.25).to(device)
    pa1_all = (torch.randn((world_size, 1, elem_g), generator=g1, dtype=torch.bfloat16) * 0.25).to(device)
    pa_buf = pa0_all[rank, 0].clone()
    x_buf.copy_(p0[rank, 0])
    dist.barrier()
    with torch.cuda.stream(cs):
        for _ in range(3):
            dist_p2p.p2p_allreduce_into(ring, x_buf, y_buf, elem_g, is_capturing=False, pre_addend=pa_buf)
    torch.cuda.current_stream(device).wait_stream(cs)
    torch.cuda.synchronize(device)
    dist.barrier()
    gpre = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gpre):
        dist_p2p.p2p_allreduce_into(ring, x_buf, y_buf, elem_g, is_capturing=True, pre_addend=pa_buf)
    for _ in range(10):
        gpre.replay()
    torch.cuda.synchronize(device)
    ref_pre0 = canonical_bf16_tree_reduce(torch.add(p0, pa0_all)).view(-1)
    assert_p2p_vs_single_gpu_0ulp(
        y_buf,
        ref_pre0,
        label="p2p_allreduce_into fused-pre-addend graph replay",
        rank=rank,
        world_size=world_size,
        pool=pool,
    )
    x_buf.copy_(p1[rank, 0])
    pa_buf.copy_(pa1_all[rank, 0])
    dist.barrier()
    for _ in range(10):
        gpre.replay()
    torch.cuda.synchronize(device)
    ref_pre1 = canonical_bf16_tree_reduce(torch.add(p1, pa1_all)).view(-1)
    assert_p2p_vs_single_gpu_0ulp(
        y_buf,
        ref_pre1,
        label="p2p_allreduce_into fused-pre-addend graph mutated replay",
        rank=rank,
        world_size=world_size,
        pool=pool,
    )
    del g1call, g97, gres, gpre

    # Reconstruct a fresh ring on the same pool (epochs were > 1000) and verify clean reset.
    ring2 = dist_p2p.SymmSlotRing(
        pool,
        slot_bytes=slot_bytes,
        sig_bytes=dist_p2p.SYMM_SIG_BYTES,
        num_slots=dist_p2p.SYMM_NUM_SLOTS,
        max_bytes=dist_p2p.DEFAULT_SYMM_MAX_BYTES,
    )
    out_rebuilt = torch.empty_like(x_buf)
    if rank == 0:
        torch.cuda._sleep(80_000)
    dist_p2p.p2p_allreduce_into(ring2, p0[rank, 0].contiguous(), out_rebuilt, elem_g, is_capturing=False)
    torch.cuda.synchronize(device)
    assert_p2p_vs_single_gpu_0ulp(
        out_rebuilt,
        ref0,
        label="p2p_allreduce_into rebuilt ring after reused pool",
        rank=rank,
        world_size=world_size,
        pool=pool,
    )
    dist.barrier()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_p2p_allreduce_fused_monotonic_epoch_skew_and_tail_tp2() -> None:
    require_sm100_multi_gpu(2, reason="SM100 CUDA required")
    run_nccl_mp(_p2p_allreduce_stress_worker, 2)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_p2p_allreduce_fused_monotonic_epoch_skew_and_tail_tp4() -> None:
    require_sm100_multi_gpu(4, reason="SM100 CUDA required")
    run_nccl_mp(_p2p_allreduce_stress_worker, 4)


# ---------------------------------------------------------------------------
# L0 Speed & Peak Memory Benchmark (TP=1 vs TP=2 vs TP=4 on GPUs 0,1,2,3)
# ---------------------------------------------------------------------------


def _bench_worker(
    rank: int,
    world_size: int,
    port: int,
    num_leaves: int,
    results_queue: Any,
) -> None:
    if world_size > 1:
        device = init_nccl_worker(rank, world_size, port)
    else:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
    try:
        k_full, n = 6144, 2560
        k_local = k_full // world_size
        w_local = torch.randn((n, k_local), dtype=torch.bfloat16, device=device) * 0.25
        ms = (1, 8, 32, 128, 256, 1024, 4096, 8192, 32768)
        rows_out: list[dict[str, float | int]] = []

        for m in ms:
            x_local = torch.randn((m, k_local), dtype=torch.bfloat16, device=device) * 0.25
            out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

            # Warmup both full forward and local-only forward
            for _ in range(5):
                tp_row_parallel_linear_forward(
                    x_local,
                    w_local,
                    group=(dist.group.WORLD if world_size > 1 else None),
                    num_leaves=num_leaves,
                    tp_size=world_size,
                    output=out,
                )
                tp_row_parallel_linear_local_forward(
                    x_local,
                    w_local,
                    num_leaves=num_leaves,
                    tp_size=world_size,
                    output=out,
                )
            torch.cuda.synchronize()
            if world_size > 1:
                dist.barrier()

            iters = 40 if m <= 1024 else 20
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)

            # Measure total (compute + comm)
            ev0.record()
            for _ in range(iters):
                tp_row_parallel_linear_forward(
                    x_local,
                    w_local,
                    group=(dist.group.WORLD if world_size > 1 else None),
                    num_leaves=num_leaves,
                    tp_size=world_size,
                    output=out,
                )
            ev1.record()
            torch.cuda.synchronize()
            total_us = ev0.elapsed_time(ev1) * 1000.0 / iters

            # Measure compute-only (local leaves + local tree)
            if world_size > 1:
                dist.barrier()
            ev0.record()
            for _ in range(iters):
                tp_row_parallel_linear_local_forward(
                    x_local,
                    w_local,
                    num_leaves=num_leaves,
                    tp_size=world_size,
                    output=out,
                )
            ev1.record()
            torch.cuda.synchronize()
            compute_us = ev0.elapsed_time(ev1) * 1000.0 / iters
            comm_us = 0.0 if world_size == 1 else max(0.0, total_us - compute_us)

            graph_total_us = None
            graph_compute_us = None
            graph_comm_us = None
            if m <= 256:
                g_fwd = torch.cuda.CUDAGraph()
                g_loc = torch.cuda.CUDAGraph()
                cs = torch.cuda.Stream(device=device)
                cs.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(cs):
                    for _ in range(3):
                        tp_row_parallel_linear_forward(
                            x_local,
                            w_local,
                            group=(dist.group.WORLD if world_size > 1 else None),
                            num_leaves=num_leaves,
                            tp_size=world_size,
                            output=out,
                        )
                        tp_row_parallel_linear_local_forward(
                            x_local,
                            w_local,
                            num_leaves=num_leaves,
                            tp_size=world_size,
                            output=out,
                        )
                torch.cuda.current_stream(device).wait_stream(cs)
                with torch.cuda.graph(g_fwd):
                    tp_row_parallel_linear_forward(
                        x_local,
                        w_local,
                        group=(dist.group.WORLD if world_size > 1 else None),
                        num_leaves=num_leaves,
                        tp_size=world_size,
                        output=out,
                    )
                with torch.cuda.graph(g_loc):
                    tp_row_parallel_linear_local_forward(
                        x_local,
                        w_local,
                        num_leaves=num_leaves,
                        tp_size=world_size,
                        output=out,
                    )
                for _ in range(5):
                    g_fwd.replay()
                    g_loc.replay()
                torch.cuda.synchronize()
                if world_size > 1:
                    dist.barrier()
                ev0.record()
                for _ in range(iters):
                    g_fwd.replay()
                ev1.record()
                torch.cuda.synchronize()
                graph_total_us = ev0.elapsed_time(ev1) * 1000.0 / iters

                if world_size > 1:
                    dist.barrier()
                ev0.record()
                for _ in range(iters):
                    g_loc.replay()
                ev1.record()
                torch.cuda.synchronize()
                graph_compute_us = ev0.elapsed_time(ev1) * 1000.0 / iters
                graph_comm_us = (
                    0.0 if world_size == 1 else max(0.0, graph_total_us - graph_compute_us)
                )
                del g_fwd, g_loc

            # Measure peak scratch/comm memory delta (MiB)
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc = torch.cuda.memory_allocated(device)
            tp_row_parallel_linear_forward(
                x_local,
                w_local,
                group=(dist.group.WORLD if world_size > 1 else None),
                num_leaves=num_leaves,
                tp_size=world_size,
                output=out,
            )
            torch.cuda.synchronize()
            peak_scratch_mib = (torch.cuda.max_memory_allocated(device) - base_alloc) / (
                1024.0 * 1024.0
            )
            if rank == 0:
                row: dict[str, Any] = {
                    "tp_size": world_size,
                    "num_leaves": num_leaves,
                    "m": m,
                    "total_us": total_us,
                    "compute_us": compute_us,
                    "comm_us": comm_us,
                    "peak_scratch_mib": peak_scratch_mib,
                }
                if graph_total_us is not None:
                    row["graph_total_us"] = graph_total_us
                    row["graph_compute_us"] = graph_compute_us
                    row["graph_comm_us"] = graph_comm_us
                rows_out.append(row)
            del x_local, out
        if rank == 0:
            results_queue.put(rows_out)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def run_l0_benchmark(*, num_leaves: int = 8) -> list[dict[str, float | int]]:
    """Run TP=1/2/4 B200 NVLink L0 speed & memory benchmark on GPUs 0,1,2,3."""
    all_rows: list[dict[str, float | int]] = []
    ctx = mp.get_context("spawn")
    for ws in (1, 2, 4):
        q = ctx.Queue()
        port = free_port()
        mp.spawn(_bench_worker, args=(ws, port, num_leaves, q), nprocs=ws, join=True)
        all_rows.extend(q.get())
    return all_rows


if __name__ == "__main__":
    import json

    rows = run_l0_benchmark(num_leaves=8)
    print(json.dumps(rows, indent=2))
