# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contracts and SM100 GPU verification for Arm 1 native VeOmni fair pre-warming.

Verifies that ``verl_default.canonicalize_fla_unused_nb_keys()`` canonicalizes
only the unused ``NB`` constexpr autotune keys to ``0`` without restricting
native OSS Triton config pools, and that a fresh subprocess warmed via
``tools/precompile_kernels.py --model qwen35 --suites veomni_native`` executes
unseen dynamic ``cu_seqlens`` / ``NB`` shapes with zero ``do_bench()`` bubbles.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.veomni import verl_default
from invariant_kernel.kernels.common.arch import is_sm100

REPO_ROOT = Path(__file__).resolve().parents[2]


class _DummyConfig:
    def __init__(self, tile: int, num_warps: int):
        self.kwargs = {"TILE": tile}
        self.num_warps = num_warps
        self.num_stages = 3


class _DummyAutotuner:
    def __init__(self, configs, arg_names):
        self.configs = list(configs)
        self.cache = {}
        self.arg_names = tuple(arg_names)
        self.calls: list[tuple[tuple, dict]] = []

    def run(self, *args, **kwargs):
        self.calls.append((args, dict(kwargs)))
        return "ok"


def test_canonicalize_fla_unused_nb_keys_preserves_configs_and_handles_kw_and_pos() -> None:
    cfgs = [_DummyConfig(16, 4), _DummyConfig(32, 4), _DummyConfig(64, 8)]
    conv_fwd = _DummyAutotuner(cfgs, ("x", "D", "W", "NB"))
    conv_bwd = _DummyAutotuner(cfgs, ("x", "D", "W", "NB"))
    l2_fwd = _DummyAutotuner(cfgs, ("x", "D", "NB"))
    no_nb = _DummyAutotuner(cfgs, ("x", "D"))

    fake_modules = {
        "fake.conv": SimpleNamespace(
            fwd=SimpleNamespace(fn=conv_fwd),
            bwd=SimpleNamespace(fn=conv_bwd),
            no_nb=no_nb,
        ),
        "fake.l2": SimpleNamespace(fwd=l2_fwd),
    }
    targets = (
        ("fake.conv", "fwd"),
        ("fake.conv", "bwd"),
        ("fake.conv", "no_nb"),
        ("fake.l2", "fwd"),
    )

    patched_first = verl_default.canonicalize_fla_unused_nb_keys(targets, modules=fake_modules)
    assert patched_first == ["fake.conv.fwd", "fake.conv.bwd", "fake.l2.fwd"]

    # Native OSS config pools must remain completely untouched (never pinned/handicapped).
    assert len(conv_fwd.configs) == 3
    assert len(conv_bwd.configs) == 3
    assert len(l2_fwd.configs) == 3

    # Second call is an idempotent no-op.
    assert verl_default.canonicalize_fla_unused_nb_keys(targets, modules=fake_modules) == []

    # Keyword NB -> 0 while preserving all other arguments.
    assert conv_fwd.run("tensor", D=8192, W=4, NB=37) == "ok"
    assert conv_fwd.run("tensor", D=8192, W=4, NB=256) == "ok"
    assert conv_fwd.calls == [
        (("tensor",), {"D": 8192, "W": 4, "NB": 0}),
        (("tensor",), {"D": 8192, "W": 4, "NB": 0}),
    ]

    # Positional NB -> 0 while preserving surrounding positional args.
    assert l2_fwd.run("tensor", 128, 99) == "ok"
    assert l2_fwd.calls == [(("tensor", 128, 0), {})]


def test_fla_unused_nb_kernels_have_zero_body_refs_and_native_config_pools() -> None:
    """Verify on environments with FLA installed that NB is unused in every target kernel body
    and that ``verl_default`` canonicalizes them (fail-open when FLA is absent).

    Fresh-subprocess native config-pool verification (isolated from Arm 2 ``pin_fla_autotune_configs``)
    is consolidated in ``tests/contracts/test_model_onboarding_contracts.py::
    test_all_installed_fla_unused_nb_kernels_canonicalized_without_shrinking_configs``.
    """
    if importlib.util.find_spec("fla") is None:
        # Fail-open contract on bare CPU-only CI environments without optional FLA.
        assert verl_default.canonicalize_fla_unused_nb_keys() == []
        return

    verl_default.canonicalize_fla_unused_nb_keys()
    for mod_name, kernel_name in verl_default._FLA_UNUSED_NB_KERNELS:
        mod = importlib.import_module(mod_name)
        kernel = getattr(mod, kernel_name)
        at = verl_default._unwrap_autotuner(kernel)
        assert at is not None, f"{mod_name}.{kernel_name} missing Autotuner"
        assert getattr(at, "_invariant_rl_nb_canonicalized", False) is True

        # AST audit: confirm NB is never referenced inside the Triton kernel body.
        src_path = Path(inspect.getfile(mod))
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        fn_nodes = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == kernel_name
        ]
        assert len(fn_nodes) == 1
        nb_refs = [
            n.lineno
            for n in ast.walk(ast.Module(body=fn_nodes[0].body, type_ignores=[]))
            if isinstance(n, ast.Name) and n.id == "NB"
        ]
        assert nb_refs == [], f"{mod_name}.{kernel_name} unexpectedly references NB at lines {nb_refs}"


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_veomni_native_fresh_process_zero_nb_autotune_bubbles(tmp_path: Path) -> None:
    """End-to-end SM100 verification: precompile Arm 1 ``veomni_native`` into an isolated
    cache, then spawn a fresh subprocess and verify 0 ``do_bench()`` calls across 10 unseen
    dynamic ``cu_seqlens`` / ``NB`` buckets.
    """
    if not torch.cuda.is_available() or not is_sm100():
        pytest.skip("SM100/B200 CUDA required")

    cache_root = tmp_path / "rl_cache"
    xdg_cache = cache_root / "xdg"
    aot_dir = xdg_cache / "invariant_kernel" / "cute_aot"
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(xdg_cache)
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
    env["CUTE_DSL_CACHE_DIR"] = str(cache_root / "cute_dsl")
    env["QUACK_CACHE_ENABLED"] = "1"
    env["QUACK_CACHE_DIR"] = str(cache_root / "quack")
    env["FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"] = "1"
    env["FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"] = str(cache_root / "fa4_cute")
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    precompile_cmd = [
        sys.executable,
        str(REPO_ROOT / "tools" / "precompile_kernels.py"),
        "--model",
        "qwen35",
        "--suites",
        "veomni_native",
        "--aot-dir",
        str(aot_dir),
        "--cache-root",
        str(cache_root),
        "--json",
    ]
    pre = subprocess.run(precompile_cmd, env=env, capture_output=True, text=True, check=False)
    assert pre.returncode == 0, f"precompile failed:\nSTDOUT:\n{pre.stdout}\nSTDERR:\n{pre.stderr}"

    verify_script = r"""
import time
import torch
import triton.runtime.autotuner as ta
import triton.testing as tt

# Fail immediately if ANY Triton autotune benchmark runs in this fresh warmed process.
def _forbid_bench(*args, **kwargs):
    raise AssertionError("Unexpected Triton do_bench() autotune bubble in warmed Arm 1 process")

tt.do_bench = _forbid_bench
ta.Autotuner._bench = _forbid_bench

import invariant_kernel.integrations.veomni.verl_default  # noqa: F401
from fla.modules.convolution import causal_conv1d
from fla.modules.fused_norm_gate import rms_norm_gated
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

device = "cuda"
dtype = torch.bfloat16
unseen_lengths = [10000, 14337, 19500, 27111, 35841, 41234, 52000, 73000, 99999, 131072]

w_conv = torch.randn((8192, 4), dtype=dtype, device=device, requires_grad=True)
w_ng = torch.randn((128,), dtype=dtype, device=device, requires_grad=True)

for idx, T in enumerate(unseen_lengths):
    s1 = T // 5
    s2 = T // 4
    s3 = T // 3
    cu = torch.tensor([0, s1, s1 + s2, s1 + s2 + s3, T], dtype=torch.int32, device=device)

    x = torch.randn((1, T, 8192), dtype=dtype, device=device, requires_grad=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    y, _ = causal_conv1d(x=x, weight=w_conv, bias=None, activation="silu", cu_seqlens=cu, backend="triton")
    y.backward(torch.randn_like(y))
    torch.cuda.synchronize()
    conv_ms = (time.perf_counter() - t0) * 1000.0
    w_conv.grad = None
    del x, y

    xn = torch.randn((T * 32, 128), dtype=dtype, device=device, requires_grad=True)
    gn = torch.randn((T * 32, 128), dtype=dtype, device=device, requires_grad=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    yn = rms_norm_gated(xn, gn, w_ng, None, activation="silu", eps=1e-6)
    yn.backward(torch.randn_like(yn))
    torch.cuda.synchronize()
    ng_ms = (time.perf_counter() - t0) * 1000.0
    w_ng.grad = None
    del xn, gn, yn

    q = torch.randn((1, T, 32, 128), dtype=dtype, device=device, requires_grad=True)
    k = torch.randn((1, T, 32, 128), dtype=dtype, device=device, requires_grad=True)
    v = torch.randn((1, T, 32, 128), dtype=dtype, device=device, requires_grad=True)
    g = (-torch.rand((1, T, 32), dtype=torch.float32, device=device) * 0.1).requires_grad_(True)
    beta = torch.sigmoid(torch.randn((1, T, 32), dtype=dtype, device=device)).requires_grad_(True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    o, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
    o.backward(torch.randn_like(o))
    torch.cuda.synchronize()
    gdn_ms = (time.perf_counter() - t0) * 1000.0
    del q, k, v, g, beta, o, cu

    print(f"T={T:6d} | conv_fb={conv_ms:6.1f}ms | norm_fb={ng_ms:5.1f}ms | gdn_fb={gdn_ms:6.1f}ms", flush=True)
    # After first-call cubin load on idx==0, every unseen dynamic NB must have zero compile/autotune bubble.
    if idx >= 1:
        assert conv_ms < 100.0, f"conv1d stall at T={T}: {conv_ms:.1f}ms"
        assert ng_ms < 100.0, f"rms_norm_gated stall at T={T}: {ng_ms:.1f}ms"
        assert gdn_ms < 250.0, f"chunk_gdn stall at T={T}: {gdn_ms:.1f}ms"
"""
    ver = subprocess.run([sys.executable, "-c", verify_script], env=env, capture_output=True, text=True, check=False)
    assert ver.returncode == 0, f"fresh-process verify failed:\nSTDOUT:\n{ver.stdout}\nSTDERR:\n{ver.stderr}"
