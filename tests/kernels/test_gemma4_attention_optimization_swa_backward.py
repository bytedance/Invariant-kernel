# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU ABI rejection and local-window config contracts; no GPU admission."""

import ast
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels/gemma4/swa/backward_cute.py"
tree = ast.parse(SOURCE.read_text())
nodes = [
    n
    for n in tree.body
    if (
        isinstance(n, (ast.FunctionDef, ast.ClassDef))
        and n.name in ("_validate", "_gemma4_swa_bwd_config")
    )
    or (
        isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id in ("_SWA_WINDOW_LEFT", "_SWA_WINDOW_RIGHT") for t in n.targets)
    )
]


class Tensor:
    def __init__(self, shape, dtype="bf16", device=None):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = device if device is not None else SimpleNamespace(type="cuda", index=0)


@dataclass(frozen=True)
class _FakeBwdConfig:
    tile_m: int = 128
    tile_n: int = 64
    cluster_size: int = 2
    use_2cta_instrs: bool = True
    pack_factor: int = 1
    head_loop: bool = False


def namespace(capability=(10, 0)):
    calls = []

    def _get_bwd_inputs(**kwargs):
        calls.append(("inputs", kwargs))
        return kwargs

    def _select_bwd_config(inputs):
        calls.append(("select", inputs))
        return _FakeBwdConfig()

    ns = {
        "torch": SimpleNamespace(
            float32="fp32",
            bfloat16="bf16",
            device=lambda *args: SimpleNamespace(
                type=args[0] if args else "cuda",
                index=args[1] if len(args) > 1 else 0,
            ),
            cuda=SimpleNamespace(get_device_capability=lambda device: capability),
        ),
        "is_sm100": lambda device=None: capability in ((10, 0), (10, 3)),
        "sm_capability": lambda device=None: capability,
        "replace": replace,
        "lru_cache": lru_cache,
        "fa4": SimpleNamespace(_get_bwd_inputs=_get_bwd_inputs),
        "fa4_config": SimpleNamespace(
            BwdConfig=_FakeBwdConfig,
            select_bwd_config=_select_bwd_config,
        ),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), ns)
    return ns, calls


def args():
    device = SimpleNamespace(type="cuda", index=0)
    shapes = (
        (1, 16, 17, 256),
        (1, 8, 17, 256),
        (1, 8, 17, 256),
        (1, 16, 17, 256),
        (1, 16, 17),
        (1, 16, 17, 256),
    )
    return [Tensor(shape, "fp32" if i == 4 else "bf16", device) for i, shape in enumerate(shapes)]


def test_supported_abi_and_local_causal_leaf_configuration():
    ns, calls = namespace()
    ns["_validate"](*args())
    assert (ns["_SWA_WINDOW_LEFT"], ns["_SWA_WINDOW_RIGHT"]) == (1023, 0)
    cfg = ns["_gemma4_swa_bwd_config"](0)
    assert cfg.pack_factor == 2 and cfg.head_loop is False
    assert (cfg.tile_m, cfg.tile_n, cfg.cluster_size, cfg.use_2cta_instrs) == (128, 64, 2, True)
    inputs_kwargs = calls[0][1]
    assert inputs_kwargs["causal"] is False and inputs_kwargs["local"] is True
    assert inputs_kwargs["deterministic"] is True
    assert (inputs_kwargs["num_heads"], inputs_kwargs["num_heads_kv"], inputs_kwargs["head_dim"]) == (16, 8, 256)


@pytest.mark.parametrize(
    "change",
    [
        "D512",
        "short",
        "empty_batch",
        "wrong_GQA",
        "unequal_KV_length",
        "wrong_LSE_shape",
        "BF16_LSE",
        "FP32_Q",
        "CPU",
        "mixed_device",
        "SM90",
    ],
)
def test_unsupported_abi_rejected(change):
    values = args()
    capability = (10, 0)
    if change == "D512":
        values[0] = Tensor((1, 16, 17, 512))
    if change == "short":
        values[0] = Tensor((1, 16, 15, 256))
    if change == "empty_batch":
        values[0] = Tensor((0, 16, 17, 256))
    if change == "wrong_GQA":
        values[1] = Tensor((1, 2, 17, 256))
    if change == "unequal_KV_length":
        values[2] = Tensor((1, 8, 18, 256))
    if change == "wrong_LSE_shape":
        values[4] = Tensor((1, 17, 16), "fp32")
    if change == "BF16_LSE":
        values[4].dtype = "bf16"
    if change == "FP32_Q":
        values[0].dtype = "fp32"
    if change == "CPU":
        values[0].device = SimpleNamespace(type="cpu", index=None)
    if change == "mixed_device":
        values[2].device = SimpleNamespace(type="cuda", index=1)
    if change == "SM90":
        capability = (9, 0)
    ns, _ = namespace(capability)
    with pytest.raises((ValueError, TypeError)):
        ns["_validate"](*values)
