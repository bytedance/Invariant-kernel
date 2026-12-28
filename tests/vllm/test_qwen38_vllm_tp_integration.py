# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from _shared.dist import (
    assert_p2p_vs_single_gpu_0ulp,
    require_sm100_multi_gpu,
    run_nccl_mp,
)
from _shared.numerics import assert_zero_ulp
from invariant_kernel.integrations.vllm.qwen3_8 import tp as qwen38_tp


ROOT = Path(__file__).resolve().parents[2]


def test_qwen38_plugin_is_inert_until_explicitly_enabled(monkeypatch):
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.delenv("VLLM_CUSTOM_ALLREDUCE_ALGO", raising=False)
    qwen38_tp.register()
    assert "VLLM_CUSTOM_ALLREDUCE_ALGO" not in os.environ


def test_qwen38_ple_norm_binding_reuses_the_shared_hc4_provider():
    source = (
        ROOT / "src/invariant_kernel/integrations/vllm/qwen3_8/ple.py"
    ).read_text(encoding="utf-8")
    assert "qwen38_gr_grouped_rms_norm_forward(" in source
    assert "torch.compile(" not in source
    assert "sum_last_dim(key * query)" in source
    assert "torch.ops.vllm.qwen4_exp_ple_short_conv(" in source


def test_qwen38_gr_binding_is_compiler_visible_and_avoids_native_opaque_glue():
    root = Path(__file__).resolve().parents[2]
    source = (
        root
        / "src/invariant_kernel/integrations/vllm/qwen3_8/gr.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("hc_gate_mix(", "hc_combine(", "hc_combine_norm(", "hc_silu("):
        assert forbidden not in source
    assert "torch.sigmoid(gate_streams)" in source
    assert ").mean(dim=-2)" in source
    assert "F.silu(lora / module.hc_count)" in source
    assert "streams + block_output.unsqueeze(-2)" in source
    assert "grouped_gemma_rmsnorm(" in source
    assert '"emulate_precision_casts": True' in source
    assert '"eager_numerics.division_rounding": True' in source


def test_qwen38_rollout_split_and_symm_pre_addend_cpu_contract(monkeypatch):
    from invariant_kernel.integrations.vllm import symm_p2p
    from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete as vllm_moe_mod

    # 1. Custom op schemas + fake meta traces for Wave 3 split/pre-addend ops.
    x = torch.empty((8, 2560), dtype=torch.bfloat16, device="meta")
    sh = torch.empty((8, 2560), dtype=torch.bfloat16, device="meta")
    assert torch.ops.invariant_kernel.symm_tp_all_reduce_with_pre_addend(x, sh).shape == (8, 2560)
    with pytest.raises(ValueError, match="matching shape and dtype"):
        torch.ops.invariant_kernel.symm_tp_all_reduce_with_pre_addend(
            x, torch.empty((4, 2560), dtype=torch.bfloat16, device="meta")
        )

    # 2. Fake SymmP2PAllReduce fallback on M=0 and disabled error check.
    fake_comm = object.__new__(symm_p2p.SymmP2PAllReduce)
    fake_comm.disabled = False
    fake_comm.world_size = 4
    fake_comm._ring = None
    fake_comm.calls = 0
    seen_fallback: list[torch.Tensor] = []
    fake_comm.all_reduce = lambda t, **kw: seen_fallback.append(t.clone()) or t
    inp_cpu = torch.ones((2, 2560), dtype=torch.bfloat16)
    pre_cpu = torch.full((2, 2560), 2.0, dtype=torch.bfloat16)
    out_fb = fake_comm.all_reduce_with_pre_addend(inp_cpu, pre_cpu)
    assert torch.equal(out_fb.view(torch.uint16), torch.add(inp_cpu, pre_cpu).view(torch.uint16))
    assert len(seen_fallback) == 1
    out_m0 = fake_comm.all_reduce_with_pre_addend(inp_cpu[:0], pre_cpu[:0])
    assert out_m0.shape == (0, 2560)
    fake_comm.disabled = True
    with pytest.raises(RuntimeError, match="closed"):
        fake_comm.all_reduce_with_pre_addend(inp_cpu, pre_cpu)

    # 3. Behavioral eligibility & fallback checks for can_symm_tp_all_reduce_with_pre_addend
    #    and moe_complete._forward (both FP8 and BF16 routes, without requiring a GPU group).
    import vllm.distributed as vllm_dist

    tp_state: dict[str, object] = {"initialized": False, "tp_group": None}
    tp_ar_calls: list[torch.Tensor] = []
    monkeypatch.setattr(
        vllm_dist, "model_parallel_is_initialized", lambda: bool(tp_state["initialized"])
    )
    monkeypatch.setattr(vllm_dist, "get_tp_group", lambda: tp_state["tp_group"])
    monkeypatch.setattr(
        vllm_dist,
        "tensor_model_parallel_all_reduce",
        lambda t: tp_ar_calls.append(t.clone()) or (t * 2.0),
    )

    # 3a. Eligibility predicate across uninitialized / TP=1 / missing / disabled / enabled states.
    assert not symm_p2p.can_symm_tp_all_reduce_with_pre_addend()
    tp_state["initialized"] = True
    tp_state["tp_group"] = SimpleNamespace(world_size=1, device_communicator=None)
    assert not symm_p2p.can_symm_tp_all_reduce_with_pre_addend()
    tp_state["tp_group"] = SimpleNamespace(world_size=4, device_communicator=SimpleNamespace(ca_comm=None))
    assert not symm_p2p.can_symm_tp_all_reduce_with_pre_addend()
    tp_state["tp_group"] = SimpleNamespace(
        world_size=4, device_communicator=SimpleNamespace(ca_comm=SimpleNamespace(disabled=False))
    )
    assert not symm_p2p.can_symm_tp_all_reduce_with_pre_addend()

    pre_addend_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    should_ar_flag = [True]

    class _StubPreAddendComm:
        disabled = False

        def should_custom_ar(self, t: torch.Tensor) -> bool:
            del t
            return should_ar_flag[0]

        def all_reduce_with_pre_addend(
            self, inp: torch.Tensor, pre_addend: torch.Tensor
        ) -> torch.Tensor:
            pre_addend_calls.append((inp.clone(), pre_addend.clone()))
            return inp + pre_addend + 1.0

    stub_comm = _StubPreAddendComm()
    tp_state["tp_group"] = SimpleNamespace(
        world_size=4, device_communicator=SimpleNamespace(ca_comm=stub_comm)
    )
    assert symm_p2p.can_symm_tp_all_reduce_with_pre_addend()
    tp_state["tp_group"] = SimpleNamespace(world_size=4, ca_comm=stub_comm)
    assert symm_p2p.can_symm_tp_all_reduce_with_pre_addend()
    stub_comm.disabled = True
    assert not symm_p2p.can_symm_tp_all_reduce_with_pre_addend()
    stub_comm.disabled = False

    # 3b. Direct custom_op fallback checks: TP=1 direct sum vs should_custom_ar=False -> TP allreduce.
    tp_state["tp_group"] = SimpleNamespace(world_size=1, device_communicator=None)
    out_tp1 = symm_p2p.symm_tp_all_reduce_with_pre_addend(inp_cpu, pre_cpu)
    assert torch.equal(out_tp1.view(torch.uint16), (inp_cpu + pre_cpu).view(torch.uint16))
    assert not tp_ar_calls

    tp_state["tp_group"] = SimpleNamespace(
        world_size=4, device_communicator=SimpleNamespace(ca_comm=stub_comm)
    )
    should_ar_flag[0] = False
    out_no_car = symm_p2p.symm_tp_all_reduce_with_pre_addend(inp_cpu, pre_cpu)
    assert len(tp_ar_calls) == 1
    assert not pre_addend_calls
    assert torch.equal(out_no_car.view(torch.uint16), ((inp_cpu + pre_cpu) * 2.0).view(torch.uint16))
    should_ar_flag[0] = True
    tp_ar_calls.clear()

    # 3c. End-to-end moe_complete._forward routing when pre_addend is eligible vs disabled fallback.
    route_log: list[str] = []
    monkeypatch.setattr(
        vllm_moe_mod,
        "qwen38_rollout_fp8_moe_split",
        lambda x_2d, *a, **kw: (route_log.append("fp8_split") or (x_2d + 1.0, x_2d + 2.0)),
    )
    monkeypatch.setattr(
        vllm_moe_mod,
        "qwen38_rollout_fp8_moe",
        lambda x_2d, *a, **kw: route_log.append("fp8_fused") or (x_2d + 3.0),
    )
    monkeypatch.setattr(
        vllm_moe_mod,
        "qwen38_rollout_moe_split",
        lambda x_2d, *a, **kw: (route_log.append("bf16_split") or (x_2d + 1.0, x_2d + 2.0)),
    )
    monkeypatch.setattr(
        vllm_moe_mod,
        "qwen38_rollout_moe",
        lambda x_2d, *a, **kw: route_log.append("bf16_fused") or (x_2d + 3.0),
    )

    dummy_t = torch.zeros((2, 2), dtype=torch.bfloat16)
    stub_experts = SimpleNamespace(
        _fp8_ready=True,
        _w13_fp8=dummy_t,
        _w13_scale=dummy_t,
        _w2_fp8=dummy_t,
        _w2_scale=dummy_t,
        w13_weight=dummy_t,
        w2_weight=dummy_t,
    )
    stub_moe = SimpleNamespace(
        experts=SimpleNamespace(routed_experts=stub_experts),
        gate=SimpleNamespace(weight=dummy_t),
        shared_expert=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=torch.zeros((4, 2560), dtype=torch.bfloat16)),
            down_proj=SimpleNamespace(weight=dummy_t),
        ),
        shared_expert_gate=SimpleNamespace(weight=dummy_t),
        _canonical_moe_owner=0,
        _canonical_moe_max_tokens=16,
        _qwen38_fp8_use_ue8m0=True,
        _qwen38_fp8_w8a8=True,
    )
    hidden = torch.ones((1, 2, 2560), dtype=torch.bfloat16)

    for is_fp8, prefix in ((True, "fp8"), (False, "bf16")):
        stub_moe._qwen38_fp8_w8a8 = is_fp8
        # Eligible: routes to *_split + symm_tp_all_reduce_with_pre_addend -> stub_comm.
        stub_comm.disabled = False
        route_log.clear()
        pre_addend_calls.clear()
        tp_ar_calls.clear()
        out_split = vllm_moe_mod._forward(stub_moe, hidden)
        assert out_split.shape == hidden.shape
        assert route_log == [f"{prefix}_split"]
        assert len(pre_addend_calls) == 1
        assert not tp_ar_calls

        # Disabled communicator: falls back to non-split *_moe + tensor_model_parallel_all_reduce.
        stub_comm.disabled = True
        route_log.clear()
        pre_addend_calls.clear()
        tp_ar_calls.clear()
        out_fb_moe = vllm_moe_mod._forward(stub_moe, hidden)
        assert out_fb_moe.shape == hidden.shape
        assert route_log == [f"{prefix}_fused"]
        assert not pre_addend_calls
        assert len(tp_ar_calls) == 1


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"VLLM_BATCH_INVARIANT": "yes"}, "must be exactly 0 or 1"),
        (
            {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_CUSTOM_ALLREDUCE_ALGO": "tbik_tree",
            },
            "symm_p2p",
        ),
        (
            {
                "VLLM_BATCH_INVARIANT": "1",
                "VLLM_CUSTOM_ALLREDUCE_ALGO": "2stage",
            },
            "symm_p2p",
        ),
    ],
)
def test_qwen38_plugin_rejects_hybrid_collective_routes(
    monkeypatch, updates, message
):
    for name in (
        "VLLM_BATCH_INVARIANT",
        "VLLM_CUSTOM_ALLREDUCE_ALGO",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in updates.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=message):
        qwen38_tp.register()


def test_qwen38_plugin_entrypoint_registered():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    plugins = project["project"]["entry-points"]["vllm.general_plugins"]
    assert plugins["invariant_kernel_qwen38"] == (
        "invariant_kernel.integrations.vllm.qwen3_8.tp:register"
    )


def test_qwen38_plugin_installs_shared_symm_p2p(monkeypatch):
    installed = []
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.delenv("VLLM_CUSTOM_ALLREDUCE_ALGO", raising=False)
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.all_gather.install_qwen38_all_gather",
        lambda: installed.append("all_gather"),
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.symm_p2p.install_symm_p2p_vllm",
        lambda: installed.append("symm_p2p"),
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.linear_configs.install_qwen38_linear_configs_vllm",
        lambda: installed.append("linear") or {"shape_count": 12},
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.gr.install_qwen38_gr_vllm",
        lambda: installed.append("gr") or True,
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.ple.install_qwen38_ple_norm_vllm",
        lambda: installed.append("ple") or True,
    )

    qwen38_tp.register()
    assert "VLLM_CUSTOM_ALLREDUCE_ALGO" not in os.environ
    assert installed == ["all_gather", "symm_p2p", "linear", "gr", "ple"]

    # Untouched vLLM 0.32 init_batch_invariance() sets VLLM_CUSTOM_ALLREDUCE_ALGO=1stage;
    # both "1stage" and "symm_p2p" (and unset) install shared SymmP2PAllReduce.
    for algo in ("1stage", "symm_p2p"):
        installed.clear()
        monkeypatch.setenv("VLLM_CUSTOM_ALLREDUCE_ALGO", algo)
        qwen38_tp.register()
        assert installed == ["all_gather", "symm_p2p", "linear", "gr", "ple"]

    for rejected_algo in ("tbik_tree", "2stage"):
        monkeypatch.setenv("VLLM_CUSTOM_ALLREDUCE_ALGO", rejected_algo)
        with pytest.raises(RuntimeError, match="symm_p2p"):
            qwen38_tp.register()


def test_qwen38_tp_plugin_propagates_transitive_import_failures_and_explicit_selection(
    monkeypatch,
):
    """Anti-regression (P1-18): tp.py never swallows transitive import errors or explicit missing plugin."""
    import builtins

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.delenv("VLLM_CUSTOM_ALLREDUCE_ALGO", raising=False)
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)

    # 1. Explicit VLLM_PLUGINS=invariant_kernel_qwen38 raises when qwen4_exp is absent.
    monkeypatch.setattr(qwen38_tp, "_has_qwen38_vllm_model", lambda: False)
    qwen38_tp.register()  # Inert when not explicitly requested
    monkeypatch.setenv("VLLM_PLUGINS", "invariant_kernel_qwen38")
    with pytest.raises(ModuleNotFoundError, match="qwen4_exp"):
        qwen38_tp.register()

    # 2. Transitive ModuleNotFoundError in bridge or rope alignment must re-raise.
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    monkeypatch.setattr(qwen38_tp, "_has_qwen38_vllm_model", lambda: True)
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge.install_vllm_qwen4_moe_bridge",
        lambda: (_ for _ in ()).throw(
            ModuleNotFoundError("No module named 'broken_bridge_dep'", name="broken_bridge_dep")
        ),
    )
    with pytest.raises(ModuleNotFoundError, match="broken_bridge_dep"):
        qwen38_tp.register()

    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge.install_vllm_qwen4_moe_bridge",
        lambda: True,
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.rope_alignment.register_training_aligned_rope",
        lambda: (_ for _ in ()).throw(
            ModuleNotFoundError("No module named 'broken_rope_dep'", name="broken_rope_dep")
        ),
    )
    with pytest.raises(ModuleNotFoundError, match="broken_rope_dep"):
        qwen38_tp.register()

    # 3. Non-vllm-namespace ModuleNotFoundError (e.g. 'vllm_broken') in all_gather / symm_p2p re-raises.
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.rope_alignment.register_training_aligned_rope",
        lambda: {},
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.all_gather.install_qwen38_all_gather",
        lambda: (_ for _ in ()).throw(
            ModuleNotFoundError("No module named 'vllm_broken'", name="vllm_broken")
        ),
    )
    with pytest.raises(ModuleNotFoundError, match="vllm_broken"):
        qwen38_tp.register()

    # 4. install_qwen38_torch_compile_vllm re-raises transitive missing dep & symbol ImportError.
    from types import ModuleType

    monkeypatch.setattr(qwen38_tp, "_TORCH_COMPILE_INSTALLED", False)
    fake_decorators = ModuleType("vllm.compilation.decorators")
    fake_decorators.TorchCompileWithNoGuardsWrapper = type("TorchCompileWithNoGuardsWrapper", (), {})
    fake_decorators.support_torch_compile = lambda **_kw: (lambda cls: cls)
    monkeypatch.setitem(sys.modules, "vllm", sys.modules.get("vllm") or ModuleType("vllm"))
    monkeypatch.setitem(
        sys.modules,
        "vllm.compilation",
        sys.modules.get("vllm.compilation") or ModuleType("vllm.compilation"),
    )
    monkeypatch.setitem(sys.modules, "vllm.compilation.decorators", fake_decorators)
    real_import = builtins.__import__

    def _fail_transitive_compile(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.models.qwen4_exp.nvidia.model":
            raise ModuleNotFoundError("No module named 'broken_compile_dep'", name="broken_compile_dep")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _fail_transitive_compile)
    with pytest.raises(ModuleNotFoundError, match="broken_compile_dep"):
        qwen38_tp.install_qwen38_torch_compile_vllm()

    def _fail_symbol_compile(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.models.qwen4_exp.nvidia.model":
            raise ImportError("cannot import name 'Qwen4ExpModel'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _fail_symbol_compile)
    with pytest.raises(ImportError, match="Qwen4ExpModel"):
        qwen38_tp.install_qwen38_torch_compile_vllm()


def test_qwen38_moe_and_rl_contract_reject_retired_tbik_tree(monkeypatch, tmp_path):
    from types import ModuleType
    from invariant_kernel.integrations.verl.qwen3_8 import rl_contract
    from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete

    base_env = dict(rl_contract.REQUIRED_ENV)
    base_env.update(
        {
            k: "fixture"
            for k in (
                "BATCH_INVARIANT_QWEN35_FLA_SOURCE",
                "BATCH_INVARIANT_RUNTIME_MANIFEST",
                "BATCH_INVARIANT_QWEN38_RL_CONTRACT",
                "BATCH_INVARIANT_QWEN38_RL_CONTRACT_SHA256",
                "BATCH_INVARIANT_QWEN38_RL_REPORT_DIR",
            )
        }
    )
    for ok_algo in (None, "", "symm_p2p", "1stage"):
        env = dict(base_env)
        if ok_algo is not None:
            env["VLLM_CUSTOM_ALLREDUCE_ALGO"] = ok_algo
        rl_contract.validate_environment(env)

    for bad_algo in ("tbik_tree", "2stage"):
        env = dict(base_env, VLLM_CUSTOM_ALLREDUCE_ALGO=bad_algo)
        with pytest.raises(RuntimeError, match="VLLM_CUSTOM_ALLREDUCE_ALGO"):
            rl_contract.validate_environment(env)

    fake_model_file = tmp_path / "model.py"
    fake_model_file.write_bytes(b"# fake\n")

    class _FakeMoeBlock:
        def __init__(self, *args, **kwargs):
            pass

        def forward(self, *args, **kwargs):
            return args[0]

    model_mod = ModuleType("vllm.models.qwen4_exp.nvidia.model")
    model_mod.__file__ = str(fake_model_file)
    model_mod.Qwen4ExpSparseMoeBlock = _FakeMoeBlock
    nvidia_pkg = ModuleType("vllm.models.qwen4_exp.nvidia")
    nvidia_pkg.model = model_mod
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp", ModuleType("vllm.models.qwen4_exp"))
    monkeypatch.setitem(sys.modules, nvidia_pkg.__name__, nvidia_pkg)
    monkeypatch.setitem(sys.modules, model_mod.__name__, model_mod)
    monkeypatch.setattr(moe_complete, "version", lambda _pkg: "0.32.0")
    monkeypatch.setattr(
        moe_complete.hashlib,
        "sha256",
        lambda _data: SimpleNamespace(
            hexdigest=lambda: "57db5f72c89dcecd9f595b466e7f87cb4efc6063cf55b1c99a536fd6e5f807c5"
        ),
    )
    monkeypatch.setattr(moe_complete, "_INSTALLED", False)
    monkeypatch.setattr(moe_complete, "_ORIGINAL_INIT", None)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    for bad_algo in ("tbik_tree", "2stage"):
        monkeypatch.setenv("VLLM_CUSTOM_ALLREDUCE_ALGO", bad_algo)
        with pytest.raises(RuntimeError, match="VLLM_CUSTOM_ALLREDUCE_ALGO"):
            moe_complete.install_qwen38_complete_moe()

    for ok_algo in (None, "1stage", "symm_p2p"):
        if ok_algo is None:
            monkeypatch.delenv("VLLM_CUSTOM_ALLREDUCE_ALGO", raising=False)
        else:
            monkeypatch.setenv("VLLM_CUSTOM_ALLREDUCE_ALGO", ok_algo)
        assert moe_complete.install_qwen38_complete_moe() is True


def test_qwen38_ple_v32_install_and_forward_contract(monkeypatch, tmp_path):
    from types import ModuleType
    from invariant_kernel.integrations.vllm.qwen3_8 import ple as qwen38_ple

    class FakePleNorm:
        def __init__(self):
            self.weight = torch.zeros(10240, dtype=torch.bfloat16)
            self.eps = 1e-6
            self.group_size = 2560

        def forward(self, x):
            return x

    class FakePleLayer:
        def forward(self, *args, **kwargs):
            return args[0]

    ple_mod = ModuleType("vllm.models.qwen4_exp.nvidia.ple_layer")
    ple_mod.__file__ = str(tmp_path / "ple_layer.py")
    ple_mod.Qwen4ExpPLEGroupedNorm = FakePleNorm
    ple_mod.Qwen4ExpPLELayer = FakePleLayer

    nvidia_pkg = ModuleType("vllm.models.qwen4_exp.nvidia")
    nvidia_pkg.ple_layer = ple_mod
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.models", ModuleType("vllm.models"))
    monkeypatch.setitem(
        sys.modules, "vllm.models.qwen4_exp", ModuleType("vllm.models.qwen4_exp")
    )
    monkeypatch.setitem(sys.modules, nvidia_pkg.__name__, nvidia_pkg)
    monkeypatch.setitem(sys.modules, ple_mod.__name__, ple_mod)
    monkeypatch.setattr(qwen38_ple, "version", lambda pkg: "0.32.0")
    monkeypatch.setattr(qwen38_ple, "_sha256", lambda path: qwen38_ple._V32_PLE_SOURCE_SHA256)
    monkeypatch.setattr(qwen38_ple, "_INSTALLED", False)
    monkeypatch.setattr(qwen38_ple, "_PLE_NORM_CLASS", None)
    monkeypatch.setattr(qwen38_ple, "_PLE_CLASS", None)
    monkeypatch.setattr(qwen38_ple, "_INSTALLED_PLE_FORWARD", None)

    assert qwen38_ple.install_qwen38_ple_norm_vllm() is True
    assert FakePleNorm.forward is qwen38_ple._forward
    assert FakePleLayer.forward is qwen38_ple._ple_forward_v32
    # Idempotent second install succeeds.
    assert qwen38_ple.install_qwen38_ple_norm_vllm() is True

    # Exercise _ple_forward_v32 wiring with 4-arg ple_embedding, merged kv_proj, and _short_conv.
    captured: dict[str, object] = {}

    class DummyKVProj:
        output_sizes = (16, 4)

        def __call__(self, emb):
            return torch.ones((emb.shape[0], 20), dtype=emb.dtype), None

    class DummyPle:
        use_sequence_parallel = False
        hc_count = 4
        hidden_size = 4

        def ple_embedding(self, hidden_states, input_ids, query_start_loc, ngram_context):
            captured["ple_embedding_arity"] = 4
            return torch.ones((hidden_states.shape[0], 4), dtype=hidden_states.dtype)

        def _dequantize_embeddings(self, embeddings, dtype):
            return embeddings.to(dtype)

        kv_proj = DummyKVProj()
        norm_key = staticmethod(lambda x: x)
        norm_query = staticmethod(lambda x: x)
        norm_conv = staticmethod(lambda x: x)

        def _short_conv(self, conv_input, gated_output, hidden_states):
            captured["short_conv_shapes"] = (
                tuple(conv_input.shape),
                tuple(gated_output.shape),
                tuple(hidden_states.shape),
            )
            gated_output.add_(hidden_states)

    monkeypatch.setattr(
        "invariant_kernel.kernels.common.reductions.sum_last_dim",
        lambda x: x.sum(dim=-1, keepdim=True),
    )
    hidden = torch.ones((3, 16), dtype=torch.float32)
    out = qwen38_ple._ple_forward_v32(
        DummyPle(),
        hidden,
        torch.tensor([1, 2, 3], dtype=torch.int64),
        torch.tensor([0, 3], dtype=torch.int32),
        torch.zeros((1, 2), dtype=torch.int64),
    )
    assert captured["ple_embedding_arity"] == 4
    assert captured["short_conv_shapes"] == ((3, 16), (3, 16), (3, 16))
    assert out.shape == (3, 16)
    assert torch.all(out > 1.0)


def test_symm_p2p_exposes_vllm_032_ca_comm_protocol():
    from invariant_kernel.integrations.vllm.symm_p2p import SymmP2PAllReduce

    comm = SymmP2PAllReduce.__new__(SymmP2PAllReduce)
    comm._ring = None
    assert not hasattr(comm, "tbik_tree_enabled")
    assert not hasattr(comm, "symm_p2p_enabled")
    assert comm.supports_dynamic_hidden_dim is False
    assert comm.supports_per_group_quant is False
    assert comm.effective_max_size() == 0
    assert comm.should_custom_all_gather(torch.empty(0)) is False
    assert comm.should_custom_reduce_scatter(torch.empty(0)) is False
    assert comm.register_graph_buffers() is None
    with comm.capture():
        pass


def test_shared_symm_p2p_row_parallel_compile_and_eager_dispatch_cpu(monkeypatch):
    """Shared install_symm_p2p_vllm handles both eager and mode=3 compiling without tracing is_sm100."""
    from types import ModuleType
    from invariant_kernel.integrations.vllm import symm_p2p

    class FakeCudaComm:
        def __init__(self, *args, **kwargs):
            self.unique_name = "tp:0"
            self.world_size = 1
            self.device_group = None
            self.device = torch.device("cpu")

        def all_reduce(self, inp):
            return inp

        def destroy(self):
            return None

    class FakeUnquantizedLinearMethod:
        pass

    fallback_calls: list[int] = []
    op_calls: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []

    class FakeRowParallelLinear:
        def __init__(self, *, tp_size: int = 4, return_bias: bool = False):
            self.tp_size = tp_size
            self.reduce_results = True
            self.input_is_parallel = True
            self.bias = None
            self.skip_bias_add = False
            self.return_bias = return_bias
            self.quant_method = FakeUnquantizedLinearMethod()
            self.weight = torch.empty((2560, 6144 // tp_size), dtype=torch.bfloat16)

        def forward(self, input_):
            fallback_calls.append(int(input_.shape[0]))
            return input_.new_zeros((*input_.shape[:-1], self.weight.shape[0]))

    fake_cuda_comm_mod = ModuleType("vllm.distributed.device_communicators.cuda_communicator")
    fake_cuda_comm_mod.CudaCommunicator = FakeCudaComm
    fake_linear_mod = ModuleType("vllm.model_executor.layers.linear")
    fake_linear_mod.RowParallelLinear = FakeRowParallelLinear
    fake_linear_mod.UnquantizedLinearMethod = FakeUnquantizedLinearMethod

    monkeypatch.setitem(
        sys.modules, "vllm.distributed.device_communicators.cuda_communicator", fake_cuda_comm_mod
    )
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", fake_linear_mod)
    monkeypatch.setattr(symm_p2p, "_INSTALLED", False)
    monkeypatch.setattr(symm_p2p, "_SM100_DEVICE", False)
    monkeypatch.setattr(symm_p2p, "is_sm100", lambda _dev=None: True)

    def _fake_op(x, w, tp_size):
        op_calls.append((tuple(x.shape), tuple(w.shape), tp_size))
        return x.new_ones((*x.shape[:-1], w.shape[0]))

    monkeypatch.setattr(symm_p2p, "symm_row_parallel_linear", _fake_op)
    symm_p2p.install_symm_p2p_vllm()
    assert symm_p2p._SM100_DEVICE is True

    # Under torch.compiler.is_compiling() == True, is_sm100(device) must NOT be called.
    monkeypatch.setattr(
        symm_p2p,
        "is_sm100",
        lambda _dev=None: (_ for _ in ()).throw(AssertionError("is_sm100 called during compile")),
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    layer = FakeRowParallelLinear(tp_size=4, return_bias=True)
    x = torch.zeros((8, 1536), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    out, bias = layer.forward(x)
    assert out.shape == (8, 2560) and bias is None
    assert op_calls == [((8, 1536), (2560, 1536), 4)]
    assert fallback_calls == []


def test_qwen38_vllm_sm100_linear_dispatch_hook_contract(monkeypatch):
    from types import ModuleType
    from invariant_kernel.integrations.vllm.qwen3_8 import linear_configs as q38_lc

    fallback_calls: list[str] = []
    sm100_calls: list[tuple[int, int, int]] = []

    class FakeLinearMethod:
        def apply(self, layer, x, bias=None):
            fallback_calls.append("linear")
            return x.new_zeros((*x.shape[:-1], layer.weight.shape[0]))

    class FakeEmbedMethod:
        def apply(self, layer, x, bias=None):
            fallback_calls.append("embed")
            return x.new_zeros((*x.shape[:-1], layer.weight.shape[0]))

    fake_vllm = ModuleType("vllm")
    fake_envs = ModuleType("vllm.envs")
    fake_envs.VLLM_BATCH_INVARIANT = True
    fake_vllm.envs = fake_envs
    fake_linear_mod = ModuleType("vllm.model_executor.layers.linear")
    fake_linear_mod.UnquantizedLinearMethod = FakeLinearMethod
    fake_embed_mod = ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    fake_embed_mod.UnquantizedEmbeddingMethod = FakeEmbedMethod

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", fake_envs)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", fake_linear_mod)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.vocab_parallel_embedding", fake_embed_mod
    )
    monkeypatch.setattr(q38_lc, "_SM100_DISPATCH_INSTALLED", False)

    def _fake_maybe(x, weight, bias):
        if bias is not None or weight.shape not in q38_lc.QWEN38_VLLM_SM100_SHAPES:
            return None
        sm100_calls.append((int(x.shape[0]), int(weight.shape[0]), int(weight.shape[1])))
        return x.new_ones((*x.shape[:-1], weight.shape[0]))

    monkeypatch.setattr(q38_lc, "_maybe_run_qwen38_sm100_linear", _fake_maybe)
    assert q38_lc._install_qwen38_sm100_vllm_linear_dispatch() is True
    # Idempotent second install does not double-wrap.
    wrapped_lin = FakeLinearMethod.apply
    wrapped_emb = FakeEmbedMethod.apply
    assert q38_lc._install_qwen38_sm100_vllm_linear_dispatch() is True
    assert FakeLinearMethod.apply is wrapped_lin
    assert FakeEmbedMethod.apply is wrapped_emb

    lm = FakeLinearMethod()
    em = FakeEmbedMethod()
    x = torch.zeros((64, 2560), dtype=torch.bfloat16)

    # All 5 TP4 Qwen3.8 linear/LM-head shapes dispatch to SM100 when VLLM_BATCH_INVARIANT=True.
    for n, k in ((4096, 2560), (24, 2560), (4224, 2560), (12800, 2560)):
        out = lm.apply(SimpleNamespace(weight=torch.zeros((n, k), dtype=torch.bfloat16)), x, None)
        assert out.shape == (64, n) and torch.all(out == 1)
    out_head = em.apply(
        SimpleNamespace(weight=torch.zeros((62080, 2560), dtype=torch.bfloat16)), x, None
    )
    assert out_head.shape == (64, 62080) and torch.all(out_head == 1)
    assert sm100_calls == [
        (64, 4096, 2560),
        (64, 24, 2560),
        (64, 4224, 2560),
        (64, 12800, 2560),
        (64, 62080, 2560),
    ]
    assert fallback_calls == []

    # Bias, unknown shape, or VLLM_BATCH_INVARIANT=False pass cleanly through to original apply.
    lm.apply(
        SimpleNamespace(weight=torch.zeros((4224, 2560), dtype=torch.bfloat16)),
        x,
        torch.zeros(4224, dtype=torch.bfloat16),
    )
    lm.apply(SimpleNamespace(weight=torch.zeros((777, 2560), dtype=torch.bfloat16)), x, None)
    fake_envs.VLLM_BATCH_INVARIANT = False
    lm.apply(SimpleNamespace(weight=torch.zeros((4224, 2560), dtype=torch.bfloat16)), x, None)
    em.apply(SimpleNamespace(weight=torch.zeros((62080, 2560), dtype=torch.bfloat16)), x, None)
    assert fallback_calls == ["linear", "linear", "linear", "embed"]


def test_qwen38_mode3_opaque_custom_ops_meta_contracts():
    """All Qwen3.8 VLLM_COMPILE (mode=3) opaque custom ops expose valid fake/meta schemas."""
    from invariant_kernel.integrations.vllm import symm_p2p
    from invariant_kernel.integrations.vllm.qwen3_8 import (
        gdn as q38_gdn,
        gr as q38_gr,
        linear_configs as q38_lc,
        ple as q38_ple,
        qsa as q38_qsa,
    )

    x_h = torch.empty((8, 2560), dtype=torch.bfloat16, device="meta")
    w_qkv = torch.empty((4224, 2560), dtype=torch.bfloat16, device="meta")
    assert tuple(q38_lc.qwen38_sm100_linear(x_h, w_qkv).shape) == (8, 4224)

    x_o = torch.empty((8, 1536), dtype=torch.bfloat16, device="meta")
    w_o = torch.empty((2560, 1536), dtype=torch.bfloat16, device="meta")
    assert tuple(symm_p2p.symm_row_parallel_linear(x_o, w_o, 4).shape) == (8, 2560)
    assert hasattr(torch.ops.invariant_kernel, "symm_row_parallel_linear")

    hs = torch.empty((8, 10240), dtype=torch.bfloat16, device="meta")
    blk = torch.empty((8, 2560), dtype=torch.bfloat16, device="meta")
    inj = torch.empty((8, 4), dtype=torch.bfloat16, device="meta")
    w_norm = torch.empty((10240,), dtype=torch.bfloat16, device="meta")
    lora = torch.empty((8, 320), dtype=torch.bfloat16, device="meta")
    assert tuple(q38_gr.qwen38_gr_combine(hs, blk, inj).shape) == (8, 10240)
    out_c, out_n = q38_gr.qwen38_gr_combine_norm(hs, blk, inj, w_norm, 1e-6)
    assert tuple(out_c.shape) == (8, 10240) and tuple(out_n.shape) == (8, 10240)
    assert tuple(q38_gr.qwen38_gr_silu(lora).shape) == (8, 320)
    assert tuple(q38_gr.qwen38_gr_gate_pdl(hs, hs).shape) == (8, 2560)

    gdn_x = torch.empty((8, 12, 128), dtype=torch.bfloat16, device="meta")
    gdn_w = torch.empty((128,), dtype=torch.bfloat16, device="meta")
    gdn_out = q38_gdn.qwen38_gdn_rms_norm_gated(
        gdn_x, gdn_w, None, gdn_x, 1e-6, None, True, "sigmoid"
    )
    assert tuple(gdn_out.shape) == (8, 12, 128)

    # Register vLLM-namespace splitting ops and verify their schemas exist.
    pytest.importorskip("vllm")
    assert q38_ple._ensure_v32_ple_custom_ops() is True
    assert q38_qsa._install_v32_qsa_splitting_op() is True
    for op_name in (
        "qwen38_qsa_run",
        "qwen38_ple_start_prefetch",
        "qwen38_ple_embedding",
        "qwen38_ple_short_conv",
    ):
        assert hasattr(torch.ops.vllm, op_name), f"missing vllm::{op_name}"


def test_qwen38_torch_compile_install_decorates_model_and_guards_breakable_cg():
    """install_qwen38_torch_compile_vllm binds @support_torch_compile and disables mode=3 downgrade."""
    from vllm.compilation.decorators import TorchCompileWithNoGuardsWrapper
    from vllm.config.vllm import VllmConfig
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel

    assert qwen38_tp.install_qwen38_torch_compile_vllm() is True
    assert TorchCompileWithNoGuardsWrapper in Qwen4ExpModel.__bases__

    q38_m3 = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"]),
        compilation_config=SimpleNamespace(mode=3),
    )
    assert VllmConfig._uses_breakable_cudagraph_by_default(q38_m3) is False
    assert VllmConfig._uses_breakable_cudagraph_for_batch_invariance(q38_m3) is False

    # Non-mode-3 configs keep upstream breakable-cudagraph behavior untouched.
    q38_m0 = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"]),
        compilation_config=SimpleNamespace(mode=0),
    )
    assert VllmConfig._uses_breakable_cudagraph_by_default(q38_m0) is True


def test_qwen38_all_gather_accepts_tp_2_4_8():
    source = (
        ROOT / "src/invariant_kernel/integrations/vllm/qwen3_8/all_gather.py"
    ).read_text(encoding="utf-8")
    assert "self.world_size not in (2, 4, 8)" in source
    assert "self.world_size != 4" not in source


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_qwen38_vllm_and_kernel_moe_accept_tp_ep_1_2_4_8(monkeypatch, tp_size: int):
    from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete as vllm_moe
    from invariant_kernel.kernels.qwen38 import moe_complete as kernel_moe

    local_experts = 512 // tp_size
    shared_inter = 640 // tp_size
    x = torch.empty((1, 2560), dtype=torch.bfloat16)
    router = torch.empty((512, 2560), dtype=torch.bfloat16)
    w13 = torch.empty((local_experts, 1280, 2560), dtype=torch.bfloat16)
    w2 = torch.empty((local_experts, 2560, 640), dtype=torch.bfloat16)
    gate = torch.empty((shared_inter, 2560), dtype=torch.bfloat16)
    up = torch.empty((shared_inter, 2560), dtype=torch.bfloat16)
    down = torch.empty((2560, shared_inter), dtype=torch.bfloat16)
    scalar = torch.empty((1, 2560), dtype=torch.bfloat16)

    fake_out = vllm_moe._rollout_fake(
        x, router, w13, w2, gate, up, down, scalar, tp_size - 1, 128
    )
    assert fake_out.shape == x.shape
    with pytest.raises(ValueError, match="EP owner"):
        vllm_moe._rollout_fake(
            x, router, w13, w2, gate, up, down, scalar, tp_size, 128
        )

    assert kernel_moe._resolve_ep_geometry(w13, ep_size=tp_size) == (
        tp_size,
        local_experts,
        shared_inter,
    )

    def _fake_orig_init(self, vllm_config, prefix=""):
        self.shared_expert = object()
        self.replicate_shared_expert = False
        self.is_fused_shared_expert_enabled = False

    monkeypatch.setattr(vllm_moe, "_ORIGINAL_INIT", _fake_orig_init)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_ep_group=lambda: SimpleNamespace(world_size=tp_size, rank_in_group=tp_size - 1)),
    )
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            enable_expert_parallel=(tp_size > 1),
            data_parallel_size=1,
            use_sequence_parallel_moe=False,
            enable_eplb=False,
            enable_dbo=False,
            expert_placement_strategy="linear",
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                hidden_size=2560,
                num_experts=512,
                num_experts_per_tok=10,
                moe_intermediate_size=640,
                shared_expert_intermediate_size=640,
                norm_topk_prob=True,
                hidden_act="silu",
            ),
        ),
        quant_config=None,
        kernel_config=SimpleNamespace(moe_backend="auto"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=256),
    )
    block = SimpleNamespace()
    vllm_moe._init(block, cfg, reduce_results=True)
    assert block._canonical_moe_owner == tp_size - 1
    with pytest.raises(RuntimeError, match="reduce_results=True"):
        vllm_moe._init(SimpleNamespace(), cfg, reduce_results=False)


def _symm_p2p_tp_worker(rank: int, world_size: int) -> None:
    from invariant_kernel.integrations.vllm.symm_p2p import SymmP2PAllReduce
    from invariant_kernel.kernels.common.dist_p2p import canonical_bf16_tree_reduce
    from invariant_kernel.kernels.common.linear.tp_tree import tp_row_parallel_linear_forward
    from invariant_kernel.kernels.qwen38.moe_complete import (
        qwen38_ep_moe_forward,
        qwen38_local_moe_forward,
    )

    device = torch.device(f"cuda:{rank}")
    comm = SymmP2PAllReduce(dist.group.WORLD, device, world_size=world_size)
    assert comm._ring is not None and not comm._ring.pool.unsupported, (
        f"Expected active SymmetricMemory P2P pool on rank {rank}"
    )

    hidden = 2560
    for m in (1, 17, 129, 1025, 4096, 16384):
        gen = torch.Generator(device="cpu").manual_seed(4200 + m)
        all_parts = (torch.randn((world_size, m, hidden), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
        ref = canonical_bf16_tree_reduce(all_parts)
        out = comm.custom_all_reduce(all_parts[rank].contiguous())
        assert_p2p_vs_single_gpu_0ulp(
            out,
            ref,
            label=f"SymmP2PAllReduce eager M={m}",
            rank=rank,
            world_size=world_size,
            pool=comm._ring.pool,
        )

    # CUDA Graph capture + changed-input replay 0-ULP stability.
    for m_graph in (1, 129):
        gen0 = torch.Generator(device="cpu").manual_seed(6100 + m_graph)
        gen1 = torch.Generator(device="cpu").manual_seed(6200 + m_graph)
        parts0 = (torch.randn((world_size, m_graph, hidden), generator=gen0, dtype=torch.bfloat16) * 0.25).to(device)
        parts1 = (torch.randn((world_size, m_graph, hidden), generator=gen1, dtype=torch.bfloat16) * 0.25).to(device)
        ref0 = canonical_bf16_tree_reduce(parts0)
        ref1 = canonical_bf16_tree_reduce(parts1)

        inp_static = parts0[rank].clone()
        out_graph = torch.empty_like(inp_static)
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(cap_stream):
            for _ in range(3):
                comm.all_reduce(inp_static, out=out_graph)
        torch.cuda.current_stream(device).wait_stream(cap_stream)
        torch.cuda.synchronize(device)
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            comm.all_reduce(inp_static, out=out_graph)

        graph.replay()
        torch.cuda.synchronize(device)
        assert_p2p_vs_single_gpu_0ulp(
            out_graph,
            ref0,
            label=f"SymmP2PAllReduce graph initial M={m_graph}",
            rank=rank,
            world_size=world_size,
            pool=comm._ring.pool,
        )

        inp_static.copy_(parts1[rank])
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize(device)
        assert_p2p_vs_single_gpu_0ulp(
            out_graph,
            ref1,
            label=f"SymmP2PAllReduce graph mutated M={m_graph}",
            rank=rank,
            world_size=world_size,
            pool=comm._ring.pool,
        )

    # RowParallel K-tree (num_leaves=4, O-proj K=6144 -> 2560) 0-ULP parity vs TP=1.
    gen_w = torch.Generator(device="cpu").manual_seed(7700)
    w_full = (torch.randn((hidden, 6144), generator=gen_w, dtype=torch.bfloat16) * 0.2).to(device)
    k_local = 6144 // world_size
    w_local = w_full[:, rank * k_local : (rank + 1) * k_local].contiguous()
    for m in (1, 17, 256, 4096):
        gen_x = torch.Generator(device="cpu").manual_seed(7800 + m)
        x_full = (torch.randn((m, 6144), generator=gen_x, dtype=torch.bfloat16) * 0.2).to(device)
        x_local = x_full[:, rank * k_local : (rank + 1) * k_local].contiguous()
        ref_o = tp_row_parallel_linear_forward(x_full, w_full, tp_size=1, num_leaves=4)
        out_o = tp_row_parallel_linear_forward(
            x_local, w_local, group=dist.group.WORLD, tp_size=world_size, num_leaves=4
        )
        assert_zero_ulp(out_o, ref_o, label=f"Qwen38 o_proj tp_tree TP={world_size} M={m}")

    # Qwen3.8 EP All-to-All MoE (EP={2,4} vs EP=1) 0-ULP parity.
    local_experts = 512 // world_size
    gen_m = torch.Generator(device="cpu").manual_seed(8800)
    router = (torch.randn((512, hidden), generator=gen_m, dtype=torch.bfloat16) * 0.05).to(device)
    w13_full = (torch.randn((512, 1280, hidden), generator=gen_m, dtype=torch.bfloat16) * 0.05).to(device)
    w2_full = (torch.randn((512, hidden, 640), generator=gen_m, dtype=torch.bfloat16) * 0.05).to(device)
    gate_s = (torch.randn((640, hidden), generator=gen_m, dtype=torch.bfloat16) * 0.05).to(device)
    up_s = (torch.randn((640, hidden), generator=gen_m, dtype=torch.bfloat16) * 0.05).to(device)
    down_s = (torch.randn((hidden, 640), generator=gen_m, dtype=torch.bfloat16) * 0.05).to(device)
    scalar_s = (torch.randn((1, hidden), generator=gen_m, dtype=torch.bfloat16) * 0.05).to(device)

    w13_local = w13_full[rank * local_experts : (rank + 1) * local_experts].contiguous()
    w2_local = w2_full[rank * local_experts : (rank + 1) * local_experts].contiguous()
    for m_tok in (1, 17, 129):
        gen_t = torch.Generator(device="cpu").manual_seed(8900 + m_tok + rank * 37)
        x_tok = (torch.randn((m_tok, hidden), generator=gen_t, dtype=torch.bfloat16) * 0.2).to(device)
        ref_ep1, _, _, _ = qwen38_ep_moe_forward(
            x_tok, router, w13_full, w2_full, gate_s, up_s, down_s, scalar_s, ep_group=None
        )
        out_ep, _, _, _ = qwen38_ep_moe_forward(
            x_tok, router, w13_local, w2_local, gate_s, up_s, down_s, scalar_s, ep_group=dist.group.WORLD
        )
        assert_zero_ulp(out_ep, ref_ep1, label=f"qwen38_ep_moe_forward EP={world_size} M={m_tok}")

    # Qwen3.8 rollout local MoE leaf (owner * local_experts) + SymmP2PAllReduce 0-ULP vs local-tree oracle.
    shared_inter = 640 // world_size
    gate_loc = gate_s[rank * shared_inter : (rank + 1) * shared_inter].contiguous()
    up_loc = up_s[rank * shared_inter : (rank + 1) * shared_inter].contiguous()
    down_loc = down_s[:, rank * shared_inter : (rank + 1) * shared_inter].contiguous()
    x_rep = (torch.randn((17, hidden), generator=torch.Generator(device="cpu").manual_seed(9100), dtype=torch.bfloat16) * 0.2).to(device)
    local_out, _, _, _ = qwen38_local_moe_forward(
        x_rep, router, w13_local, w2_local, gate_loc, up_loc, down_loc, scalar_s, owner=rank
    )
    reduced_local = comm.custom_all_reduce(local_out)
    oracle_leaves = torch.stack(
        [
            qwen38_local_moe_forward(
                x_rep,
                router,
                w13_full[r * local_experts : (r + 1) * local_experts].contiguous(),
                w2_full[r * local_experts : (r + 1) * local_experts].contiguous(),
                gate_s[r * shared_inter : (r + 1) * shared_inter].contiguous(),
                up_s[r * shared_inter : (r + 1) * shared_inter].contiguous(),
                down_s[:, r * shared_inter : (r + 1) * shared_inter].contiguous(),
                scalar_s,
                owner=r,
            )[0]
            for r in range(world_size)
        ],
        dim=0,
    )
    oracle_reduced = canonical_bf16_tree_reduce(oracle_leaves)
    assert_zero_ulp(
        reduced_local,
        oracle_reduced,
        label=f"qwen38_local_moe_forward + SymmP2P TP={world_size}",
    )

    comm.close()
    dist.barrier()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_symm_p2p_all_reduce_tp2_zero_ulp() -> None:
    require_sm100_multi_gpu(2, reason="SM100 CUDA required")
    run_nccl_mp(_symm_p2p_tp_worker, 2)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_symm_p2p_all_reduce_tp4_zero_ulp() -> None:
    require_sm100_multi_gpu(4, reason="SM100 CUDA required")
    run_nccl_mp(_symm_p2p_tp_worker, 4)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_model_state_sleep_level2_preserves_offsets_gpu() -> None:
    require_sm100_multi_gpu(1, reason="SM100 CUDA required")
    pytest.importorskip("vllm")
    code = """
from types import SimpleNamespace
import torch
from vllm.device_allocator.cumem import CuMemAllocator
from invariant_kernel.integrations.verl.qwen3_8 import worker as q38_worker
from invariant_kernel.integrations.vllm.qwen3_8.model_state import runtime_sleep_pool_context

alloc = CuMemAllocator.get_instance()
vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))
with alloc.use_memory_pool(tag="weights"):
    discarded_weight = torch.full((4096,), 7.0, device="cuda", dtype=torch.float32)
    with runtime_sleep_pool_context(vllm_cfg):
        preserved_offsets = torch.arange(-2, 0, dtype=torch.int64, device="cuda")

# Also check worker patch preserves allocations inside Qwen4ExpModelState.__init__ wrapper.
fake_ms_mod = type(torch)("_fake_ms")
class _DummyState:
    def __init__(self, vllm_config):
        self.offsets = torch.arange(-2, 0, dtype=torch.int64, device="cuda")
fake_ms_mod.__name__ = "vllm.models.qwen4_exp.nvidia.model_state"
fake_ms_mod.Qwen4ExpModelState = _DummyState
q38_worker._patch(fake_ms_mod)
with alloc.use_memory_pool(tag="weights"):
    patched_state = _DummyState(vllm_cfg)

alloc.sleep(offload_tags=("runtime", "cudagraph"))
alloc.wake_up(["weights"])
assert preserved_offsets.tolist() == [-2, -1], preserved_offsets.tolist()
assert patched_state.offsets.tolist() == [-2, -1], patched_state.offsets.tolist()
assert discarded_weight[0].item() != 7.0
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_r2_p1_13_tp_register_does_not_swallow_hook_failures_or_set_installed_prematurely(
    monkeypatch,
):
    """R2-P1-13 (tp.py): mandatory hook failures raise under strict/explicit selection and never set _INSTALLED."""
    from types import ModuleType

    # 1. install_qwen38_torch_compile_vllm leaves _TORCH_COMPILE_INSTALLED=False when decoration or guard fails.
    monkeypatch.setattr(qwen38_tp, "_TORCH_COMPILE_INSTALLED", False)
    fake_wrapper = type("TorchCompileWithNoGuardsWrapper", (), {})
    fake_model_cls = type("Qwen4ExpModel", (), {})
    fake_decorators = ModuleType("vllm.compilation.decorators")
    fake_decorators.TorchCompileWithNoGuardsWrapper = fake_wrapper
    # No-op decorator that fails to add TorchCompileWithNoGuardsWrapper to __bases__.
    fake_decorators.support_torch_compile = lambda **_kw: (lambda cls: cls)
    fake_model_mod = ModuleType("vllm.models.qwen4_exp.nvidia.model")
    fake_model_mod.Qwen4ExpModel = fake_model_cls

    monkeypatch.setitem(sys.modules, "vllm.compilation.decorators", fake_decorators)
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.nvidia.model", fake_model_mod)
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.compilation.install_gemma4_inductor_compatibility",
        lambda: {"installed": True},
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.compilation.install_breakable_cudagraph_guard",
        lambda *_a, **_kw: True,
    )
    assert qwen38_tp.install_qwen38_torch_compile_vllm() is False
    assert qwen38_tp._TORCH_COMPILE_INSTALLED is False

    # Even when decoration succeeds, failing breakable cudagraph guard keeps _TORCH_COMPILE_INSTALLED=False.
    fake_decorated_cls = type("Qwen4ExpModel", (fake_wrapper,), {})
    fake_decorators.support_torch_compile = lambda **_kw: (lambda _cls: fake_decorated_cls)
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.compilation.install_breakable_cudagraph_guard",
        lambda *_a, **_kw: False,
    )
    assert qwen38_tp.install_qwen38_torch_compile_vllm() is False
    assert qwen38_tp._TORCH_COMPILE_INSTALLED is False

    # 2. Under explicit VLLM_PLUGINS=invariant_kernel_qwen38, register() never swallows vllm.*
    #    import errors or False installer returns, and sets _INSTALLED=True ONLY when all hooks succeed.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_PLUGINS", "invariant_kernel_qwen38")
    monkeypatch.delenv("VLLM_CUSTOM_ALLREDUCE_ALGO", raising=False)
    monkeypatch.setattr(qwen38_tp, "_has_qwen38_vllm_model", lambda: True)
    monkeypatch.setattr(qwen38_tp, "_vllm_installed", lambda: True)

    def _wire_all_ok():
        monkeypatch.setattr(qwen38_tp, "_INSTALLED", False)
        monkeypatch.setattr(
            "invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge.install_vllm_qwen4_moe_bridge",
            lambda: True,
        )
        monkeypatch.setattr(
            "invariant_kernel.integrations.vllm.rope_alignment.register_training_aligned_rope",
            lambda: {},
        )
        monkeypatch.setattr(
            "invariant_kernel.integrations.vllm.qwen3_8.all_gather.install_qwen38_all_gather",
            lambda: None,
        )
        monkeypatch.setattr(
            "invariant_kernel.integrations.vllm.symm_p2p.install_symm_p2p_vllm",
            lambda: None,
        )
        monkeypatch.setattr(
            "invariant_kernel.integrations.vllm.qwen3_8.linear_configs.install_qwen38_linear_configs_vllm",
            lambda: {"shape_count": 12},
        )
        monkeypatch.setattr(
            "invariant_kernel.integrations.vllm.qwen3_8.gr.install_qwen38_gr_vllm",
            lambda: True,
        )
        monkeypatch.setattr(
            "invariant_kernel.integrations.vllm.qwen3_8.ple.install_qwen38_ple_norm_vllm",
            lambda: True,
        )
        monkeypatch.setattr(qwen38_tp, "install_qwen38_torch_compile_vllm", lambda: True)
        monkeypatch.setattr(
            "invariant_kernel.integrations.vllm.reload_compat.install_layerwise_reload_clone_guard",
            lambda: True,
        )
        monkeypatch.setattr(
            "invariant_kernel.integrations.vllm.fp8_weights.install_fp8_sleep_discardable_patch",
            lambda: True,
        )

    # 2a. Missing vllm.* inside all_gather / symm_p2p raises when plugin is explicitly selected.
    for target_attr in (
        "invariant_kernel.integrations.vllm.qwen3_8.all_gather.install_qwen38_all_gather",
        "invariant_kernel.integrations.vllm.symm_p2p.install_symm_p2p_vllm",
    ):
        _wire_all_ok()
        monkeypatch.setattr(
            target_attr,
            lambda: (_ for _ in ()).throw(
                ModuleNotFoundError("No module named 'vllm.distributed.broken'", name="vllm.distributed.broken")
            ),
        )
        with pytest.raises(ModuleNotFoundError, match="vllm.distributed.broken"):
            qwen38_tp.register()
        assert qwen38_tp._INSTALLED is False

    # 2b. False return from bridge, torch_compile, reload_compat, or fp8_weights raises and keeps _INSTALLED=False.
    for target_attr, msg in (
        ("invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge.install_vllm_qwen4_moe_bridge", "bridge"),
        ("invariant_kernel.integrations.vllm.qwen3_8.tp.install_qwen38_torch_compile_vllm", "torch-compile"),
        ("invariant_kernel.integrations.vllm.reload_compat.install_layerwise_reload_clone_guard", "layerwise reload"),
        ("invariant_kernel.integrations.vllm.fp8_weights.install_fp8_sleep_discardable_patch", "FP8 level-2 sleep"),
    ):
        _wire_all_ok()
        monkeypatch.setattr(target_attr, lambda: False)
        with pytest.raises(RuntimeError, match=msg):
            qwen38_tp.register()
        assert qwen38_tp._INSTALLED is False

    # 2c. Full success sets _INSTALLED=True.
    _wire_all_ok()
    qwen38_tp.register()
    assert qwen38_tp._INSTALLED is True
