# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import tomllib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.vllm.qwen3_8 import qsa as integration
from invariant_kernel.kernels.qwen38.qsa.qsa import (
    QWEN38_QSA_ATTENTION_BLOCK_N,
    QWEN38_QSA_ATTENTION_FAKE_SPLIT_MIN_ROWS,
    QWEN38_QSA_ATTENTION_NUM_SPLITS,
    QWEN38_QSA_ATTENTION_PARTIAL_WARPS,
    QWEN38_QSA_ATTENTION_ROW_CHUNK,
    QWEN38_QSA_BLOCK_TOPK,
    QWEN38_QSA_OUTPUT_WIDTH,
    QWEN38_QSA_TOKEN_TOPK,
    qwen38_qsa_fixed_route,
    qwen38_qsa_ordered_expand_block_indices,
)
from invariant_kernel.kernels.qwen38.qsa.contiguous import (
    QWEN38_QSA_HEADS_PER_PROGRAM,
    QWEN38_QSA_HEAD_GROUPS,
    QWEN38_QSA_INDEX_HEADS,
    QWEN38_QSA_INDEX_HEAD_DIM,
    QWEN38_QSA_KV_HEADS,
    QWEN38_QSA_QUERY_HEADS,
    qwen38_qsa_fixed_sparse_contiguous_attention,
)


def test_qwen38_attention_route_is_cross_m_fixed():
    route = qwen38_qsa_fixed_route()

    assert route.block_n == QWEN38_QSA_ATTENTION_BLOCK_N == 64
    assert route.num_splits == QWEN38_QSA_ATTENTION_NUM_SPLITS == 8
    assert route.partial_warps == QWEN38_QSA_ATTENTION_PARTIAL_WARPS == 2
    assert route.row_chunk == QWEN38_QSA_ATTENTION_ROW_CHUNK == 1024
    assert QWEN38_QSA_ATTENTION_FAKE_SPLIT_MIN_ROWS == 513


def test_qwen38_attention_route_orders_default_selected_set_only():
    blocks = torch.arange(QWEN38_QSA_BLOCK_TOPK - 1, -1, -1, dtype=torch.int32)
    ordered = qwen38_qsa_ordered_expand_block_indices(
        blocks[None, :],
        torch.tensor([35_499], dtype=torch.int64),
        torch.tensor([35_500], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        4,
        QWEN38_QSA_TOKEN_TOPK,
    )

    assert ordered.tolist() == [list(range(QWEN38_QSA_TOKEN_TOPK)) + [-1, -1, -1]]
    assert QWEN38_QSA_BLOCK_TOPK == 512
    assert QWEN38_QSA_TOKEN_TOPK == 2048
    assert QWEN38_QSA_OUTPUT_WIDTH == 2051


def test_qwen38_attention_route_preserves_native_short_history_order():
    blocks = torch.cat(
        (torch.arange(511, dtype=torch.int32), torch.tensor([-1], dtype=torch.int32))
    )[None, :]
    expected = torch.cat(
        (torch.arange(2047, dtype=torch.int32), torch.full((4,), -1, dtype=torch.int32))
    )[None, :]

    actual = qwen38_qsa_ordered_expand_block_indices(
        blocks,
        torch.tensor([2046], dtype=torch.int64),
        torch.tensor([2047], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        4,
        QWEN38_QSA_TOKEN_TOPK,
    )

    assert torch.equal(actual, expected)


def test_qwen38_attention_route_rejects_wrong_dtype():
    with pytest.raises(ValueError, match="int32"):
        qwen38_qsa_ordered_expand_block_indices(
            torch.zeros((1, QWEN38_QSA_BLOCK_TOPK), dtype=torch.int64),
            torch.tensor([35_499], dtype=torch.int64),
            torch.tensor([35_500], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            4,
            QWEN38_QSA_TOKEN_TOPK,
        )


def test_qwen38_contiguous_attention_is_one_full_head_four_group_route():
    assert QWEN38_QSA_INDEX_HEADS == 4
    assert QWEN38_QSA_INDEX_HEAD_DIM == 128
    assert QWEN38_QSA_QUERY_HEADS == 24
    assert QWEN38_QSA_KV_HEADS == 2
    assert QWEN38_QSA_HEAD_GROUPS == 4
    assert QWEN38_QSA_HEADS_PER_PROGRAM == 6

    root = Path(__file__).resolve().parents[2]
    source = (
        root / "src/invariant_kernel/kernels/qwen38/qsa/contiguous.py"
    ).read_text()
    attention_source = source[
        source.index("def _qwen38_qsa_fixed_sparse_contiguous_kernel(") :
        source.index("def _require_cuda_bf16(")
    ]
    public_source = source[
        source.index("def qwen38_qsa_fixed_sparse_contiguous_attention(") :
        source.index("__all__ =")
    ]
    assert "head_group = tl.program_id(1)" in attention_source
    assert "kv_head = head_group // (NUM_HEAD_GROUPS // NUM_KV_HEADS)" in attention_source
    assert "for split_id in range(0, NUM_SPLITS):" in attention_source
    assert "total_accumulator * total_alpha[:, None]" in attention_source
    assert "block_table" not in attention_source
    assert "physical_page" not in attention_source
    assert "(rows, QWEN38_QSA_ATTN_HEAD_GROUPS)" in public_source
    assert "for rank in range(4)" not in source


def test_qwen38_contiguous_attention_rejects_rank_local_query_shape():
    with pytest.raises(ValueError, match=r"\[rows, 24, 256\]"):
        qwen38_qsa_fixed_sparse_contiguous_attention(
            torch.zeros((1, 6, 256), dtype=torch.bfloat16),
            torch.zeros((1, 2, 256), dtype=torch.bfloat16),
            torch.zeros((1, 2, 256), dtype=torch.bfloat16),
            torch.zeros((1, QWEN38_QSA_OUTPUT_WIDTH), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int64),
            torch.ones((1,), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
        )


def test_qwen38_qsa_plugin_is_inert_until_enabled(monkeypatch):
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setattr(
        integration,
        "install_qwen38_qsa_candidate",
        lambda: pytest.fail("disabled plugin must not install"),
    )

    integration.register()


def test_qwen38_qsa_plugin_is_inert_when_qwen4_exp_absent(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    for mod_name in [
        name
        for name in sys.modules
        if name == "vllm.models.qwen4_exp" or name.startswith("vllm.models.qwen4_exp.")
    ]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.models", ModuleType("vllm.models"))
    monkeypatch.setattr(
        integration,
        "install_qwen38_qsa_candidate",
        lambda: pytest.fail("plugin must no-op when qwen4_exp is absent"),
    )

    integration.register()


def test_qwen38_qsa_plugin_propagates_transitive_import_errors_and_explicit_selection(
    monkeypatch,
):
    """Anti-regression (P1-18): transitive dependency failures and explicit plugin activation fail loudly."""
    import builtins

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    for mod_name in [
        name
        for name in sys.modules
        if name == "vllm.models.qwen4_exp" or name.startswith("vllm.models.qwen4_exp.")
    ]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.models", ModuleType("vllm.models"))

    # 1. Explicit VLLM_PLUGINS=invariant_kernel_qwen38_qsa must NOT silently no-op when qwen4_exp is absent.
    monkeypatch.setenv("VLLM_PLUGINS", "invariant_kernel_qwen38_qsa")
    with pytest.raises(ModuleNotFoundError, match="qwen4_exp"):
        integration.register()

    # 2. Transitive ModuleNotFoundError inside qwen4_exp.nvidia.ops.qsa must ALWAYS propagate.
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    real_import = builtins.__import__

    def _transitive_missing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.models.qwen4_exp.nvidia.ops.qsa":
            raise ModuleNotFoundError("No module named 'broken_transitive_dep'", name="broken_transitive_dep")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _transitive_missing_import)
    with pytest.raises(ModuleNotFoundError, match="broken_transitive_dep"):
        integration.register()

    # 3. Non-ModuleNotFoundError ImportError inside qwen4_exp.nvidia.ops.qsa must propagate.
    def _broken_symbol_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.models.qwen4_exp.nvidia.ops.qsa":
            raise ImportError("cannot import name 'qsa_sparse_paged_attention'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _broken_symbol_import)
    with pytest.raises(ImportError, match="qsa_sparse_paged_attention"):
        integration.register()

    # 4. Transitive ModuleNotFoundError inside install_vllm_qwen4_moe_bridge must propagate.
    monkeypatch.setattr(builtins, "__import__", real_import)
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp", ModuleType("vllm.models.qwen4_exp"))
    monkeypatch.setitem(
        sys.modules, "vllm.models.qwen4_exp.nvidia", ModuleType("vllm.models.qwen4_exp.nvidia")
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.qwen4_exp.nvidia.model",
        ModuleType("vllm.models.qwen4_exp.nvidia.model"),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.qwen4_exp.nvidia.ops",
        ModuleType("vllm.models.qwen4_exp.nvidia.ops"),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.qwen4_exp.nvidia.ops.qsa",
        ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa"),
    )
    monkeypatch.setattr(
        "invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge.install_vllm_qwen4_moe_bridge",
        lambda: (_ for _ in ()).throw(
            ModuleNotFoundError("No module named 'broken_bridge_dep'", name="broken_bridge_dep")
        ),
    )
    with pytest.raises(ModuleNotFoundError, match="broken_bridge_dep"):
        integration.register()


def test_qwen38_qsa_plugin_rejects_ambiguous_enable_value(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "yes")

    with pytest.raises(RuntimeError, match="must be 0 or 1"):
        integration.register()


def test_qwen38_qsa_rejects_workspace_env_without_initialized_gemm_lock(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")
    determinism = ModuleType("vllm.model_executor.determinism")
    determinism.batch_invariant = SimpleNamespace(_batch_invariant_MODE=False)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.model_executor", ModuleType("model_executor"))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.determinism", determinism)

    with pytest.raises(RuntimeError, match="init_batch_invariance"):
        integration._assert_projection_gemm_lock()


def test_qwen38_plugin_binds_cutoff_repair_and_cross_m_attention(
    monkeypatch, tmp_path
):
    native_qsa = ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa")

    def native_selector(*args, **kwargs):
        return args, kwargs

    def native_attention(*args, **kwargs):
        return args, kwargs

    def native_expand(*args, **kwargs):
        return args, kwargs

    native_qsa.__file__ = str(tmp_path / "qsa.py")
    native_qsa.qsa_select_paged_tokens = native_selector
    native_qsa.qsa_sparse_paged_attention = native_attention
    native_qsa.expand_qsa_block_indices_cuda = native_expand
    ops = ModuleType("vllm.models.qwen4_exp.nvidia.ops")
    ops.qsa = native_qsa
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.models", ModuleType("vllm.models"))
    monkeypatch.setitem(
        sys.modules, "vllm.models.qwen4_exp", ModuleType("vllm.models.qwen4_exp")
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.qwen4_exp.nvidia",
        ModuleType("vllm.models.qwen4_exp.nvidia"),
    )
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.nvidia.ops", ops)
    monkeypatch.setitem(sys.modules, native_qsa.__name__, native_qsa)
    monkeypatch.setattr(
        integration, "_sha256", lambda path: integration._EXPECTED_NATIVE_QSA_SHA256
    )
    monkeypatch.setattr(integration, "_INSTALLED", False)
    monkeypatch.setattr(integration, "_NATIVE_SELECTOR", None)
    monkeypatch.setattr(integration, "_STABLE_SELECTOR_IMPL", None)
    monkeypatch.setattr(integration, "_NATIVE_ATTENTION", None)
    monkeypatch.setattr(integration, "_NATIVE_EXPAND", None)
    monkeypatch.setattr(integration, "_ORDERED_EXPAND_IMPL", None)
    monkeypatch.setattr(integration, "_FIXED_ATTENTION_IMPL", None)
    monkeypatch.setattr(integration, "_NATIVE_QSA_MODULE", None)

    assert integration.install_qwen38_qsa_candidate()
    assert native_qsa.qsa_select_paged_tokens is integration._STABLE_SELECTOR_IMPL
    assert integration._NATIVE_SELECTOR is native_selector
    assert native_qsa.qsa_sparse_paged_attention is integration._fixed_attention
    assert native_qsa.expand_qsa_block_indices_cuda is integration._ordered_expand
    assert integration._NATIVE_ATTENTION is native_attention
    assert integration._NATIVE_EXPAND is native_expand
    assert native_qsa.qwen38_qsa_fixed_route().num_splits == 8
    assert integration.install_qwen38_qsa_candidate()
    native_qsa.qsa_select_paged_tokens = native_selector
    with pytest.raises(RuntimeError, match="binding changed"):
        integration.install_qwen38_qsa_candidate()


def test_qwen38_qsa_general_plugin_entrypoint_matches_register():
    root = Path(__file__).resolve().parents[2]
    with (root / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    plugins = project["project"]["entry-points"]["vllm.general_plugins"]

    assert plugins["invariant_kernel_qwen38_qsa"] == (
        "invariant_kernel.integrations.vllm.qwen3_8.qsa:register"
    )


def test_qwen38_qsa_v32_ordered_expand_writes_sorted_indices_and_trailing_count():
    from invariant_kernel.integrations.vllm.qwen3_8.qsa_selection import (
        qwen38_qsa_v32_ordered_expand_block_indices,
    )

    blocks = torch.stack(
        [
            torch.arange(QWEN38_QSA_BLOCK_TOPK - 1, -1, -1, dtype=torch.int32),
            torch.cat(
                [
                    torch.arange(511, dtype=torch.int32),
                    torch.tensor([-1], dtype=torch.int32),
                ]
            ),
            torch.full((QWEN38_QSA_BLOCK_TOPK,), -1, dtype=torch.int32),
            torch.arange(QWEN38_QSA_BLOCK_TOPK - 1, -1, -1, dtype=torch.int32),
        ]
    )
    qpos = torch.tensor([35_499, 2046, -1, 35_502], dtype=torch.int32)
    vis = torch.tensor([8875, 511, 0, 8875], dtype=torch.int32)
    out = torch.empty((4, QWEN38_QSA_OUTPUT_WIDTH + 1), dtype=torch.int32)

    qwen38_qsa_v32_ordered_expand_block_indices(
        blocks, qpos, vis, 4, QWEN38_QSA_TOKEN_TOPK, out
    )

    assert out[0, :QWEN38_QSA_TOKEN_TOPK].tolist() == list(range(QWEN38_QSA_TOKEN_TOPK))
    assert out[0, QWEN38_QSA_TOKEN_TOPK:QWEN38_QSA_OUTPUT_WIDTH].tolist() == [-1, -1, -1]
    assert out[0, QWEN38_QSA_OUTPUT_WIDTH].item() == 2048
    assert out[1, :2047].tolist() == list(range(2047))
    assert out[1, 2047:QWEN38_QSA_OUTPUT_WIDTH].tolist() == [-1, -1, -1, -1]
    assert out[1, QWEN38_QSA_OUTPUT_WIDTH].item() == 2047
    assert (out[2, :QWEN38_QSA_OUTPUT_WIDTH] == -1).all()
    assert out[2, QWEN38_QSA_OUTPUT_WIDTH].item() == 0
    assert out[3, :QWEN38_QSA_TOKEN_TOPK].tolist() == list(range(QWEN38_QSA_TOKEN_TOPK))
    assert out[3, QWEN38_QSA_TOKEN_TOPK:QWEN38_QSA_OUTPUT_WIDTH].tolist() == [
        35_500,
        35_501,
        35_502,
    ]
    assert out[3, QWEN38_QSA_OUTPUT_WIDTH].item() == 2051


def test_qwen38_qsa_v32_plugin_installs_indexer_and_attention_and_rejects_fp8(
    monkeypatch, tmp_path
):
    from invariant_kernel.integrations.vllm.qwen3_8 import qsa_output_gate
    from invariant_kernel.kernels.qwen38.qsa import qsa as qsa_kernel

    native_qsa = ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa")
    native_indexer = ModuleType("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
    native_owner = ModuleType("vllm.models.qwen4_exp.nvidia.qsa")

    def native_attention(*args, **kwargs):
        return args, kwargs

    def native_topk(*args, **kwargs):
        return None

    def native_prefill_logits(*args, **kwargs):
        return None

    def native_decode_select(*args, **kwargs):
        return None

    def native_expand(*args, **kwargs):
        return None

    qsa_file = tmp_path / "ops_qsa.py"
    idx_file = tmp_path / "ops_qsa_indexer.py"
    owner_file = tmp_path / "nvidia_qsa.py"
    qsa_file.write_bytes(b"qsa")
    idx_file.write_bytes(b"idx")
    owner_file.write_bytes(b"owner")

    native_qsa.__file__ = str(qsa_file)
    native_qsa.qsa_sparse_paged_attention = native_attention
    native_indexer.__file__ = str(idx_file)
    native_indexer._topk = native_topk
    native_indexer._prefill_logits = native_prefill_logits
    native_indexer.qsa_select_paged_decode = native_decode_select
    native_indexer.expand_qsa_block_indices = native_expand
    native_owner.__file__ = str(owner_file)

    class FakeQSAAttn:
        def forward(self, *args, **kwargs):
            return None

        def _run_qsa(self, *args, **kwargs):
            return None

    native_owner.Qwen4ExpQSAAttention = FakeQSAAttn

    ops = ModuleType("vllm.models.qwen4_exp.nvidia.ops")
    ops.qsa = native_qsa
    ops.qsa_indexer = native_indexer
    nvidia = ModuleType("vllm.models.qwen4_exp.nvidia")
    nvidia.ops = ops
    nvidia.qsa = native_owner
    vllm_utils = ModuleType("vllm.utils")
    vllm_torch_utils = ModuleType("vllm.utils.torch_utils")
    registered_ops: list[str] = []
    fake_vllm_ops = SimpleNamespace()

    def _fake_direct_register_custom_op(*, op_name: str, op_func=None, **_kwargs):
        registered_ops.append(op_name)
        setattr(fake_vllm_ops, op_name, op_func)

    vllm_torch_utils.direct_register_custom_op = _fake_direct_register_custom_op
    vllm_utils.torch_utils = vllm_torch_utils
    monkeypatch.setattr(integration.torch, "ops", SimpleNamespace(vllm=fake_vllm_ops))
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.utils", vllm_utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", vllm_torch_utils)
    monkeypatch.setitem(sys.modules, "vllm.models", ModuleType("vllm.models"))
    monkeypatch.setitem(
        sys.modules, "vllm.models.qwen4_exp", ModuleType("vllm.models.qwen4_exp")
    )
    monkeypatch.setitem(sys.modules, nvidia.__name__, nvidia)
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    monkeypatch.setitem(sys.modules, native_qsa.__name__, native_qsa)
    monkeypatch.setitem(sys.modules, native_indexer.__name__, native_indexer)
    monkeypatch.setitem(sys.modules, native_owner.__name__, native_owner)

    sha_map = {
        qsa_file.resolve(): integration._V32_NATIVE_QSA_SHA256,
        idx_file.resolve(): integration._V32_NATIVE_INDEXER_SHA256,
    }
    monkeypatch.setattr(integration, "_sha256", lambda path: sha_map[path])
    for attr in (
        "_INSTALLED",
        "_INSTALLED_V32",
        "_V32_QSA_OP_REGISTERED",
        "_ORIG_V32_RUN_QSA",
        "_NATIVE_SELECTOR",
        "_STABLE_SELECTOR_IMPL",
        "_NATIVE_ATTENTION",
        "_NATIVE_EXPAND",
        "_ORDERED_EXPAND_IMPL",
        "_FIXED_ATTENTION_IMPL",
        "_NATIVE_QSA_MODULE",
        "_NATIVE_INDEXER_MODULE",
        "_NATIVE_INDEXER_TOPK",
        "_STABLE_INDEXER_TOPK_IMPL",
        "_NATIVE_PREFILL_LOGITS",
        "_FIXED_PREFILL_LOGITS_IMPL",
        "_NATIVE_DECODE_SELECT",
        "_GUARDED_DECODE_SELECT_IMPL",
    ):
        monkeypatch.setattr(
            integration,
            attr,
            False
            if attr.startswith("_INSTALLED") or attr == "_V32_QSA_OP_REGISTERED"
            else None,
        )
    monkeypatch.setattr(qsa_kernel, "_NATIVE_PARTIAL_KERNEL", None)
    monkeypatch.setattr(qsa_kernel, "_NATIVE_MERGE_KERNEL", None)

    assert integration.install_qwen38_qsa_candidate() is True
    assert "qwen38_qsa_run" in registered_ops
    assert FakeQSAAttn._run_qsa is integration._v32_compiled_run_qsa
    assert native_indexer._topk is integration._v32_stable_topk
    assert native_indexer._prefill_logits is integration._v32_fixed_prefill_logits
    assert native_indexer.qsa_select_paged_decode is integration._v32_guarded_decode_select
    assert native_indexer.expand_qsa_block_indices is integration._ordered_expand_v32
    assert native_qsa.qsa_sparse_paged_attention is integration._fixed_attention
    assert qsa_kernel._NATIVE_PARTIAL_KERNEL is qsa_kernel._qwen38_qsa_split_paged_partial_kernel
    assert qsa_kernel._NATIVE_MERGE_KERNEL is qsa_kernel._qwen38_qsa_sequential_merge_kernel
    assert integration.install_qwen38_qsa_candidate() is True

    # R2-P1-13: Missing _run_qsa on Qwen4ExpQSAAttention must fail closed instead of marking installed.
    class FakeBrokenQSAAttn:
        def forward(self, *args, **kwargs):
            return None

    native_owner.Qwen4ExpQSAAttention = FakeBrokenQSAAttn
    native_qsa.qsa_sparse_paged_attention = native_attention
    native_indexer._topk = native_topk
    native_indexer._prefill_logits = native_prefill_logits
    native_indexer.qsa_select_paged_decode = native_decode_select
    native_indexer.expand_qsa_block_indices = native_expand
    monkeypatch.setattr(integration, "_INSTALLED", False)
    monkeypatch.setattr(integration, "_INSTALLED_V32", False)
    monkeypatch.setattr(integration, "_V32_QSA_OP_REGISTERED", False)
    monkeypatch.setattr(integration, "_ORIG_V32_RUN_QSA", None)
    with pytest.raises(RuntimeError, match="failed to register vllm::qwen38_qsa_run"):
        integration.install_qwen38_qsa_candidate()
    assert integration._INSTALLED is False
    assert integration._INSTALLED_V32 is False

    # Restore valid owner for tamper + FP8 checks below.
    native_owner.Qwen4ExpQSAAttention = FakeQSAAttn
    native_qsa.qsa_sparse_paged_attention = native_attention
    native_indexer._topk = native_topk
    native_indexer._prefill_logits = native_prefill_logits
    native_indexer.qsa_select_paged_decode = native_decode_select
    native_indexer.expand_qsa_block_indices = native_expand
    assert integration.install_qwen38_qsa_candidate() is True

    # Tamper detection fails closed (both indexer binding and R3-P1-10 splitting hook on re-entry).
    orig_patched_run = FakeQSAAttn._run_qsa
    FakeQSAAttn._run_qsa = lambda self, *a, **kw: None
    with pytest.raises(RuntimeError, match="binding changed"):
        integration.install_qwen38_qsa_candidate()
    FakeQSAAttn._run_qsa = orig_patched_run
    assert integration.install_qwen38_qsa_candidate() is True

    native_indexer._topk = native_topk
    with pytest.raises(RuntimeError, match="binding changed"):
        integration.install_qwen38_qsa_candidate()

    # FP8 rejection in v0.32 attention & indexer decode/prefill.
    bf16 = torch.zeros((1, 6, 256), dtype=torch.bfloat16)
    fp8_cache = torch.zeros((1, 64, 1, 256), dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="BF16 KV cache"):
        integration._v32_fixed_sparse_paged_attention(
            bf16,
            fp8_cache,
            fp8_cache,
            torch.zeros((1, 2052), dtype=torch.int32),
            torch.zeros((1, 1), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            k_scale=1.0,
            v_scale=1.0,
        )
    with pytest.raises(RuntimeError, match="BF16 Q and K cache"):
        integration._v32_guarded_decode_select(bf16, fp8_cache)

    # v0.32 output gate installer leaves Qwen4ExpQSAAttention.forward untouched.
    monkeypatch.setattr(qsa_output_gate, "_NATIVE", None)
    monkeypatch.setattr(qsa_output_gate, "_ORIGINAL_FORWARD", None)
    monkeypatch.setattr(qsa_output_gate, "_INSTALLED_V32", False)
    monkeypatch.setattr(
        qsa_output_gate.hashlib,
        "sha256",
        lambda _data: SimpleNamespace(
            hexdigest=lambda: qsa_output_gate._V32_NATIVE_OWNER_SHA256
        ),
    )
    orig_fwd = FakeQSAAttn.forward
    qsa_output_gate.install_qwen38_qsa_output_gate()
    assert FakeQSAAttn.forward is orig_fwd
    qsa_output_gate.install_qwen38_qsa_output_gate()

    # v0.32 attention wrapper preserves packed 2052-column indices (valid_count) and forwards output_gate.
    captured: dict[str, object] = {}

    def _fake_fixed_attn(q, kc, vc, idx, bt, t2r, out=None, *, output_gate=None, **_kw):
        captured["idx_shape"] = tuple(idx.shape)
        captured["output_gate"] = output_gate
        return q

    monkeypatch.setattr(qsa_kernel, "qwen38_qsa_fixed_sparse_paged_attention", _fake_fixed_attn)
    bf16_cache = torch.zeros((1, 1600, 1, 256), dtype=torch.bfloat16)
    gate_t = torch.ones((1, 1536), dtype=torch.bfloat16)
    idx_2052 = torch.zeros((1, 2052), dtype=torch.int32)
    res = integration._v32_fixed_sparse_paged_attention(
        bf16,
        bf16_cache,
        bf16_cache,
        idx_2052,
        torch.zeros((1, 1), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        output_gate=gate_t,
    )
    assert res is bf16
    assert captured["idx_shape"] == (1, 2052)
    assert captured["output_gate"] is gate_t
