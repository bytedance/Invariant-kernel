# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contract tests preventing stale <512K wrapper caps and 32-bit Triton/CuTe row math.

Verifies on CPU with zero GPU requirement:
1. All Qwen3.5, Qwen3.8, Gemma 4, GDN, vLLM, Transformers, VeOmni, and VeRL outer
   wrappers accept ``262,144``, ``327,680``, ``524,288``, and ``524,800`` (262K-524.8K)
   tokens without stale ``32768`` / ``65536`` / ``83886`` / ``131071`` / ``327680`` /
   ``int32`` element caps.
2. Static AST/source guard across ``src/invariant_kernel/{kernels,integrations}/``
   forbidding stale ``*_MAX_TOKENS < 524800``, literal ``65536`` MoE capacity checks,
   and ``int32`` token*top_k*hidden ``>= 2**31`` wrapper guards.
3. Static AST/source check that Triton/Gluon kernels indexing ``[rows, hidden]`` or
   batched strided tensors widen ``tl.program_id(0)`` / row offsets and
   ``tl.arange``/``gl.arange``-derived non-contiguous column/dim ``* stride_*``
   offsets to ``int64`` before stride multiplication.
"""

from __future__ import annotations

import ast
import inspect
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_python_files as _iter_src_py,
    parse_ast_cached as _parse_ast,
    read_text_cached as _read_text,
)

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
KERNELS_ROOT = SRC_ROOT / "kernels"
INTEGRATIONS_ROOT = SRC_ROOT / "integrations"

TARGET_TOKEN_COUNTS = (262144, 327680, 524288, 524800)


def _eval_int_const(node: ast.AST, env: dict[str, int]) -> int | None:
    """Safely evaluate integer constant expressions in module-level assignments."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_int_const(node.operand, env)
        return None if v is None else -v
    if isinstance(node, ast.BinOp):
        left = _eval_int_const(node.left, env)
        right = _eval_int_const(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
        if isinstance(node.op, ast.Pow):
            return left**right
        if isinstance(node.op, ast.LShift):
            return left << right
        if isinstance(node.op, ast.RShift):
            return left >> right
    return None


# ============================================================================
# 1. Runtime Outer-Wrapper 262K / 320K Acceptance Contracts (CPU-only)
# ============================================================================


class TestOuterWrapper320KCapacity:
    def test_qwen35_moe_constants_and_signatures_cover_320k(self):
        from invariant_kernel.kernels.qwen35 import moe as q35_moe
        from invariant_kernel.kernels.qwen35 import moe_cute as q35_cute

        assert q35_moe.QWEN35_MOE_DEFAULT_MAX_TOKENS >= 524800
        assert q35_moe.QWEN35_MOE_STRUCTURAL_MAX_TOKENS >= 524800
        assert q35_moe.QWEN35_MOE_STRUCTURAL_MAX_TOKENS >= q35_moe.QWEN35_MOE_DEFAULT_MAX_TOKENS
        assert q35_cute.QWEN35_MOE.hidden == q35_moe.QWEN35_MOE_HIDDEN_SIZE
        assert q35_cute.QWEN35_MOE.top_k == 8

        for tokens in (1, 64, 65536, 131072, *TARGET_TOKEN_COUNTS):
            assert tokens <= q35_moe.QWEN35_MOE_STRUCTURAL_MAX_TOKENS
            slots = q35_cute.QWEN35_MOE.capacity(tokens)
            assert slots >= tokens * q35_cute.QWEN35_MOE.top_k

        with pytest.raises(ValueError, match="unsupported MoE invocation capacity"):
            q35_cute.Qwen35CuteRuntime.__init__(
                object.__new__(q35_cute.Qwen35CuteRuntime),
                torch.device("cuda", 0),
                q35_moe.QWEN35_MOE_STRUCTURAL_MAX_TOKENS + 1,
                q35_cute.QWEN35_MOE,
            )

        assert "QWEN35_MOE_STRUCTURAL_MAX_TOKENS" in _read_text(KERNELS_ROOT / "qwen35" / "moe_cute.py")

        for fn in (
            q35_moe.qwen35_complete_moe_forward,
            q35_cute.qwen35_canonical_moe_parts,
            q35_cute.qwen35_canonical_moe_forward,
            q35_cute.qwen35_canonical_moe_forward_with_state,
        ):
            default = inspect.signature(fn).parameters["max_tokens"].default
            assert default >= 524800, f"{fn.__name__} default max_tokens={default} < 524800"

    def test_qwen38_moe_constants_and_prepare_cover_320k(self, monkeypatch: pytest.MonkeyPatch):
        from invariant_kernel.kernels.qwen38 import moe as q38_moe
        from invariant_kernel.kernels.qwen38 import moe_complete as q38_complete

        assert q38_moe.QWEN38_MOE_DEFAULT_MAX_TOKENS >= 524800
        assert q38_moe.QWEN38_MOE_STRUCTURAL_MAX_TOKENS >= 524800
        assert q38_moe.QWEN38_MOE_STRUCTURAL_MAX_TOKENS >= q38_moe.QWEN38_MOE_DEFAULT_MAX_TOKENS

        monkeypatch.setattr(q38_complete, "_patch_quack_sm100", lambda: None)
        monkeypatch.setattr(q38_complete, "_load_deep_gemm", lambda: None)

        q38_complete.prepare_qwen38_complete_moe(torch.device("cuda", 0), None)
        for tokens in TARGET_TOKEN_COUNTS:
            q38_complete.prepare_qwen38_complete_moe(torch.device("cuda", 0), tokens)

        with pytest.raises(ValueError, match="Q38 MoE capacity"):
            q38_complete.prepare_qwen38_complete_moe(torch.device("cuda", 0), 0)
        with pytest.raises(ValueError, match="Q38 MoE capacity"):
            q38_complete.prepare_qwen38_complete_moe(
                torch.device("cuda", 0), q38_moe.QWEN38_MOE_STRUCTURAL_MAX_TOKENS + 1
            )

    @pytest.mark.parametrize("tokens", TARGET_TOKEN_COUNTS)
    @pytest.mark.parametrize("local", [True, False])
    def test_qwen38_moe_complete_validate_accepts_320k_without_int32_cap(self, tokens: int, local: bool):
        from invariant_kernel.kernels.qwen38 import moe as q38_moe
        from invariant_kernel.kernels.qwen38 import moe_complete as q38_complete

        class _FakeCudaTensor:
            def __init__(self, shape: tuple[int, ...]):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = torch.bfloat16
                self.is_cuda = True
                self.device = torch.device("cuda", 0)

            def is_contiguous(self) -> bool:
                return True

        e, i = (128, 160) if local else (512, 640)
        x = _FakeCudaTensor((tokens, 2560))
        params = tuple(
            _FakeCudaTensor(shape)
            for shape in (
                (512, 2560),
                (e, 1280, 2560),
                (e, 2560, 640),
                (i, 2560),
                (i, 2560),
                (2560, i),
                (1, 2560),
            )
        )
        # Default (None) and explicit 262K/320K limits must succeed.
        q38_complete._validate(x, params, None, local=local)
        q38_complete._validate(x, params, tokens, local=local)

        with pytest.raises(ValueError, match="invalid Q38 MoE input/capacity"):
            q38_complete._validate(x, params, tokens - 1, local=local)
        with pytest.raises(ValueError, match="invalid Q38 MoE input/capacity"):
            q38_complete._validate(
                x, params, q38_moe.QWEN38_MOE_STRUCTURAL_MAX_TOKENS + 1, local=local
            )

    @pytest.mark.parametrize("tokens", [None, *TARGET_TOKEN_COUNTS])
    def test_qwen35_transformers_and_veomni_installers_accept_320k(
        self, monkeypatch: pytest.MonkeyPatch, tokens: int | None
    ):
        from invariant_kernel.integrations.transformers.qwen3_5 import modeling as q35_hf
        from invariant_kernel.integrations.veomni import qwen3_5 as q35_veomni
        from invariant_kernel.kernels.qwen35 import moe_cute as q35_cute
        from invariant_kernel.kernels.qwen35.moe import QWEN35_MOE_STRUCTURAL_MAX_TOKENS

        class _DummyMoE(nn.Module):
            def forward(self, x):
                return x

        class _DummyLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_type = "none"
                self.mlp = _DummyMoE()

        class _DummyText(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace()
                self.layers = nn.ModuleList([_DummyLayer()])

        class _DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(text_config=SimpleNamespace())
                self.model = SimpleNamespace(language_model=_DummyText())

        monkeypatch.setattr(q35_cute, "qwen35_require_cute_api", lambda: None)

        # Transformers installer
        from invariant_kernel.integrations.transformers.qwen3_5 import chunked_output as q35_co
        from invariant_kernel.integrations.transformers.qwen3_5 import row_metadata as q35_rm

        monkeypatch.setattr(q35_rm, "install_row_metadata", lambda *a, **kw: None)
        monkeypatch.setattr(q35_co, "install_chunked_output", lambda *a, **kw: None)

        hf_model = _DummyModel()
        q35_hf.install_qwen35_hf_forward(hf_model, strict=False, max_tokens=tokens)
        expected = QWEN35_MOE_STRUCTURAL_MAX_TOKENS if tokens is None else tokens
        assert hf_model.model.language_model.layers[0].mlp._qwen35_moe_max_tokens == expected

        # VeOmni installer
        monkeypatch.setattr(q35_veomni, "_install_veomni_row_metadata", lambda *a, **kw: None)
        monkeypatch.setattr(q35_veomni, "_install_veomni_multimodal_text_only_guard", lambda *a, **kw: None)
        monkeypatch.setattr(q35_veomni, "_align_qwen35_text_rope_inv_freq_cpu_fp32", lambda *a, **kw: None)
        monkeypatch.setattr(q35_veomni, "install_chunked_output", lambda *a, **kw: None)
        monkeypatch.setattr(q35_veomni, "preserve_qwen35_a_log_across_module_to", lambda *a, **kw: None)

        veomni_model = _DummyModel()
        q35_veomni.install_qwen35_veomni_forward(
            veomni_model, strict=False, install_vision=False, max_tokens=tokens
        )
        assert veomni_model.model.language_model.layers[0].mlp._qwen35_moe_max_tokens == expected

    @pytest.mark.parametrize("tokens", [None, *TARGET_TOKEN_COUNTS])
    def test_qwen38_transformers_and_verl_rl_contract_accept_320k(self, tokens: int | None):
        from invariant_kernel.integrations.transformers.qwen3_8.modeling import (
            install_qwen38_moe_hf_forward,
        )
        from invariant_kernel.integrations.verl.qwen3_8.rl_contract import moe_token_capacity
        from invariant_kernel.kernels.qwen38.moe import QWEN38_MOE_STRUCTURAL_MAX_TOKENS

        expected = QWEN38_MOE_STRUCTURAL_MAX_TOKENS if tokens is None else tokens
        assert moe_token_capacity(capacity=tokens) == expected

        empty_model = nn.Module()
        summary = install_qwen38_moe_hf_forward(empty_model, max_tokens=tokens, strict=False)
        assert summary["moe_blocks"] == 0

        with pytest.raises(ValueError, match="Q38 MoE"):
            moe_token_capacity(capacity=QWEN38_MOE_STRUCTURAL_MAX_TOKENS + 1)
        with pytest.raises(ValueError, match="Q38 MoE capacity"):
            install_qwen38_moe_hf_forward(
                empty_model, max_tokens=QWEN38_MOE_STRUCTURAL_MAX_TOKENS + 1, strict=False
            )

    def test_vllm_qwen35_and_qwen38_moe_max_tokens_accept_320k(self, monkeypatch: pytest.MonkeyPatch):
        from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete as q38_vllm_moe
        from invariant_kernel.kernels.qwen35.moe import QWEN35_MOE_STRUCTURAL_MAX_TOKENS
        from invariant_kernel.kernels.qwen38.moe import QWEN38_MOE_STRUCTURAL_MAX_TOKENS

        # Extract _qwen35_moe_max_tokens via AST so this CPU test does not require vLLM import.
        q35_vllm_path = INTEGRATIONS_ROOT / "vllm" / "qwen3_5" / "modeling.py"
        tree = _parse_ast(q35_vllm_path)
        fn_node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_qwen35_moe_max_tokens"
        )
        ns: dict[str, object] = {"VllmConfig": object}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(q35_vllm_path), "exec"), ns)
        q35_max_tokens_fn = ns["_qwen35_moe_max_tokens"]

        for tokens in TARGET_TOKEN_COUNTS:
            cfg = SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens),
                compilation_config=SimpleNamespace(cudagraph_capture_sizes=(1, 8, 128)),
            )
            assert q35_max_tokens_fn(cfg) == tokens

        over_cfg = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=QWEN35_MOE_STRUCTURAL_MAX_TOKENS + 1),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=()),
        )
        with pytest.raises(RuntimeError, match=str(QWEN35_MOE_STRUCTURAL_MAX_TOKENS)):
            q35_max_tokens_fn(over_cfg)

        # Verify vLLM Qwen3.8 moe_complete._init accepts 262K and 320K.
        def _fake_orig_init(self, vllm_config, prefix=""):
            self.shared_expert = object()
            self.replicate_shared_expert = False
            self.is_fused_shared_expert_enabled = False

        monkeypatch.setattr(q38_vllm_moe, "_ORIGINAL_INIT", _fake_orig_init)
        monkeypatch.setitem(
            sys.modules,
            "vllm.distributed",
            SimpleNamespace(get_ep_group=lambda: SimpleNamespace(world_size=4, rank_in_group=1)),
        )

        def _make_q38_cfg(tokens: int):
            return SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=4,
                    enable_expert_parallel=True,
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
                scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens),
                compilation_config=SimpleNamespace(max_cudagraph_capture_size=128),
            )

        for tokens in TARGET_TOKEN_COUNTS:
            block = SimpleNamespace()
            q38_vllm_moe._init(block, _make_q38_cfg(tokens))
            assert block._canonical_moe_max_tokens == tokens

        with pytest.raises(RuntimeError, match=str(QWEN38_MOE_STRUCTURAL_MAX_TOKENS)):
            q38_vllm_moe._init(
                SimpleNamespace(), _make_q38_cfg(QWEN38_MOE_STRUCTURAL_MAX_TOKENS + 1)
            )

    @pytest.mark.parametrize("tokens", TARGET_TOKEN_COUNTS)
    def test_gemma4_gdn_and_linear_attention_wrappers_accept_320k(self, tokens: int):
        from invariant_kernel.kernels.common.linear.sm100_core import select_bucket_spec
        from invariant_kernel.kernels.gdn.chunk_synced import host_chunk_meta
        from invariant_kernel.kernels.gemma4.attention.fa4.runtime import (
            workspace_size_bytes as gemma4_fa4_workspace_bytes,
        )
        from invariant_kernel.kernels.gemma4.linear_sm100 import select_kernel_key as select_gemma4_spec
        from invariant_kernel.kernels.gemma4.moe import moe as gemma4_moe
        from invariant_kernel.kernels.gemma4.swa.triton import (
            gemma4_swa_num_region_slots,
            gemma4_swa_workspace_shapes,
        )
        from invariant_kernel.kernels.qwen35.attention import qwen35_attention_workspace_bytes
        from invariant_kernel.kernels.qwen35.linear_sm100 import select_qwen35_spec
        from invariant_kernel.kernels.qwen38.linear_sm100 import (
            QWEN38_MOE_SHARED_SM100_DISPATCH,
            select_qwen38_head_spec,
            select_qwen38_n1_spec,
        )

        # Gemma 4 SWA, Global FA4, MoE, and Linear SM100
        assert gemma4_swa_num_region_slots(max_query_len=tokens, max_seq_len=tokens) > 0
        acc_shape, scalar_shape = gemma4_swa_workspace_shapes(
            num_query_tokens=tokens, max_query_len=tokens, max_seq_len=tokens
        )
        assert acc_shape[0] == tokens and scalar_shape[0] == tokens
        assert gemma4_fa4_workspace_bytes(batch=1, queries=1, capacity=tokens, region=512) > 0
        assert select_gemma4_spec(tokens, 262144, 2816)
        if getattr(gemma4_moe, "_HAS_QUACK_SM100", False):
            assert gemma4_moe._quack_sm100_config("w13", tokens) is not None
            assert gemma4_moe._quack_sm100_config("w2", tokens) is not None

        # Qwen3.5 & Qwen3.8 Attention + Linear SM100
        assert qwen35_attention_workspace_bytes(batch=1, kv_capacity=tokens) > 0
        assert select_qwen35_spec(4096, 2048, tokens)
        assert select_qwen38_head_spec(tokens)
        assert select_qwen38_n1_spec(tokens)
        assert select_bucket_spec(tokens, 160, 2560, QWEN38_MOE_SHARED_SM100_DISPATCH)

        # GDN chunk metadata builder at 262K..524.8K on CPU
        chunk_indices, chunk_offsets = host_chunk_meta([tokens], 64, torch.device("cpu"), torch.int32)
        assert chunk_indices.shape == (tokens // 64, 2)
        assert int(chunk_offsets[-1].item()) == tokens // 64

    @pytest.mark.parametrize("tokens", TARGET_TOKEN_COUNTS)
    def test_qwen35_fa4_output_gate_chunks_avoid_int32_shape_overflow(self, tokens: int):
        from invariant_kernel.kernels.qwen35.fa4.runtime import (
            _OUTPUT_GATE_MAX_CHUNK_ELEMS,
            _output_gate_chunks,
        )

        # Use 0-byte meta tensors so 524,800 * 16 * 256 (> 2**31 elems) runs cleanly on CPU.
        target = torch.empty((tokens, 16, 256), dtype=torch.bfloat16, device="meta")
        gate = torch.empty((tokens, 16, 256), dtype=torch.bfloat16, device="meta")
        output = torch.empty((tokens, 16, 256), dtype=torch.bfloat16, device="meta")
        chunks = _output_gate_chunks(target, gate, output)
        total_elems = tokens * 16 * 256
        assert sum(t.numel() for t, _, _ in chunks) == total_elems
        for t, g, o in chunks:
            assert t.numel() == g.numel() == o.numel()
            assert 0 < t.numel() <= _OUTPUT_GATE_MAX_CHUNK_ELEMS < 2**31
        if total_elems <= _OUTPUT_GATE_MAX_CHUNK_ELEMS:
            assert len(chunks) == 1
        else:
            assert len(chunks) >= 2

    @pytest.mark.parametrize("tokens", TARGET_TOKEN_COUNTS)
    def test_inkling2_wrappers_and_workspaces_cover_320k(self, tokens: int):
        from invariant_kernel.kernels.inkling2.attention import (
            inkling2_decode_workspace_shapes,
            select_inkling2_decode_splits,
        )
        from invariant_kernel.kernels.inkling2.moe import (
            INKLING2_LOCAL_SM100_MOE,
            INKLING2_SM100_MOE,
        )

        # Inkling-2 MoE geometries impose no static token cap through 524,800 tokens.
        for geom in (INKLING2_SM100_MOE, INKLING2_LOCAL_SM100_MOE):
            assert geom.hidden == 4608
            assert geom.intermediate == 2304
            assert geom.top_k == 8
            assert tokens * geom.top_k >= tokens * 8

        # SWA workspace slots stay bounded at 320K/524.8K; global scales cleanly with R_GLOBAL=512.
        po_swa, pl_swa = inkling2_decode_workspace_shapes(
            total_q=64, num_heads=6, max_kv_len=tokens, is_local=True, max_seqlen_q=1
        )
        assert po_swa == (64, 6, 5, 128) and pl_swa == (64, 6, 5)

        po_glob, pl_glob = inkling2_decode_workspace_shapes(
            total_q=1, num_heads=6, max_kv_len=tokens, is_local=False, max_seqlen_q=1
        )
        expected_slots = (tokens + 511) // 512
        assert po_glob == (1, 6, expected_slots, 128) and pl_glob == (1, 6, expected_slots)
        assert select_inkling2_decode_splits(1, 1, expected_slots, device=torch.device("cpu"), sm_count=148) >= 1

        # Anti-regression (P0-2): AttnRes forward must never put dynamic num_tokens on gridDim.y (max 65535).
        attn_res_src = _read_text(KERNELS_ROOT / "inkling2" / "attn_res.py")
        assert "[(num_q, num_tokens)]" not in attn_res_src


# ============================================================================
# 2. Static AST/Source Guard: Zero Stale <512K Structural Caps in Wrappers
# ============================================================================


class TestNoStaleWrapperTokenCapsAst:
    def test_no_structural_or_default_max_tokens_constant_below_320k(self):
        """Every *_DEFAULT_MAX_TOKENS or *_STRUCTURAL_MAX_TOKENS in src/ must be >= 524800."""
        violations: list[str] = []
        for py_path in _iter_src_py(SRC_ROOT):
            rel = py_path.relative_to(SRC_ROOT).as_posix()
            tree = _parse_ast(py_path)
            consts: dict[str, int] = {}
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    val = _eval_int_const(node.value, consts)
                    for target in node.targets:
                        if isinstance(target, ast.Name) and val is not None:
                            consts[target.id] = val
                            if target.id.endswith(("_DEFAULT_MAX_TOKENS", "_STRUCTURAL_MAX_TOKENS")):
                                if val < 524800:
                                    violations.append(f"{rel}:{node.lineno}: {target.id} = {val}")
        assert not violations, f"Stale < 524800 MAX_TOKENS constant(s): {violations}"

    def test_no_stale_int32_or_65536_moe_token_caps_in_wrappers(self):
        """Forbid literal 65536/131071/83886 or int32 element token guards in MoE/integration wrappers."""
        wrapper_files = (
            "kernels/qwen35/moe.py",
            "kernels/qwen35/moe_cute.py",
            "kernels/qwen38/moe.py",
            "kernels/qwen38/moe_complete.py",
            "kernels/common/moe/sm100_swiglu.py",
            "kernels/common/moe/sm100_swiglu_backward.py",
            "kernels/gemma4/moe/moe.py",
            "kernels/inkling2/attention.py",
            "kernels/inkling2/attn_res.py",
            "kernels/inkling2/moe.py",
            "kernels/inkling2/prologue.py",
            "kernels/inkling2/router.py",
            "kernels/inkling2/sconv.py",
            "kernels/inkling2/vision.py",
            "integrations/vllm/qwen3_5/modeling.py",
            "integrations/vllm/qwen3_8/moe_complete.py",
            "integrations/vllm/symm_p2p.py",
            "integrations/vllm/glm5/attention.py",
            "integrations/vllm/glm5/config.py",
            "integrations/vllm/glm5/modeling.py",
            "integrations/vllm/glm5/moe.py",
            "integrations/vllm/glm5/operators.py",
            "integrations/vllm/inkling2/attention.py",
            "integrations/vllm/inkling2/config.py",
            "integrations/vllm/inkling2/modeling.py",
            "integrations/vllm/inkling2/moe.py",
            "integrations/vllm/inkling2/vision.py",
            "integrations/transformers/qwen3_5/modeling.py",
            "integrations/transformers/qwen3_8/modeling.py",
            "integrations/transformers/glm5/modeling.py",
            "integrations/transformers/inkling2/attention.py",
            "integrations/transformers/inkling2/chunked_output.py",
            "integrations/transformers/inkling2/invariant_logprob.py",
            "integrations/transformers/inkling2/modeling.py",
            "integrations/veomni/qwen3_5.py",
            "integrations/veomni/glm5.py",
            "integrations/veomni/inkling2.py",
            "integrations/veomni/inkling2_modeling.py",
            "integrations/verl/qwen3_8/rl_contract.py",
        )
        stale_patterns = (
            (re.compile(r"capacity\s*>\s*65536|<=?\s*65536"), "literal 65536 capacity check"),
            (re.compile(r"\b131071\b"), "stale 131071 int32 cap"),
            (re.compile(r"\b83886\b"), "stale 83886 int32 cap"),
            (re.compile(r"(?:max_tokens|x\.shape\[0\])\s*\*\s*\d+\s*\*\s*\d+\s*>=\s*2\s*\*\*\s*31"), "int32 element cap"),
            (re.compile(r"max_tokens\s*\*\s*geometry\.top_k\s*\*\s*geometry\.hidden\s*>=\s*2\s*\*\*\s*31"), "int32 element cap"),
        )
        violations: list[str] = []
        for rel in wrapper_files:
            text = _read_text(SRC_ROOT / rel)
            for lineno, line in enumerate(text.splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                for pat, label in stale_patterns:
                    if pat.search(line):
                        # Ignore QuACK tuning dispatch thresholds (e.g. `if tokens <= 65536:` in schedule selectors)
                        if "if tokens <= 65536" in line or "if m <= 65536" in line:
                            continue
                        violations.append(f"{rel}:{lineno} ({label}): {stripped}")
        assert not violations, f"Stale MoE/wrapper token cap(s) detected: {violations}"

    def test_large_numel_int64_guards_use_ge_not_gt_2pow31(self):
        """Signed int32 overflows at exact 2**31, so *_LARGE guards must use >= 2**31."""
        targets = (
            SRC_ROOT / "kernels/common/training_vision.py",
            SRC_ROOT / "kernels/qwen38/gr/gated_residual.py",
            REPO_ROOT / "tools/kernel_benchmark/qwen38_linear.py",
        )
        violations: list[str] = []
        pat = re.compile(r"\.numel\(\)\s*>\s*2\s*\*\*\s*31")
        for path in targets:
            rel = path.relative_to(REPO_ROOT).as_posix()
            for lineno, line in enumerate(_read_text(path).splitlines(), 1):
                if pat.search(line):
                    violations.append(f"{rel}:{lineno}: {line.strip()}")
        assert not violations, f"Off-by-one `numel() > 2**31` guard(s) (must be >= 2**31): {violations}"


# ============================================================================
# 3. Static AST Check: Triton Kernels Indexing [rows, hidden] Cast to tl.int64
# ============================================================================

# Bounded small-index / 1D-slot / expert-id Triton kernels where program_id(0)
# never multiplies by a [rows, hidden] stride that can exceed signed int32 at 320K.
_BOUNDED_1D_OR_NON_ROW_STRIDE_KERNELS: frozenset[tuple[str, str]] = frozenset(
    {
        ("kernels/common/moe/sm100_swiglu.py", "fused_moe_w13_gated_fast_kernel"),
        ("kernels/common/moe/sm100_swiglu_backward.py", "_gather_droute_kernel"),
        ("kernels/common/moe/sm100_swiglu_backward.py", "_route_vjp_indexed_kernel"),
        ("kernels/common/moe/triton_sort.py", "gemma4_fwd_sort_scan_experts_kernel"),
        ("kernels/common/moe/triton_sort.py", "fused_moe_w2_fast_kernel"),
        ("kernels/common/rms_norm.py", "_sm100_rms_norm_reduce_weight"),
        ("kernels/common/training_vision.py", "matmul_kernel_persistent"),
        ("kernels/gdn/cs_rows.py", "_cs_rows_kernel"),
        ("kernels/gdn/native_prefill_glue.py", "_tail_kernel"),
        ("kernels/gdn/native_prefill_glue.py", "_pool_kernel"),
        ("kernels/gdn/native_prefill_glue.py", "_handoff_kernel"),
        ("kernels/gdn/native_prefill_glue.py", "_handoff_boundary_one_kernel"),
        ("kernels/gdn/native_prefill_glue.py", "_zero_rows_kernel"),
        ("kernels/gdn/prefix_copy.py", "_publish_prefix"),
        ("kernels/gemma4/moe/triton.py", "fused_moe_kernel"),
        ("kernels/gemma4/moe/triton.py", "fused_moe_w13_geglu_kernel"),
        ("kernels/gemma4/swa/fused.py", "_gemma4_swa_fused_canonical"),
        ("kernels/gemma4/swa/triton.py", "_gemma4_swa_producer"),
        ("kernels/gemma4/swa/triton.py", "_gemma4_swa_row_reducer"),
        ("kernels/gemma4/swa/triton.py", "_dec_px_clean"),
        ("kernels/gemma4/swa/triton.py", "_ws1_comp_clean"),
        ("kernels/gemma4/swa/triton.py", "_ws1_tma_clean"),
        ("kernels/gemma4/swa/triton.py", "_dec_large_exact"),
        ("kernels/gemma4/swa/triton.py", "_dec_large_dyn"),
        ("kernels/qwen38/gr/gated_residual.py", "_qwen38_gr_grouped_rms_norm_reduce_dw"),
        ("kernels/qwen38/gr/gated_residual.py", "_qwen38_gr_persistent_matmul_kernel"),
    }
)


def _is_triton_or_gluon_jit(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        s = ast.unparse(dec)
        if "triton.jit" in s or "gluon.jit" in s:
            return True
    return False


def _is_pid0_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if not (isinstance(fn, ast.Attribute) and fn.attr == "program_id"):
        return False
    if len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
        return True
    for kw in node.keywords:
        if kw.arg == "axis" and isinstance(kw.value, ast.Constant) and kw.value.value == 0:
            return True
    return False


def _is_arange_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "arange"
    )


def _has_int64_dtype_arg(call: ast.Call) -> bool:
    return any("int64" in ast.unparse(arg) for arg in call.args) or any(
        "int64" in ast.unparse(kw.value) for kw in call.keywords
    )


def _is_int64_expr(node: ast.AST, int64_vars: set[str]) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        attr = node.func.attr
        if attr in ("to", "full", "zeros"):
            return _has_int64_dtype_arg(node)
        if attr == "zeros_like":
            return bool(node.args) and _is_int64_expr(node.args[0], int64_vars)
        if attr in (
            "where",
            "maximum",
            "minimum",
            "max_contiguous",
            "multiple_of",
            "reshape",
            "view",
            "broadcast_to",
        ):
            return any(_is_int64_expr(arg, int64_vars) for arg in node.args)
        return False
    if isinstance(node, ast.Name):
        return node.id in int64_vars
    if isinstance(node, ast.Subscript):
        return _is_int64_expr(node.value, int64_vars)
    if isinstance(node, ast.BinOp):
        return _is_int64_expr(node.left, int64_vars) or _is_int64_expr(node.right, int64_vars)
    if isinstance(node, ast.UnaryOp):
        return _is_int64_expr(node.operand, int64_vars)
    if isinstance(node, ast.IfExp):
        return _is_int64_expr(node.body, int64_vars) and _is_int64_expr(node.orelse, int64_vars)
    return False


def _is_arange_derived(node: ast.AST, arange_vars: set[str]) -> bool:
    if _is_arange_call(node):
        return True
    if isinstance(node, ast.Name):
        return node.id in arange_vars
    if isinstance(node, ast.Subscript):
        return _is_arange_derived(node.value, arange_vars)
    if isinstance(node, ast.BinOp):
        return _is_arange_derived(node.left, arange_vars) or _is_arange_derived(
            node.right, arange_vars
        )
    if isinstance(node, ast.UnaryOp):
        return _is_arange_derived(node.operand, arange_vars)
    if isinstance(node, ast.IfExp):
        return _is_arange_derived(node.body, arange_vars) or _is_arange_derived(
            node.orelse, arange_vars
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        attr = node.func.attr
        if attr == "to":
            return _is_arange_derived(node.func.value, arange_vars)
        if attr in (
            "where",
            "maximum",
            "minimum",
            "max_contiguous",
            "multiple_of",
            "reshape",
            "view",
            "broadcast_to",
        ):
            return any(_is_arange_derived(arg, arange_vars) for arg in node.args)
    return False


def _is_stride_operand(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and "stride" in node.id.lower():
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "to"
        and _is_stride_operand(node.func.value)
    ):
        return True
    return False


def _is_constexpr_only(node: ast.AST, constexpr_params: set[str]) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return node.id in constexpr_params
    if isinstance(node, ast.UnaryOp):
        return _is_constexpr_only(node.operand, constexpr_params)
    if isinstance(node, ast.BinOp):
        return _is_constexpr_only(node.left, constexpr_params) and _is_constexpr_only(
            node.right, constexpr_params
        )
    return False


def _is_large_dispatch_guard(test: ast.AST, constexpr_params: set[str]) -> bool:
    """Return True for explicit constexpr ``*_LARGE`` int32/int64 dual-path guards."""
    if isinstance(test, ast.Name):
        return test.id in constexpr_params and test.id.endswith("_LARGE")
    if isinstance(test, ast.BoolOp) and isinstance(test.op, (ast.And, ast.Or)):
        return bool(test.values) and all(
            _is_large_dispatch_guard(v, constexpr_params) for v in test.values
        )
    return False


def _ends_with_return(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], ast.Return)


def _find_uncast_triton_arange_stride_muls(fn: ast.FunctionDef) -> list[tuple[int, str]]:
    """Find ``arange(...)``-derived int32 offsets multiplied by ``* stride_*`` without int64 widening."""
    constexpr_params = {
        arg.arg
        for arg in fn.args.args
        if arg.annotation is not None and "constexpr" in ast.unparse(arg.annotation)
    }
    int64_vars: set[str] = set()
    arange_vars: set[str] = set()
    findings: list[tuple[int, str]] = []
    seen_nodes: set[int] = set()

    def scan_expr(expr: ast.AST) -> None:
        for sub in ast.walk(expr):
            if not (isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult)):
                continue
            l_is_stride = _is_stride_operand(sub.left)
            r_is_stride = _is_stride_operand(sub.right)
            if l_is_stride and not r_is_stride:
                stride_node, off_node = sub.left, sub.right
            elif r_is_stride and not l_is_stride:
                stride_node, off_node = sub.right, sub.left
            else:
                continue
            if _is_constexpr_only(off_node, constexpr_params):
                continue
            if (
                _is_arange_derived(off_node, arange_vars)
                and not _is_int64_expr(off_node, int64_vars)
                and not _is_int64_expr(stride_node, int64_vars)
            ):
                key = id(sub)
                if key not in seen_nodes:
                    seen_nodes.add(key)
                    findings.append((sub.lineno, ast.unparse(sub)))

    def bind_target(target: ast.AST, is_i64: bool, is_ar: bool) -> None:
        if isinstance(target, ast.Name):
            if is_i64:
                int64_vars.add(target.id)
            else:
                int64_vars.discard(target.id)
            if is_ar:
                arange_vars.add(target.id)
            else:
                arange_vars.discard(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                bind_target(elt, False, False)

    def walk_stmts(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, ast.Assign):
                scan_expr(st.value)
                is_i64 = _is_int64_expr(st.value, int64_vars)
                is_ar = _is_arange_derived(st.value, arange_vars)
                for target in st.targets:
                    bind_target(target, is_i64, is_ar)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                scan_expr(st.value)
                bind_target(
                    st.target,
                    _is_int64_expr(st.value, int64_vars),
                    _is_arange_derived(st.value, arange_vars),
                )
            elif isinstance(st, ast.AugAssign):
                scan_expr(st.value)
                if isinstance(st.target, ast.Name):
                    if _is_int64_expr(st.value, int64_vars):
                        int64_vars.add(st.target.id)
                    if _is_arange_derived(st.value, arange_vars):
                        arange_vars.add(st.target.id)
            elif isinstance(st, ast.If):
                scan_expr(st.test)
                snap_i64, snap_ar = set(int64_vars), set(arange_vars)
                walk_stmts(st.body)
                body_i64, body_ar = set(int64_vars), set(arange_vars)
                int64_vars.clear()
                int64_vars.update(snap_i64)
                arange_vars.clear()
                arange_vars.update(snap_ar)
                walk_stmts(st.orelse)
                else_i64, else_ar = set(int64_vars), set(arange_vars)
                int64_vars.clear()
                arange_vars.clear()
                if _ends_with_return(st.body) and not _ends_with_return(st.orelse):
                    int64_vars.update(else_i64)
                    arange_vars.update(else_ar)
                elif _ends_with_return(st.orelse) and not _ends_with_return(st.body):
                    int64_vars.update(body_i64)
                    arange_vars.update(body_ar)
                elif _is_large_dispatch_guard(st.test, constexpr_params):
                    int64_vars.update(body_i64)
                    arange_vars.update(body_ar | else_ar)
                else:
                    int64_vars.update(body_i64 & else_i64)
                    arange_vars.update(body_ar | else_ar)
            elif isinstance(st, (ast.For, ast.While)):
                scan_expr(st.iter if isinstance(st, ast.For) else st.test)
                walk_stmts(st.body)
                walk_stmts(st.orelse)
            elif isinstance(st, ast.Expr):
                scan_expr(st.value)
            elif isinstance(st, ast.Return) and st.value is not None:
                scan_expr(st.value)

    walk_stmts(fn.body)
    return findings


class TestTritonInt64ProgramIdContracts:
    def test_bounded_triton_allowlist_entries_resolve_to_live_jit_kernels(self):
        """Every (rel_path, fn_name) in _BOUNDED_1D_OR_NON_ROW_STRIDE_KERNELS must still exist."""
        stale: list[str] = []
        by_file: dict[str, list[str]] = {}
        for rel, fn_name in sorted(_BOUNDED_1D_OR_NON_ROW_STRIDE_KERNELS):
            by_file.setdefault(rel, []).append(fn_name)
        for rel, fn_names in by_file.items():
            path = SRC_ROOT / rel
            if not path.is_file():
                for fn_name in fn_names:
                    stale.append(f"{rel}::{fn_name} (missing file)")
                continue
            tree = _parse_ast(path)
            live_jits = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and _is_triton_or_gluon_jit(node)
            }
            for fn_name in fn_names:
                if fn_name not in live_jits:
                    stale.append(f"{rel}::{fn_name} (no matching @triton.jit/@gluon.jit function)")
        assert not stale, (
            "Stale deleted/renamed kernel(s) in _BOUNDED_1D_OR_NON_ROW_STRIDE_KERNELS:\n"
            + "\n".join(stale)
        )

    def test_triton_kernels_widen_program_id0_to_int64_before_stride_math(self):
        """Every @triton.jit/@gluon.jit indexing [rows, hidden] must widen program_id(0) to int64."""
        violations: list[str] = []
        for py_path in _iter_src_py(SRC_ROOT):
            rel = py_path.relative_to(SRC_ROOT).as_posix()
            text = _read_text(py_path)
            if "program_id" not in text:
                continue
            lines = text.splitlines()
            tree = _parse_ast(py_path)
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef) or not _is_triton_or_gluon_jit(node):
                    continue
                if (rel, node.name) in _BOUNDED_1D_OR_NON_ROW_STRIDE_KERNELS:
                    continue
                fn_src = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                # Find every program_id(0) inside the kernel
                pid0_lines: list[int] = []
                for sub in ast.walk(node):
                    if _is_pid0_call(sub):
                        pid0_lines.append(sub.lineno)
                if not pid0_lines:
                    continue
                # Must cast program_id(0) to int64 (or gate via USE_INT32)
                for ln in sorted(set(pid0_lines)):
                    line = lines[ln - 1]
                    if "int64" not in line and "USE_INT32" not in line:
                        violations.append(
                            f"{rel}:{ln} ({node.name}): raw int32 program_id(0) -> {line.strip()}"
                        )
                # Also require int64 presence in the kernel overall
                if "int64" not in fn_src:
                    violations.append(f"{rel}:{node.lineno} ({node.name}): missing int64 addressing")
        assert not violations, (
            "Triton kernel(s) with uncast int32 tl.program_id(0) row/batch addressing:\n"
            + "\n".join(violations)
        )

    def test_audited_pointer_math_fixes_stay_int64(self):
        """Lock exact 64-bit casts on kernels fixed during the 320K/512K wrapper/pointer-math audits."""
        checks = (
            ("kernels/common/training_vision.py", "pid_b = tl.program_id(0).to(tl.int64)"),
            ("kernels/common/logprob/softmax_split.py", "row = tl.program_id(0).to(tl.int64)"),
            ("kernels/common/moe/sm100_swiglu.py", "pid = tl.program_id(0).to(tl.int64)"),
            ("kernels/gdn/resync_copy.py", "tile = tl.program_id(0).to(tl.int64)"),
            ("kernels/gdn/resync_copy.py", "off = tl.program_id(0).to(tl.int64) * BLOCK"),
            ("kernels/gdn/fused_split.py", "rb = tl.program_id(0).to(tl.int64)"),
            ("kernels/gemma4/moe/routing.py", "pid = tl.program_id(0).to(tl.int64)"),
            ("kernels/common/fa4/producer.py", "utils.elem_pointer(tensor, (Int64(row), Int64(col_offset))).toint()"),
            ("kernels/qwen35/fa4/runtime.py", "_OUTPUT_GATE_MAX_CHUNK_ELEMS = 1 << 30"),
            ("kernels/qwen38/qsa/backward/_qsa_d256.py", "stride=(self.head_dim_v, 1, (Int64(q_row_stride), 0))"),
            ("kernels/qwen38/qsa/backward/_qsa_d256.py", "stride=(1, self.head_dim, (Int64(q_row_stride), 0))"),
            ("kernels/gdn/fla/chunk_delta_h.py", "i_nh = tl.program_id(0).to(tl.int64)"),
            ("kernels/gdn/fla/wy_fast.py", "i_tb = tl.program_id(0).to(tl.int64)"),
            ("kernels/gdn/fla/l2norm.py", "xoffset = tl.program_id(0).to(tl.int64) * MBLOCK"),
            ("kernels/gdn/fla/solve_tril.py", "b_a_11 = -tl.load(A + (t_off + i) * H * BT + o_i)"),
            ("kernels/gdn/fla/fused_recurrent.py", "i_nh = tl.program_id(0).to(tl.int64)"),
            ("kernels/gdn/fla/fused_sigmoid_gating.py", "i_nh = tl.program_id(0).to(tl.int64)"),
            ("kernels/gdn/fla/chunk_scaled_dot_kkt.py", "i_tb = tl.program_id(0).to(tl.int64)"),
            ("kernels/gdn/fla/cumsum.py", "i_tb = tl.program_id(0).to(tl.int64)"),
        )
        for rel, snippet in checks:
            assert snippet in _read_text(SRC_ROOT / rel), f"{rel} missing expected 64-bit cast: {snippet!r}"

    def test_triton_kernels_widen_arange_offsets_before_stride_mul(self):
        """Forbid raw int32 tl.arange/gl.arange-derived offsets multiplied by * stride_* across kernels/."""
        violations: list[str] = []
        for py_path in _iter_src_py(KERNELS_ROOT):
            rel = py_path.relative_to(SRC_ROOT).as_posix()
            text = _read_text(py_path)
            if "arange" not in text or "stride" not in text.lower():
                continue
            tree = _parse_ast(py_path)
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef) or not _is_triton_or_gluon_jit(node):
                    continue
                for lineno, expr in _find_uncast_triton_arange_stride_muls(node):
                    violations.append(f"{rel}:{lineno} ({node.name}): {expr}")
        assert not violations, (
            "Triton/Gluon kernel(s) multiplying raw int32 arange-derived offset by * stride_* "
            "without tl.int64/gl.int64 widening:\n" + "\n".join(violations)
        )

    def test_triton_arange_stride_ast_guard_self_test(self):
        """Negative-control self-test proving the arange * stride_* AST guard catches real regressions."""
        src = """
@triton.jit
def bad_col_stride(a_ptr, stride_ak, BLOCK_K: tl.constexpr):
    offs_k = tl.arange(0, BLOCK_K)
    for k0 in range(0, 128, BLOCK_K):
        k = k0 + offs_k
        tl.load(a_ptr + k[None, :] * stride_ak)

@gluon.jit
def bad_gluon_stride(o_ptr, stride_od):
    dims = gl.arange(0, 256)
    gl.store(o_ptr + dims[None, :] * stride_od, 0)

@triton.jit
def bad_non_large_branch(a_ptr, stride_ak, flag, BLOCK_K: tl.constexpr):
    offs_k = tl.arange(0, BLOCK_K)
    if flag:
        offs_k = offs_k.to(tl.int64)
    tl.load(a_ptr + offs_k[None, :] * stride_ak)

@triton.jit
def good_hoisted_int64(a_ptr, stride_ak, BLOCK_K: tl.constexpr):
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
    for k0 in range(0, 128, BLOCK_K):
        k = k0 + offs_k
        tl.load(a_ptr + k[None, :] * stride_ak)

@triton.jit
def good_contiguous_no_stride(row_ptr, BLOCK_N: tl.constexpr):
    col_offs = tl.arange(0, BLOCK_N)
    tl.load(row_ptr + col_offs)

@triton.jit
def good_large_dual_path(a_ptr, stride_ak, BLOCK_K: tl.constexpr, A_LARGE: tl.constexpr):
    if A_LARGE:
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
    else:
        offs_k = tl.arange(0, BLOCK_K)
    tl.load(a_ptr + offs_k[None, :] * stride_ak)
"""
        tree = ast.parse(src)
        by_name = {
            node.name: _find_uncast_triton_arange_stride_muls(node)
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        assert len(by_name["bad_col_stride"]) == 1
        assert len(by_name["bad_gluon_stride"]) == 1
        assert len(by_name["bad_non_large_branch"]) == 1
        assert by_name["good_hoisted_int64"] == []
        assert by_name["good_contiguous_no_stride"] == []
        assert by_name["good_large_dual_path"] == []


# ============================================================================
# 4. Static AST & Unit Contracts: CUDA gridDim.y/z <= 65,535 & FP8 P1-2/P1-3
# ============================================================================

# Dynamic batch / sequence-count / row-tile identifiers that must not sit on
# CUDA gridDim.y (axis 1) or gridDim.z (axis 2), both capped at 65,535.
_DYNAMIC_GRID_YZ_NAMES: frozenset[str] = frozenset(
    {
        "b",
        "B",
        "batch",
        "N",
        "num_requests",
        "num_reqs",
        "query_start_loc",
        "grid_m",
        "rows",
        "n_rows",
        "m_rows",
        "num_rows",
        "num_tokens",
        "tokens",
        "total_q",
        "total_k",
        "m_blocks",
        "sf_cap",
        "NT",
        "M",
    }
)
_DYNAMIC_ROW_DIV_ARGS: frozenset[str] = frozenset(
    {
        "m",
        "M",
        "m_pad",
        "rows",
        "n_rows",
        "m_rows",
        "num_rows",
        "tokens",
        "num_tokens",
        "total_q",
        "total_k",
        "sf_cap",
        "T",
    }
)

# Verified bounded non-batch / weight-expert (E <= 512) / bounded-chunk / decode-only
# legacy launch sites outside the P0-2 / P0-6 / P1-2 / P0-C1 / P1-C3 audit scope. Every
# entry must resolve to a live function so new regressions cannot hide behind stale names.
_BOUNDED_GRID_YZ_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        # Persistent TileScheduler.get_grid_shape -> (min(sm_count, total), 1, 1); non-persistent bounded ViT only
        ("kernels/common/fa4/producer.py", "FixedRegionForwardSm100Base.__call__"),
        # Weight expert count b = E <= 512 (bounded static model parameter, guarded <= 65535)
        ("kernels/common/fp8/quant.py", "_build_sm100_cute_quant_classes._Sm100Fp8WeightQuant128x128PackedUe8m0.__call__"),
        ("kernels/common/fp8/quant.py", "fp8_quantize_weight_128x128._launch_w_triton"),
        ("kernels/common/fp8/backward.py", "_build_sm100_cute_bwd_classes._Sm100Fp8WeightQuant128x128NN.__call__"),
        ("kernels/common/fp8/backward.py", "_build_sm100_cute_bwd_classes._Sm100Fp8WeightQuant128x128Transposed.__call__"),
        ("kernels/common/fp8/backward.py", "_build_sm100_cute_bwd_classes._Sm100Fp8WeightTranspose128x128.__call__"),
        ("kernels/common/fp8/backward.py", "fp8_weight_scale_to_nn"),
        ("kernels/common/fp8/backward.py", "fp8_quantize_weight_128x128_transposed"),
        ("kernels/common/fp8/backward.py", "fp8_transpose_weight_128x128"),
        # Chunked by _FP8_TP_TREE_CUTE_MAX_CHUNK_ROWS <= 8192 (grid_m <= 1024)
        ("kernels/common/fp8/tp_tree_cute.py", "_build_blocked_sf_quant_classes._Sm100Fp8ActQuant1x128BlockedSf.__call__"),
        # Bounded vLLM decode-only (B <= max_num_seqs <= 512) or bounded ViT/legacy fallback
        ("kernels/common/fa4/decode_sm100_base.py", "DecodeSm100Base._launch_decode"),
        ("kernels/common/logprob/vocab_ops.py", "apply_sparse_vocab_mask"),
        ("kernels/common/training_vision.py", "bmm_batch_invariant"),
        ("kernels/gdn/causal_wy_decode.py", "CausalWyDecodeV35Sm100.__call__"),
        ("kernels/gemma4/attention/fa4/decode_sm100.py", "DecodeSm100Q128.__call__"),
        ("kernels/gemma4/swa/decode_sm100.py", "_DecodeSwaSm100Base.__call__"),
        ("kernels/gemma4/swa/fused.py", "gemma4_swa_contiguous_fused_forward"),
        ("kernels/gemma4/swa/triton.py", "_launch_gemma4_swa"),
    }
)


def _is_static_tile_divisor(
    node: ast.AST,
    local_defs: dict[str, list[ast.AST]],
    seen: frozenset[str] = frozenset(),
) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return True
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        return _is_static_tile_divisor(node.args[0], local_defs, seen)
    if isinstance(node, ast.Attribute):
        return True
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
        return True
    if isinstance(node, ast.Name):
        if node.id.isupper():
            return True
        if node.id in local_defs and node.id not in seen:
            return any(
                _is_static_tile_divisor(v, local_defs, seen | {node.id})
                for v in local_defs[node.id]
            )
        return False
    if isinstance(node, ast.BinOp):
        return (
            _is_static_tile_divisor(node.left, local_defs, seen)
            and _is_static_tile_divisor(node.right, local_defs, seen)
        )
    return False


def _node_is_dynamic_row_div(node: ast.AST, local_defs: dict[str, list[ast.AST]]) -> bool:
    if isinstance(node, ast.Call):
        fn = node.func
        fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        if fn_name in ("cdiv", "ceil_div") and node.args:
            return any(
                isinstance(arg_sub, ast.Name) and arg_sub.id in _DYNAMIC_ROW_DIV_ARGS
                for arg_sub in ast.walk(node.args[0])
            )
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.RShift, ast.FloorDiv)):
        left_is_row = any(
            isinstance(arg_sub, ast.Name) and arg_sub.id in _DYNAMIC_ROW_DIV_ARGS
            for arg_sub in ast.walk(node.left)
        )
        if left_is_row and _is_static_tile_divisor(node.right, local_defs):
            return True
    return False


def _expr_has_dynamic_grid_yz(
    expr: ast.AST,
    local_defs: dict[str, list[ast.AST]],
    seen: frozenset[str] = frozenset(),
) -> bool:
    """Return True if ``expr`` evaluates to an unbounded dynamic batch/row/tile count."""
    if isinstance(expr, ast.IfExp):
        return (
            _expr_has_dynamic_grid_yz(expr.body, local_defs, seen)
            or _expr_has_dynamic_grid_yz(expr.orelse, local_defs, seen)
        )
    if isinstance(expr, ast.Call):
        fn = expr.func
        fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        if fn_name in ("min", "dsl_min"):
            return False
        if _node_is_dynamic_row_div(expr, local_defs):
            return True
        return any(_expr_has_dynamic_grid_yz(arg, local_defs, seen) for arg in expr.args)
    if isinstance(expr, ast.BinOp):
        if _node_is_dynamic_row_div(expr, local_defs):
            return True
        # Dividing by a dynamic chunk size (e.g. `(T + chunk_t - 1) // chunk_t`) is wave-bounded,
        # not an unbounded constant-tile grid axis.
        if isinstance(expr.op, (ast.RShift, ast.FloorDiv)) and not _is_static_tile_divisor(
            expr.right, local_defs
        ):
            return False
        return (
            _expr_has_dynamic_grid_yz(expr.left, local_defs, seen)
            or _expr_has_dynamic_grid_yz(expr.right, local_defs, seen)
        )
    if isinstance(expr, ast.UnaryOp):
        return _expr_has_dynamic_grid_yz(expr.operand, local_defs, seen)
    if isinstance(expr, ast.Name):
        if expr.id in _DYNAMIC_GRID_YZ_NAMES:
            return True
        if expr.id in local_defs and expr.id not in seen and "grid" not in expr.id.lower():
            for bound in local_defs[expr.id]:
                if isinstance(bound, ast.Tuple) or isinstance(bound, ast.List):
                    continue
                if _expr_has_dynamic_grid_yz(bound, local_defs, seen | {expr.id}):
                    return True
        elif expr.id in local_defs and expr.id == "grid_m":
            return True
        return False
    return False


def _resolve_grid_candidates(
    expr: ast.AST,
    local_defs: dict[str, list[ast.AST]],
    seen: frozenset[str] = frozenset(),
) -> list[ast.AST]:
    if isinstance(expr, ast.Name) and expr.id in local_defs and expr.id not in seen:
        out: list[ast.AST] = []
        for bound in local_defs[expr.id]:
            out.extend(_resolve_grid_candidates(bound, local_defs, seen | {expr.id}))
        return out
    if isinstance(expr, ast.IfExp):
        return (
            _resolve_grid_candidates(expr.body, local_defs, seen)
            + _resolve_grid_candidates(expr.orelse, local_defs, seen)
        )
    if isinstance(expr, ast.Call):
        fn = expr.func
        fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        if fn_name == "round_up" and expr.args:
            return _resolve_grid_candidates(expr.args[0], local_defs, seen)
    return [expr]


def _find_unsafe_grid_yz_launches(tree: ast.AST) -> list[tuple[str, int, int, str]]:
    """Return ``(qualname, lineno, axis_idx, grid_expr)`` for unsafe dynamic gridDim.y/z launches."""
    findings: list[tuple[str, int, int, str]] = []

    def _visit_scope(
        node: ast.AST,
        scope_stack: list[str],
        inherited_defs: dict[str, list[ast.AST]],
    ) -> None:
        if isinstance(node, ast.ClassDef):
            scope_stack.append(node.name)
            for child in node.body:
                _visit_scope(child, scope_stack, inherited_defs)
            scope_stack.pop()
            return
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.iter_child_nodes(node):
                _visit_scope(child, scope_stack, inherited_defs)
            return

        scope_stack.append(node.name)
        qual = ".".join(scope_stack)
        local_defs: dict[str, list[ast.AST]] = {k: list(v) for k, v in inherited_defs.items()}

        def _bind(name: str, value: ast.AST) -> None:
            local_defs.setdefault(name, []).append(value)

        # Collect local bindings directly inside this function body (plus `def grid(meta): return (...)`,
        # tuple-unpacked helper returns `_, grid = compute_grid(...)`, and all `if`/`else` branches).
        def _collect_local_defs(cur: ast.AST) -> None:
            for child in ast.iter_child_nodes(cur):
                if isinstance(child, ast.ClassDef):
                    continue
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if "grid" in child.name.lower():
                        for sub in ast.walk(child):
                            if isinstance(sub, ast.Return) and sub.value is not None:
                                _bind(child.name, sub.value)
                    continue
                if isinstance(child, ast.Assign):
                    for target in child.targets:
                        if isinstance(target, ast.Name):
                            _bind(target.id, child.value)
                        elif isinstance(target, (ast.Tuple, ast.List)):
                            for idx, elt in enumerate(target.elts):
                                if isinstance(elt, ast.Name):
                                    if isinstance(child.value, (ast.Tuple, ast.List)) and idx < len(child.value.elts):
                                        _bind(elt.id, child.value.elts[idx])
                                    elif isinstance(child.value, ast.Call) and "grid" in elt.id.lower():
                                        _bind(elt.id, child.value)
                elif isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name) and child.value is not None:
                    _bind(child.target.id, child.value)
                _collect_local_defs(child)

        _collect_local_defs(node)

        def _scan_body(cur: ast.AST) -> None:
            for child in ast.iter_child_nodes(cur):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    _visit_scope(child, scope_stack, local_defs)
                    continue
                grid_val: ast.AST | None = None
                is_cute_launch = False
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "launch"
                ):
                    for kw in child.keywords:
                        if kw.arg == "grid":
                            grid_val = kw.value
                            is_cute_launch = True
                            break
                elif isinstance(child, ast.Call) and isinstance(child.func, ast.Subscript):
                    grid_val = child.func.slice

                if grid_val is not None:
                    for resolved in _resolve_grid_candidates(grid_val, local_defs):
                        if isinstance(resolved, (ast.Tuple, ast.List)) and len(resolved.elts) >= 2:
                            for axis_idx, elt in enumerate(resolved.elts[1:], start=1):
                                if _expr_has_dynamic_grid_yz(elt, local_defs):
                                    findings.append((qual, child.lineno, axis_idx, ast.unparse(resolved)))
                        elif is_cute_launch and not isinstance(resolved, (ast.Tuple, ast.List)):
                            findings.append((qual, child.lineno, -1, f"opaque grid <- {ast.unparse(resolved)}"))
                _scan_body(child)

        _scan_body(node)
        scope_stack.pop()

    _visit_scope(tree, [], {})
    return findings


def _collect_live_qualnames(tree: ast.AST) -> set[str]:
    names: set[str] = set()

    def _walk(node: ast.AST, stack: list[str]) -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.append(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(".".join(stack))
            for child in ast.iter_child_nodes(node):
                _walk(child, stack)
            stack.pop()
            return
        for child in ast.iter_child_nodes(node):
            _walk(child, stack)

    _walk(tree, [])
    return names


class TestCudaGridDimYZCapacityContracts:
    def test_bounded_grid_yz_allowlist_entries_resolve_to_live_functions(self):
        """Every (rel_path, qualname) in _BOUNDED_GRID_YZ_ALLOWLIST must resolve to a live function."""
        stale: list[str] = []
        by_file: dict[str, list[str]] = {}
        for rel, qual in sorted(_BOUNDED_GRID_YZ_ALLOWLIST):
            by_file.setdefault(rel, []).append(qual)
        for rel, quals in by_file.items():
            path = SRC_ROOT / rel
            if not path.is_file():
                for qual in quals:
                    stale.append(f"{rel}::{qual} (missing file)")
                continue
            live = _collect_live_qualnames(_parse_ast(path))
            for qual in quals:
                if qual not in live:
                    stale.append(f"{rel}::{qual} (no matching function/method)")
        assert not stale, (
            "Stale entry in _BOUNDED_GRID_YZ_ALLOWLIST:\n" + "\n".join(stale)
        )

    def test_no_dynamic_batch_or_row_dim_on_cuda_grid_y_or_z(self):
        """Ban unbounded dynamic B, N*HV, B*H, num_requests, or ceil(m/8) on gridDim.y/z (<= 65,535)."""
        violations: list[str] = []
        for py_path in _iter_src_py(SRC_ROOT):
            rel = py_path.relative_to(SRC_ROOT).as_posix()
            text = _read_text(py_path)
            if ".launch(" not in text and "[" not in text:
                continue
            tree = _parse_ast(py_path)
            for qual, lineno, axis_idx, grid_expr in _find_unsafe_grid_yz_launches(tree):
                if (rel, qual) in _BOUNDED_GRID_YZ_ALLOWLIST:
                    continue
                axis_label = "opaque" if axis_idx < 0 else f"gridDim.{('x', 'y', 'z')[axis_idx]}"
                violations.append(
                    f"{rel}:{lineno} ({qual}) {axis_label} <- {grid_expr}"
                )
        assert not violations, (
            "CUDA kernel launch(es) placing dynamic batch/request/row dim on gridDim.y/z (max 65,535):\n"
            + "\n".join(violations)
        )

    def test_cuda_grid_yz_ast_guard_self_test(self):
        """Negative-control self-test proving the CUDA gridDim.y/z AST contract catches P0-2/P0-6/P1-2."""
        src = """
def bad_gdn_bh(NT, B, H):
    kernel[(NT, B * H)](1)

def bad_gdn_nhv(NK, NV, N, HV):
    grid = (NK, NV, N * HV)
    kernel[grid](1)

def bad_gemma4_swa(max_query_len, num_requests):
    kernel[(triton.cdiv(max_query_len, 16), num_requests * 8)](1)

def bad_inkling2_triton(mq, batch, hq):
    kernel[(triton.cdiv(mq, 64), batch, hq)](1)

class BadCute:
    def bad_fp8_quant(self, m, s_cols, stream):
        grid_m = cute.ceil_div(m, 8)
        self.kernel(m).launch(grid=(s_cols, grid_m, 1), stream=stream)

    def bad_fp8_inline_ceil(self, m, s_cols, stream):
        self.kernel(m).launch(grid=(s_cols, cute.ceil_div(m, 8), 1), stream=stream)

    def bad_inkling2_cute(self, HKV, B, grid_z, stream):
        self.kernel(B).launch(grid=(HKV, B, grid_z), stream=stream)

    def bad_gemma4_dkdv(self, num_k_clusters, h_k, b, stream):
        grid = (num_k_clusters * h_k * 2, 1, b)
        self.dkdv_kernel().launch(grid=grid, stream=stream)

    def bad_fp8_bwd_rshift(self, m_pad, c_blocks, stream):
        m_blocks = m_pad >> 7
        self.kernel().launch(grid=(c_blocks, m_blocks, 1), stream=stream)

    def bad_fp8_bwd_rshift_int32(self, m_pad, c_blocks, stream):
        y_tiles = m_pad >> Int32(7)
        self.kernel().launch(grid=(c_blocks, y_tiles, 1), stream=stream)

    def bad_fp8_bwd_floordiv(self, m_pad, c_blocks, stream):
        y_tiles = m_pad // 128
        self.kernel().launch(grid=(c_blocks, y_tiles, 1), stream=stream)

    def bad_moe_sf_cap(self, n_chunks, sf_cap, stream):
        self.kernel().launch(grid=(n_chunks, sf_cap, 1), stream=stream)

    def bad_qsa_num_rows(self, num_rows, stream):
        self.kernel().launch(grid=(self.cluster_size, num_rows, self.num_kv_heads), stream=stream)

    def bad_tuple_unpacked_helper_grid(self, shape, tiler, stream):
        self.tile_sched_params, grid = compute_grid(shape, tiler, False)
        grid = cute.round_up(grid, self.cluster_shape_mnk)
        self.kernel().launch(grid=grid, stream=stream)

    def bad_branch_masked_grid(self, cond, m_blocks, c_blocks, stream):
        if cond:
            grid = (c_blocks, m_blocks, 1)
        else:
            grid = (m_blocks, c_blocks, 1)
        self.kernel().launch(grid=grid, stream=stream)

def bad_triton_nt_and_m(H, NT, K, M):
    kernel[(H, NT)](1)
    kernel[(K, M)](1)

def good_launches(NT, B, H, N, HV, NK, NV, m, m_pad, s_cols, HKV, hkv_grid, grid_z, hidden, sf_cap, n_chunks, num_rows, T, num_sms, num_d, stream):
    kernel[(NT * B, H)](1)
    kernel[(N * HV, NV, NK)](1)
    kernel[(m, triton.cdiv(hidden, 256))](1)
    grid_m = cute.ceil_div(m, 8)
    m_blocks = m_pad >> 7
    c_blocks = hidden >> 7
    nt = min(max(1, (T + 63) // 64), num_sms)
    chunk_t = (T + nt - 1) // nt
    nt_eff = (T + chunk_t - 1) // chunk_t
    kernel[(num_d, nt_eff)](1)
    op.launch(grid=(grid_m, s_cols, 1), stream=stream)
    op.launch(grid=(m_blocks, c_blocks, 1), stream=stream)
    op.launch(grid=(sf_cap, n_chunks, 1), stream=stream)
    op.launch(grid=(num_rows * 4, HKV, 1), stream=stream)
    op.launch(grid=(B, HKV, grid_z), stream=stream)
    op.launch(grid=(B * NT * 6, hkv_grid, 1), stream=stream)
"""
        findings = _find_unsafe_grid_yz_launches(ast.parse(src))
        by_fn: dict[str, list[tuple[int, int, str]]] = {}
        for qual, lineno, ax, expr in findings:
            by_fn.setdefault(qual, []).append((lineno, ax, expr))
        for bad_name in (
            "bad_gdn_bh",
            "bad_gdn_nhv",
            "bad_gemma4_swa",
            "bad_inkling2_triton",
            "bad_triton_nt_and_m",
            "BadCute.bad_fp8_quant",
            "BadCute.bad_fp8_inline_ceil",
            "BadCute.bad_inkling2_cute",
            "BadCute.bad_gemma4_dkdv",
            "BadCute.bad_fp8_bwd_rshift",
            "BadCute.bad_fp8_bwd_rshift_int32",
            "BadCute.bad_fp8_bwd_floordiv",
            "BadCute.bad_moe_sf_cap",
            "BadCute.bad_qsa_num_rows",
            "BadCute.bad_tuple_unpacked_helper_grid",
            "BadCute.bad_branch_masked_grid",
        ):
            assert bad_name in by_fn, f"AST guard missed unsafe launch {bad_name}"
        assert "good_launches" not in by_fn, f"AST guard falsely flagged good_launches: {by_fn['good_launches']}"

    def test_gemma4_d512_bwd_dq_grid_folds_b_onto_x_with_2cta_parity(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """P0-C1: Sm100D512BackwardDQKernel folds (num_m_blocks_even, b) onto gridDim.x with b=70,000 <= 65,535 on y/z."""
        import math
        import types
        from invariant_kernel.kernels.common.fa4 import sm100_bwd_helpers

        def _py_size(obj, **_kw):
            if isinstance(obj, (tuple, list)):
                return math.prod(_py_size(x) for x in obj)
            return int(obj)

        def _py_ceil_div(a, b):
            if isinstance(a, tuple):
                b_t = b if isinstance(b, tuple) else (b,) * len(a)
                return tuple(_py_ceil_div(x, y) for x, y in zip(a, b_t))
            return (int(a) + int(b) - 1) // int(b)

        def _py_round_up(a, b):
            if isinstance(a, tuple):
                b_t = b if isinstance(b, tuple) else (b,) * len(a)
                return tuple(_py_round_up(x, y) for x, y in zip(a, b_t))
            return ((int(a) + int(b) - 1) // int(b)) * int(b)

        py_cute = types.SimpleNamespace(
            size=_py_size,
            ceil_div=_py_ceil_div,
            round_up=_py_round_up,
            make_layout=lambda shape, **_kw: shape,
        )
        monkeypatch.setattr(sm100_bwd_helpers, "cute", py_cute)

        cta_tiler = (64, 128, 512)
        num_heads = 16
        b_large = 70_000
        for s_q, expected_m_even in ((1, 2), (64, 2), (128, 2), (192, 4), (256, 4), (300, 6)):
            o_shape = (s_q, 512, (num_heads, b_large))
            params, grid = sm100_bwd_helpers.compute_sm100_fmha_grid(
                o_shape, cta_tiler, is_persistent=False, cluster_shape_m=2
            )
            assert params.problem_shape_mbh == (expected_m_even, num_heads, b_large)
            assert expected_m_even % 2 == 0
            assert grid == (expected_m_even * b_large, num_heads, 1)
            assert grid[0] % 2 == 0
            assert 1 <= grid[1] <= 65535
            assert 1 <= grid[2] <= 65535

            # Verify 2-CTA cluster parity & exact (m_block, head, bidb) decoding across clusters.
            for bidb in (0, 1, 65_535, b_large - 1):
                for m_cluster in range(expected_m_even // 2):
                    bx0 = bidb * expected_m_even + 2 * m_cluster
                    bx1 = bx0 + 1
                    sched0 = sm100_bwd_helpers.Sm100FmhaStaticTileScheduler(
                        params, bx0, (bx0, 7, 0), grid
                    )
                    sched1 = sm100_bwd_helpers.Sm100FmhaStaticTileScheduler(
                        params, bx1, (bx1, 7, 0), grid
                    )
                    w0 = sched0.initial_work_tile_info()
                    w1 = sched1.initial_work_tile_info()
                    assert w0.is_valid_tile and w1.is_valid_tile
                    assert w0.tile_idx == (2 * m_cluster, 0, (7, bidb))
                    assert w1.tile_idx == (2 * m_cluster + 1, 0, (7, bidb))
                    assert w0.tile_idx[0] // 2 == w1.tile_idx[0] // 2
                    assert w0.tile_idx[2] == w1.tile_idx[2]

            # CLC helper also folds b onto gridDim.x (never gridDim.z).
            clc_params, clc_grid = sm100_bwd_helpers.compute_sm100_fmha_grid_clc(
                o_shape, cta_tiler, (2, 1, 1)
            )
            assert clc_params.problem_shape_mbh == (expected_m_even, num_heads, b_large)
            assert clc_grid == (expected_m_even * b_large, 1, num_heads)
            assert clc_grid[0] % 2 == 0
            assert 1 <= clc_grid[1] <= 65535
            assert 1 <= clc_grid[2] <= 65535

        # Verify bwd_sm100.py bumped AOT cache keys for both contiguous and varlen dQ kernels.
        bwd_src = _read_text(KERNELS_ROOT / "gemma4" / "attention" / "bwd_sm100.py")
        assert '"gemma4_d512_bwd_dq_sm100_b39_v2"' in bwd_src
        assert 'f"gemma4_d512_bwd_dq_varlen_sm100_v4_{suffix}"' in bwd_src
        assert "cluster_shape_m=self.cluster_shape_mn[0]" in bwd_src

    def test_fp8_bwd_and_qsa_decode_grid_x_migration_and_no_m_blocks_cliff(self):
        """P1-C3: FP8 backward quantizers, MoE dSwiGLU, and QSA decode keep dynamic rows on gridDim.x with zero m_blocks<=65535 cliffs."""
        bwd_src = _read_text(KERNELS_ROOT / "common" / "fp8" / "backward.py")
        moe_bwd_src = _read_text(KERNELS_ROOT / "common" / "fp8" / "moe_backward.py")
        qsa_dec_src = _read_text(KERNELS_ROOT / "qwen38" / "qsa" / "_cute_decode.py")

        assert "grid=(c_blocks, m_blocks, 1)" not in bwd_src
        assert bwd_src.count("grid=(m_blocks, c_blocks, 1)") == 4
        assert bwd_src.count("pid_m, pid_c, _ = cute.arch.block_idx()") == 4
        assert "m_blocks <= 65535" not in bwd_src

        assert "grid=(n_chunks, sf_cap, 1)" not in moe_bwd_src
        assert "grid=(sf_cap, n_chunks, 1)" in moe_bwd_src
        assert "p_idx, c_blk, _ = cute.arch.block_idx()" in moe_bwd_src

        assert "grid=(self.cluster_size, num_rows, self.num_kv_heads)" not in qsa_dec_src
        assert "grid=(num_rows * Int32(self.cluster_size), self.num_kv_heads, 1)" in qsa_dec_src
        assert "bx, kv_head, _ = cute.arch.block_idx()" in qsa_dec_src

    def test_fp8_act_quant_no_524280_cutoff_and_grid_m_on_x(self):
        """P1-2: SM100 CuTe FP8 activation quant places grid_m on gridDim.x with zero m<=524,280 cutoff."""
        quant_src = _read_text(KERNELS_ROOT / "common" / "fp8" / "quant.py")
        linear_src = _read_text(KERNELS_ROOT / "common" / "fp8" / "linear.py")

        assert "524_280" not in quant_src and "524280" not in quant_src
        assert "524_280" not in linear_src and "524280" not in linear_src
        assert "grid=(grid_m, s_cols, 1)" in quant_src
        assert "grid=(s_cols, grid_m, 1)" not in quant_src
        assert "pid_m, pid_k4, _ = cute.arch.block_idx()" in quant_src
        assert "_FP8_SCRATCH_MAX_BYTES" not in quant_src

    def test_fp8_stream_scratch_hbm_budget_and_telemetry(self, monkeypatch: pytest.MonkeyPatch):
        """P1-3: FP8 stream scratch derives a rank-invariant HBM budget covering 320K*6144 and emits telemetry on bypass."""
        from invariant_kernel.kernels.common import degradation
        from invariant_kernel.kernels.common.fp8 import quant

        gib = 1 << 30
        b200_hbm = int(178.35 * gib)
        b200_180_hbm = 180 * gib
        h200_hbm = 141 * gib
        h100_hbm = 80 * gib

        b200_limit = quant.effective_fp8_scratch_max_bytes(total_memory_bytes=b200_hbm)
        b200_180_limit = quant.effective_fp8_scratch_max_bytes(total_memory_bytes=b200_180_hbm)
        h200_limit = quant.effective_fp8_scratch_max_bytes(total_memory_bytes=h200_hbm)
        h100_limit = quant.effective_fp8_scratch_max_bytes(total_memory_bytes=h100_hbm)
        small_limit = quant.effective_fp8_scratch_max_bytes(total_memory_bytes=8 * gib)
        cpu_limit = quant.effective_fp8_scratch_max_bytes(torch.device("cpu"))

        # B200 must sit in [1.5 GiB, 2.0 GiB] and cover GLM-5.3 320K (327,680 * 6144 = 1.875 GiB)
        # and DeepSeek-V4.1 256K (262,144 * 8192 = 2.0 GiB).
        assert int(1.5 * gib) <= b200_limit <= 2 * gib
        assert b200_limit >= 327_680 * 6144
        assert b200_limit >= 262_144 * 8192
        assert b200_180_limit == b200_limit
        assert h100_limit < h200_limit <= b200_limit
        assert h100_limit == 1 * gib
        assert small_limit == 128 << 20
        assert cpu_limit == 128 << 20

        # When CUDA is unavailable on CPU but arch.is_sm100 is mocked True, fallback uses 2.0 GiB SM100 cap.
        monkeypatch.setattr(quant, "is_sm100", lambda _dev=None: True)
        assert quant.effective_fp8_scratch_max_bytes(torch.device("cuda", 0)) == 2 * gib
        monkeypatch.undo()

        # Verify alloc_fp8_stream_scratch reuses buffers under budget and emits one-shot degradation over budget.
        degradation.reset_degradations()
        pool: dict = {}
        monkeypatch.setattr(quant, "_IS_CAPTURING", lambda: False)
        monkeypatch.setattr(quant, "_GET_RAW_STREAM", lambda _idx: 777)

        q1, s1 = quant.alloc_fp8_stream_scratch(
            pool, 16, 128, 16 * 128, 16, (16, 1), (1, 16), torch.device("cpu"), 0, max_bytes=4096
        )
        q2, s2 = quant.alloc_fp8_stream_scratch(
            pool, 16, 128, 16 * 128, 16, (16, 1), (1, 16), torch.device("cpu"), 0, max_bytes=4096
        )
        assert q1.data_ptr() == q2.data_ptr() and s1.data_ptr() == s2.data_ptr()
        assert degradation.snapshot_degradations() == []

        # Exceeding budget bypasses scratch reuse and records one-shot telemetry (outside capture).
        q3, _ = quant.alloc_fp8_stream_scratch(
            pool, 64, 128, 64 * 128, 64, (64, 1), (1, 64), torch.device("cpu"), 0, max_bytes=4096
        )
        assert q3.shape == (64, 128)
        recs = degradation.snapshot_degradations()
        assert len(recs) == 1
        assert recs[0]["category"] == "fp8_quant"
        assert recs[0]["code"] == "stream_scratch_exceeds_budget"
        assert recs[0]["count"] == 1

        # During CUDA-Graph capture, bypassing the pool must not emit degradation telemetry.
        degradation.reset_degradations()
        monkeypatch.setattr(quant, "_IS_CAPTURING", lambda: True)
        q4, _ = quant.alloc_fp8_stream_scratch(
            pool, 64, 128, 64 * 128, 64, (64, 1), (1, 64), torch.device("cpu"), 0, max_bytes=4096
        )
        assert q4.shape == (64, 128)
        assert degradation.snapshot_degradations() == []

    def test_fla_backward_kkt_solve_chunks_large_batch_within_grid_y_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """P0-2: fla_backward._launch_fla_kkt_solve keeps gridDim.y <= 65,535 for arbitrary batch * value_heads."""
        from invariant_kernel.kernels.gdn import fla_backward

        launches: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        class _FakeKktSolve:
            def __getitem__(self, grid):
                def _call(**kwargs):
                    launches.append((tuple(grid), tuple(kwargs["k"].shape)))
                return _call

        monkeypatch.setattr(fla_backward, "_fla_kkt_solve", _FakeKktSolve())

        # Large batch=2500 x value_heads=64 -> 160,000 > 65,535 -> must split into <= 65,535 slices.
        batch, tokens, heads, value_heads, width = 2500, 128, 16, 64, 128
        k = torch.empty((batch, tokens, heads, width), dtype=torch.bfloat16, device="meta")
        gc = torch.empty((batch, tokens, value_heads), dtype=torch.float32, device="meta")
        beta = torch.empty((batch, tokens, value_heads), dtype=torch.float32, device="meta")
        A = torch.empty((batch, tokens, value_heads, 64), dtype=torch.bfloat16, device="meta")

        fla_backward._launch_fla_kkt_solve(
            k, gc, beta, A,
            cu=None, indices=None, batch=batch, tokens=tokens,
            heads=heads, value_heads=value_heads, width=width,
        )
        assert len(launches) == 3  # ceil(2500 / 1023) = 3 chunks
        assert sum(shape[0] for _, shape in launches) == batch
        for grid, _ in launches:
            assert grid[0] == 2
            assert 0 < grid[1] <= 65535

        # Varlen path (batch=1) uses grid=(len(indices), value_heads) directly.
        launches.clear()
        cu = torch.tensor([0, 64, 128], dtype=torch.int32)
        indices = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32)
        k1 = torch.empty((1, tokens, heads, width), dtype=torch.bfloat16, device="meta")
        gc1 = torch.empty((1, tokens, value_heads), dtype=torch.float32, device="meta")
        beta1 = torch.empty((1, tokens, value_heads), dtype=torch.float32, device="meta")
        A1 = torch.empty((1, tokens, value_heads, 64), dtype=torch.bfloat16, device="meta")
        fla_backward._launch_fla_kkt_solve(
            k1, gc1, beta1, A1,
            cu=cu, indices=indices, batch=1, tokens=tokens,
            heads=heads, value_heads=value_heads, width=width,
        )
        assert launches == [((2, 64), (1, 128, 16, 128))]
