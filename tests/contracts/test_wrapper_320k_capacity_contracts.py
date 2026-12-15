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


# ============================================================================
# 2. Static AST/Source Guard: Zero Stale <512K Structural Caps in Wrappers
# ============================================================================


class TestNoStaleWrapperTokenCapsAst:
    def test_no_structural_or_default_max_tokens_constant_below_320k(self):
        """Every *_DEFAULT_MAX_TOKENS or *_STRUCTURAL_MAX_TOKENS in src/ must be >= 524800."""
        violations: list[str] = []
        for py_path in _iter_src_py(SRC_ROOT):
            rel = py_path.relative_to(SRC_ROOT).as_posix()
            if rel.startswith("kernels/gdn/fla/"):
                continue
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
            "integrations/vllm/qwen3_5/modeling.py",
            "integrations/vllm/qwen3_8/moe_complete.py",
            "integrations/vllm/glm5/attention.py",
            "integrations/vllm/glm5/comm.py",
            "integrations/vllm/glm5/config.py",
            "integrations/vllm/glm5/modeling.py",
            "integrations/vllm/glm5/moe.py",
            "integrations/vllm/glm5/operators.py",
            "integrations/transformers/qwen3_5/modeling.py",
            "integrations/transformers/qwen3_8/modeling.py",
            "integrations/transformers/glm5/modeling.py",
            "integrations/veomni/qwen3_5.py",
            "integrations/veomni/glm5.py",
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
        ("kernels/gemma4/attention/bwd_sm100.py", "_bwd_preprocess_d512_kernel"),
        ("kernels/gemma4/attention/training_attention.py", "_flash_attn_gqa_bwd_dq_kernel"),
        ("kernels/gemma4/attention/training_attention.py", "_flash_attn_gqa_bwd_dkv_packed_kernel"),
        ("kernels/gemma4/moe/triton.py", "fused_moe_kernel"),
        ("kernels/gemma4/moe/triton.py", "fused_moe_w13_geglu_kernel"),
        ("kernels/gemma4/swa/fused.py", "_gemma4_swa_fused_canonical"),
        ("kernels/gemma4/swa/paged_fused.py", "_gemma4_swa_paged_fused_canonical"),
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
            if rel.startswith("kernels/gdn/fla/"):
                continue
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
        )
        for rel, snippet in checks:
            assert snippet in _read_text(SRC_ROOT / rel), f"{rel} missing expected 64-bit cast: {snippet!r}"

    def test_triton_kernels_widen_arange_offsets_before_stride_mul(self):
        """Forbid raw int32 tl.arange/gl.arange-derived offsets multiplied by * stride_* across kernels/."""
        violations: list[str] = []
        for py_path in _iter_src_py(KERNELS_ROOT):
            rel = py_path.relative_to(SRC_ROOT).as_posix()
            if rel.startswith("kernels/gdn/fla/"):
                continue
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
