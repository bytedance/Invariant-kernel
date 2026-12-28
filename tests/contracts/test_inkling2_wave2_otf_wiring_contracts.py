# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU anti-regression contracts for Inkling-2 Wave-2 OTF mRel/mDRel wiring & precompile."""

from __future__ import annotations

import ast
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from _shared.loaders import SRC_ROOT
from _shared.repo_ast_cache import REPO_ROOT, parse_ast_cached, read_text_cached


def _find_function_node(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found")


def test_inkling2_otf_autograd_cpu_3d_4d_gradcheck_and_materialized_parity() -> None:
    """``inkling2_attention(..., rel_logits=None, r_eff=..., rel_proj=...)`` routes through OTF backward."""
    from invariant_kernel.kernels.inkling2.attention import (
        inkling2_attention,
        inkling2_attention_backward_otf,
    )
    from invariant_kernel.kernels.inkling2.spec import D_REL

    torch.manual_seed(101)
    for is_local in (False, True):
        # 3D packed varlen FP64 gradcheck through OTF autograd path.
        tq = 6
        cu = torch.tensor([0, 2, tq], dtype=torch.int32)
        q = (torch.randn(tq, 3, 4, dtype=torch.float64) * 0.4).requires_grad_(True)
        k = (torch.randn(tq, 1, 4, dtype=torch.float64) * 0.4).requires_grad_(True)
        v = (torch.randn(tq, 1, 4, dtype=torch.float64) * 0.4).requires_grad_(True)
        r_eff = (torch.randn(tq, 3, D_REL, dtype=torch.float64) * 0.3).requires_grad_(True)
        rel_proj = (torch.randn(D_REL, 8, dtype=torch.float64) * 0.3).requires_grad_(True)
        sinks = (torch.randn(tq, 3, dtype=torch.float64) * 0.5).requires_grad_(True)
        gate = (torch.randn(tq, 3, 4, dtype=torch.float64) * 0.5).requires_grad_(True)

        assert torch.autograd.gradcheck(
            lambda q_, k_, v_, re_, rp_, s_, g_: inkling2_attention(
                q_,
                k_,
                v_,
                None,
                s_,
                g_,
                r_eff=re_,
                rel_proj=rp_,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                is_local=is_local,
                window_size=4,
                region_size=64,
            ),
            (q, k, v, r_eff, rel_proj, sinks, gate),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # 4D dense OTF backward returns exact matching shapes and matches materialized autograd.
    b, t, hq, hkv, d, e_rel = 2, 5, 6, 1, 8, 16
    q4 = (torch.randn(b, t, hq, d, dtype=torch.float64) * 0.3).requires_grad_(True)
    k4 = (torch.randn(b, t, hkv, d, dtype=torch.float64) * 0.3).requires_grad_(True)
    v4 = (torch.randn(b, t, hkv, d, dtype=torch.float64) * 0.3).requires_grad_(True)
    re4 = (torch.randn(b, t, hq, D_REL, dtype=torch.float64) * 0.2).requires_grad_(True)
    rp = (torch.randn(D_REL, e_rel, dtype=torch.float64) * 0.2).requires_grad_(True)
    s4 = (torch.randn(b, t, hq, dtype=torch.float64) * 0.3).requires_grad_(True)
    g4 = (torch.randn(b, t, hq, d, dtype=torch.float64) * 0.3).requires_grad_(True)
    dy = torch.randn(b, t, hq, d, dtype=torch.float64)

    out_otf = inkling2_attention(q4, k4, v4, None, s4, g4, r_eff=re4, rel_proj=rp, region_size=64)
    grads_otf = torch.autograd.grad(out_otf, (q4, k4, v4, re4, rp, s4, g4), dy)

    rel_mat = torch.matmul(re4, rp)
    out_mat = inkling2_attention(q4, k4, v4, rel_mat, s4, g4, region_size=64)
    grads_mat = torch.autograd.grad(out_mat, (q4, k4, v4, re4, rp, s4, g4), dy)

    for g_o, g_m in zip(grads_otf, grads_mat):
        assert g_o.shape == g_m.shape
        assert torch.allclose(g_o, g_m, atol=1e-10, rtol=1e-10)

    # Direct inkling2_attention_backward_otf call returns 7-tuple with exact shapes.
    dq, dk, dv, dre, drp, ds, dg = inkling2_attention_backward_otf(
        dy, q4.detach(), k4.detach(), v4.detach(), re4.detach(), rp.detach(),
        s4.detach(), out_otf.detach(), torch.zeros(b, t, hq, dtype=torch.float64), g4.detach(),
    )
    assert dq.shape == q4.shape and dk.shape == k4.shape and dv.shape == v4.shape
    assert dre.shape == re4.shape and drp.shape == rp.shape
    assert ds.shape == s4.shape and dg is not None and dg.shape == g4.shape


def test_inkling2_attention_otf_validate_accepts_row_and_col_major_rel_proj() -> None:
    """``_validate_sm100_common`` accepts both row-major (16, 1024) and col-major vLLM cached view."""
    from invariant_kernel.kernels.inkling2.attention import _validate_sm100_common
    from invariant_kernel.kernels.inkling2.spec import D, D_REL, REL_EXTENT

    q = torch.empty((4, 6, D), dtype=torch.bfloat16)
    k = torch.empty((4, 1, D), dtype=torch.bfloat16)
    v = torch.empty((4, 1, D), dtype=torch.bfloat16)
    sinks = torch.empty((4, 6), dtype=torch.bfloat16)
    gate = torch.empty((4, 6, D), dtype=torch.bfloat16)
    r_eff = torch.empty((4, 6, D_REL), dtype=torch.bfloat16)

    rel_proj_rm = torch.empty((D_REL, REL_EXTENT), dtype=torch.bfloat16)
    assert _validate_sm100_common(q, k, v, None, sinks, gate, r_eff=r_eff, rel_proj=rel_proj_rm) == (
        6, 1, 6, D, REL_EXTENT
    )

    rel_proj_t = torch.empty((REL_EXTENT, D_REL), dtype=torch.bfloat16)
    rel_proj_cm = rel_proj_t.transpose(0, 1)  # shape (16, 1024), stride (1, 16)
    assert rel_proj_cm.shape == (D_REL, REL_EXTENT)
    assert rel_proj_cm.stride() == (1, D_REL)
    assert _validate_sm100_common(q, k, v, None, sinks, gate, r_eff=r_eff, rel_proj=rel_proj_cm) == (
        6, 1, 6, D, REL_EXTENT
    )
    # Zero-copy no-op contract for SM100 CuTe launchers during CUDA Graph replay.
    assert rel_proj_cm.transpose(0, 1).contiguous().data_ptr() == rel_proj_t.data_ptr()

    # Non-contiguous along both dims must fail closed.
    bad = torch.empty((D_REL * 2, REL_EXTENT * 2), dtype=torch.bfloat16)[::2, ::2]
    with pytest.raises(ValueError, match="rel_proj must have unit last-dim stride or contiguous transpose"):
        _validate_sm100_common(q, k, v, None, sinks, gate, r_eff=r_eff, rel_proj=bad)


def test_inkling2_attention_otf_bwd_ast_contract_and_zero_materialization_on_sm100() -> None:
    """AST contract: ``inkling2_attention_backward_otf`` calls SM100 OTF APIs with zero ``mRel``/``mDRel``."""
    attn_path = SRC_ROOT / "invariant_kernel" / "kernels" / "inkling2" / "attention.py"
    src = read_text_cached(attn_path)
    tree = parse_ast_cached(attn_path)

    for sym in (
        "can_use_inkling2_cute_bwd_otf",
        "inkling2_attention_backward_otf_cute_sm100",
    ):
        assert sym in src, f"Expected exact Wave-2 OTF backward contract symbol `{sym}` in attention.py"

    bwd_otf_fn = _find_function_node(tree, "inkling2_attention_backward_otf")
    bwd_otf_src = ast.unparse(bwd_otf_fn)
    assert "_can_use_cute_bwd_otf(" in bwd_otf_src
    assert "_launch_cute_bwd_otf(" in bwd_otf_src

    # Verify _Inkling2AttentionAutograd.backward delegates directly to inkling2_attention_backward_otf
    # without calling inkling2_dot16_otf_reference on the SM100 path.
    autograd_bwd_src = ""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_Inkling2AttentionAutograd":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "backward":
                    autograd_bwd_src = ast.unparse(item)
    assert "inkling2_attention_backward_otf(" in autograd_bwd_src
    assert "inkling2_dot16_otf_reference" not in autograd_bwd_src


def test_hf_and_vllm_inkling2_attention_unified_sm100_otf_dispatch_and_zero_env_knobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both HF training and vLLM rollout default to OTF on SM100 BF16 with zero env knobs."""
    from invariant_kernel.integrations.transformers.inkling2 import attention as hf_attn
    from invariant_kernel.integrations.vllm.inkling2 import attention as vllm_attn
    from invariant_kernel.kernels.common import arch as arch_mod
    from invariant_kernel.kernels.inkling2 import attention_cute_sm100 as cute_mod
    from invariant_kernel.kernels.inkling2.spec import D, D_REL, REL_EXTENT, R_SWA, W_SWA

    # Decision 0011: zero os.environ / os.getenv switches in both attention integration files.
    for rel in (
        "src/invariant_kernel/integrations/transformers/inkling2/attention.py",
        "src/invariant_kernel/integrations/vllm/inkling2/attention.py",
    ):
        text = read_text_cached(REPO_ROOT / rel)
        assert "os.environ" not in text and "os.getenv" not in text, (
            f"Decision 0011 violation: env knob detected in {rel}"
        )

    # 1. HF _should_use_otf_rel: CPU -> False; SM100 BF16 Inkling-2 -> True; FP64/non-SM100 -> False.
    q_cpu = torch.empty((4, 48, D), dtype=torch.bfloat16)
    rp_cpu = torch.empty((D_REL, REL_EXTENT), dtype=torch.bfloat16)
    sinks_cpu = torch.empty((4, 48), dtype=torch.bfloat16)
    gate_cpu = torch.empty((4, 48, D), dtype=torch.bfloat16)
    assert not hf_attn._should_use_otf_rel(
        q_cpu, rp_cpu, sinks_cpu, gate_cpu, hq=48, hkv=8, head_dim=D, is_sliding=True, window_size=W_SWA
    )

    fake_cuda_q = SimpleNamespace(is_cuda=True, device=torch.device("cpu"), dtype=torch.bfloat16)
    with monkeypatch.context() as mp:
        mp.setattr(hf_attn, "is_inkling2_cute_sm100_available", lambda _dev=None: True)
        assert hf_attn._should_use_otf_rel(
            fake_cuda_q,  # type: ignore[arg-type]
            rp_cpu,
            sinks_cpu,
            gate_cpu,
            hq=48,
            hkv=8,
            head_dim=D,
            is_sliding=True,
            window_size=W_SWA,
        )
        assert hf_attn._should_use_otf_rel(
            fake_cuda_q,  # type: ignore[arg-type]
            rp_cpu,
            sinks_cpu,
            gate_cpu,
            hq=48,
            hkv=8,
            head_dim=D,
            is_sliding=False,
            window_size=W_SWA,
        )
        # Non-standard head_dim / FP32 / wrong rel_proj shape cleanly stay materialized.
        assert not hf_attn._should_use_otf_rel(
            fake_cuda_q,  # type: ignore[arg-type]
            rp_cpu.float(),
            sinks_cpu,
            gate_cpu,
            hq=48,
            hkv=8,
            head_dim=D,
            is_sliding=True,
            window_size=W_SWA,
        )
        mp.setattr(hf_attn, "is_inkling2_cute_sm100_available", lambda _dev=None: False)
        assert not hf_attn._should_use_otf_rel(
            fake_cuda_q,  # type: ignore[arg-type]
            rp_cpu,
            sinks_cpu,
            gate_cpu,
            hq=48,
            hkv=8,
            head_dim=D,
            is_sliding=True,
            window_size=W_SWA,
        )

    # 2. vLLM _assert_sm100_cute_paged_eligible forwards (r_eff, rel_proj) cleanly.
    kc_cpu = torch.empty((1, 64, 1, D), dtype=torch.bfloat16)
    r_eff_cpu = torch.empty((1, 6, D_REL), dtype=torch.bfloat16)
    seen_kwargs: dict[str, Any] = {}

    def _fake_can_use(*args: Any, **kwargs: Any) -> bool:
        seen_kwargs.update(kwargs)
        return True

    with monkeypatch.context() as mp:
        mp.setattr(arch_mod, "is_sm100", lambda _dev=None: True)
        mp.setattr(cute_mod, "can_use_inkling2_cute_paged", _fake_can_use)
        vllm_attn._assert_sm100_cute_paged_eligible(
            SimpleNamespace(is_cuda=True, device=torch.device("cpu"), shape=(1, 6, D), dtype=torch.bfloat16),  # type: ignore[arg-type]
            kc_cpu,
            kc_cpu,
            None,
            torch.empty((1, 6), dtype=torch.bfloat16),
            torch.empty((1, 6, D), dtype=torch.bfloat16),
            r_eff=r_eff_cpu,
            rel_proj=rp_cpu,
            layer_name="model.layers.0.attn",
            region_size=R_SWA,
            window_size=W_SWA,
            is_local=True,
        )
        assert seen_kwargs["r_eff"] is r_eff_cpu
        assert seen_kwargs["rel_proj"] is rp_cpu

    # 3. vLLM Inkling2InvariantAttention pre-cached fixed-address _rel_logits_proj_t contract.
    fake_vllm_cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    conv_state = vllm_attn.Inkling2InvariantConvState(
        num_kv_heads=8,
        head_dim=D,
        hidden_size=256,
        kernel_size=4,
        tp_size=8,
        vllm_config=fake_vllm_cfg,  # type: ignore[arg-type]
        prefix="test.conv_state",
    )
    text_cfg = SimpleNamespace(
        hidden_size=256,
        num_attention_heads=48,
        num_key_value_heads=8,
        head_dim=D,
        d_rel=D_REL,
        sliding_window_size=W_SWA,
        rel_extent=REL_EXTENT,
    )
    layer = vllm_attn.Inkling2InvariantAttention(
        text_cfg,
        fake_vllm_cfg,  # type: ignore[arg-type]
        layer_idx=0,
        is_local=True,
        conv_state=conv_state,
        tp_rank=0,
        tp_size=8,
        prefix="test.attn",
    )
    # Non-persistent buffer must NOT pollute state_dict keys.
    assert "_rel_logits_proj_t" not in layer.state_dict()
    ptr_before = layer._rel_logits_proj_t.data_ptr()
    w1 = torch.randn((D_REL, REL_EXTENT), dtype=torch.bfloat16)
    layer.load_weights([("rel_logits_proj.proj", w1)])
    assert layer._rel_logits_proj_t.data_ptr() == ptr_before
    assert torch.equal(layer._rel_logits_proj_t, w1.transpose(0, 1))
    # Reloading new RL weights updates in place at identical address (CG safe!).
    w2 = torch.randn((D_REL, REL_EXTENT), dtype=torch.bfloat16)
    layer.load_weights([("relative_position_bias.proj", w2)])
    assert layer._rel_logits_proj_t.data_ptr() == ptr_before
    assert torch.equal(layer._rel_logits_proj_t, w2.transpose(0, 1))
    # Passing _rel_logits_proj_t.transpose(0, 1) makes .transpose(0, 1).contiguous() a zero-alloc no-op.
    col_view = layer._rel_logits_proj_t.transpose(0, 1)
    assert col_view.shape == (D_REL, REL_EXTENT)
    assert col_view.transpose(0, 1).contiguous().data_ptr() == ptr_before
    # Direct in-place weight copy (DummyModelLoader / load_state_dict / wake_up) +
    # refresh_runtime_buffers() must sync _rel_logits_proj_t at the same address.
    w3 = torch.randn((D_REL, REL_EXTENT), dtype=torch.bfloat16)
    layer.rel_logits_proj.data.copy_(w3)
    layer.refresh_runtime_buffers()
    assert layer._rel_logits_proj_t.data_ptr() == ptr_before
    assert torch.equal(layer._rel_logits_proj_t, w3.transpose(0, 1))
    # Modeling process_weights_after_loading() must call layer.attn.refresh_runtime_buffers().
    modeling_src = (
        REPO_ROOT / "src" / "invariant_kernel" / "integrations" / "vllm" / "inkling2" / "modeling.py"
    ).read_text(encoding="utf-8")
    assert "layer.attn.refresh_runtime_buffers()" in modeling_src


def test_precompile_inkling2_attention_warms_otf_fwd_and_bwd_across_48q_and_6q() -> None:
    """``tools/precompile_kernels.py`` warms OTF + materialized forward & backward on both 6Q and 48Q."""
    precompile_path = REPO_ROOT / "tools" / "precompile_kernels.py"
    tree = parse_ast_cached(precompile_path)
    fn = _find_function_node(tree, "_precompile_inkling2_attention")
    src = ast.unparse(fn)
    assert "include_otf_rel=True" in src
    assert "materialize_rel_logits=materialize_rel" in src
    assert "rel_proj_colmajor" in src
    assert "otf_rel_warmed" in src
    # Backward warmup must no longer be restricted to hq == 6 only (must cover SFT's 48Q/8KV too).
    assert "if not forward_only and hq == 6:" not in src
    assert "if not forward_only:" in src


def test_wave2_review_p1_smem_alias_and_snapshot_timing_contracts() -> None:
    """Anti-regression contracts for Wave-2 review P1 fixes:
    1. Inkling2PrefillSm100 epilogue aliases sRelProj (>=72 KiB), never 1-stage 32 KiB sK.
    2. bench_veomni_train_standalone captures _snapshot() AFTER wall_ms and dist.barrier().
    3. attention.py imports OTF backward symbols directly without inspect/ImportError shims.
    """
    cute_fwd_src = (
        REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "inkling2" / "attention_cute_sm100.py"
    ).read_text(encoding="utf-8")
    assert "sEpi0_base = Uint32(storage.sRelProj.data_ptr().toint())" in cute_fwd_src
    assert "sEpi0_base = Uint32(storage.sK.data_ptr().toint())" not in cute_fwd_src
    assert "def _inkling2_sum64_tree_single" not in cute_fwd_src

    bench_src = (REPO_ROOT / "tools" / "bench_veomni_train_standalone.py").read_text(encoding="utf-8")
    idx_wall = bench_src.index("wall_ms = (time.perf_counter() - t0_prof) * 1000.0")
    idx_barrier = bench_src.index("dist.barrier()", idx_wall)
    idx_snap = bench_src.index("raw_mem_snapshot = torch.cuda.memory._snapshot()")
    assert idx_wall < idx_barrier < idx_snap
    assert "_record_memory_history(enabled=None, device=device)" in bench_src

    attn_src = (
        REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "inkling2" / "attention.py"
    ).read_text(encoding="utf-8")
    assert "import inspect" not in attn_src
    assert "except ImportError:" not in attn_src


def test_inkling2_vit_gelu_avoids_libdevice_erf_drift() -> None:
    """Inkling-2 ViT exact GELU must use ATen ``F.gelu`` rather than Triton ``libdevice.erf``.

    vLLM sets ``TRITON_LIBDEVICE_PATH=/usr/local/cuda/nvvm/libdevice/libdevice.10.bc``
    while VeOmni/HF leaves it unset (Triton's bundled ``libdevice.10.bc``). The two
    ``__nv_erff`` implementations differ by 1 ULP in the negative tail ``x in [-5, -3]``,
    breaking 0-ULP rollout-vs-training parity in multimodal RL.
    """
    from invariant_kernel.kernels.inkling2.vision import inkling2_vit_bias_gelu_exact

    vis_path = REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "inkling2" / "vision.py"
    vis_tree = parse_ast_cached(vis_path)
    vis_src = vis_path.read_text(encoding="utf-8")
    for node in ast.walk(vis_tree):
        if isinstance(node, ast.ImportFrom) and node.module and "triton.language.extra" in node.module:
            assert all(alias.name != "libdevice" for alias in node.names)
        if isinstance(node, ast.Attribute) and node.attr == "erf":
            raise AssertionError("kernels/inkling2/vision.py must not call libdevice.erf")
    assert "_vit_bias_gelu_exact_kernel" not in vis_src
    assert 'F.gelu(val, approximate="none")' in vis_src

    x = torch.tensor([[-5.0, -4.375, -4.03125, -3.140625, 0.0, 2.5]], dtype=torch.bfloat16)
    y = inkling2_vit_bias_gelu_exact(x, bias=None)
    expected = torch.nn.functional.gelu(x.float(), approximate="none").to(torch.bfloat16)
    assert torch.equal(y.view(torch.int16), expected.view(torch.int16))

    b = torch.tensor([0.25, -0.5, 0.125, 0.0, 1.0, -0.25], dtype=torch.bfloat16)
    y_b = inkling2_vit_bias_gelu_exact(x, bias=b)
    val_b = (x.float() + b.float()).to(torch.bfloat16).float()
    expected_b = torch.nn.functional.gelu(val_b, approximate="none").to(torch.bfloat16)
    assert torch.equal(y_b.view(torch.int16), expected_b.view(torch.int16))


def test_inkling2_vllm_mm_processor_deduplicates_preexpanded_image_pad_tokens() -> None:
    """``Inkling2InvariantMultiModalProcessor`` must not duplicate ``IMAGE_PAD_ID`` (200054).

    Verifies all five prompt token forms on CPU:
    1. Pre-expanded VeRL/HF TokensPrompt ``[200005] + [200054] * N``
    2. Unexpanded HF chat template ``[200005, 200054]``
    3. Legacy vLLM marker ``[200005]``
    4. Bare HF image token ``[200054] * N``
    5. Heterogeneous 2-image pre-expanded prompt (``N1=49, N2=64``)
    """
    vllm = pytest.importorskip("vllm")
    del vllm
    from invariant_kernel.integrations.vllm.inkling2.vision import (
        IMAGE_MARKER_ID,
        IMAGE_PAD_ID,
        Inkling2InvariantMultiModalProcessor,
    )

    class _FakeGridField:
        def __init__(self, rows: int, cols: int) -> None:
            self.data = torch.tensor([1, rows, cols], dtype=torch.int64)

    class _FakeProcessor(Inkling2InvariantMultiModalProcessor):
        def __init__(self) -> None:
            pass

        def _bind_and_group_updates(self, updates, counts):
            return super()._bind_and_group_updates(updates, counts)

    proc = _FakeProcessor()

    def _run_case(prompt_ids: list[int], grids: list[tuple[int, int]]) -> list[int]:
        out_mm_kwargs = {
            "image": [{"vision_grid_thw": _FakeGridField(r, c)} for r, c in grids]
        }
        unbound = proc._get_prompt_updates(None, {}, out_mm_kwargs)  # type: ignore[arg-type]
        bound = proc._bind_and_group_updates(unbound, {"image": len(grids)})
        new_ids, placeholders = proc._apply_prompt_updates(prompt_ids, bound)
        assert len(placeholders["image"]) == len(grids)
        return new_ids

    prefix, suffix = [200002, 200000], [200010, 42]
    expected_1 = prefix + [IMAGE_MARKER_ID] + [IMAGE_PAD_ID] * 49 + suffix
    # 1. Pre-expanded VeRL/HF TokensPrompt
    assert _run_case(expected_1, [(7, 7)]) == expected_1
    # 2. Unexpanded HF chat template ([200005, 200054])
    assert _run_case(prefix + [IMAGE_MARKER_ID, IMAGE_PAD_ID] + suffix, [(7, 7)]) == expected_1
    # 3. Legacy vLLM marker ([200005])
    assert _run_case(prefix + [IMAGE_MARKER_ID] + suffix, [(7, 7)]) == expected_1
    # 4. Bare HF image_token ([200054] * N)
    expected_bare = prefix + [IMAGE_PAD_ID] * 49 + suffix
    assert _run_case(expected_bare, [(7, 7)]) == expected_bare
    # 5. Multi-image heterogeneous pre-expanded (49 + 64)
    mid = [200010, 100, 200000]
    expected_2 = (
        prefix
        + [IMAGE_MARKER_ID]
        + [IMAGE_PAD_ID] * 49
        + mid
        + [IMAGE_MARKER_ID]
        + [IMAGE_PAD_ID] * 64
        + suffix
    )
    assert _run_case(expected_2, [(7, 7), (8, 8)]) == expected_2


def test_ep_all2all_pingpong_sorted_out_hbm_guard_and_hier_activation_plumbing() -> None:
    """Ping-pong sorted_out auto-gates on HBM budget (protecting GLM-5.3 744B & 131K) and hier EP supports SiTU."""
    import inspect

    from invariant_kernel.kernels.common.moe import ep_all2all, ep_hier_all2all

    b200_bytes = int(178.4 * (1024**3))
    h100_bytes = int(80.0 * (1024**3))

    # Inkling-2 65K (9.05 GiB extra slot, 2*I == H) stays enabled on B200.
    assert ep_all2all._should_use_pingpong_sorted_out(
        None,
        num_waves=4,
        recompute_skip_output=False,
        use_remote_leaf_combine=False,
        fp8_w8a8=True,
        max_sorted_out_rows=1_054_720,
        hidden=4608,
        inter=2304,
        total_memory_bytes=b200_bytes,
    )
    # Inkling-2 131K (10.34 GiB extra slot > 5.5% HBM) stays single-slot (-10.3 GiB HBM).
    assert not ep_all2all._should_use_pingpong_sorted_out(
        None,
        num_waves=8,
        recompute_skip_output=False,
        use_remote_leaf_combine=False,
        fp8_w8a8=True,
        max_sorted_out_rows=1_205_248,
        hidden=4608,
        inter=2304,
        total_memory_bytes=b200_bytes,
    )
    # Inkling-2 131K packed SFT (num_waves=6..7, 9.74-9.81 GiB dipping just under 5.5% HBM)
    # must also stay single-slot instead of allocating a surprise +9.81 GiB second pool.
    assert not ep_all2all._should_use_pingpong_sorted_out(
        None,
        num_waves=7,
        recompute_skip_output=False,
        use_remote_leaf_combine=False,
        fp8_w8a8=True,
        max_sorted_out_rows=1_142_784,
        hidden=4608,
        inter=2304,
        total_memory_bytes=b200_bytes,
    )
    assert not ep_all2all._should_use_pingpong_sorted_out(
        None,
        num_waves=6,
        recompute_skip_output=False,
        use_remote_leaf_combine=False,
        fp8_w8a8=True,
        max_sorted_out_rows=1_054_720,
        hidden=4608,
        inter=2304,
        total_memory_bytes=b200_bytes,
    )
    # GLM-5.3 744B 65K (12.07 GiB extra slot, 2*I=4096 < H=6144) stays single-slot (no +12 GiB OOM).
    assert not ep_all2all._should_use_pingpong_sorted_out(
        None,
        num_waves=4,
        recompute_skip_output=False,
        use_remote_leaf_combine=False,
        fp8_w8a8=True,
        max_sorted_out_rows=1_054_720,
        hidden=6144,
        inter=2048,
        total_memory_bytes=b200_bytes,
    )
    # Auto-scales down on 80 GiB GPUs.
    assert not ep_all2all._should_use_pingpong_sorted_out(
        None,
        num_waves=4,
        recompute_skip_output=False,
        use_remote_leaf_combine=False,
        fp8_w8a8=True,
        max_sorted_out_rows=1_054_720,
        hidden=4608,
        inter=2304,
        total_memory_bytes=h100_bytes,
    )
    # Smaller 2*I < H shape well within <= 3.125% HBM is still permitted.
    assert ep_all2all._should_use_pingpong_sorted_out(
        None,
        num_waves=2,
        recompute_skip_output=False,
        use_remote_leaf_combine=False,
        fp8_w8a8=True,
        max_sorted_out_rows=262_144,
        hidden=6144,
        inter=2048,
        total_memory_bytes=b200_bytes,
    )

    # Hierarchical EP>8 path must plumb non-SwiGLU activations (SiTU/GeGLU) and fp8_backward.
    ep_src = read_text_cached(
        REPO_ROOT / "src/invariant_kernel/kernels/common/moe/ep_all2all.py"
    )
    assert "if use_symm_p2p and combine_fn is None and act_id == W13_ACTIVATION_SWIGLU:" not in ep_src
    for fn in (
        ep_hier_all2all.hier_ep_all2all_moe_forward,
        ep_hier_all2all.hier_ep_all2all_moe_autograd_forward,
    ):
        sig = inspect.signature(fn)
        assert {"activation", "gate_softcap", "up_softcap"}.issubset(sig.parameters)
    assert "fp8_backward" in inspect.signature(ep_hier_all2all.hier_ep_all2all_moe_autograd_forward).parameters


def test_inkling2_moe_reuses_shared_autograd_and_direct_ep_tree_leaves() -> None:
    """Inkling-2 MoE delegates autograd to shared common cores and passes ep_tree_leaves directly."""
    import inspect

    from invariant_kernel.kernels.common.fp8.moe import sm100_fp8_swiglu_moe_autograd
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import sm100_swiglu_moe_autograd
    from invariant_kernel.kernels.inkling2 import moe as inkling2_moe

    moe_src = read_text_cached(REPO_ROOT / "src/invariant_kernel/kernels/inkling2/moe.py")
    assert "class _Inkling2MoEAutogradFn" not in moe_src
    assert "sm100_fp8_swiglu_moe_autograd" in moe_src
    assert "sm100_swiglu_moe_autograd" in moe_src

    assert "num_total_experts" in inspect.signature(sm100_fp8_swiglu_moe_autograd).parameters
    assert {"activation", "gate_softcap", "up_softcap", "ep_tree_leaves"}.issubset(
        inspect.signature(sm100_swiglu_moe_autograd).parameters
    )

    a2a_src = inspect.getsource(inkling2_moe.inkling2_ep_all2all_moe)
    assert "ep_tree_leaves=resolved_leaves" in a2a_src
    assert "combine_fn=" not in a2a_src
