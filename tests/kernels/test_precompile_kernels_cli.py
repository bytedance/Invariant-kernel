# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for ``tools/precompile_kernels.py`` CLI and cache-path resolution."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_TOOLS_DIR = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import precompile_kernels as pk  # noqa: E402


def _empty_bf16(
    device: object,
    shape: tuple[int, ...],
    scale: float = 1.0,
    requires_grad: bool = False,
) -> object:
    del scale
    import torch

    return torch.empty(shape, dtype=torch.bfloat16, device=device, requires_grad=requires_grad)


def test_resolve_cache_paths_default_aot_dir() -> None:
    paths = pk.resolve_cache_paths(environ={})
    assert paths.aot_dir == Path(pk.DEFAULT_AOT_DIR).expanduser().resolve()
    assert paths.aot_dir == (
        Path("~/.cache/invariant_kernel/rl_cache/invariant_kernel/cute_aot").expanduser().resolve()
    )
    assert paths.cache_root == Path(pk.DEFAULT_CACHE_ROOT).expanduser().resolve()


def test_resolve_cache_paths_honors_env_and_cli_override(tmp_path: Path) -> None:
    xdg_root = str(tmp_path / "xdg_root")
    cli_aot = str(tmp_path / "cli_aot")
    cli_root = str(tmp_path / "cli_root")

    from_env = pk.resolve_cache_paths(environ={"XDG_CACHE_HOME": xdg_root})
    assert from_env.cache_root == Path(xdg_root).resolve()
    assert from_env.aot_dir == (Path(xdg_root) / "invariant_kernel" / "cute_aot").resolve()

    from_cli = pk.resolve_cache_paths(
        aot_dir=cli_aot,
        cache_root=cli_root,
        environ={"XDG_CACHE_HOME": xdg_root},
    )
    assert from_cli.aot_dir == Path(cli_aot).resolve()
    assert from_cli.cache_root == Path(cli_root).resolve()
    assert from_cli.env_vars["XDG_CACHE_HOME"] == str((tmp_path / "cli_root").resolve())
    assert from_cli.env_vars["TRITON_CACHE_DIR"] == str((tmp_path / "cli_root" / "triton").resolve())
    assert from_cli.env_vars["CUTE_DSL_CACHE_DIR"] == str((tmp_path / "cli_root" / "cute_dsl").resolve())
    assert from_cli.env_vars["FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"] == "1"
    assert from_cli.env_vars["VLLM_CACHE_ROOT"] == str(
        (tmp_path / "cli_root" / "vllm").resolve()
    )


def test_resolve_selected_suites_models_and_filter() -> None:
    assert "veomni_native" in pk.QWEN35_SUITES
    qwen_suites = pk.resolve_selected_suites("qwen35")
    assert qwen_suites == [("qwen35", s) for s in pk.QWEN35_SUITES]

    gemma_suites = pk.resolve_selected_suites("gemma4")
    assert gemma_suites == [("gemma4", s) for s in pk.GEMMA4_SUITES]

    qwen38_suites = pk.resolve_selected_suites("qwen38")
    assert qwen38_suites == [("qwen38", s) for s in pk.QWEN38_SUITES]

    qwen4_35b_suites = pk.resolve_selected_suites("qwen4_35b")
    assert qwen4_35b_suites == [("qwen4_35b", s) for s in pk.QWEN4_35B_SUITES]

    glm5_suites = pk.resolve_selected_suites("glm5")
    assert glm5_suites == [("glm5", s) for s in pk.GLM5_SUITES]

    inkling2_suites = pk.resolve_selected_suites("inkling2")
    assert inkling2_suites == [("inkling2", s) for s in pk.INKLING2_SUITES]

    deepseek_v41_suites = pk.resolve_selected_suites("deepseek_v41")
    assert deepseek_v41_suites == [("deepseek_v41", s) for s in pk.DEEPSEEK_V41_SUITES]

    all_suites = pk.resolve_selected_suites("all")
    assert (
        all_suites
        == qwen_suites
        + gemma_suites
        + qwen38_suites
        + qwen4_35b_suites
        + glm5_suites
        + inkling2_suites
        + deepseek_v41_suites
    )

    filtered = pk.resolve_selected_suites("qwen35", ["linear", "gdn", "fa4", "veomni_native"])
    assert filtered == [
        ("qwen35", "veomni_native"),
        ("qwen35", "linear"),
        ("qwen35", "gdn"),
        ("qwen35", "fa4"),
    ]

    scoped = pk.resolve_selected_suites("all", ["qwen35.moe", "gemma4.swa"])
    assert scoped == [("qwen35", "moe"), ("gemma4", "swa")]

    with pytest.raises(ValueError, match="Unknown suite"):
        pk.resolve_selected_suites("qwen35", ["does_not_exist"])


def test_dry_run_cli_emits_json_without_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    aot_out = tmp_path / "cute_aot"
    cache_root = tmp_path / "cache_root"
    for key in pk.resolve_cache_paths(environ={}).env_vars:
        monkeypatch.delenv(key, raising=False)

    rc = pk.main(
        [
            "--model",
            "qwen35",
            "--aot-dir",
            str(aot_out),
            "--cache-root",
            str(cache_root),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["dry_run"] is True
    assert captured["model"] == "qwen35"
    assert captured["aot_dir"] == str(aot_out.resolve())
    assert captured["cache_root"] == str(cache_root.resolve())
    assert captured["cache_env"]["XDG_CACHE_HOME"] == str(cache_root.resolve())
    assert captured["suites"] == [f"qwen35.{s}" for s in pk.QWEN35_SUITES]


def test_precompile_all_models_dry_run_and_qwen38_gemma4_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import inspect

    assert "gdn" in pk.QWEN38_SUITES
    for model_name, suites in pk.MODEL_SUITES.items():
        for suite_name in suites:
            assert (model_name, suite_name) in pk._SUITE_RUNNERS

    aot_out = tmp_path / "cute_aot_all"
    cache_root = tmp_path / "cache_root_all"
    for key in pk.resolve_cache_paths(environ={}).env_vars:
        monkeypatch.delenv(key, raising=False)

    rc = pk.main(
        [
            "--model",
            "all",
            "--aot-dir",
            str(aot_out),
            "--cache-root",
            str(cache_root),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["dry_run"] is True
    assert captured["model"] == "all"
    expected_all = [
        f"{m}.{s}"
        for m in pk.MODEL_SUITES
        for s in pk.MODEL_SUITES[m]
    ]
    assert captured["suites"] == expected_all
    assert "qwen38.gdn" in captured["suites"]

    q38_moe_src = inspect.getsource(pk._precompile_qwen38_moe)
    assert "full_e, local_e, h, inter, top_k = 512, 128, 2560, 640, 10" in q38_moe_src
    assert "sm100_swiglu_moe_backward_from_state" in q38_moe_src
    assert "1024" not in q38_moe_src

    q38_lin_src = inspect.getsource(pk._precompile_qwen38_linear)
    assert "QWEN38_N1_SM100_DISPATCH" in q38_lin_src

    q38_lp_src = inspect.getsource(pk._precompile_qwen38_logprob)
    assert "selected_logprob_logits_vjp" in q38_lp_src

    # Every fused selected-logprob head also warms its same-pass entropy / sum(p^2) kernels.
    aux_src = inspect.getsource(pk._warm_selected_logprob_aux_suite)
    assert "launch_sm100_selected_logprobs_aux" in aux_src
    assert "selected_logprob_aux_vjp_fast" in aux_src
    assert "_warm_selected_logprob_aux_suite" in inspect.getsource(pk._warm_selected_logprob_suite)
    assert "_warm_selected_logprob_aux_suite" in inspect.getsource(pk._precompile_glm5_logprob)
    assert "aux_max_contiguous_4=True" in inspect.getsource(pk._precompile_qwen35_logprob)
    assert "aux_max_contiguous_4=False" in q38_lp_src

    g4_attn_src = inspect.getsource(pk._precompile_gemma4_attention)
    assert "Attention(" in g4_attn_src and 'route="virtual"' in g4_attn_src

    g4_nr_src = inspect.getsource(pk._precompile_gemma4_norm_rope)
    assert "gemma4_rope_direct" in g4_nr_src and "gemma4_rope_backward" in g4_nr_src
    assert "gemma4_gated_gelu" in g4_nr_src and "requires_grad" in g4_nr_src

    g4_moe_src = inspect.getsource(pk._precompile_gemma4_moe)
    assert "gemma4_moe_gather_backward_from_state" in g4_moe_src


def test_write_json_atomic_and_concurrent_counters(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "summary.json"
    payload = {"ok": True, "suites": ["qwen35.linear", "qwen35.moe"]}
    written = pk.write_json_atomic(target, payload)
    assert written == target.resolve()
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    # Ensure no leftover temporary files in target directory.
    assert [p.name for p in target.parent.iterdir()] == ["summary.json"]

    aot_dir = tmp_path / "cute_aot"
    aot_dir.mkdir()
    (aot_dir / "kernel_a.o").write_bytes(b"1234")
    (aot_dir / "kernel_b.so").write_bytes(b"123456")
    # Simulate transient files/dirs created by concurrent workers.
    (aot_dir / ".tmp_cute_aot_123").mkdir()
    (aot_dir / ".tmp_cute_aot_123" / "partial.o").write_bytes(b"x")
    (aot_dir / "kernel_c.o.tmp.999").write_bytes(b"partial")

    counts = pk._count_aot_artifacts(aot_dir)
    assert counts == {"o_files": 1, "so_files": 1, "total_bytes": 10}

    triton_dir = tmp_path / "triton"
    (triton_dir / "abc").mkdir(parents=True)
    (triton_dir / "abc" / "kernel.cubin").write_bytes(b"cubin")
    (triton_dir / "abc" / "tmp.pid_42_rand").mkdir()
    (triton_dir / "abc" / "tmp.pid_42_rand" / "kernel.cubin").write_bytes(b"tmp")
    assert pk._count_files(triton_dir) == 1


def test_summary_json_flag_skipped_on_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    aot_out = tmp_path / "cute_aot"
    cache_root = tmp_path / "cache_root"
    summary_out = tmp_path / "summary.json"
    for key in pk.resolve_cache_paths(environ={}).env_vars:
        monkeypatch.delenv(key, raising=False)

    rc = pk.main(
        [
            "--model",
            "qwen35",
            "--aot-dir",
            str(aot_out),
            "--cache-root",
            str(cache_root),
            "--summary-json",
            str(summary_out),
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)
    assert not summary_out.exists()


def test_precompile_qwen35_veomni_native_fa4_buckets_and_nb_reporting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import torch

    discovered_targets = (
        ("fla.modules.convolution", "causal_conv1d_fwd_kernel"),
        ("fla.ops.common.chunk_scaled_dot_kkt", "chunk_scaled_dot_kkt_fwd_kernel"),
    )
    canonicalize_calls = 0

    def _fake_canonicalize() -> list[str]:
        nonlocal canonicalize_calls
        canonicalize_calls += 1
        # Simulate already-patched-at-import-time returning [] on second call.
        return []

    fake_verl_default = types.ModuleType("invariant_kernel.integrations.veomni.verl_default")
    fake_verl_default.canonicalize_fla_unused_nb_keys = _fake_canonicalize
    fake_verl_default.discover_fla_unused_nb_kernels = lambda: discovered_targets

    fa4_calls: list[dict[str, object]] = []
    bwd_shapes: list[tuple[int, int]] = []

    def _fake_flash_attn_varlen_func(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        causal: bool,
    ) -> torch.Tensor:
        cu_list = cu_seqlens_q.tolist()
        batch_size = len(cu_list) - 1
        fa4_calls.append(
            {
                "q_shape": tuple(q.shape),
                "k_shape": tuple(k.shape),
                "v_shape": tuple(v.shape),
                "cu_q": cu_list,
                "cu_k": cu_seqlens_k.tolist(),
                "max_seqlen_q": max_seqlen_q,
                "max_seqlen_k": max_seqlen_k,
                "causal": causal,
                "grad_enabled": torch.is_grad_enabled(),
                "requires_grad": q.requires_grad,
            }
        )
        if q.requires_grad and torch.is_grad_enabled():
            out = q + k.sum() * 0 + v.sum() * 0
            q.register_hook(lambda grad, bs=batch_size, sl=max_seqlen_q: bwd_shapes.append((bs, sl)))
            return out
        return torch.zeros_like(q)

    fake_flash_attn = types.ModuleType("flash_attn")
    fake_flash_attn_cute = types.ModuleType("flash_attn.cute")
    fake_flash_attn_cute.flash_attn_varlen_func = _fake_flash_attn_varlen_func
    fake_flash_attn.cute = fake_flash_attn_cute

    import importlib.machinery

    monkeypatch.setattr(pk, "_bf16_randn", _empty_bf16)
    monkeypatch.setattr(pk, "_release_cuda", lambda device: None)
    monkeypatch.setitem(sys.modules, "invariant_kernel.integrations.veomni.verl_default", fake_verl_default)
    monkeypatch.setitem(sys.modules, "flash_attn", fake_flash_attn)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", fake_flash_attn_cute)
    for stub_pkg in ("veomni", "fla"):
        if getattr(sys.modules.get(stub_pkg), "__spec__", None) is None:
            pkg_mod = types.ModuleType(stub_pkg)
            pkg_mod.__path__ = []  # type: ignore[attr-defined]
            pkg_mod.__spec__ = importlib.machinery.ModuleSpec(
                stub_pkg, loader=None, is_package=True
            )
            monkeypatch.setitem(sys.modules, stub_pkg, pkg_mod)
    # Block unrelated heavy FLA/VeOmni/Liger native warmups so this test stays fast and CPU-only.
    for blocked in (
        "fla.modules.convolution",
        "fla.ops.gated_delta_rule",
        "fla.modules.fused_norm_gate",
        "veomni.ops.kernels.moe_experts.standard.quack",
        "liger_kernel.ops.fused_linear_cross_entropy",
    ):
        monkeypatch.setitem(sys.modules, blocked, None)

    result = pk._precompile_qwen35_veomni_native(torch.device("cpu"), forward_only=False)
    assert canonicalize_calls == 1
    assert result["nb_canonicalized"] == [
        "fla.modules.convolution.causal_conv1d_fwd_kernel",
        "fla.ops.common.chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel",
    ]

    # Expect 1 no_grad causal call + 4 SM100 BwdConfig causal calls + 1 ViT non-causal call = 6 calls.
    assert len(fa4_calls) == 6
    inf_call = fa4_calls[0]
    assert inf_call["q_shape"] == (2048, 16, 256)
    assert inf_call["k_shape"] == (2048, 2, 256)
    assert inf_call["cu_q"] == [0, 1024, 2048]
    assert inf_call["max_seqlen_q"] == 1024
    assert inf_call["max_seqlen_k"] == 1024
    assert inf_call["causal"] is True
    assert inf_call["grad_enabled"] is False
    assert inf_call["requires_grad"] is False

    expected_bwd = [(1, 256), (1, 2048), (2, 2048), (4, 2048)]
    train_calls = fa4_calls[1:5]
    for call, (bs, sl) in zip(train_calls, expected_bwd, strict=True):
        assert call["q_shape"] == (bs * sl, 16, 256)
        assert call["k_shape"] == (bs * sl, 2, 256)
        assert call["v_shape"] == (bs * sl, 2, 256)
        assert call["cu_q"] == [i * sl for i in range(bs + 1)]
        assert call["cu_k"] == call["cu_q"]
        assert call["max_seqlen_q"] == sl
        assert call["max_seqlen_k"] == sl
        assert call["causal"] is True
        assert call["grad_enabled"] is True
        assert call["requires_grad"] is True
    assert bwd_shapes == expected_bwd

    vit_call = fa4_calls[5]
    assert vit_call["q_shape"] == (256, 16, 72)
    assert vit_call["k_shape"] == (256, 16, 72)
    assert vit_call["cu_q"] == [0, 128, 256]
    assert vit_call["max_seqlen_q"] == 128
    assert vit_call["causal"] is False

    assert result["components"]["veomni_fa4"] == [
        "text_h16_kv2_d256_causal_nograd_b2_s1024",
        "text_h16_kv2_d256_causal_bwd_b1_s256",
        "text_h16_kv2_d256_causal_bwd_b1_s2048",
        "text_h16_kv2_d256_causal_bwd_b2_s2048",
        "text_h16_kv2_d256_causal_bwd_b4_s2048",
        "vit_h16_kv16_d72_noncausal",
    ]

    # Verify forward_only=True runs no_grad text + ViT without the 4 backward buckets.
    fa4_calls.clear()
    bwd_shapes.clear()
    fwd_result = pk._precompile_qwen35_veomni_native(torch.device("cpu"), forward_only=True)
    assert canonicalize_calls == 2
    assert len(fa4_calls) == 2
    assert fa4_calls[0]["grad_enabled"] is False
    assert fa4_calls[0]["requires_grad"] is False
    assert fa4_calls[1]["causal"] is False
    assert bwd_shapes == []
    assert fwd_result["components"]["veomni_fa4"] == [
        "text_h16_kv2_d256_causal_nograd_b2_s1024",
        "vit_h16_kv16_d72_noncausal",
    ]


def test_precompile_qwen35_fa4_page_sizes_36864_and_bwd_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import torch

    decode_calls: list[tuple[int, int, int, int]] = []
    decode_heads: dict[tuple[int, int], set[int]] = {}
    paged_calls: list[tuple[int, int, bool]] = []
    ragged_heads: set[tuple[int, int]] = set()
    vjp_calls: list[dict[str, object]] = []
    op_forwards: list[tuple[int, int, int]] = []
    op_backwards: list[tuple[tuple[int, ...], list[int]]] = []

    class _FakeSm100Decode:
        def __init__(
            self,
            batch: int,
            capacity: int,
            region: int,
            page_size: int,
            has_uk: bool,
            has_uq: bool,
            has_gate: bool,
            device: torch.device,
            *,
            query_heads: int,
            kv_heads: int,
        ) -> None:
            del has_uk, has_uq, has_gate, device
            decode_heads.setdefault((query_heads, kv_heads), set()).add(page_size)
            if (query_heads, kv_heads) == (16, 2):
                decode_calls.append((batch, capacity, region, page_size))

    class _FakeRagged:
        def __init__(self, device: torch.device, *, region_size: int) -> None:
            del device, region_size

        def run(self, q, k, v, g, indptr, *, return_aux: bool = False):
            del v, g, indptr, return_aux
            ragged_heads.add((int(q.shape[1]), int(k.shape[1])))
            return torch.zeros_like(q)

    class _FakeConfig:
        def __init__(self, *, region_size: int) -> None:
            self.region_size = region_size

    def _fake_run_varlen_paged_virtual(
        q, k, v, cu_q, used_k, pt, *, output, lse, gate=None, seqused_q=None, config=None
    ):
        del v, cu_q, used_k, pt, gate, config
        assert int(q.shape[1]) == {2: 16, 4: 24}[int(k.shape[2])]
        paged_calls.append((int(q.shape[1]), int(k.shape[1]), seqused_q is not None))
        return output, lse

    def _fake_gated_attention_vjp(q, k, v, g, indptr, u, lse, do, *, max_seqlen: int, needs):
        del k, v, g, u, lse, do, needs
        indptr_list = indptr.tolist()
        vjp_calls.append(
            {
                "tq": int(q.shape[0]),
                "query_heads": int(q.shape[1]),
                "batch_size": len(indptr_list) - 1,
                "indptr": indptr_list,
                "max_seqlen": max_seqlen,
            }
        )
        return (None, None, None, None)

    def _fake_op_varlen(q, k, v, g, indptr, *, region_size: int, lengths):
        op_forwards.append((int(q.shape[1]), int(k.shape[1]), region_size))

        def record(grad):
            op_backwards.append((tuple(lengths), indptr.tolist()))
            return grad

        out = (q + g) + (k + v).sum(dim=1, keepdim=True)
        out.register_hook(record)
        return out

    fake_ops_mod = types.ModuleType("invariant_kernel.ops.attention")
    fake_ops_mod.gated_fixed_region_attention_varlen = _fake_op_varlen
    fake_bwd_mod = types.ModuleType("invariant_kernel.integrations.transformers.qwen3_5.attention_backward")
    fake_bwd_mod.gated_attention_vjp = _fake_gated_attention_vjp
    fake_fa4_mod = types.ModuleType("invariant_kernel.integrations.transformers.qwen3_5.attention_fa4")
    fake_fa4_mod.Qwen35FA4RaggedAttention = _FakeRagged
    fake_cfg_mod = types.ModuleType("invariant_kernel.kernels.qwen35.attention_config")
    fake_cfg_mod.QWEN35_ATTENTION_REGION = 256
    fake_cfg_mod.QWEN35_ATTENTION_HEAD_GEOMETRIES = ((16, 2), (24, 4))
    fake_dec_mod = types.ModuleType("invariant_kernel.kernels.qwen35.fa4.decode_sm100")
    fake_dec_mod.Sm100Decode = _FakeSm100Decode
    fake_rt_mod = types.ModuleType("invariant_kernel.kernels.qwen35.fa4.runtime")
    fake_rt_mod.Attention = object
    fake_rt_mod.Config = _FakeConfig
    fake_rt_mod.run_varlen_paged_virtual = _fake_run_varlen_paged_virtual

    monkeypatch.setattr(pk, "_bf16_randn", _empty_bf16)
    monkeypatch.setitem(sys.modules, fake_ops_mod.__name__, fake_ops_mod)
    monkeypatch.setitem(sys.modules, fake_bwd_mod.__name__, fake_bwd_mod)
    monkeypatch.setitem(sys.modules, fake_fa4_mod.__name__, fake_fa4_mod)
    monkeypatch.setitem(sys.modules, fake_cfg_mod.__name__, fake_cfg_mod)
    monkeypatch.setitem(sys.modules, fake_dec_mod.__name__, fake_dec_mod)
    monkeypatch.setitem(sys.modules, fake_rt_mod.__name__, fake_rt_mod)

    res = pk._precompile_qwen35_fa4(torch.device("cpu"), forward_only=False)
    assert res["page_sizes"] == [64, 128]
    assert res["bwd_buckets"] == [[1, 256], [1, 2048], [2, 2048], [4, 2048]]

    # Every admitted head pair is warmed on every route.
    assert res["head_geometries"] == [[16, 2], [24, 4]]
    assert decode_heads == {(16, 2): {64, 128}, (24, 4): {64, 128}}
    assert ragged_heads == {(16, 2), (24, 4)}

    # Sm100Decode warmed for both page_size in (64, 128), including 36864 capacity buckets.
    seen_decode_page_sizes = {ps for _, _, _, ps in decode_calls}
    assert seen_decode_page_sizes == {64, 128}
    for ps in (64, 128):
        for batch in (1, 8, 96):
            assert (batch, 36864, 256, ps) in decode_calls

    # run_varlen_paged_virtual warmed for both page_size in (64, 128) with seqused_q=None and non-None.
    expected_paged = [(hq, ps, sq) for hq in (16, 24) for ps in (64, 128) for sq in (False, True)]
    assert paged_calls == expected_paged

    # All 4 SM100 BwdConfig buckets are warmed for both head pairs, each through the route that
    # runs the pair: the HF VJP for 16Q/2KV, the public op (deterministic backward) for 24Q/4KV.
    buckets = ((1, 256), (1, 2048), (2, 2048), (4, 2048))
    assert op_forwards == [(24, 4, 256)] * 4
    assert op_backwards == [((sl,) * bs, [i * sl for i in range(bs + 1)]) for bs, sl in buckets]
    assert len(vjp_calls) == 4
    for call, (bs, sl) in zip(vjp_calls, buckets, strict=True):
        assert call["query_heads"] == 16
        assert call["tq"] == bs * sl
        assert call["batch_size"] == bs
        assert call["indptr"] == [i * sl for i in range(bs + 1)]
        assert call["max_seqlen"] == sl

    # forward_only=True skips both backward routes while preserving both page_sizes.
    vjp_calls.clear()
    op_forwards.clear()
    paged_calls.clear()
    fwd_res = pk._precompile_qwen35_fa4(torch.device("cpu"), forward_only=True)
    assert fwd_res["bwd_buckets"] == []
    assert vjp_calls == [] and op_forwards == []
    assert paged_calls == expected_paged


def test_precompile_qwen38_linear_p2p_allreduce_v3_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import torch

    p2p_calls: list[tuple[int, int, int, int, bool, bool]] = []
    tree_reduce_ws: list[int] = []

    def _fake_p2p_runner(
        world_size: int,
        rank: int,
        *,
        num_threads: int = 512,
        protocol: int = 0,
        has_residual: bool = False,
        has_pre_addend: bool = False,
    ) -> None:
        p2p_calls.append((world_size, rank, num_threads, protocol, has_residual, has_pre_addend))

    def _fake_tree_reduce(leaves: torch.Tensor, out: torch.Tensor) -> None:
        del out
        tree_reduce_ws.append(int(leaves.shape[0]))

    class _FakeDeepGemm:
        def bf16_gemm_nt(self, x, w, out, *, compiled_dims: str) -> None:
            del x, w, out, compiled_dims

    fake_dist = types.ModuleType("invariant_kernel.kernels.common.dist_p2p")
    fake_dist._get_sm100_p2p_allreduce_runner = _fake_p2p_runner
    fake_dist.launch_tree_reduce = _fake_tree_reduce

    fake_core = types.ModuleType("invariant_kernel.kernels.common.linear.sm100_core")
    fake_core.DEEPGEMM_SPEC_KEYS = frozenset({"deep_gemm"})
    fake_core._get_runner = lambda spec, loader: None

    fake_lin = types.ModuleType("invariant_kernel.kernels.qwen38.linear")
    fake_lin._load_deep_gemm = lambda: _FakeDeepGemm()

    fake_lin_sm100 = types.ModuleType("invariant_kernel.kernels.qwen38.linear_sm100")
    fake_lin_sm100.QWEN38_HEAD_SHAPE = (64, 16)
    fake_lin_sm100.QWEN38_HEAD_SM100_DISPATCH = ((16, "deep_gemm"),)
    fake_lin_sm100.QWEN38_MOE_SHARED_SM100_DISPATCH = {}
    fake_lin_sm100.QWEN38_N1_SM100_DISPATCH = {(1, 2560): ((16, "Q38N1_64x8_k128"),)}
    fake_lin_sm100.QWEN38_PLE_VALUE_SHAPE = (16, 16)
    fake_lin_sm100.QWEN38_PLE_VALUE_SM100_DISPATCH = ((16, "L_64x8"),)
    fake_lin_sm100.QWEN38_SM100_DISPATCH = {}
    fake_lin_sm100.QWEN38_TP4_HEAD_SHAPE = (32, 16)
    fake_lin_sm100.QWEN38_TP4_HEAD_SM100_DISPATCH = ((16, "deep_gemm"),)
    fake_lin_sm100.QWEN38_VLLM_EXTRA_SM100_DISPATCH = {}
    fake_lin_sm100._QWEN38_ATTN_CUSTOM_OVERRIDES = {}
    fake_lin_sm100._QWEN38_CUSTOM_LEAN_SPECS = {}
    fake_lin_sm100._QWEN38_CUSTOM_QUACK_SPECS = {}
    fake_lin_sm100._get_head_rowmax_runner = lambda: None
    fake_lin_sm100._get_qwen38_custom_runner = lambda spec: None
    fake_lin_sm100._get_qwen38_n1_runner = lambda spec: None

    fake_oproj = types.ModuleType("invariant_kernel.kernels.qwen38.o_projection_cute")
    fake_oproj.qwen38_o_projection_cute_prepare = lambda: None

    monkeypatch.setattr(pk, "_bf16_randn", _empty_bf16)
    for mod in (fake_dist, fake_core, fake_lin, fake_lin_sm100, fake_oproj):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    res = pk._precompile_qwen38_linear(torch.device("cpu"), forward_only=False)
    assert res["p2p_allreduce_world_sizes"] == [4, 8]
    assert res["p2p_allreduce_protocols"] == [0, 1, 2, 3]
    assert res["p2p_allreduce_variants"] == (4 + 8) * 4 * 3
    assert tree_reduce_ws == [4, 8]
    expected_p2p = [
        (ws, rank, 1024 if proto == 3 else 512, proto, has_res, has_pre)
        for ws in (4, 8)
        for rank in range(ws)
        for proto in (0, 1, 2, 3)
        for has_res, has_pre in ((False, False), (True, False), (False, True))
    ]
    assert p2p_calls == expected_p2p


def test_precompile_qwen38_moe_ep_shapes_and_combine_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import torch

    fwd_seen: set[tuple[int, int, bool]] = set()
    fws_seen: set[tuple[int, int, bool, torch.dtype]] = set()
    bwd_state_seen: set[tuple[int, tuple[bool, bool, bool, bool]]] = set()
    routed_k1_seen: set[tuple[int, int]] = set()
    bwd_k1_seen: set[tuple[int, int]] = set()
    combine_seen: set[tuple[int, int, bool, bool, bool]] = set()
    shared_lin_shapes: set[tuple[int, int]] = set()

    def _fake_fwd(x, w13, w2, weights, ids, *, expert_offset=0, ep_tree_leaves=0, shared_leaves=None, **_kw):
        del w2, weights, ids, expert_offset
        if shared_leaves is not None:
            assert shared_leaves.shape == (ep_tree_leaves, x.shape[0], 2560)
        fwd_seen.add((int(w13.shape[0]), int(ep_tree_leaves), shared_leaves is not None))
        return torch.empty_like(x)

    def _fake_fws(x, w13, w2, weights, ids, *, expert_offset=0, ep_tree_leaves=0, shared_leaves=None):
        del w2, ids, expert_offset
        if shared_leaves is not None:
            assert shared_leaves.shape == (ep_tree_leaves, x.shape[0], 2560)
        fws_seen.add((int(w13.shape[0]), int(ep_tree_leaves), shared_leaves is not None, weights.dtype))
        return torch.empty_like(x), [int(w13.shape[0]), int(x.shape[0])]

    def _fake_bwd_state(state, dy, *, needs, dw_dtype, droute_dtype, release_state=False):
        del dy, dw_dtype, droute_dtype, release_state
        bwd_state_seen.add((state[0], tuple(needs)))
        return (None, None, None, None)

    def _fake_routed(x, w13, w2, ids, *, mask_invalid=True, **_kw):
        del w2, mask_invalid
        assert ids.shape[1] == 1
        routed_k1_seen.add((int(w13.shape[0]), int(x.shape[0])))
        return torch.empty((x.shape[0], 1, x.shape[1]), dtype=x.dtype, device=x.device)

    def _fake_bwd(x, w13, w2, weights, dy, ids, *, needs, dw13_dtype, dw2_dtype):
        del w2, weights, dy, needs, dw13_dtype, dw2_dtype
        assert ids.shape[1] == 1
        bwd_k1_seen.add((int(w13.shape[0]), int(x.shape[0])))
        return (None, None, None, None)

    def _fake_combine(
        routed,
        weights,
        ids,
        num_experts,
        *,
        expert_offset=0,
        inverse=None,
        out=None,
        used_pdl=False,
        ep_tree_leaves=0,
        shared_leaves=None,
    ):
        del weights, ids, expert_offset
        if ep_tree_leaves == 0:
            assert shared_leaves is None
        elif shared_leaves is not None:
            m = out.shape[0] if out is not None else routed.shape[0]
            assert shared_leaves.shape == (ep_tree_leaves, m, 2560)
        combine_seen.add(
            (int(num_experts), int(ep_tree_leaves), shared_leaves is not None, inverse is not None, bool(used_pdl))
        )
        return out if out is not None else torch.empty((1, 2560), dtype=routed.dtype)

    fake_ep_a2a = types.ModuleType("invariant_kernel.kernels.common.moe.ep_all2all")
    ep_leaf_lprs: list[int] = []
    fake_ep_a2a._get_sm100_ep_remote_leaf_reduce_k10_runner = lambda lpr: ep_leaf_lprs.append(int(lpr))

    fake_routing = types.ModuleType("invariant_kernel.kernels.common.moe.sm100_routing")
    fake_routing._get_qwen38_compiled = lambda has_exp, has_pad: None

    fake_swiglu = types.ModuleType("invariant_kernel.kernels.common.moe.sm100_swiglu")
    fake_swiglu._patch_quack_sm100 = lambda: None
    fake_swiglu.sm100_cast_expert_weights_bf16 = lambda a, b: (a.to(torch.bfloat16), b.to(torch.bfloat16))
    fake_swiglu.sm100_swiglu_moe_forward = _fake_fwd
    fake_swiglu.sm100_swiglu_moe_forward_routed = _fake_routed
    fake_swiglu.sm100_swiglu_moe_forward_with_state = _fake_fws
    fake_swiglu.sm100_swiglu_moe_combine_slots = _fake_combine

    fake_bwd_mod = types.ModuleType("invariant_kernel.kernels.common.moe.sm100_swiglu_backward")
    fake_bwd_mod.sm100_swiglu_moe_backward = _fake_bwd
    fake_bwd_mod.sm100_swiglu_moe_backward_from_state = _fake_bwd_state

    fake_mc = types.ModuleType("invariant_kernel.kernels.qwen38.moe_complete")
    fake_mc.qwen38_moe_linear = lambda x, w: shared_lin_shapes.add((int(w.shape[0]), int(w.shape[1])))
    fake_mc.qwen38_route = lambda x, rw: (None, None, None)

    monkeypatch.setattr(pk, "_bf16_randn", _empty_bf16)
    for mod in (fake_ep_a2a, fake_routing, fake_swiglu, fake_bwd_mod, fake_mc):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    res = pk._precompile_qwen38_moe(torch.device("cpu"), forward_only=False)
    assert ep_leaf_lprs == [1, 2]
    assert res["ep8_local_e"] == 64
    assert res["local_e"] == 128
    assert res["full_e"] == 512
    assert res["ep_tree_leaves"] == [0, 4, 8]
    assert (80, 2560) in shared_lin_shapes and (2560, 80) in shared_lin_shapes

    for n_exp in (64, 128, 512):
        assert (n_exp, 0, False) in fwd_seen
        assert (n_exp, 4, False) in fwd_seen and (n_exp, 4, True) in fwd_seen
        assert (n_exp, 8, False) in fwd_seen and (n_exp, 8, True) in fwd_seen
        for dt in (torch.float32, torch.bfloat16):
            assert (n_exp, 0, False, dt) in fws_seen
            assert (n_exp, 4, False, dt) in fws_seen and (n_exp, 4, True, dt) in fws_seen
            assert (n_exp, 8, False, dt) in fws_seen and (n_exp, 8, True, dt) in fws_seen
        assert (n_exp, (True, True, True, True)) in bwd_state_seen
        assert (n_exp, (True, True, True, False)) in bwd_state_seen
        assert (n_exp, (True, False, False, True)) in bwd_state_seen
        # combine_slots: both inverse=True and inverse=False across ep_tree_leaves=(0,4,8)
        assert (n_exp, 0, False, True, False) in combine_seen
        assert (n_exp, 0, False, False, True) in combine_seen
        for leaves in (4, 8):
            for has_sh in (False, True):
                assert (n_exp, leaves, has_sh, True, False) in combine_seen
                assert (n_exp, leaves, has_sh, False, False) in combine_seen
                assert (n_exp, leaves, has_sh, False, True) in combine_seen

    assert (64, 4096) in routed_k1_seen and (128, 8192) in routed_k1_seen
    assert (64, 8192) in bwd_k1_seen and (128, 8192) in bwd_k1_seen

    bwd_state_seen.clear()
    bwd_k1_seen.clear()
    fws_seen.clear()
    _ = pk._precompile_qwen38_moe(torch.device("cpu"), forward_only=True)
    assert not bwd_state_seen and not bwd_k1_seen and not fws_seen


def test_precompile_qwen38_qsa_blnhc_cutoff_ties_and_qk_gate_v2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import torch

    blnhc_calls: list[dict[str, object]] = []
    cutoff_cols: list[int] = []
    qk_gate_rows: list[int] = []
    v32_expand_dtypes: list[torch.dtype] = []
    bwd_topks: list[int] = []
    fwd_compile_cfgs: list[tuple[object, ...]] = []
    compact_compile_cfgs: list[tuple[int, int]] = []
    score_cfgs: list[tuple[int, int]] = []

    def _fake_paged(q, kc, vc, idx, bt, t2r, out=None, *, output_gate=None):
        del out
        assert kc.shape[1] == 1600 and vc.shape[1] == 1600
        assert kc.stride(1) == 512 and vc.stride(1) == 512
        assert kc.stride(0) >= 2 * 1600 * 512
        blnhc_calls.append(
            {
                "rows": int(q.shape[0]),
                "num_reqs": int(bt.shape[0]),
                "idx_cols": int(idx.shape[1]),
                "has_gate": output_gate is not None,
                "t2r_len": int(t2r.shape[0]),
            }
        )
        return torch.empty_like(q)

    def _fake_cutoff(logits, visible, blocks):
        assert logits.dtype == torch.float32 and logits.shape[1] > 512
        assert visible.dtype == torch.int32 and blocks.shape[1] == 512
        cutoff_cols.append(int(logits.shape[1]))
        return blocks

    def _fake_qk_gate(qg, k, cos, sin, qw, kw, *, eps: float):
        del k, cos, sin, qw, kw, eps
        qk_gate_rows.append(int(qg.shape[0]))
        return (None, None, None)

    class _FakeScoreKernel:
        def __getitem__(self, grid):
            del grid

            def _launch(*_args, **kwargs):
                score_cfgs.append((int(kwargs["ROW_BLOCK"]), int(kwargs["TILES_PER_PROG"])))

            return _launch

    fake_arch = types.ModuleType("invariant_kernel.kernels.common.arch")
    fake_arch.sm_count = lambda device: 148

    fake_bwd = types.ModuleType("invariant_kernel.kernels.qwen38.qsa.backward._bridge")
    v2_bwd_calls: list[tuple[str, int | None]] = []
    fake_bwd._compile_qsa_d256_backward = lambda max_topk: bwd_topks.append(int(max_topk))
    fake_bwd._compile_v2_lse_odo = lambda: v2_bwd_calls.append(("lse_odo", None))
    fake_bwd._compile_v2_dq_dense = lambda: v2_bwd_calls.append(("dq_dense", None))
    fake_bwd._compile_v2_dq_sparse = lambda: v2_bwd_calls.append(("dq_sparse", None))
    fake_bwd._compile_v2_dkv = lambda: v2_bwd_calls.append(("dkv", None))
    fake_bwd._compile_v2_convert_dkv = lambda: v2_bwd_calls.append(("convert_dkv", None))
    fake_bwd._compile_v2_pack_routes = lambda: v2_bwd_calls.append(("pack_routes", None))
    fake_bwd._compile_v2_qouter_csr = lambda max_kv: v2_bwd_calls.append(("qouter_csr", int(max_kv)))
    fake_bwd._compile_v2_kv_csr = lambda max_kv: v2_bwd_calls.append(("kv_csr", int(max_kv)))

    fake_contig = types.ModuleType("invariant_kernel.kernels.qwen38.qsa.contiguous")
    fake_contig._qwen38_qsa_contiguous_score_kernel = _FakeScoreKernel()
    fake_contig.qwen38_qsa_contiguous_qk_gate = _fake_qk_gate

    fake_cute = types.ModuleType("invariant_kernel.kernels.qwen38.qsa.cute_fwd")
    classify_compile_cfgs: list[tuple[int, int, bool]] = []
    sparse_compile_cfgs: list[tuple[int, bool, bool, bool, bool]] = []
    ep_stream_flags: list[bool] = []
    fake_cute._compile_qsa_cute_decode = lambda *args: None
    fake_cute._compile_qsa_cute_decode_warp_mma = lambda *args: None
    fake_cute._compile_qsa_cute_merge = lambda *args: None
    fake_cute._compile_qsa_cute_compact_splits = lambda g, r: compact_compile_cfgs.append((g, r))
    fake_cute._compile_qsa_cute_classify = lambda g, r, sm: classify_compile_cfgs.append((g, r, sm))
    fake_cute._compile_qsa_cute_sparse = lambda *args: sparse_compile_cfgs.append(args)
    fake_cute._compile_qsa_cute_fwd = lambda *args: fwd_compile_cfgs.append(args)
    fake_cute.qwen38_qsa_apply_sigmoid_gate = lambda u, g, out=None: u

    fake_ep = types.ModuleType("invariant_kernel.kernels.common.moe.ep_all2all")
    fake_ep._get_sm100_ep_stream_runner = lambda has_src_idx: ep_stream_flags.append(bool(has_src_idx))

    fake_qsa = types.ModuleType("invariant_kernel.kernels.qwen38.qsa.qsa")
    fake_qsa.qwen38_qsa_fixed_sparse_paged_attention = _fake_paged
    fake_qsa.qwen38_qsa_ordered_expand_block_indices = lambda *args: args[-1]

    fake_topk = types.ModuleType("invariant_kernel.kernels.qwen38.qsa.topk")
    fake_topk.qwen38_qsa_resolve_cutoff_ties = _fake_cutoff

    fake_sel = types.ModuleType("invariant_kernel.integrations.vllm.qwen3_8.qsa_selection")
    fake_sel.qwen38_qsa_v32_ordered_expand_block_indices = (
        lambda blk, qpos, vis, cr, tk, out: (v32_expand_dtypes.append(qpos.dtype), out)[1]
    )

    monkeypatch.setattr(pk, "_bf16_randn", _empty_bf16)
    for mod in (fake_arch, fake_bwd, fake_contig, fake_cute, fake_ep, fake_qsa, fake_topk, fake_sel):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    res = pk._precompile_qwen38_qsa(torch.device("cpu"), forward_only=False)
    assert res["cutoff_tie_cols"] == [800, 601]
    assert cutoff_cols == [800, 601]
    assert qk_gate_rows == [64, 512]
    assert v32_expand_dtypes == [torch.int64, torch.int32]
    assert bwd_topks == [2048, 2051]
    assert res["bwd_v2_qouter_tiers"] == [2048, 8192]
    assert res["bwd_v2_kv_csr_tiers"] == [1024, 2048, 4096, 8192]
    assert v2_bwd_calls == [
        ("lse_odo", None),
        ("dq_dense", None),
        ("dq_sparse", None),
        ("dkv", None),
        ("convert_dkv", None),
        ("pack_routes", None),
        ("qouter_csr", 2048),
        ("qouter_csr", 8192),
        ("kv_csr", 1024),
        ("kv_csr", 2048),
        ("kv_csr", 4096),
        ("kv_csr", 8192),
    ]
    assert compact_compile_cfgs == [(6, 16), (12, 8)]
    assert (6, 16, False) in classify_compile_cfgs and (6, 20, True) in classify_compile_cfgs
    assert (12, 8, False) in classify_compile_cfgs and (12, 8, True) in classify_compile_cfgs
    assert (12, False, True, False, True) in sparse_compile_cfgs
    assert ep_stream_flags == [False, True]
    assert (6, 20, True, True, False) in fwd_compile_cfgs
    assert (6, 16, True, False, False) in fwd_compile_cfgs
    assert (12, 8, False, False, True) in fwd_compile_cfgs
    assert set(score_cfgs) == {(1, 1), (4, 1), (4, 2), (4, 8), (16, 1), (16, 2), (16, 8)}

    # BLNHC paged decode (standard + warp-MMA rows=192) and prefill (rows=256 & 2056) with valid_count & gate.
    assert any(c["rows"] == 192 and c["idx_cols"] == 2052 and c["has_gate"] is True for c in blnhc_calls)
    assert any(c["rows"] == 192 and c["idx_cols"] == 2052 and c["has_gate"] is False for c in blnhc_calls)
    assert any(c["rows"] == 256 and c["num_reqs"] == 2 and c["has_gate"] is True for c in blnhc_calls)
    assert any(c["rows"] == 2056 and c["num_reqs"] == 2 and c["has_gate"] is True for c in blnhc_calls)

    bwd_topks.clear()
    v2_bwd_calls.clear()
    fwd_res = pk._precompile_qwen38_qsa(torch.device("cpu"), forward_only=True)
    assert fwd_res["bwd_max_topks"] == []
    assert fwd_res["bwd_v2_qouter_tiers"] == []
    assert fwd_res["bwd_v2_kv_csr_tiers"] == []
    assert bwd_topks == []
    assert v2_bwd_calls == []


def test_precompile_gdn_warms_sm100_causal_conv1d_aot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect
    import types

    import torch

    fwd_calls: list[tuple[int, bool, str | None]] = []
    bwd_calls: list[tuple[int, bool, torch.dtype, str | None]] = []

    def _fake_conv_fwd(x, weight, bias, *, cu_seqlens, activation="silu"):
        del weight, cu_seqlens
        fwd_calls.append((int(x.shape[1]), bias is not None, activation))
        return torch.empty_like(x)

    def _fake_conv_bwd(dy, x, weight, bias, *, cu_seqlens, activation="silu"):
        del dy, cu_seqlens
        bwd_calls.append((int(x.shape[1]), bias is not None, weight.dtype, activation))
        return torch.empty_like(x), torch.empty_like(weight), (torch.empty_like(bias) if bias is not None else None)

    fake_conv = types.ModuleType("invariant_kernel.kernels.gdn.causal_conv1d_sm100")
    fake_conv.sm100_causal_conv1d_fwd = _fake_conv_fwd
    fake_conv.sm100_causal_conv1d_bwd = _fake_conv_bwd
    monkeypatch.setattr(pk, "_bf16_randn", _empty_bf16)
    monkeypatch.setitem(sys.modules, fake_conv.__name__, fake_conv)

    # Confirm both Qwen3.5 and Qwen3.8 GDN precompile suites invoke _warm_sm100_causal_conv1d.
    assert "_warm_sm100_causal_conv1d" in inspect.getsource(pk._precompile_qwen35_gdn)
    assert "_warm_sm100_causal_conv1d" in inspect.getsource(pk._precompile_qwen38_gdn)

    # Full forward + backward warmup for Qwen3.5 (D=8192) and Qwen3.8 (D=10240).
    res_q35 = pk._warm_sm100_causal_conv1d(torch.device("cpu"), 8192, forward_only=False)
    res_q38 = pk._warm_sm100_causal_conv1d(torch.device("cpu"), 10240, forward_only=False)
    assert res_q35 == {
        "conv_d": 8192,
        "fwd_has_bias": [False, True],
        "bwd_variants": [[False, False], [False, True], [True, False], [True, True]],
    }
    assert res_q38["conv_d"] == 10240
    assert fwd_calls == [
        (8192, False, "silu"),
        (8192, True, "silu"),
        (10240, False, "silu"),
        (10240, True, "silu"),
    ]
    assert bwd_calls == [
        (8192, False, torch.bfloat16, "silu"),
        (8192, False, torch.float32, "silu"),
        (8192, True, torch.bfloat16, "silu"),
        (8192, True, torch.float32, "silu"),
        (10240, False, torch.bfloat16, "silu"),
        (10240, False, torch.float32, "silu"),
        (10240, True, torch.bfloat16, "silu"),
        (10240, True, torch.float32, "silu"),
    ]

    # forward_only=True skips backward AOT compilation.
    fwd_calls.clear()
    bwd_calls.clear()
    res_fwd = pk._warm_sm100_causal_conv1d(torch.device("cpu"), 8192, forward_only=True)
    assert res_fwd == {"conv_d": 8192, "fwd_has_bias": [False, True], "bwd_variants": []}
    assert fwd_calls == [(8192, False, "silu"), (8192, True, "silu")]
    assert bwd_calls == []


def test_precompile_inkling2_attention_bwd_delegates_exclusively_to_otf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-1 materialized CuTe bwd was deleted; precompile_inkling2_attention_bwd_cute warms OTF only."""
    from invariant_kernel.kernels.inkling2 import attention_bwd_cute_sm100 as bwd_mod

    assert not hasattr(bwd_mod, "Inkling2BwdDQSm100")
    assert not hasattr(bwd_mod, "Inkling2BwdDKVSm100")

    otf_calls: list[tuple[object, bool]] = []

    def _fake_otf(device=None, *, use_aot_cache: bool = True) -> dict[str, int]:
        otf_calls.append((device, use_aot_cache))
        return {"bwd_dq_otf": 4, "bwd_dkv_otf": 4, "bwd_drel_proj_reduce": 1}

    monkeypatch.setattr(bwd_mod, "precompile_inkling2_attention_bwd_otf_cute", _fake_otf)

    res = bwd_mod.precompile_inkling2_attention_bwd_cute(include_otf_rel=True, use_aot_cache=False)
    assert res == {"bwd_dq_otf": 4, "bwd_dkv_otf": 4, "bwd_drel_proj_reduce": 1}
    assert "bwd_dq" not in res and "bwd_dkv" not in res
    assert otf_calls == [(None, False)]

    otf_calls.clear()
    res_no_otf = bwd_mod.precompile_inkling2_attention_bwd_cute(include_otf_rel=False)
    assert res_no_otf == {}
    assert otf_calls == []

