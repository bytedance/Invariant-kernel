# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Anti-regression tests for Qwen4-35B / Qwen3.5 / Qwen3.8 ViT 0-ULP parity on wide grids.

Guards the exact root cause localized from the 2026-12-05 Qwen4-35B-A3B Geo3K 100-step
RL run (rows 971, 1280, 1959, 1981 of ``geo3k/train.parquet``, image size ``1604x440``,
``grid_thw=[[1, 28, 100]]``):
- vLLM's ``register_training_aligned_rope()`` patches ``RotaryEmbeddingBase._compute_inv_freq``
  globally to compute ``inv_freq`` on CPU in FP32 and then evaluates ``cos``/``sin`` on
  CUDA in FP32 before casting to BF16.
- Previously, ``invariant_vision.py`` computed ``inv_freq`` on CUDA (1 FP32 ULP drift at
  ``inv_freq[1]``, flipping BF16 ``cos`` starting at grid position ``76`` and ``87`` —
  affecting every image with ``max(H, W) > 76`` such as ``1604x440`` ``W=100``), while
  ``refresh_veomni_vision_cache`` computed both ``inv_freq`` and ``cos``/``sin`` on CPU
  (1-bit trig drift at position ``1052``).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch


def _require_sm100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100 CUDA required")


def test_vision_cos_sin_cache_uses_cpu_fp32_inv_freq_and_tracks_compute_device() -> None:
    from invariant_kernel.integrations.transformers.qwen3_5.invariant_vision import (
        build_qwen_vllm_vision_cos_sin_cache,
        ensure_qwen_vllm_vision_cos_sin_cache,
    )
    from invariant_kernel.integrations.veomni._common import (
        refresh_veomni_vision_cache,
    )

    rotary_dim = (1152 // 16) // 2  # 36
    cache_cpu = build_qwen_vllm_vision_cos_sin_cache(
        rotary_dim, device="cpu", max_position=8192
    )
    assert cache_cpu.shape == (8192, 36)
    assert cache_cpu.dtype is torch.bfloat16
    assert cache_cpu.device.type == "cpu"

    # Reference CPU FP32 inv_freq matching vLLM _training_aligned_base_inv_freq.
    inv_cpu = 1.0 / (
        10000.0
        ** (torch.arange(0, rotary_dim, 2, dtype=torch.int64).to(dtype=torch.float32) / rotary_dim)
    )
    assert inv_cpu[1].view(torch.int32).item() == 0x3F1977CC
    pos = torch.arange(8192, dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", pos, inv_cpu)
    expected = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.bfloat16)
    assert torch.equal(cache_cpu.view(torch.int16), expected.view(torch.int16))

    # Exact BF16 values at positions 76 & 87 (where CUDA powf inv_freq[1]=0x3f1977cd drifted).
    assert cache_cpu[76, 1].item() == pytest.approx(-0.0076904296875, abs=0.0)
    assert cache_cpu[87, 1].item() == pytest.approx(-0.3125, abs=0.0)

    # Meta -> CPU materialization via ensure & refresh_veomni_vision_cache.
    class _FakeVisual(torch.nn.Module):
        def __init__(self, device: str) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=1152, num_heads=16)
            self.pos_embed = torch.nn.Embedding(2304, 1152, device=device, dtype=torch.bfloat16)
            self._qwen35_vllm_vision_frontend = True

    class _FakeRoot(torch.nn.Module):
        def __init__(self, device: str) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.visual = _FakeVisual(device)

    meta_root = _FakeRoot("meta")
    ensure_qwen_vllm_vision_cos_sin_cache(meta_root.model.visual)
    assert meta_root.model.visual._qwen35_vllm_cos_sin_cache.is_meta
    assert meta_root.model.visual._qwen35_vllm_cos_sin_cache_compute_device == "meta"

    refresh_veomni_vision_cache(meta_root)
    mat_cache = meta_root.model.visual._qwen35_vllm_cos_sin_cache
    assert not mat_cache.is_meta
    assert mat_cache.device.type == "cpu"
    assert mat_cache.dtype is torch.bfloat16
    assert meta_root.model.visual._qwen35_vllm_cos_sin_cache_compute_device == "cpu"
    assert torch.equal(mat_cache.view(torch.int16), cache_cpu.view(torch.int16))
    assert "model.visual._qwen35_vllm_cos_sin_cache" not in meta_root.state_dict()


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.vllm
def test_vision_cos_sin_cache_matches_vllm_training_aligned_rope_all_8192_positions() -> None:
    _require_sm100()
    pytest.importorskip("vllm")

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    from invariant_kernel.integrations.transformers.qwen3_5.invariant_vision import (
        build_qwen_vllm_vision_cos_sin_cache,
        ensure_qwen_vllm_vision_cos_sin_cache,
    )
    from invariant_kernel.integrations.veomni._common import (
        refresh_veomni_vision_cache,
    )
    from invariant_kernel.integrations.vllm.rope_alignment import (
        register_training_aligned_rope,
    )

    register_training_aligned_rope()

    head_dim = 1152 // 16  # 72
    rotary_dim = head_dim // 2  # 36
    device = torch.device("cuda:0")

    with set_current_vllm_config(VllmConfig()):
        with torch.device(device):
            vllm_rope = RotaryEmbedding(
                head_size=head_dim,
                rotary_dim=rotary_dim,
                max_position_embeddings=8192,
                base=10000.0,
                is_neox_style=True,
                dtype=torch.bfloat16,
            )
    vllm_cache = vllm_rope.cos_sin_cache
    hf_cache = build_qwen_vllm_vision_cos_sin_cache(
        rotary_dim, device=device, max_position=8192, dtype=torch.bfloat16
    )

    diff_bits = (vllm_cache.view(torch.int16) != hf_cache.view(torch.int16)).sum().item()
    assert diff_bits == 0, f"Expected 0 differing BF16 bits across 0..8191, got {diff_bits}"

    # Verify CPU -> CUDA migration rebuilds on CUDA so pos=1052 also matches bit-for-bit.
    class _FakeVisual(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=1152, num_heads=16)
            self.pos_embed = torch.nn.Embedding(2304, 1152, dtype=torch.bfloat16)
            self._qwen35_vllm_vision_frontend = True

    class _FakeRoot(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.visual = _FakeVisual()

    root = _FakeRoot()
    ensure_qwen_vllm_vision_cos_sin_cache(root.model.visual)
    assert root.model.visual._qwen35_vllm_cos_sin_cache_compute_device == "cpu"
    root.to(device=device)
    refresh_veomni_vision_cache(root)
    assert root.model.visual._qwen35_vllm_cos_sin_cache_compute_device == "cuda"
    migrated = root.model.visual._qwen35_vllm_cos_sin_cache
    assert (vllm_cache.view(torch.int16) != migrated.view(torch.int16)).sum().item() == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.vllm
def test_qwen4_vision_hf_vs_vllm_0ulp_on_1604x440_grid_and_pos1052() -> None:
    _require_sm100()
    pytest.importorskip("vllm")
    pytest.importorskip("transformers")

    # Run in an isolated child process because vLLM's ``init_batch_invariance()``
    # permanently overrides PyTorch global dispatchers (``aten::_log_softmax``,
    # ``aten::mm``, etc.) for the remainder of the process.
    script = textwrap.dedent(
        """
        import socket
        import torch
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.distributed import parallel_state
        from vllm.model_executor.determinism.batch_invariant import init_batch_invariance
        from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

        from invariant_kernel.integrations.transformers.qwen3_8.vision import (
            install_qwen4_vision_hf_forward,
        )
        from invariant_kernel.integrations.vllm.rope_alignment import (
            register_training_aligned_rope,
        )
        from invariant_kernel.kernels.qwen38.spec import QWEN4_35B_A3B_SPEC

        init_batch_invariance()
        register_training_aligned_rope()

        device = torch.device("cuda:0")
        vis_cfg = Qwen4ExpVisionConfig(
            depth=2,
            hidden_size=1152,
            intermediate_size=4304,
            num_heads=16,
            out_hidden_size=2048,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=2304,
            deepstack_visual_indexes=[],
            hidden_act="gelu_pytorch_tanh",
        )

        torch.manual_seed(0)
        hf_vis = Qwen4ExpVisionModel._from_config(vis_cfg).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            for p in hf_vis.parameters():
                p.normal_(mean=0.0, std=0.02)

        class _Wrap(torch.nn.Module):
            def __init__(self, visual: torch.nn.Module) -> None:
                super().__init__()
                self.model = torch.nn.Module()
                self.model.visual = visual

        install_qwen4_vision_hf_forward(
            _Wrap(hf_vis), spec=QWEN4_35B_A3B_SPEC, tp_size=1, strict=False
        )

        try:
            prev_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with set_current_vllm_config(VllmConfig()):
                    if not parallel_state.model_parallel_is_initialized():
                        with socket.socket() as sock:
                            sock.bind(("127.0.0.1", 0))
                            port = sock.getsockname()[1]
                        parallel_state.init_distributed_environment(
                            world_size=1,
                            rank=0,
                            distributed_init_method=f"tcp://127.0.0.1:{port}",
                            local_rank=0,
                        )
                        parallel_state.initialize_model_parallel(
                            tensor_model_parallel_size=1,
                            pipeline_model_parallel_size=1,
                        )
                    with torch.device(device):
                        vllm_vis = Qwen3_VisionTransformer(
                            vis_cfg,
                            norm_eps=1e-6,
                            quant_config=None,
                            input_norm=None,
                            prefix="visual",
                        )
                    vllm_vis.load_weights([(k, v.detach()) for k, v in hf_vis.state_dict().items()])
            finally:
                torch.set_default_dtype(prev_dtype)

            hf_vis.eval()
            vllm_vis.eval()

            gen = torch.Generator(device=device).manual_seed(123)
            test_cases = [
                ("geo3k_1604x440_single", [[1, 28, 100]]),
                ("geo3k_1604x440_packed", [[1, 16, 16], [1, 28, 100]]),
                ("wide_pos1052_crossing", [[1, 2, 1060]]),
            ]
            with torch.no_grad():
                for name, grids in test_cases:
                    total_patches = sum(t * h * w for t, h, w in grids)
                    pv = torch.randn((total_patches, 1536), device=device, dtype=torch.float32, generator=gen)
                    grid_t = torch.tensor(grids, device=device, dtype=torch.long)
                    out_hf = hf_vis(pv, grid_thw=grid_t).pooler_output.contiguous()
                    out_vllm = vllm_vis(pv, grid_thw=grid_t).contiguous()
                    diff_bits = (out_hf.view(torch.int16) != out_vllm.view(torch.int16)).sum().item()
                    assert diff_bits == 0, (
                        f"{name}: HF vs vLLM ViT diff_bits={diff_bits}, "
                        f"max_diff={(out_hf.float() - out_vllm.float()).abs().max().item():.3e}"
                    )
        finally:
            parallel_state.destroy_model_parallel()
            parallel_state.destroy_distributed_environment()
        """
    )
    env = os.environ.copy()
    env["VLLM_BATCH_INVARIANT"] = "1"
    subprocess.run([sys.executable, "-c", script], env=env, check=True)
