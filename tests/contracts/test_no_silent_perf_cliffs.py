# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU anti-regression contracts blocking silent performance & 0-ULP regime cliffs.

Runs strictly on CPU in < 2 seconds with zero skips under ``pytest --contract``:
1. All 8 registered models (Gemma-4-26B-A4B, Qwen3.5-35B-A3B, Qwen4-35B-A3B,
   Qwen3.5-122B-A10B, Qwen3.8-180B, Inkling-2-Small-594B, DeepSeek-V4.1-749B,
   GLM-5.3-744B) stay on EP streaming ``save_x_uniq``, bounded ``fc1_save``
   (``>= 1.5x`` skew margin), smooth ``pingpong``, and host-sync-free
   ``_resolve_fp8_bwd_t_pad_cap_override`` across real SFT & RL operating points.
2. FSDP2 prefix-greedy dense-unsharded budgeting, colocated-RL opt-out
   (``keep_dense_unsharded_after_forward=False``), sub-batched coalesced offload
   AllGather (``> 64 MiB`` layers), and HBM-derived ``tp_tree`` chunk sizing
   cover all registered models without silent fast-path drops.
3. Model-registry completeness for ``sm100_selected`` split-tile vocab configs,
   ``SM100_RMS_NORM_WIDTHS``, and Decision-0011 / acyclicity on
   ``kernels/common/degradation.py`` (with explicit tracked TODO allowlists for
   remaining deferred items P0-3/P2-4; P0-1/P0-2/P1-2 resolved in Wave-2).
4. Static AST scan over ``src/invariant_kernel/kernels/`` blocking any newly
   introduced un-reshaped Triton 2D/3D ``tl.sum``/``tl.reduce`` forward kernel
   whose host dispatcher varies ``BLOCK_R``/``BLOCK_M``/``TILE_H_Q`` or
   ``num_warps`` across runtime batch regimes.
5. One-shot structured degradation telemetry (``kernels/common/degradation.py``)
   and ``tools/bench_veomni_train_standalone.py`` JSON / Markdown /
   ``--fail-on-anomalies`` integration.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.distributed.fsdp import FSDPModule

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_files,
    parse_ast_cached,
    read_text_cached,
)

_MIB = 1024 ** 2
_GIB = 1024 ** 3
_B200_HBM = int(178.35 * _GIB)
_H200_HBM = 141 * _GIB
_H100_HBM = 80 * _GIB

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
KERNELS_ROOT = SRC_ROOT / "kernels"


@dataclass(frozen=True)
class ModelOperatingSpec:
    name: str
    hidden: int
    inter: int
    num_experts: int
    top_k: int
    vocab_size: int
    uses_sm100_selected: bool
    norm_widths: tuple[int, ...]
    sft_points: tuple[tuple[int, int], ...]  # (tokens_per_gpu, ep_size)
    rl_points: tuple[tuple[int, int], ...]  # (tokens_per_gpu, ep_size)


MODEL_OPERATING_MATRIX: tuple[ModelOperatingSpec, ...] = (
    ModelOperatingSpec(
        name="gemma4_26b_a4b",
        hidden=2816,
        inter=704,
        num_experts=128,
        top_k=8,
        vocab_size=262_144,
        uses_sm100_selected=False,
        norm_widths=(256, 512, 2816),
        sft_points=((32768, 4), (32768, 8), (65536, 8), (131072, 8)),
        rl_points=((8192, 4), (16384, 4), (32768, 8)),
    ),
    ModelOperatingSpec(
        name="qwen35_35b_a3b",
        hidden=2048,
        inter=512,
        num_experts=256,
        top_k=8,
        vocab_size=248_320,
        uses_sm100_selected=True,
        norm_widths=(256, 2048),
        sft_points=((32768, 4), (32768, 8), (65536, 8), (131072, 8)),
        rl_points=((8192, 4), (16384, 8), (32768, 8)),
    ),
    ModelOperatingSpec(
        name="qwen4_35b_a3b",
        hidden=2048,
        inter=512,
        num_experts=256,
        top_k=8,
        vocab_size=248_320,
        uses_sm100_selected=True,
        norm_widths=(256, 2048),
        sft_points=((32768, 4), (32768, 8), (65536, 8), (131072, 8)),
        rl_points=((8192, 4), (16384, 8), (32768, 8)),
    ),
    ModelOperatingSpec(
        name="qwen35_122b_a10b",
        hidden=3072,
        inter=1024,
        num_experts=256,
        top_k=8,
        vocab_size=248_320,
        uses_sm100_selected=True,
        norm_widths=(256, 3072),
        sft_points=((32768, 4), (32768, 8), (65536, 8), (131072, 8)),
        rl_points=((8192, 4), (16384, 8), (32768, 8)),
    ),
    ModelOperatingSpec(
        name="qwen38_180b",
        hidden=2560,
        inter=1024,
        num_experts=512,
        top_k=10,
        vocab_size=248_320,
        uses_sm100_selected=True,
        norm_widths=(256, 2560),
        sft_points=((32768, 4), (32768, 8), (65536, 8), (131072, 8)),
        rl_points=((8192, 4), (16384, 8), (32768, 8)),
    ),
    ModelOperatingSpec(
        name="inkling2_small_594b",
        hidden=4608,
        inter=2304,
        num_experts=384,
        top_k=8,
        vocab_size=200_058,
        uses_sm100_selected=True,
        norm_widths=(128, 4608),
        sft_points=((32768, 4), (49152, 8), (65536, 8), (131072, 8)),
        rl_points=((8192, 4), (16384, 8), (32768, 8)),
    ),
    ModelOperatingSpec(
        name="deepseek_v41_749b",
        hidden=5120,
        inter=2048,
        num_experts=384,
        top_k=6,
        vocab_size=129_280,
        uses_sm100_selected=True,
        norm_widths=(128, 512, 1280, 5120),
        sft_points=((32768, 4), (49152, 8), (65536, 8), (131072, 8)),
        rl_points=((8192, 4), (16384, 8), (32768, 8), (65536, 8)),
    ),
    ModelOperatingSpec(
        name="glm53_744b",
        hidden=6144,
        inter=2048,
        num_experts=256,
        top_k=8,
        vocab_size=154_880,
        uses_sm100_selected=True,
        norm_widths=(128, 512, 2048, 6144),
        sft_points=((32768, 4), (49152, 8), (65536, 8), (131072, 8)),
        rl_points=((8192, 4), (16384, 8), (32768, 8), (81920, 8)),
    ),
)

# ---------------------------------------------------------------------------
# 1. EP Operating Points Stay on Fast Path (P1-1, P1-3, P1-4, P1-10)
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_ep_operating_points_stay_on_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every registered model stays on EP save_x_uniq, >=1.5x fc1_save, smooth pingpong, and sync-free bwd_meta."""
    from invariant_kernel.kernels.common.moe import ep_all2all

    # 1a. Byte-budget save_x_uniq covers ALL 8 models at SFT 131K x EP=4/8 (+1 token!) on B200 & H200.
    for spec in MODEL_OPERATING_MATRIX:
        for hbm_name, hbm_bytes in (("B200", _B200_HBM), ("H200", _H200_HBM)):
            for tpg, ep in (*spec.sft_points, *spec.rl_points):
                m_total = tpg * ep
                cap_fp8 = ep_all2all._effective_stream_max_save_uniq_tokens(
                    fp8_w8a8=True,
                    fp8_backward=True,
                    top_k=spec.top_k,
                    hidden=spec.hidden,
                    ep_size=ep,
                    total_memory_bytes=hbm_bytes,
                )
                assert cap_fp8 >= m_total + 1, (
                    f"{spec.name} dropped off FP8 save_x_uniq on {hbm_name} at "
                    f"T={tpg} x EP={ep} (m_total={m_total}): cap={cap_fp8}"
                )
        # BF16/STE on B200 must cover every model's SFT up to 131,072 (+1 token) AND RL points
        # (fixes #403 P1-4 cliff where glm5/inkling2/deepseek_v41 dropped off BF16 save_x_uniq at 83K-119K).
        for tpg, ep in (*spec.sft_points, *spec.rl_points):
            m_total = tpg * ep
            cap_bf16 = ep_all2all._effective_stream_max_save_uniq_tokens(
                fp8_w8a8=False,
                fp8_backward=False,
                top_k=spec.top_k,
                hidden=spec.hidden,
                ep_size=ep,
                total_memory_bytes=_B200_HBM,
            )
            assert cap_bf16 >= m_total + 1, (
                f"{spec.name} dropped off BF16 save_x_uniq on B200 at "
                f"T={tpg} x EP={ep} (m_total={m_total}): cap={cap_bf16}"
            )

    # 1b. Smaller 80 GiB H100 auto-scales wide models down to protect HBM without magic token constants.
    glm5_h100 = ep_all2all._effective_stream_max_save_uniq_tokens(
        fp8_w8a8=True,
        fp8_backward=True,
        top_k=8,
        hidden=6144,
        ep_size=8,
        total_memory_bytes=_H100_HBM,
    )
    glm5_bf16_h100 = ep_all2all._effective_stream_max_save_uniq_tokens(
        fp8_w8a8=False,
        fp8_backward=False,
        top_k=8,
        hidden=6144,
        ep_size=8,
        total_memory_bytes=_H100_HBM,
    )
    q35_h100 = ep_all2all._effective_stream_max_save_uniq_tokens(
        fp8_w8a8=True,
        fp8_backward=True,
        top_k=8,
        hidden=2048,
        ep_size=8,
        total_memory_bytes=_H100_HBM,
    )
    assert glm5_h100 < 131072 * 8
    assert glm5_bf16_h100 < 131072 * 8
    assert q35_h100 >= 131072 * 8

    # 1c. Monkeypatch override on _STREAM_MAX_SAVE_UNIQ_TOKENS retains full precedence for unit tests.
    monkeypatch.setattr(ep_all2all, "_STREAM_MAX_SAVE_UNIQ_TOKENS", 64)
    assert (
        ep_all2all._effective_stream_max_save_uniq_tokens(
            fp8_w8a8=True,
            fp8_backward=True,
            top_k=8,
            hidden=6144,
            ep_size=8,
            total_memory_bytes=_B200_HBM,
        )
        == 64
    )
    monkeypatch.undo()

    # 1d. HBM-derived _compute_fc1_save_cap retains >= 1.5x skew margin at 131K x EP=8 on B200 for all 8 models.
    wave_max_slots = ep_all2all._DEFAULT_STREAM_WAVE_MAX_SLOTS
    for spec in MODEL_OPERATING_MATRIX:
        for tpg, ep in spec.sft_points:
            total_slots = tpg * ep * spec.top_k
            num_waves = max(1, (total_slots + wave_max_slots - 1) // wave_max_slots)
            wave_slots = (total_slots + num_waves - 1) // num_waves
            local_experts = spec.num_experts // ep
            cap = ep_all2all._compute_fc1_save_cap(
                wave_slots,
                local_experts=local_experts,
                ep_size=ep,
                inter=spec.inter,
                num_waves=num_waves,
                total_memory_bytes=_B200_HBM,
            )
            est_local = (wave_slots + ep - 1) // ep
            need_1p5x = min(
                ep_all2all._fp8_padded_rows_bound(wave_slots, local_experts, 128),
                ep_all2all._fp8_padded_rows_bound((est_local * 3) // 2, local_experts, 128),
            )
            assert cap >= need_1p5x, (
                f"{spec.name} fc1_save_cap fell below 1.5x skew margin on B200 at "
                f"T={tpg} x EP={ep} (waves={num_waves}): cap={cap} < need_1p5x={need_1p5x}"
            )

        # 1d-ii. Shallow 4L FP8 sweeps (e.g. ~140 GiB free HBM on B200) must scale fc1_save_cap
        # smoothly from 131K -> 262K -> 327K instead of collapsing to 0 (100% GEMM1 recompute).
        for tpg_shallow in (131072, 262144, 327680):
            ep_sh = 8
            total_slots_sh = tpg_shallow * ep_sh * spec.top_k
            num_waves_sh = max(1, (total_slots_sh + wave_max_slots - 1) // wave_max_slots)
            wave_slots_sh = (total_slots_sh + num_waves_sh - 1) // num_waves_sh
            local_experts_sh = spec.num_experts // ep_sh
            cap_sh = ep_all2all._compute_fc1_save_cap(
                wave_slots_sh,
                local_experts=local_experts_sh,
                ep_size=ep_sh,
                inter=spec.inter,
                num_waves=num_waves_sh,
                total_memory_bytes=_B200_HBM,
                available_memory_bytes=int(140 * _GIB),
            )
            est_loc_sh = (wave_slots_sh + ep_sh - 1) // ep_sh
            need_1p5x_sh = min(
                ep_all2all._fp8_padded_rows_bound(wave_slots_sh, local_experts_sh, 128),
                ep_all2all._fp8_padded_rows_bound((est_loc_sh * 3) // 2, local_experts_sh, 128),
            )
            assert cap_sh >= need_1p5x_sh, (
                f"{spec.name} shallow 4L FP8 fc1_save_cap collapsed at T={tpg_shallow} x EP={ep_sh} "
                f"(waves={num_waves_sh}, avail=140 GiB): cap={cap_sh} < need_1p5x={need_1p5x_sh}"
            )

    # 1d-iii. Symmetric fc1_save_disabled_or_tight telemetry across BOTH overlap AND sync wave paths.
    from invariant_kernel.kernels.common import degradation as deg_mod

    deg_mod.reset_degradations()
    try:
        for wave_path in ("overlap", "sync"):
            deg_mod.reset_degradations()
            emitted_tight = ep_all2all._maybe_record_fc1_save_degradation(
                0,
                n_recv_slot_buf=1048576,
                local_experts=32,
                ep_size=8,
                inter=2048,
                num_waves=13,
                path=wave_path,
            )
            assert emitted_tight is True
            snap_fc1 = deg_mod.snapshot_degradations()
            assert len(snap_fc1) == 1
            assert snap_fc1[0]["full_code"] == "ep/fc1_save_disabled_or_tight"
            assert snap_fc1[0]["severity"] == "warning"
            assert snap_fc1[0]["metadata"]["path"] == wave_path

            deg_mod.reset_degradations()
            emitted_ok = ep_all2all._maybe_record_fc1_save_degradation(
                266240,
                n_recv_slot_buf=1048576,
                local_experts=32,
                ep_size=8,
                inter=2048,
                num_waves=8,
                path=wave_path,
            )
            assert emitted_ok is False
            assert deg_mod.snapshot_degradations() == []
    finally:
        deg_mod.reset_degradations()

    ep_tree = parse_ast_cached(Path(ep_all2all.__file__))
    p2p_fwd_fn = next(
        n
        for n in ast.walk(ep_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_p2p_stream_forward_waves"
    )
    fc1_deg_paths: set[str] = set()
    for node in ast.walk(p2p_fwd_fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_maybe_record_fc1_save_degradation"
        ):
            for kw in node.keywords:
                if kw.arg == "path" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    fc1_deg_paths.add(kw.value.value)
    assert fc1_deg_paths == {"overlap", "sync"}, (
        f"_p2p_stream_forward_waves must emit fc1_save degradation symmetrically on both "
        f"overlap and sync paths; found {sorted(fc1_deg_paths)}"
    )

    # 1d-iv. Non-reentrant checkpoint side-channel delivers dynamic Pass-2 fc1_save without CheckpointError.
    from invariant_kernel.kernels.common.checkpoint_frame import active_checkpoint_frame

    class _SideChannelCkptTestFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
            mode, frame = active_checkpoint_frame()
            if mode == 1 and frame is not None:
                ctx._ep_fc1_side_box = ep_all2all._ep_ckpt_fc1_register_pass1(
                    frame, num_waves=1
                )
            elif mode == 2 and frame is not None:
                # Dynamically sized tensor in Pass 2 (not saved in Pass 1 at all!)
                delivered = ep_all2all._ep_ckpt_fc1_deliver_pass2(
                    frame, [torch.full((7, 4), 3.0)]
                )
                assert delivered is True
            ctx.save_for_backward(x * 1.0)
            return x * 2.0

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
            (_x,) = ctx.saved_tensors
            payload = ep_all2all._ep_ckpt_fc1_consume_backward(
                getattr(ctx, "_ep_fc1_side_box", None), expected_waves=1
            )
            assert payload is not None and len(payload) == 1 and payload[0] is not None
            assert tuple(payload[0].shape) == (7, 4)
            return grad_out * 2.0

    x_ck = torch.randn(4, requires_grad=True)
    y_ck = torch.utils.checkpoint.checkpoint(
        lambda t: _SideChannelCkptTestFn.apply(t), x_ck, use_reentrant=False
    )
    y_ck.sum().backward()
    assert x_ck.grad is not None and torch.allclose(x_ck.grad, torch.full_like(x_ck, 2.0))

    # 1e. _should_use_pingpong_sorted_out has smooth monotone wave budget (no harsh 4->5 cliff).
    # Verify a Qwen3.8-like pool (6.0 GiB, H=2560, I=1024) at w=5 stays enabled on B200 (6.28 GiB budget).
    rows_6gib = int((6.0 * _GIB) // (2560 * 2))
    assert ep_all2all._should_use_pingpong_sorted_out(
        None,
        num_waves=5,
        recompute_skip_output=False,
        use_remote_leaf_combine=False,
        fp8_w8a8=True,
        max_sorted_out_rows=rows_6gib,
        hidden=2560,
        inter=1024,
        total_memory_bytes=_B200_HBM,
    )

    # 1f. P1-4: _resolve_fp8_bwd_t_pad_cap_override handles all fwd_align in {16, 32, 64, 128}
    #     WITHOUT touching recv_totals (zero CUDA host sync!).
    class _ForbiddenSyncTensor:
        def numel(self) -> int:
            return 2

        def __getitem__(self, _idx: int) -> Any:
            raise AssertionError("Blocking recv_totals[1].item() host sync must not execute when end_row is known")

    for align in (16, 32, 64, 128):
        local_e = 256 if align == 64 else 48
        # Simulate exact expert distribution where end_row_fwd = sum_e align_up(c_e, align).
        counts = [17] * min(local_e, 10) + [0] * max(0, local_e - 10)
        end_row_fwd = sum(((c + align - 1) // align) * align for c in counts if c > 0)
        true_bwd_rows = sum(((c + 127) // 128) * 128 for c in counts if c > 0)
        n_slot_buf = 65536
        bound = ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
            end_row_fwd,
            is_capturing=False,
            actual_recv_slot=-1,
            recv_totals=_ForbiddenSyncTensor(),  # type: ignore[arg-type]
            local_experts=local_e,
            n_recv_slot_buf=n_slot_buf,
            fwd_align=align,
        )
        assert bound is not None and bound % 128 == 0
        assert bound >= true_bwd_rows, (
            f"Unsound t_pad bound for fwd_align={align}: bound={bound} < true_bwd={true_bwd_rows}"
        )
        assert bound <= ep_all2all._fp8_padded_rows_bound(n_slot_buf, local_e, 128)


# ---------------------------------------------------------------------------
# 2. FSDP2 Dense-Unsharded, Colocated RL Opt-Out, Coalesced AG & TP-Tree (P0-5, P1-5, P1-6)
# ---------------------------------------------------------------------------


class _StubFsdpParam:
    def __init__(self, fqn: str, numel: int) -> None:
        self._param_fqn = fqn
        self._orig_size = torch.Size((numel,))
        self._module_info = type("ModInfo", (), {"param_name": fqn.rsplit(".", 1)[-1], "module": None})()
        self.post_forward_mesh_info: Any = "sharded"


class _StubFsdpGroup:
    def __init__(self, params: list[_StubFsdpParam]) -> None:
        self.fsdp_params = params
        self.mp_policy = type("MP", (), {"param_dtype": torch.bfloat16})()
        self.post_forward_mesh_info: Any = "sharded"
        self.reshard_after_backward = True
        self._reset_sharded_params = False
        self.device = torch.device("cpu")


class _StubLayer(FSDPModule, nn.Module):
    def __new__(cls, *args: Any, **kwargs: Any) -> _StubLayer:
        return object.__new__(cls)

    def __init__(self, groups: list[_StubFsdpGroup]) -> None:
        super().__init__()
        self._groups = groups

    def _get_fsdp_state(self) -> Any:
        return type("State", (), {"_fsdp_param_groups": self._groups})()


class _StubModel(nn.Module):
    def __init__(self, model_type: str, layer_groups: list[list[_StubFsdpGroup]]) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"model_type": model_type})()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_StubLayer(gs) for gs in layer_groups])


@pytest.mark.contract
def test_fsdp2_offload_l2_and_tp_tree_cover_all_models() -> None:
    """Verify prefix-greedy dense-unsharded, colocated RL opt-out, coalesced AG sub-batching, and tp_tree."""
    from invariant_kernel.integrations.veomni import (
        deepseek_v41 as veomni_dsv41,
        fp8_all_gather as fp8_ag,
        fsdp2_cpu_offload_opt as offload_opt,
        glm5 as veomni_glm5,
        inkling2 as veomni_inkling2,
    )
    from invariant_kernel.kernels.common.linear import tp_tree

    mib_bf16 = _MIB // 2

    # 2a. DeepSeek-V4.1 40L (L1=610 MiB, L14=630 MiB, 38x312 MiB = 12.77 GiB):
    #     - On B200 (178.35 GiB): keeps 40/40 layers AND tolerates up to ~890 MiB/layer.
    #     - On H200 (141 GiB, 8%=11.28 GiB): prefix-greedy keeps >= 34/40 (NEVER drops to 0!).
    def _build_dsv41_40l(extra_l14_mib: int = 630) -> _StubModel:
        layers: list[list[_StubFsdpGroup]] = []
        for lid in range(40):
            sz = 610 if lid == 1 else (extra_l14_mib if lid == 14 else 312)
            layers.append([_StubFsdpGroup([_StubFsdpParam(f"model.layers.{lid}.attn.wq_b.weight", sz * mib_bf16)])])
        return _StubModel("deepseek_v41", layers)

    assert (
        fp8_ag._keep_inkling2_dense_layers_unsharded_after_forward(
            _build_dsv41_40l(extra_l14_mib=750),
            total_memory_bytes=_B200_HBM,
        )
        == 40
    )
    kept_h200 = fp8_ag._keep_inkling2_dense_layers_unsharded_after_forward(
        _build_dsv41_40l(),
        total_memory_bytes=_H200_HBM,
    )
    assert 34 <= kept_h200 < 40, f"Expected prefix-greedy retention on H200, got {kept_h200}/40"

    # 2b. Colocated RL post_parallelize hooks MUST disable dense-unsharded alongside gpu_l2_cache=False.
    from invariant_kernel.integrations.veomni import _common as veomni_common

    common_tree = parse_ast_cached(Path(veomni_common.__file__))
    shared_fn = next(
        n
        for n in ast.walk(common_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "run_veomni_fp8_post_parallelize"
    )
    shared_comm_calls = [
        n
        for n in ast.walk(shared_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "configure_glm5_fsdp2_comm_overlap"
    ]
    assert len(shared_comm_calls) == 1, (
        "run_veomni_fp8_post_parallelize must call configure_glm5_fsdp2_comm_overlap once"
    )
    shared_kw_map = {kw.arg: kw.value for kw in shared_comm_calls[0].keywords if kw.arg is not None}
    assert isinstance(shared_kw_map.get("keep_dense_unsharded_after_forward"), ast.Name), (
        "run_veomni_fp8_post_parallelize must forward keep_dense_unsharded_after_forward"
    )

    for mod_obj, fn_name in (
        (veomni_dsv41, "_deepseek_v41_fp8_post_parallelize"),
        (veomni_inkling2, "_inkling2_fp8_post_parallelize"),
        (veomni_glm5, "_glm5_fp8_post_parallelize"),
    ):
        src_path = Path(mod_obj.__file__)
        tree = parse_ast_cached(src_path)
        fn_node = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        comm_calls = [
            n
            for n in ast.walk(fn_node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in ("configure_glm5_fsdp2_comm_overlap", "run_veomni_fp8_post_parallelize")
        ]
        assert len(comm_calls) == 1, (
            f"{fn_name} must call run_veomni_fp8_post_parallelize / configure_glm5_fsdp2_comm_overlap once"
        )
        kw_map = {kw.arg: kw.value for kw in comm_calls[0].keywords if kw.arg is not None}
        assert (
            isinstance(kw_map.get("keep_dense_unsharded_after_forward"), ast.Constant)
            and kw_map["keep_dense_unsharded_after_forward"].value is False
        ), f"Colocated RL {fn_name} must pass keep_dense_unsharded_after_forward=False"

    # 2c. P1-6: Coalesced offload AG sub-batching handles >64 MiB dense layers cleanly.
    #     DSV4.1 L14 at Tier-B FSDP=8 (~78.7 MiB across 18 params) & GLM-5.3 at FSDP=4 (~90 MiB across 16 params).
    dsv41_l14_entries = [(i, None, (4 + (i % 3)) * (_MIB // 2)) for i in range(18)]  # 90 MiB total BF16
    chunks, skipped = offload_opt._partition_coalesced_ag_chunks(
        dsv41_l14_entries, elem_size=2, max_chunk_bytes=64 * _MIB
    )
    assert len(chunks) == 2 and not skipped, f"Expected 2 clean <=64 MiB sub-batches, got {len(chunks)}, skipped={len(skipped)}"
    assert all(c_numel * 2 <= 64 * _MIB for _, c_numel in chunks)
    assert sum(len(c_ent) for c_ent, _ in chunks) == 18

    # Giant individual embed/lm_head shards (>64 MiB each) stay on direct async H2D without coalescing.
    giant_entries = [(0, None, 70 * (_MIB // 2)), (1, None, 70 * (_MIB // 2))]
    g_chunks, g_skipped = offload_opt._partition_coalesced_ag_chunks(
        giant_entries, elem_size=2, max_chunk_bytes=64 * _MIB
    )
    assert g_chunks == [] and len(g_skipped) == 2

    # 2d. P1-5: HBM-derived tp_tree leaf chunk sizing prevents 256/512-row fragmentation on B200 & H100.
    for spec in MODEL_OPERATING_MATRIX:
        chunk_b200 = tp_tree.compute_local_leaf_chunk_rows(
            65536, spec.hidden, leaves_per_rank=8, total_memory_bytes=_B200_HBM
        )
        chunk_h100 = tp_tree.compute_local_leaf_chunk_rows(
            65536, spec.hidden, leaves_per_rank=8, total_memory_bytes=_H100_HBM
        )
        assert chunk_b200 >= 4096, (
            f"{spec.name} (N={spec.hidden}, leaves=8) tp_tree fragmented on B200: chunk_rows={chunk_b200}"
        )
        assert chunk_h100 >= 3072, (
            f"{spec.name} (N={spec.hidden}, leaves=8) tp_tree fragmented on H100: chunk_rows={chunk_h100}"
        )


# ---------------------------------------------------------------------------
# 3. Model-Registry Completeness & Degradation Module Acyclicity / Decision 0011
# ---------------------------------------------------------------------------

# Explicit tracked TODO allowlists for remaining deferred items:
# - P1-2 resolved via sm100_selected._resolve_split_tile_cfg (supports all V > 1024, incl. DSV4.1 V=129,280).
_TRACKED_MISSING_SPLIT_TILE_VOCABS: frozenset[tuple[str, int]] = frozenset()
# - P2-4: Qwen3.5-122B hidden width 3072 missing in SM100_RMS_NORM_WIDTHS.
_TRACKED_MISSING_RMS_NORM_WIDTHS: frozenset[tuple[str, int]] = frozenset(
    {
        ("qwen35_122b_a10b", 3072),
    }
)


@pytest.mark.contract
def test_model_registry_fast_path_completeness_and_degradation_hygiene() -> None:
    """Guard split-tile logprob vocab coverage, RMSNorm width registry, and degradation.py Decision-0011 hygiene."""
    from invariant_kernel.kernels.common import rms_norm
    from invariant_kernel.kernels.common.logprob import sm100_selected

    # 3a. sm100_selected._resolve_split_tile_cfg completeness (bidirectional allowlist).
    missing_vocabs: set[tuple[str, int]] = set()
    for spec in MODEL_OPERATING_MATRIX:
        if spec.uses_sm100_selected and sm100_selected._resolve_split_tile_cfg(spec.vocab_size) is None:
            missing_vocabs.add((spec.name, spec.vocab_size))
    unexpected_vocabs = sorted(missing_vocabs - _TRACKED_MISSING_SPLIT_TILE_VOCABS)
    stale_vocabs = sorted(_TRACKED_MISSING_SPLIT_TILE_VOCABS - missing_vocabs)
    assert not unexpected_vocabs, (
        f"New sm100_selected vocab(s) missing split-tile config (1-CTA fallback cliff): {unexpected_vocabs}"
    )
    assert not stale_vocabs, (
        f"Remove resolved P1-2 entries from _TRACKED_MISSING_SPLIT_TILE_VOCABS: {stale_vocabs}"
    )

    # 3b. SM100_RMS_NORM_WIDTHS completeness (bidirectional allowlist).
    missing_widths: set[tuple[str, int]] = set()
    for spec in MODEL_OPERATING_MATRIX:
        for width in spec.norm_widths:
            if width not in rms_norm.SM100_RMS_NORM_WIDTHS:
                missing_widths.add((spec.name, width))
    unexpected_widths = sorted(missing_widths - _TRACKED_MISSING_RMS_NORM_WIDTHS)
    stale_widths = sorted(_TRACKED_MISSING_RMS_NORM_WIDTHS - missing_widths)
    assert not unexpected_widths, (
        f"New model norm width(s) missing from SM100_RMS_NORM_WIDTHS: {unexpected_widths}"
    )
    assert not stale_widths, (
        f"Remove resolved P2-4 entries from _TRACKED_MISSING_RMS_NORM_WIDTHS: {stale_widths}"
    )

    # 3c. kernels/common/degradation.py obeys Decision 0011 (zero env access) and strict stdlib acyclicity.
    deg_path = KERNELS_ROOT / "common" / "degradation.py"
    deg_tree = parse_ast_cached(deg_path)
    for node in ast.walk(deg_tree):
        if isinstance(node, ast.Attribute) and node.attr in {"environ", "getenv"}:
            raise AssertionError(f"Decision 0011 violation: os.{node.attr} in degradation.py")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("invariant_kernel", "torch")), (
                    f"degradation.py must remain stdlib-only acyclic leaf; found import {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("invariant_kernel", "torch")), (
                f"degradation.py must remain stdlib-only acyclic leaf; found from {node.module}"
            )


# ---------------------------------------------------------------------------
# 4. AST Guard: Triton 2D/3D Reduction Kernels Cannot Introduce Silent Warp-Split Cliffs
# ---------------------------------------------------------------------------

# Closed allowlist of existing dynamic (BLOCK_R/BLOCK_M/TILE_H_Q, num_warps) launches on
# un-reshaped Triton forward kernels with axis>=1 tl.sum/tl.reduce.
# Zero new entries may be added without explicit GPU 0-ULP boundary qualification.
_TRACKED_DYNAMIC_2D_REDUCTION_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        # P0-1 (common/rms_norm.py::_sm100_rms_norm_block_2d_direct) & P0-2
        # (qwen38/qsa/contiguous.py::_qsa_prepare_kernel) resolved in Wave-2.
        # P0-3: BM=16 vs BM=64 regime switch at M=2048 (boundary-tested in test_cliff_kernels_0ulp.py).
        ("deepseek_v41/mhc.py", "_mhc_norm_linear_tmem_splitk_kernel"),
        # Verified geometry-only (depends on model width/head_dim, invariant across batch M/rows) or GPU-qualified:
        ("gdn/gated_norm_stats.py", "_native_gated_rms_rstd_kernel"),
        ("gemma4/swa/triton.py", "_gemma4_swa_producer"),
        ("glm5/router_rope.py", "_glm5_layernorm_fp32_fwd_kernel"),
        ("qwen35/norm_rope.py", "_qwen35_gdn_gated_norm_kernel"),
        ("qwen38/qsa/backward/_forward_lse.py", "_qwen38_qsa_fixed_sparse_contiguous_lse_kernel"),
        ("qwen38/qsa/contiguous.py", "_qwen38_qsa_contiguous_splitk_kernel"),
        ("qwen38/qsa/contiguous.py", "_qwen38_qsa_fixed_sparse_contiguous_kernel"),
        ("qwen38/qsa/qsa.py", "_qwen38_qsa_fake_split_prefill_kernel"),
    }
)

_DYNAMIC_REDUCTION_LAUNCH_KWS: frozenset[str] = frozenset(
    {"num_warps", "BLOCK_R", "BLOCK_M", "TILE_H_Q", "TILE_T_Q", "BLOCK_ROWS"}
)
_EXTERNAL_TILE_KWS: frozenset[str] = frozenset({"TILE_H_Q", "TILE_T_Q"})


def _is_triton_jit(fn: ast.FunctionDef) -> bool:
    return any(
        "triton.jit" in ast.unparse(d) or "triton.autotune" in ast.unparse(d)
        for d in fn.decorator_list
    )


def _is_backward_kernel_name(name: str) -> bool:
    low = name.lower()
    return any(
        tok in low
        for tok in (
            "bwd",
            "backward",
            "_dx",
            "_dw",
            "_dq",
            "_dk",
            "_dv",
            "_grad",
            "_dgate",
            "_dnorm",
            "_dweight",
        )
    )


def _has_axis_ge1_reduction(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr in ("sum", "reduce")
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "tl"
            ):
                if (
                    len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, int)
                    and node.args[1].value >= 1
                ):
                    return True
                for kw in node.keywords:
                    if (
                        kw.arg == "axis"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, int)
                        and kw.value.value >= 1
                    ):
                        return True
    return False


def _has_explicit_reshape(fn: ast.FunctionDef) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "reshape"
        for node in ast.walk(fn)
    )


def _is_dynamic_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return False
    if isinstance(expr, ast.Name) and expr.id.isupper():
        return False
    return True


@pytest.mark.contract
def test_ast_triton_2d_reduction_no_regime_warp_split() -> None:
    """AST guard preventing un-audited dynamic warp/row-tile splits on Triton axis>=1 reductions."""
    cand_kernels: set[str] = set()
    py_files = [
        p
        for p in iter_repo_files(KERNELS_ROOT, "*.py")
        if not p.relative_to(KERNELS_ROOT).as_posix().startswith("gdn/fla/")
    ]
    for path in py_files:
        text = read_text_cached(path)
        if "triton" not in text or ("tl.sum" not in text and "tl.reduce" not in text):
            continue
        tree = parse_ast_cached(path)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.FunctionDef)
                and _is_triton_jit(node)
                and not _is_backward_kernel_name(node.name)
                and _has_axis_ge1_reduction(node)
                and not _has_explicit_reshape(node)
            ):
                cand_kernels.add(node.name)

    observed: set[tuple[str, str]] = set()
    for path in py_files:
        text = read_text_cached(path)
        if "[" not in text:
            continue
        rel = path.relative_to(KERNELS_ROOT).as_posix()
        tree = parse_ast_cached(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                kname = node.func.value.id if isinstance(node.func.value, ast.Name) else None
                if kname is None:
                    continue
                if kname in cand_kernels:
                    if any(
                        kw.arg in _DYNAMIC_REDUCTION_LAUNCH_KWS and _is_dynamic_expr(kw.value)
                        for kw in node.keywords
                    ):
                        observed.add((rel, kname))
                elif any(
                    kw.arg in _EXTERNAL_TILE_KWS and _is_dynamic_expr(kw.value)
                    for kw in node.keywords
                ):
                    observed.add((rel, kname))

    unexpected = sorted(observed - _TRACKED_DYNAMIC_2D_REDUCTION_ALLOWLIST)
    stale = sorted(_TRACKED_DYNAMIC_2D_REDUCTION_ALLOWLIST - observed)
    assert not unexpected, (
        "Un-audited dynamic warp/tile launch on Triton axis>=1 reduction kernel(s) "
        "(use explicit inner-tile reshape or fixed block_r==num_warps to guarantee 0-ULP):\n"
        + "\n".join(f"  - {rel}::{kname}" for rel, kname in unexpected)
    )
    assert not stale, (
        "Remove resolved entries from _TRACKED_DYNAMIC_2D_REDUCTION_ALLOWLIST:\n"
        + "\n".join(f"  - {rel}::{kname}" for rel, kname in stale)
    )


# ---------------------------------------------------------------------------
# 5. One-Shot Structured Degradation Telemetry & Benchmark Anomaly Integration
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_degradation_telemetry_and_bench_anomaly_integration(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify one-shot warning deduplication, live fallback telemetry, and standalone SFT anomaly promotion."""
    import importlib.util

    from invariant_kernel.integrations.veomni import fp8_all_gather as fp8_ag
    from invariant_kernel.kernels.common import degradation as deg_mod
    from invariant_kernel.kernels.common.moe import ep_all2all

    deg_mod.reset_degradations()
    try:
        # 5a. One-shot deduplication & counter increment.
        with caplog.at_level(logging.WARNING, logger=deg_mod.__name__):
            for _ in range(5):
                deg_mod.record_degradation(
                    "ep",
                    "save_x_uniq_disabled",
                    "test synthetic cap hit",
                    bucket="unit_bkt",
                    severity="warning",
                    m_total=12345,
                )
        warn_msgs = [r.message for r in caplog.records if "save_x_uniq_disabled" in r.message]
        assert len(warn_msgs) == 1, f"Expected exact one-shot warning, got {len(warn_msgs)}"
        snap = deg_mod.snapshot_degradations()
        assert len(snap) == 1
        assert snap[0]["full_code"] == "ep/save_x_uniq_disabled"
        assert snap[0]["count"] == 5
        assert snap[0]["metadata"]["m_total"] == 12345

        # 5b. Live degraded fallback code paths emit structured telemetry.
        deg_mod.reset_degradations()
        # (i) EP ping-pong HBM guard -> info telemetry
        assert not ep_all2all._should_use_pingpong_sorted_out(
            None,
            num_waves=4,
            recompute_skip_output=False,
            use_remote_leaf_combine=False,
            fp8_w8a8=True,
            max_sorted_out_rows=1_054_720,
            hidden=6144,
            inter=2048,
            total_memory_bytes=_B200_HBM,
            emit_telemetry=True,
        )
        # (ii) EP backward meta blocking host-sync fallback -> warning telemetry
        rt = torch.tensor([128, 256], dtype=torch.int32)
        assert (
            ep_all2all._resolve_fp8_bwd_t_pad_cap_override(
                None,
                is_capturing=False,
                actual_recv_slot=-1,
                recv_totals=rt,
                local_experts=32,
                n_recv_slot_buf=65536,
            )
            is not None
        )
        # (iii) FSDP2 GPU L2 disabled on 80 GiB GPU -> warning telemetry
        assert fp8_ag._auto_offload_gpu_l2_budget_bytes(None, total_memory_bytes=_H100_HBM) == 0
        # (iv) FSDP2 prefix-greedy partial dense-unsharded on H200 -> warning telemetry
        mib_bf16 = _MIB // 2
        dsv_layers = [
            [_StubFsdpGroup([_StubFsdpParam(f"model.layers.{i}.attn.wq_b.weight", 350 * mib_bf16)])]
            for i in range(40)
        ]
        fp8_ag._keep_inkling2_dense_layers_unsharded_after_forward(
            _StubModel("deepseek_v41", dsv_layers),
            total_memory_bytes=_H200_HBM,
        )

        live_snap = deg_mod.snapshot_degradations()
        codes = {item["full_code"]: item["severity"] for item in live_snap}
        assert codes.get("ep/pingpong_disabled") == "info"
        assert codes.get("ep/bwd_meta_sync_fallback") == "warning"
        assert codes.get("fsdp/gpu_l2_disabled_small_hbm") == "warning"
        assert codes.get("fsdp/dense_unsharded_partial_or_dropped") == "warning"

        # 5c. Standalone SFT benchmark anomaly promotion & Markdown rendering.
        bench_path = REPO_ROOT / "tools" / "bench_veomni_train_standalone.py"
        spec_mod = importlib.util.spec_from_file_location("_bench_sft_cliff_test", bench_path)
        assert spec_mod is not None and spec_mod.loader is not None
        bench = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(bench)

        bd = bench.aggregate_gpu_kernel_breakdown(
            [],
            wall_ms=100.0,
            arm="invariant_veomni_fp8",
            ep_size=8,
            fsdp_size=32,
            world_size=32,
            seq_len=131072,
            tokens_per_gpu=131072,
            degradations=live_snap,
        )
        assert len(bd["degradations"]) == 4
        # Only warning/critical degradations (3 of 4; NOT info pingpong_disabled) promote to anomalies!
        anom_codes = {a["code"] for a in bd["anomalies"] if a.get("kind") == "silent_perf_degradation"}
        assert anom_codes == {
            "ep/bwd_meta_sync_fallback",
            "fsdp/gpu_l2_disabled_small_hbm",
            "fsdp/dense_unsharded_partial_or_dropped",
        }
        plan = bench.build_benchmark_plan(
            bench.build_parser().parse_args(
                [
                    "--model",
                    "inline",
                    "--model-profile",
                    "deepseek_v41",
                    "--arm",
                    "invariant_veomni_fp8",
                    "--nnodes",
                    "4",
                    "--gpus",
                    "0,1,2,3,4,5,6,7",
                    "--fsdp-size",
                    "32",
                    "--ep-sizes",
                    "8",
                    "--tokens-per-gpu",
                    "131072",
                    "--seq-len",
                    "131072",
                    "--profile-breakdown",
                    "--dry-run",
                ]
            ),
            model_config={
                "model_type": "deepseek_v41",
                "hidden_size": 5120,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 1280,
                "kv_lora_rank": 512,
                "vocab_size": 129280,
                "intermediate_size": 12288,
                "moe_intermediate_size": 2048,
                "n_routed_experts": 384,
                "num_experts_per_tok": 6,
                "n_shared_experts": 1,
                "first_k_dense_replace": 1,
            },
        )
        plan["profile_breakdowns"] = [bd]
        plan["degradations"] = live_snap
        assert bench.count_profile_anomalies(plan) == 3
        md = bench.render_markdown_report(plan)
        assert "**Fast-Path Degradations:**" in md
        assert "`ep/bwd_meta_sync_fallback`" in md
        assert "`fsdp/dense_unsharded_partial_or_dropped`" in md
        # Non-profiled report also surfaces top-level degradations in Markdown and anomaly count.
        plan_noprof = dict(plan)
        plan_noprof["profile_breakdowns"] = []
        assert bench.count_profile_anomalies(plan_noprof) == 3
        md_noprof = bench.render_markdown_report(plan_noprof)
        assert "## Fast-Path Degradations" in md_noprof
        assert "`fsdp/gpu_l2_disabled_small_hbm`" in md_noprof
    finally:
        deg_mod.reset_degradations()


# ---------------------------------------------------------------------------
# 6. Anti-Cliff Guards: Indexer >64 Doc Cutoff, FP8 MoE Bwd 3 GiB Cap, vLLM Qwen3.5 Workspace
# ---------------------------------------------------------------------------


def _eval_int_const(node: ast.AST) -> int | None:
    """Evaluate simple integer constant arithmetic AST expressions (e.g. ``3 * (1024 ** 3)``)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.BinOp):
        lv = _eval_int_const(node.left)
        rv = _eval_int_const(node.right)
        if lv is None or rv is None:
            return None
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.Pow) and 0 <= rv <= 40:
            return int(lv ** rv)
        if isinstance(node.op, ast.LShift) and 0 <= rv <= 40:
            return lv << rv
    return None


@pytest.mark.contract
def test_indexer_ep_bwd_and_vllm_workspace_anti_cliff_guards() -> None:
    """Block #403 P1-1 (>64 doc indexer cutoff & .tolist()), P1-4 (3 GiB moe_backward cap), and P0-1 (zero-arg qwen35 workspace)."""
    from invariant_kernel.kernels.common.fp8 import moe_backward
    from invariant_kernel.kernels.deepseek_v41 import indexer as dsv41_indexer
    from invariant_kernel.kernels.glm5 import indexer as glm5_indexer
    from invariant_kernel.kernels.qwen35.attention import qwen35_attention_workspace_bytes

    # 6a. P1-1: Ban cu_seqlens.numel() <= 65 doc-count cutoffs & .tolist() host syncs in contiguous indexers.
    for mod_obj, fn_name in (
        (glm5_indexer, "glm5_indexer_scores_and_topk_contiguous"),
        (dsv41_indexer, "dsv41_indexer_scores_and_topk_contiguous"),
    ):
        idx_path = Path(mod_obj.__file__)
        idx_tree = parse_ast_cached(idx_path)
        fn_node = next(
            n for n in ast.walk(idx_tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        for sub in ast.walk(fn_node):
            # Ban any .tolist() host sync inside contiguous indexer dispatch.
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "tolist":
                raise AssertionError(
                    f"Blocking .tolist() host sync found in {idx_path.name}::{fn_name} line {sub.lineno}"
                )
            # Ban doc-count ceiling cutoffs on cu_seqlens.numel() (e.g. <= 65; allow <= 2 single-doc fast check).
            if isinstance(sub, ast.Compare):
                src_cmp = ast.unparse(sub)
                if "cu_seqlens" in src_cmp and "numel()" in src_cmp:
                    for comp in sub.comparators:
                        val = _eval_int_const(comp)
                        if val is not None and val > 2:
                            raise AssertionError(
                                f"Doc-count cliff cutoff ({src_cmp}) forbidden in "
                                f"{idx_path.name}::{fn_name} line {sub.lineno}"
                            )
        # Verify explicit degradation telemetry exists when max_seqlen_k is omitted on varlen.
        assert any(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id == "record_degradation"
            for sub in ast.walk(fn_node)
        ), f"{idx_path.name}::{fn_name} must emit record_degradation on missing max_seqlen_k fallback"

    # Unit-verify zero-sync slab planners for GLM-5 & DeepSeek-V4.1 across 2x32K and 100+ packed docs (131K).
    short_end_2x32, slabs_2x32, buf_2x32 = glm5_indexer._plan_glm5_contig_slabs(
        65536, 32768, 2048, is_causal_prefix=True, use_sm100_align=True, n_sm=148
    )
    assert short_end_2x32 == 2048
    assert 1 <= len(slabs_2x32) <= 36, f"GLM-5 2x32K launch consolidation regressed: {len(slabs_2x32)} > 36"
    assert buf_2x32 <= glm5_indexer._SCORE_SLAB_MAX_ELEMS
    cur = short_end_2x32
    for q_start, m_cur, stride in slabs_2x32:
        assert q_start == cur and m_cur > 0
        assert stride >= min(32768, q_start + m_cur) and stride % 4 == 0
        assert m_cur * stride <= glm5_indexer._SCORE_SLAB_MAX_ELEMS
        cur += m_cur
    assert cur == 65536

    # 131K packed docs (e.g., 100+ DAPO-Math-17k docs, max_doc_kv=16384): tight prefix + bounded slabs.
    short_131k, slabs_131k, buf_131k = glm5_indexer._plan_glm5_contig_slabs(
        131072, 16384, 2048, is_causal_prefix=True, use_sm100_align=True, n_sm=148
    )
    assert short_131k == 2048 and buf_131k <= glm5_indexer._SCORE_SLAB_MAX_ELEMS
    assert slabs_131k[0][2] < 16384, "Expected tight triangular stride on early causal prefix slab"
    assert sum(m for _, m, _ in slabs_131k) == 131072 - short_131k

    # DeepSeek-V4.1 packed varlen causal prefix peeling & tight slabs.
    dsv_short, dsv_slabs = dsv41_indexer._plan_dsv41_contig_slabs(
        65536,
        65536,
        32768,
        512,
        is_causal_prefix=True,
        can_skip_short=True,
        use_sm100_align=True,
        n_sm=148,
        buf_elems=dsv41_indexer._SCORE_SLAB_MAX_ELEMS,
    )
    assert dsv_short == 512
    assert dsv_slabs[0][3] < 32768, "DeepSeek-V4.1 packed varlen must use tight causal prefix strides"
    assert sum(m for _, m, _, _ in dsv_slabs) == 65536 - dsv_short
    assert all(m * st <= dsv41_indexer._SCORE_SLAB_MAX_ELEMS for _, m, _, st in dsv_slabs)

    # 6b. P1-4: Ban hardcoded 3 GiB byte cap in kernels/common/fp8/moe_backward.py and verify HBM-derived formula + telemetry.
    bwd_path = Path(moe_backward.__file__)
    bwd_tree = parse_ast_cached(bwd_path)
    dedup_fn = next(
        n
        for n in ast.walk(bwd_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "sm100_fp8_moe_backward_dedup"
    )
    for sub in ast.walk(dedup_fn):
        val = _eval_int_const(sub)
        if val == 3 * _GIB:
            raise AssertionError(
                f"Hardcoded 3 GiB cap forbidden in {bwd_path.name}::sm100_fp8_moe_backward_dedup line {sub.lineno}"
            )
    assert any(
        isinstance(sub, ast.Call)
        and isinstance(sub.func, ast.Name)
        and sub.func.id == "record_degradation"
        for sub in ast.walk(dedup_fn)
    ), "sm100_fp8_moe_backward_dedup must emit record_degradation when overlap_x_col_before_dy is disabled"

    cap_h100 = moe_backward._overlap_x_col_max_bytes(total_memory_bytes=_H100_HBM)
    cap_h200 = moe_backward._overlap_x_col_max_bytes(total_memory_bytes=_H200_HBM)
    cap_b200 = moe_backward._overlap_x_col_max_bytes(total_memory_bytes=_B200_HBM)
    assert 0 < cap_h100 < cap_h200 < cap_b200
    # Must exceed 3 GiB on B200 (covering EP=2 528,384 x 6144 = 3.02 GiB & 1.5x skew = 4.52 GiB).
    assert cap_b200 >= 528_384 * 6144
    assert cap_b200 >= int(5.0 * _GIB)

    # 6c. P0-1: Ban zero-arg qwen35_attention_workspace_bytes() in vLLM metadata builders & verify B=512@262K sizing.
    vllm_backends_dir = SRC_ROOT / "integrations" / "vllm" / "backends"
    builder_calls_checked = 0
    for path in iter_repo_files(vllm_backends_dir, "*.py"):
        tree = parse_ast_cached(path)
        for cls_node in ast.walk(tree):
            if not (isinstance(cls_node, ast.ClassDef) and cls_node.name.endswith("MetadataBuilder")):
                continue
            for sub in ast.walk(cls_node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "qwen35_attention_workspace_bytes"
                ):
                    builder_calls_checked += 1
                    kw_names = {kw.arg for kw in sub.keywords if kw.arg is not None}
                    has_batch = ("batch" in kw_names) or (len(sub.args) >= 1)
                    has_kv_cap = ("kv_capacity" in kw_names) or (len(sub.args) >= 2)
                    assert has_batch and has_kv_cap, (
                        f"Zero-arg or under-specified qwen35_attention_workspace_bytes() in "
                        f"{path.name}::{cls_node.name} line {sub.lineno} caps workspace at 3 GiB "
                        f"and crashes B=384/512@262K CUDA Graph capture"
                    )
    assert builder_calls_checked >= 1, "Expected >=1 qwen35_attention_workspace_bytes call in vLLM MetadataBuilder"
    assert qwen35_attention_workspace_bytes(batch=384, kv_capacity=262_144) > 3 * _GIB
    assert qwen35_attention_workspace_bytes(batch=512, kv_capacity=262_144) >= 4_311_744_512
