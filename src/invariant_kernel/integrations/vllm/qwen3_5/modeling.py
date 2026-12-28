# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Single-stream invariant vLLM model for Qwen3.5-35B-A3B.

HF keeps the official split Parameters. Rollout uses native packed attention
QKV after cross-layout arithmetic qualification; other checkpoint Parameters
retain their official shapes. vLLM owns paged KV/state scheduling.
"""

from __future__ import annotations

from collections.abc import Iterable
import re

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import QKVParallelLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.utils import default_unquantized_gemm
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForCausalLMBase,
    Qwen3_5MoeForConditionalGeneration as _NativeQwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeProcessingInfo,
    build_mm_input_norm,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3_VisionTransformer,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import _encode_layer_name
from vllm.v1.attention.backend import AttentionType

from ..backends.qwen35 import Qwen35AttentionBackend
from ..fp8_weights import (
    alloc_fp8_weight_buffers as _alloc_fp8_weight_buffers,
    copy_fp8_slice as _copy_fp8_slice,
    init_dummy_fp8_buffers as _init_dummy_fp8_buffers,
    move_fp8_buffers as _shared_move_fp8_buffers,
    quantize_for_fp8_dst as _quantize_for_fp8_dst,
    register_discardable_weight_attrs as _register_discardable_weight_attrs,
)
from ..gdn_v2_common import (
    assert_v2_model_runner,
    gdn_mamba_state_dtypes,
    get_gdn_mamba_state_spec_pair,
    vllm_config_device as _vllm_config_device,
)
from .operators import (
    qwen35_gated_attention_core,
    qwen35_invariant_add_norm,
    qwen35_invariant_complete_moe,
    qwen35_invariant_fp8_complete_moe_packed,
    qwen35_invariant_fp8_linear,
    qwen35_invariant_gated_norm,
    qwen35_invariant_linear,
    qwen35_invariant_norm,
    qwen35_invariant_cached_rope,
)


def _qwen35_fp8_policy(vllm_config: VllmConfig) -> tuple[bool, bool, bool, bool]:
    """Read typed FP8 W8A8 opt-in policy flags from ``vllm_config.additional_config``."""
    cfg = getattr(vllm_config, "additional_config", None) or {}
    return (
        bool(cfg.get("qwen35_fp8_w8a8", False)),
        bool(cfg.get("qwen35_fp8_use_ue8m0", True)),
        bool(cfg.get("qwen35_fp8_include_gdn", False)),
        bool(cfg.get("qwen35_fp8_include_lm_head", False)),
    )


def _move_fp8_buffers(
    target: nn.Module,
    pairs: tuple[tuple[str, str, tuple[int, ...]], ...],
    fn,
    *,
    use_ue8m0: bool,
    loaded: bool,
) -> None:
    """Apply Module._apply device moves safely without casting FP8/scale dtypes."""
    _shared_move_fp8_buffers(
        target,
        pairs,
        fn,
        use_ue8m0=use_ue8m0,
        loaded=loaded,
        alloc_fn=_alloc_fp8_weight_buffers,
    )


def _qwen35_moe_max_tokens(vllm_config: VllmConfig) -> int:
    """Return the one explicit token capacity shared by eager and graph calls."""
    from invariant_kernel.kernels.qwen35.moe import (
        QWEN35_MOE_STRUCTURAL_MAX_TOKENS,
    )

    sizes = vllm_config.compilation_config.cudagraph_capture_sizes or ()
    capacity = max(
        int(vllm_config.scheduler_config.max_num_batched_tokens),
        max((int(size) for size in sizes), default=0),
    )
    if capacity <= 0 or capacity > QWEN35_MOE_STRUCTURAL_MAX_TOKENS:
        raise RuntimeError(
            "Qwen3.5 canonical CuTe MoE requires a fixed token capacity in "
            f"[1, {QWEN35_MOE_STRUCTURAL_MAX_TOKENS}], found {capacity}"
        )
    return capacity


def _validate_contract(vllm_config: VllmConfig) -> None:
    config = vllm_config.model_config.hf_text_config
    parallel = vllm_config.parallel_config
    cache = vllm_config.cache_config
    scheduler = vllm_config.scheduler_config
    expected = {
        "model_type": "qwen3_5_moe_text",
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "vocab_size": 248320,
    }
    mismatches = [
        f"{name}={getattr(config, name, None)!r}, expected {value!r}"
        for name, value in expected.items()
        if getattr(config, name, None) != value
    ]
    num_layers = getattr(config, "num_hidden_layers", None)
    if not isinstance(num_layers, int) or num_layers <= 0 or num_layers % 4 != 0:
        mismatches.append(f"num_hidden_layers={num_layers!r}, expected positive multiple of 4")
    elif list(config.layer_types) != [
        kind
        for _ in range(num_layers // 4)
        for kind in ("linear_attention",) * 3 + ("full_attention",)
    ]:
        mismatches.append("layer_types must repeat GDN,GDN,GDN,full")
    if vllm_config.model_config.dtype is not torch.bfloat16:
        mismatches.append("model dtype must be BF16")
    if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
        mismatches.append("rollout requires TP=PP=1")
    if getattr(parallel, "enable_expert_parallel", False):
        mismatches.append("expert parallel is unsupported")
    if cache.cache_dtype not in ("auto", "bfloat16"):
        mismatches.append("KV cache dtype must be BF16")
    if cache.block_size is None or cache.block_size % 64:
        mismatches.append("attention manager block size must be a multiple of kernel block size 64")
    if cache.mamba_ssm_cache_dtype not in ("auto", "float32"):
        mismatches.append("native CPR running/entry pages require FP32 (auto or float32)")
    if cache.enable_prefix_caching:
        from .cache_config import (
            require_native_partial_prefix_api, validate_native_prefix_config,
        )
        try:
            validate_native_prefix_config(cache, scheduler)
            require_native_partial_prefix_api()
        except (ValueError, RuntimeError) as exc:
            mismatches.append(str(exc))
    if vllm_config.speculative_config is not None:
        mismatches.append("speculative decode is unsupported")
    try:
        assert_v2_model_runner(vllm_config, owner="Qwen3.5 GDN")
    except RuntimeError as exc:
        mismatches.append(str(exc))
    if not vllm_config.model_config.enforce_eager:
        compilation = vllm_config.compilation_config
        graph_mode = str(compilation.cudagraph_mode)
        if compilation.backend != "inductor":
            mismatches.append("graph rollout requires compilation backend=inductor")
        if list(compilation.custom_ops) != ["all"]:
            mismatches.append("graph rollout requires custom_ops=['all']")
        mode = compilation.mode
        if getattr(mode, "value", mode) != 3:
            mismatches.append("graph rollout requires VLLM_COMPILE mode=3")
        if graph_mode.rsplit(".", 1)[-1] not in {"FULL_AND_PIECEWISE", "PIECEWISE"}:
            mismatches.append("graph rollout requires a PIECEWISE-capable CUDA Graph mode")
    if mismatches:
        raise RuntimeError("Unsupported Qwen3.5 invariant rollout contract:\n- " + "\n- ".join(mismatches))
    # Stock Qwen warmup targets fused projection/post-conv kernels that this
    # model never calls.  It is both expensive and false route evidence.
    vllm_config.kernel_config.enable_jit_warmup = False
    vllm_config.kernel_config.enable_cutedsl_warmup = False


class _InvariantLinear(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        fp8_w8a8: bool = False,
        fp8_use_ue8m0: bool = True,
    ) -> None:
        super().__init__()
        self._weight_shape = (output_size, input_size)
        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._fp8_loaded = False
        self._fp8_ready = False
        if self._fp8_w8a8:
            dev = torch.empty((), dtype=torch.bfloat16).device
            self._fp8_weight, self._fp8_scale = _alloc_fp8_weight_buffers(
                self._weight_shape,
                device=dev,
                use_ue8m0=self._fp8_use_ue8m0,
            )
            _register_discardable_weight_attrs(self, ("_fp8_weight", "_fp8_scale"))
        else:
            self.weight = nn.Parameter(torch.empty(output_size, input_size))
            self._fp8_weight = None
            self._fp8_scale = None

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self._fp8_w8a8:
            _move_fp8_buffers(
                self,
                (("_fp8_weight", "_fp8_scale", self._weight_shape),),
                fn,
                use_ue8m0=self._fp8_use_ue8m0,
                loaded=self._fp8_loaded,
            )
        return self

    @torch.no_grad()
    def load_fp8_from_bf16(self, weight: torch.Tensor) -> None:
        if not self._fp8_w8a8 or self._fp8_weight is None or self._fp8_scale is None:
            raise RuntimeError("load_fp8_from_bf16 called on non-FP8 _InvariantLinear")
        w_q, w_s = _quantize_for_fp8_dst(
            weight, self._fp8_weight, use_ue8m0=self._fp8_use_ue8m0
        )
        _copy_fp8_slice(self._fp8_weight, self._fp8_scale, w_q, w_s)
        self._fp8_loaded = True
        self._fp8_ready = False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name != "weight":
                raise ValueError(
                    f"Unexpected weight key {name!r} for _InvariantLinear"
                )
            if self._fp8_w8a8:
                self.load_fp8_from_bf16(tensor)
            else:
                loader = getattr(self.weight, "weight_loader", None)
                if callable(loader):
                    loader(self.weight, tensor)
                else:
                    self.weight.data.copy_(tensor)
            loaded.add("weight")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if not self._fp8_w8a8:
            return
        if self._fp8_weight is None or self._fp8_scale is None:
            raise RuntimeError("FP8 linear storage missing")
        if not self._fp8_loaded:
            _init_dummy_fp8_buffers(self._fp8_weight, self._fp8_scale)
        self._fp8_ready = True

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, shape[-1]).contiguous()
        if self._fp8_w8a8:
            if not self._fp8_ready or self._fp8_weight is None or self._fp8_scale is None:
                raise RuntimeError(
                    "Qwen3.5 FP8 linear ran before post-load runtime preparation"
                )
            result = qwen35_invariant_fp8_linear(
                x_2d,
                self._fp8_weight,
                self._fp8_scale,
                self._fp8_use_ue8m0,
            )
        else:
            result = qwen35_invariant_linear(x_2d, self.weight.contiguous())
        return result.view(*shape[:-1], result.shape[-1])


class _InvariantNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))
        self.variance_epsilon = float(eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return qwen35_invariant_norm(
                hidden_states, self.weight, self.variance_epsilon
            )
        return qwen35_invariant_add_norm(
            hidden_states, residual, self.weight, self.variance_epsilon
        )


class _InvariantGatedNorm(nn.Module):
    def __init__(self, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(128))
        self.eps = float(eps)
        self.activation = "silu"

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return qwen35_invariant_gated_norm(
            hidden_states, gate, self.weight, self.eps
        )


class _InvariantGDN(QwenGatedDeltaNetAttention):
    """IsoExec's complete rollout GDN with official checkpoint Parameters.

    The checkpoint-facing projections stay split so weight loading and policy
    publication retain the official names.  A fixed-address, non-persistent
    qkvzba image is refreshed at those lifecycle boundaries and executes the
    single packed projection used by IsoExec's engine module.
    """

    _qwen35_native_pages = True

    def get_cache_checkpoint_alignment(self) -> int | None:
        """Invariant GDN writes scheduler-endpoint pages, not internal prefill checkpoints."""
        return None

    def _forward_core(self, mixed_qkv, b, a, core_attn_out):
        from .native_gdn import native_forward_core

        return native_forward_core(self, mixed_qkv, b, a, core_attn_out)

    def __init__(self, config, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__(
            config=config,
            vllm_config=vllm_config,
            prefix=prefix,
            gqa_interleaved_layout=False,
            reduce_results=True,
        )
        del self.in_proj_qkvz
        del self.in_proj_ba
        del self.out_proj
        del self.norm
        fp8_w8a8, fp8_use_ue8m0, fp8_include_gdn, _ = _qwen35_fp8_policy(vllm_config)
        self._fp8_gdn_w8a8 = bool(fp8_w8a8 and fp8_include_gdn)
        self.in_proj_qkv = _InvariantLinear(
            2048, 8192, fp8_w8a8=self._fp8_gdn_w8a8, fp8_use_ue8m0=fp8_use_ue8m0
        )
        self.in_proj_z = _InvariantLinear(
            2048, 4096, fp8_w8a8=self._fp8_gdn_w8a8, fp8_use_ue8m0=fp8_use_ue8m0
        )
        self.in_proj_b = _InvariantLinear(2048, 32)
        self.in_proj_a = _InvariantLinear(2048, 32)
        self.norm = _InvariantGatedNorm(config.rms_norm_eps)
        self.out_proj = _InvariantLinear(
            4096, 2048, fp8_w8a8=self._fp8_gdn_w8a8, fp8_use_ue8m0=fp8_use_ue8m0
        )
        from vllm.platforms import current_platform

        # Derived execution storage, rebuilt after every weight publication.
        # Native level-2 sleep saves all named buffers to CPU, including
        # non-persistent ones. Saving this image would duplicate the official
        # split weights and be overwritten by refresh_runtime_buffers anyway.
        # CuMem still owns the allocation and retains its virtual address.
        self._in_proj_qkvzba_weight = torch.empty(
            (12352, 2048),
            dtype=torch.bfloat16,
            device=current_platform.current_device(),
        )
        _register_discardable_weight_attrs(
            self,
            ("_in_proj_qkvzba_weight",),
            depends_on_params=(
                "in_proj_qkv.weight",
                "in_proj_z.weight",
                "in_proj_b.weight",
                "in_proj_a.weight",
            ),
        )

    def _apply(self, fn, recurse=True):
        # Keep ordinary Module device/dtype moves valid before graph capture.
        # This tensor deliberately participates in neither state_dict nor the
        # native sleep buffer backup; publication reconstructs its contents.
        super()._apply(fn, recurse=recurse)
        self._in_proj_qkvzba_weight = fn(self._in_proj_qkvzba_weight)
        return self

    def _fused_gdn_decode_unsupported_reason(
        self, vllm_config: VllmConfig
    ) -> str | None:
        """Run vLLM's operator check against the two arithmetic states.

        CPR appends a third page payload to ``get_state_dtype``:
        the canonical FP32 chunk-entry accumulator.  It belongs to the cache
        lifecycle ABI, not to vLLM's fused GDN arithmetic, whose constructor
        still deliberately validates only ``(conv, recurrent)``.
        """
        from vllm.platforms import current_platform

        conv_state_dtype, recurrent_state_dtype = super().get_state_dtype()
        if (
            self.gqa_interleaved_layout
            or self.head_k_dim != 128
            or self.head_v_dim != 128
            or self.norm.activation != "silu"
            or vllm_config.model_config.dtype != torch.bfloat16
            or conv_state_dtype != torch.bfloat16
            or recurrent_state_dtype not in (torch.float32, torch.bfloat16)
            or not current_platform.has_device_capability(80)
        ):
            return (
                "the fused CUDA kernel requires a BF16 GDN model with "
                "K=V=128, SiLU gating, non-interleaved GQA layout, BF16 "
                "convolution cache, BF16 or FP32 recurrent state, and a "
                "GPU with compute capability 8.0+"
            )
        if not hasattr(torch.ops._C, "fused_gdn_decode_post_conv_mtp"):
            return "torch.ops._C.fused_gdn_decode_post_conv_mtp is not built"
        return None

    def _mamba_state_device(self) -> torch.device | None:
        param = getattr(self, "A_log", None)
        if isinstance(param, torch.Tensor) and param.is_cuda:
            return param.device
        return None

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        conv, ssm = super().get_state_shape()
        return get_gdn_mamba_state_spec_pair(
            conv, ssm, device=self._mamba_state_device()
        )

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        conv_dtype, _ = super().get_state_dtype()
        return gdn_mamba_state_dtypes(conv_dtype, device=self._mamba_state_device())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        if self._fp8_gdn_w8a8:
            mixed_qkv = self.in_proj_qkv(hidden_states)
            z_flat = self.in_proj_z(hidden_states)
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)
        else:
            projected = qwen35_invariant_linear(
                hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous(),
                self._in_proj_qkvzba_weight,
            )
            mixed_qkv, z_flat, b, a = projected.split((8192, 4096, 32, 32), dim=-1)
        z = z_flat.view(tokens, 32, 128)
        core = torch.zeros(
            (tokens, 32, 128), dtype=hidden_states.dtype, device=hidden_states.device
        )
        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b.contiguous(),
            a.contiguous(),
            core,
            layer_name=_encode_layer_name(self.prefix),
        )
        normalized = self.norm(core, z)
        return self.out_proj(normalized.view(tokens, 4096))

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        """Refresh IsoExec's packed projection without changing Parameters."""
        if not getattr(self, "_fp8_gdn_w8a8", False):
            offset = 0
            for projection in (
                self.in_proj_qkv,
                self.in_proj_z,
                self.in_proj_b,
                self.in_proj_a,
            ):
                weight = projection.weight
                stop = offset + weight.shape[0]
                self._in_proj_qkvzba_weight[offset:stop].copy_(weight)
                offset = stop
            if offset != self._in_proj_qkvzba_weight.shape[0]:
                raise RuntimeError(
                    "Qwen3.5 IsoExec GDN projection packing did not fill qkvzba"
                )
        state = getattr(self, "_qwen35_native_state", None)
        if state is not None:
            state.refresh_weight_refs(self)


class _Qwen35NativeQKVMethod(UnquantizedLinearMethod):
    """Use the qualified native GEMM, keeping native packing and shard loading.

    The global invariant flag otherwise selects vLLM's separate persistent
    Triton matmul. Only this proven packed-QKV site uses the default route.
    """

    def apply(self, layer, x, bias=None):
        return default_unquantized_gemm(layer, x, layer.weight, bias)


class _InvariantFullAttention(nn.Module):
    _QKV_SHAPE: tuple[int, int] = (9216, 2048)

    def __init__(self, config, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        # Native Qwen QKV includes the output gate in Q's per-head lanes.
        # HF remains split; the native shard loader consumes its three keys.
        fp8_w8a8, fp8_use_ue8m0, _, _ = _qwen35_fp8_policy(vllm_config)
        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._qkv_fp8_loaded = False
        self._qkv_fp8_ready = False
        if self._fp8_w8a8:
            dev = torch.empty((), dtype=torch.bfloat16).device
            self._qkv_fp8, self._qkv_scale = _alloc_fp8_weight_buffers(
                self._QKV_SHAPE,
                device=dev,
                use_ue8m0=self._fp8_use_ue8m0,
            )
            _register_discardable_weight_attrs(self, ("_qkv_fp8", "_qkv_scale"))
            self.qkv_proj = None
        else:
            self._qkv_fp8 = None
            self._qkv_scale = None
            self.qkv_proj = QKVParallelLinear(
                2048, 256, 32, 2, bias=False, quant_config=None,
                prefix=f"{prefix}.qkv_proj",
            )
            self.qkv_proj.quant_method = _Qwen35NativeQKVMethod()
        self.o_proj = _InvariantLinear(
            4096, 2048, fp8_w8a8=self._fp8_w8a8, fp8_use_ue8m0=self._fp8_use_ue8m0
        )
        self.q_norm = _InvariantNorm(256, config.rms_norm_eps)
        self.k_norm = _InvariantNorm(256, config.rms_norm_eps)
        rope = config.rope_parameters
        rotary_dim = int(config.head_dim * rope.get("partial_rotary_factor", 1.0))
        if rotary_dim != 64 or rope.get("rope_type") != "default":
            raise RuntimeError("Qwen3.5 invariant attention requires default partial D64 RoPE")
        inv_freq = 1.0 / (
            float(rope["rope_theta"])
            ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attn = Attention(
            num_heads=16,
            head_size=256,
            scale=256**-0.5,
            num_kv_heads=2,
            cache_config=vllm_config.cache_config,
            quant_config=None,
            prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER,
            attn_backend=Qwen35AttentionBackend,
        )
        self._encoded_attn_name = _encode_layer_name(f"{prefix}.attn")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        remaining: list[tuple[str, torch.Tensor]] = []
        qkv_row_offsets = {
            "q_proj.weight": 0,
            "k_proj.weight": 8192,
            "v_proj.weight": 8704,
            "qkv_proj.weight": 0,
        }
        for name, weight in weights:
            if name in qkv_row_offsets:
                if self._fp8_w8a8:
                    if self._qkv_fp8 is None or self._qkv_scale is None:
                        raise RuntimeError("FP8 QKV storage missing")
                    w_q, w_s = _quantize_for_fp8_dst(
                        weight, self._qkv_fp8, use_ue8m0=self._fp8_use_ue8m0
                    )
                    _copy_fp8_slice(
                        self._qkv_fp8,
                        self._qkv_scale,
                        w_q,
                        w_s,
                        row_start=qkv_row_offsets[name],
                    )
                    self._qkv_fp8_loaded = True
                    self._qkv_fp8_ready = False
                    loaded.add("qkv_proj.weight")
                elif name == "qkv_proj.weight":
                    self.qkv_proj.weight.data.copy_(weight)
                    loaded.add("qkv_proj.weight")
                else:
                    parameter = self.qkv_proj.weight
                    parameter.weight_loader(parameter, weight, name[0])
                    loaded.add("qkv_proj.weight")
            else:
                remaining.append((name, weight))
        if remaining:
            loader = AutoWeightsLoader(self)
            loaded.update(loader.load_weights(remaining))
        return loaded

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self._fp8_w8a8:
            shape = (
                tuple(self._qkv_fp8.shape)
                if self._qkv_fp8 is not None
                else self._QKV_SHAPE
            )
            _move_fp8_buffers(
                self,
                (("_qkv_fp8", "_qkv_scale", shape),),
                fn,
                use_ue8m0=self._fp8_use_ue8m0,
                loaded=self._qkv_fp8_loaded,
            )
        return self

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if not self._fp8_w8a8:
            return
        if self._qkv_fp8 is None or self._qkv_scale is None:
            raise RuntimeError("FP8 QKV storage missing")
        if not self._qkv_fp8_loaded:
            _init_dummy_fp8_buffers(self._qkv_fp8, self._qkv_scale)
        self._qkv_fp8_ready = True

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        tokens = hidden_states.shape[0]
        if self._fp8_w8a8:
            if not self._qkv_fp8_ready or self._qkv_fp8 is None or self._qkv_scale is None:
                raise RuntimeError(
                    "Qwen3.5 FP8 attention qkv_proj ran before post-load runtime preparation"
                )
            qkv = qwen35_invariant_fp8_linear(
                hidden_states.reshape(-1, 2048).contiguous(),
                self._qkv_fp8,
                self._qkv_scale,
                self._fp8_use_ue8m0,
            )
        else:
            qkv, _ = self.qkv_proj(hidden_states)
        q_gate, k, v = qkv.split((8192, 512, 512), dim=-1)
        q_gate = q_gate.view(tokens, 16, 512)
        q, gate = q_gate.chunk(2, dim=-1)
        k = k.view(tokens, 2, 256)
        v = v.view(tokens, 2, 256)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k, gate = qwen35_invariant_cached_rope(
            q, k, gate, positions, self._rope_table, self._rope_axes, self._rope_columns
        )
        attended = qwen35_gated_attention_core(
            q, k, v, gate, self._encoded_attn_name
        )
        return self.o_proj(attended)


class _Experts(nn.Module):
    def __init__(self, *, fp8_w8a8: bool = False) -> None:
        super().__init__()
        if not fp8_w8a8:
            self.gate_up_proj = nn.Parameter(torch.empty(256, 1024, 2048))
            self.down_proj = nn.Parameter(torch.empty(256, 2048, 512))


class _SharedExpert(nn.Module):
    def __init__(self, *, fp8_w8a8: bool = False) -> None:
        super().__init__()
        if not fp8_w8a8:
            self.gate_proj = _InvariantLinear(2048, 512)
            self.up_proj = _InvariantLinear(2048, 512)
            self.down_proj = _InvariantLinear(512, 2048)


class _InvariantMoE(nn.Module):
    _FP8_ATTRS: tuple[str, ...] = (
        "_w13_fp8",
        "_w13_scale",
        "_w2_fp8",
        "_w2_scale",
        "_sgu_fp8",
        "_sgu_scale",
        "_sd_fp8",
        "_sd_scale",
    )
    _W13_SHAPE: tuple[int, int, int] = (256, 1024, 2048)
    _W2_SHAPE: tuple[int, int, int] = (256, 2048, 512)
    _SGU_SHAPE: tuple[int, int] = (1024, 2048)
    _SD_SHAPE: tuple[int, int] = (2048, 512)
    _PER_EXPERT_WEIGHT_RE = re.compile(
        r"^experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj)\.weight$"
    )

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__()
        fp8_w8a8, fp8_use_ue8m0, _, _ = _qwen35_fp8_policy(vllm_config)
        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self.gate = nn.Linear(2048, 256, bias=False)
        self.experts = _Experts(fp8_w8a8=self._fp8_w8a8)
        self.shared_expert = _SharedExpert(fp8_w8a8=self._fp8_w8a8)
        self.shared_expert_gate = _InvariantLinear(2048, 1)
        self._moe_max_tokens = _qwen35_moe_max_tokens(vllm_config)
        self._moe_runtime_ready = False
        self._fp8_loaded = False
        if self._fp8_w8a8:
            dev = torch.empty((), dtype=torch.bfloat16).device
            self._w13_fp8, self._w13_scale = _alloc_fp8_weight_buffers(
                self._W13_SHAPE, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            self._w2_fp8, self._w2_scale = _alloc_fp8_weight_buffers(
                self._W2_SHAPE, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            self._sgu_fp8, self._sgu_scale = _alloc_fp8_weight_buffers(
                self._SGU_SHAPE, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            self._sd_fp8, self._sd_scale = _alloc_fp8_weight_buffers(
                self._SD_SHAPE, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            _register_discardable_weight_attrs(self, self._FP8_ATTRS)
        else:
            for attr in self._FP8_ATTRS:
                setattr(self, attr, None)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self._fp8_w8a8:
            pairs = (
                (
                    "_w13_fp8",
                    "_w13_scale",
                    tuple(self._w13_fp8.shape) if self._w13_fp8 is not None else self._W13_SHAPE,
                ),
                (
                    "_w2_fp8",
                    "_w2_scale",
                    tuple(self._w2_fp8.shape) if self._w2_fp8 is not None else self._W2_SHAPE,
                ),
                (
                    "_sgu_fp8",
                    "_sgu_scale",
                    tuple(self._sgu_fp8.shape) if self._sgu_fp8 is not None else self._SGU_SHAPE,
                ),
                (
                    "_sd_fp8",
                    "_sd_scale",
                    tuple(self._sd_fp8.shape) if self._sd_fp8 is not None else self._SD_SHAPE,
                ),
            )
            _move_fp8_buffers(
                self,
                pairs,
                fn,
                use_ue8m0=self._fp8_use_ue8m0,
                loaded=self._fp8_loaded,
            )
        return self

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self._moe_runtime_ready:
            raise RuntimeError(
                "Qwen3.5 rollout MoE ran before post-load runtime preparation"
            )
        shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, 2048).contiguous()
        if self._fp8_w8a8:
            output = qwen35_invariant_fp8_complete_moe_packed(
                x_2d,
                self.gate.weight,
                self._w13_fp8,
                self._w13_scale,
                self._w2_fp8,
                self._w2_scale,
                self._sgu_fp8,
                self._sgu_scale,
                self._sd_fp8,
                self._sd_scale,
                self.shared_expert_gate.weight,
                self._fp8_use_ue8m0,
            )
        else:
            output = qwen35_invariant_complete_moe(
                x_2d,
                self.gate.weight,
                self.experts.gate_up_proj,
                self.experts.down_proj,
                self.shared_expert.gate_proj.weight,
                self.shared_expert.up_proj.weight,
                self.shared_expert.down_proj.weight,
                self.shared_expert_gate.weight,
                self._moe_max_tokens,
            )
        return output.view(shape)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if not self._fp8_w8a8:
            loaded = AutoWeightsLoader(self).load_weights(weights)
            if loaded:
                self.mark_weights_updated()
            return loaded

        loaded: set[str] = set()
        remaining: list[tuple[str, torch.Tensor]] = []
        sgu_half = self._sgu_fp8.shape[0] // 2
        w13_half = self._w13_fp8.shape[1] // 2

        for name, tensor in weights:
            if name == "experts.gate_up_proj":
                w_q, w_s = _quantize_for_fp8_dst(
                    tensor, self._w13_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                _copy_fp8_slice(self._w13_fp8, self._w13_scale, w_q, w_s)
                loaded.add(name)
                self._fp8_loaded = True
            elif name == "experts.down_proj":
                w_q, w_s = _quantize_for_fp8_dst(
                    tensor, self._w2_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                _copy_fp8_slice(self._w2_fp8, self._w2_scale, w_q, w_s)
                loaded.add(name)
                self._fp8_loaded = True
            elif name in (
                "shared_expert.gate_proj.weight",
                "shared_expert.up_proj.weight",
            ):
                row_start = 0 if name.endswith("gate_proj.weight") else sgu_half
                w_q, w_s = _quantize_for_fp8_dst(
                    tensor, self._sgu_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                _copy_fp8_slice(
                    self._sgu_fp8, self._sgu_scale, w_q, w_s, row_start=row_start
                )
                loaded.add(name)
                self._fp8_loaded = True
            elif name == "shared_expert.down_proj.weight":
                w_q, w_s = _quantize_for_fp8_dst(
                    tensor, self._sd_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                _copy_fp8_slice(self._sd_fp8, self._sd_scale, w_q, w_s)
                loaded.add(name)
                self._fp8_loaded = True
            elif (match := self._PER_EXPERT_WEIGHT_RE.match(name)) is not None:
                expert_idx = int(match.group(1))
                proj = match.group(2)
                if proj == "down_proj":
                    w_q, w_s = _quantize_for_fp8_dst(
                        tensor, self._w2_fp8, use_ue8m0=self._fp8_use_ue8m0
                    )
                    _copy_fp8_slice(
                        self._w2_fp8,
                        self._w2_scale,
                        w_q,
                        w_s,
                        expert_idx=expert_idx,
                    )
                    loaded.add("experts.down_proj")
                else:
                    row_start = w13_half if proj == "up_proj" else 0
                    w_q, w_s = _quantize_for_fp8_dst(
                        tensor, self._w13_fp8, use_ue8m0=self._fp8_use_ue8m0
                    )
                    _copy_fp8_slice(
                        self._w13_fp8,
                        self._w13_scale,
                        w_q,
                        w_s,
                        expert_idx=expert_idx,
                        row_start=row_start,
                    )
                    loaded.add("experts.gate_up_proj")
                self._fp8_loaded = True
            else:
                remaining.append((name, tensor))

        if remaining:
            loaded.update(AutoWeightsLoader(self).load_weights(remaining))
        if loaded:
            self.mark_weights_updated()
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        """Finalize FP8 weight/scale readiness after load, dummy init, or refit."""
        if getattr(self, "_fp8_w8a8", False) and not getattr(self, "_fp8_loaded", False):
            for q_attr, s_attr in (
                ("_w13_fp8", "_w13_scale"),
                ("_w2_fp8", "_w2_scale"),
                ("_sgu_fp8", "_sgu_scale"),
                ("_sd_fp8", "_sd_scale"),
            ):
                q = getattr(self, q_attr, None)
                s = getattr(self, s_attr, None)
                if not isinstance(q, torch.Tensor) or not isinstance(s, torch.Tensor):
                    raise RuntimeError(f"FP8 MoE storage {q_attr}/{s_attr} missing")
                _init_dummy_fp8_buffers(q, s)
        self._moe_runtime_ready = True

    def mark_weights_updated(self) -> None:
        """Require the model's normal post-load preparation after publication."""
        self._moe_runtime_ready = False


class _InvariantDecoderLayer(nn.Module):
    def __init__(self, config, vllm_config: VllmConfig, index: int, prefix: str) -> None:
        super().__init__()
        self.layer_type = config.layer_types[index]
        if self.layer_type == "linear_attention":
            self.linear_attn = _InvariantGDN(
                config, vllm_config, f"{prefix}.linear_attn"
            )
        elif self.layer_type == "full_attention":
            self.self_attn = _InvariantFullAttention(
                config, vllm_config, f"{prefix}.self_attn"
            )
        else:
            raise RuntimeError(f"unknown Qwen3.5 layer type {self.layer_type!r}")
        self.mlp = _InvariantMoE(vllm_config)
        self.input_layernorm = _InvariantNorm(2048, config.rms_norm_eps)
        self.post_attention_layernorm = _InvariantNorm(2048, config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual
            )
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class _InvariantTextModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                _InvariantDecoderLayer(
                    config, vllm_config, index, f"{prefix}.layers.{index}"
                )
                for index in range(config.num_hidden_layers)
            ]
        )
        self.norm = _InvariantNorm(2048, config.rms_norm_eps)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        # Match native MRoPE's position envelope and keep one table per model.
        self._rope_max_positions = int(config.max_position_embeddings) * 4
        from .rope_cache import refresh_model_rope_cache

        refresh_model_rope_cache(self)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if intermediate_tensors is not None:
            raise RuntimeError("Qwen3.5 invariant rollout does not support pipeline parallelism")
        hidden_states = (
            inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        )
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions, hidden_states, residual
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3_5MoeForCausalLM(Qwen3_5ForCausalLMBase):
    """vLLM architecture registration target for the 35B-A3B text model."""

    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": None,
            "model.language_model.": "model.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        _validate_contract(vllm_config)
        from invariant_kernel.kernels.qwen35.moe_cute import (
            qwen35_require_cute_api,
        )
        from .prefix_cache import set_materialized_prefill

        qwen35_require_cute_api()
        set_materialized_prefill(False)
        from .native_gdn import install_native_gdn_runtime

        install_native_gdn_runtime()
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.config = vllm_config.model_config.hf_text_config
        self.scheduler_config = vllm_config.scheduler_config
        self.quant_config = None
        self.model = _InvariantTextModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        fp8_w8a8, fp8_use_ue8m0, _, fp8_include_lm_head = _qwen35_fp8_policy(vllm_config)
        self.lm_head = _InvariantLinear(
            2048,
            248320,
            fp8_w8a8=bool(fp8_w8a8 and fp8_include_lm_head),
            fp8_use_ue8m0=fp8_use_ue8m0,
        )
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    @classmethod
    def get_model_state_cls(cls):
        from .native_gdn import build_qwen35_invariant_model_state_cls

        return build_qwen35_invariant_model_state_cls()

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...], ...]:
        conv, ssm = Qwen3_5ForCausalLMBase.get_mamba_state_shape_from_config(vllm_config)
        return get_gdn_mamba_state_spec_pair(
            conv, ssm, device=_vllm_config_device(vllm_config)
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        conv_dtype, _ = Qwen3_5ForCausalLMBase.get_mamba_state_dtype_from_config(vllm_config)
        return gdn_mamba_state_dtypes(
            conv_dtype, device=_vllm_config_device(vllm_config)
        )

    @classmethod
    def get_mamba_state_copy_func(cls):
        conv_copy, temporal_copy = Qwen3_5ForCausalLMBase.get_mamba_state_copy_func()
        return get_gdn_mamba_state_spec_pair(conv_copy, temporal_copy)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        _per_expert_re = re.compile(
            r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj)\.weight$"
        )
        loaded: set[str] = set()
        touched_layers: set[int] = set()

        def _stream_remaining() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                match = _per_expert_re.match(name)
                if match is None:
                    yield name, tensor
                    continue
                layer_idx = int(match.group(1))
                expert_idx = int(match.group(2))
                proj = match.group(3)
                mlp = self.model.layers[layer_idx].mlp
                if getattr(mlp, "_fp8_w8a8", False):
                    sub_key = f"experts.{expert_idx}.{proj}.weight"
                    loaded_sub = mlp.load_weights([(sub_key, tensor)])
                    for key in loaded_sub:
                        loaded.add(f"model.layers.{layer_idx}.mlp.{key}")
                else:
                    experts = mlp.experts
                    if proj == "gate_proj":
                        half = experts.gate_up_proj.shape[1] // 2
                        experts.gate_up_proj.data[expert_idx, :half].copy_(tensor)
                        loaded.add(f"model.layers.{layer_idx}.mlp.experts.gate_up_proj")
                    elif proj == "up_proj":
                        half = experts.gate_up_proj.shape[1] // 2
                        experts.gate_up_proj.data[expert_idx, half:].copy_(tensor)
                        loaded.add(f"model.layers.{layer_idx}.mlp.experts.gate_up_proj")
                    elif proj == "gate_up_proj":
                        experts.gate_up_proj.data[expert_idx].copy_(tensor)
                        loaded.add(f"model.layers.{layer_idx}.mlp.experts.gate_up_proj")
                    else:
                        experts.down_proj.data[expert_idx].copy_(tensor)
                        loaded.add(f"model.layers.{layer_idx}.mlp.experts.down_proj")
                touched_layers.add(layer_idx)

        loader = AutoWeightsLoader(self, ignore_unexpected_prefixes=["mtp."])
        loaded.update(loader.load_weights(_stream_remaining(), mapper=self.hf_to_vllm_mapper))

        for index, layer in enumerate(self.model.layers):
            moe_prefix = f"model.layers.{index}.mlp."
            if index in touched_layers or any(name.startswith(moe_prefix) for name in loaded):
                layer.mlp.mark_weights_updated()
        return loaded

    @torch.no_grad()
    def _refresh_runtime_buffers(self) -> None:
        from invariant_kernel.kernels.qwen35.moe_cute import (
            qwen35_prepare_cute_runtime,
            qwen35_require_cute_api,
        )

        from .rope_cache import refresh_model_rope_cache

        refresh_model_rope_cache(self.model)
        qwen35_require_cute_api()
        device = self.model.layers[0].mlp.gate.weight.device
        max_tokens = self.model.layers[0].mlp._moe_max_tokens
        qwen35_prepare_cute_runtime(device, max_tokens)
        for module in self.modules():
            if isinstance(module, _InvariantLinear):
                module.refresh_runtime_buffers()
            elif isinstance(module, _InvariantFullAttention):
                module.refresh_runtime_buffers()
            elif isinstance(module, _InvariantGDN):
                module.refresh_runtime_buffers()
            elif isinstance(module, _InvariantMoE):
                if module._moe_max_tokens != max_tokens:
                    raise RuntimeError(
                        "Qwen3.5 MoE layers disagree on fixed token capacity"
                    )
                module.refresh_runtime_buffers()

    def process_weights_after_loading(self) -> None:
        """Finalize initial loads, bucketed RL publication, and wake reloads."""
        self._refresh_runtime_buffers()


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5MoeForConditionalGeneration(
    _NativeQwen3_5MoeForConditionalGeneration
):
    """Native Qwen3.5 multimodal frontend with the invariant text model.

    The processor, vision tower, projector, modality merge, and MRoPE metadata
    stay owned by pinned vLLM.  Only the nested language model is replaced by
    the invariant candidate, with native packed rollout QKV and split HF QKV.
    """

    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        _validate_contract(vllm_config)
        from invariant_kernel.kernels.qwen35.moe_cute import (
            qwen35_require_cute_api,
        )

        qwen35_require_cute_api()
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise RuntimeError(
                "Qwen3.5 conditional generation requires the native multimodal config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = (
            multimodal_config.is_multimodal_pruning_enabled()
        )
        self.video_pruning_rate = multimodal_config.video_pruning_rate

        from vllm.tokenizers.registry import cached_tokenizer_from_config

        self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        self.use_deepstack = hasattr(
            config.vision_config, "deepstack_visual_indexes"
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )
        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5MoeForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        self.moe_layers = [
            layer.mlp.experts for layer in self.language_model.model.layers
        ]
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = 256
        self.num_physical_experts = 256
        self.num_local_physical_experts = 256
        self.num_routed_experts = 256
        self.num_redundant_experts = 0

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5MoeForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return Qwen3_5MoeForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return Qwen3_5MoeForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_model_state_cls(cls):
        from .native_gdn import build_qwen35_invariant_model_state_cls

        return build_qwen35_invariant_model_state_cls()

    def process_weights_after_loading(self) -> None:
        self.language_model.process_weights_after_loading()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Native multimodal loading bypasses language_model.load_weights().
        # Invalidate the router cache for any changed MoE Parameter as well.
        loaded = super().load_weights(weights)
        for index, layer in enumerate(self.language_model.model.layers):
            moe_path = f"model.layers.{index}.mlp."
            if any(moe_path in name for name in loaded):
                layer.mlp.mark_weights_updated()
        return loaded


__all__ = [
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
]
