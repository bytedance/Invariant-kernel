# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Model-scoped Q38 complete MoE binding; native loading and TP transport stay native.

The Triton backend is used only to allocate/load canonical native Parameters.
Forward is the complete invariant router/shared/CuTe operator. No global
TritonExperts monkeypatch is installed, and no weight is cached or transformed.
"""
from collections.abc import Iterable
import hashlib
import os
from importlib.metadata import version
from pathlib import Path
import types
import torch

from .fp8 import (
    convert_qwen38_routed_experts_to_fp8,
    fp8_routed_experts_creation_context,
    qwen38_fp8_policy,
    qwen38_rollout_fp8_moe,
    slice_local_experts_3d,
    validate_rollout_fake_ep as _validate_rollout_fake_ep,
)

_INSTALLED = False
_ORIGINAL_INIT = None
_PREPARED_DEVICES: set[torch.device] = set()


def _prepare_native_workspace(device) -> None:
    """Keep DeepGEMM's process-lifetime 32MiB workspace prepared before CUDA Graph capture."""
    key = torch.device(device)
    if key in _PREPARED_DEVICES:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('prepare DeepGEMM before Q38 Graph capture')
    from invariant_kernel.kernels.common.arch import is_sm103
    from invariant_kernel.kernels.common.linear.sm100_core import try_load_deep_gemm

    if is_sm103(key):
        # SM103 routes BF16 to QuACK; warm DeepGEMM's 32 MiB workspace via FP8 before CUDA Graph capture.
        import contextlib

        from invariant_kernel.kernels.common.fp8.quant import (
            _load_fp8_deep_gemm,
            fp8_quantize_act_1x128,
            fp8_quantize_weight_128x128,
        )

        dg = try_load_deep_gemm(_load_fp8_deep_gemm)
        if dg is not None:
            dev_ctx = torch.cuda.device(key) if key.type == "cuda" else contextlib.nullcontext()
            with dev_ctx:
                x = torch.zeros((1, 128), device=key, dtype=torch.bfloat16)
                weight = torch.zeros((128, 128), device=key, dtype=torch.bfloat16)
                output = torch.empty((1, 128), device=key, dtype=torch.bfloat16)
                x_fp8, x_scale = fp8_quantize_act_1x128(x, use_ue8m0=True, pack_ue8m0=True)
                w_fp8, w_scale = fp8_quantize_weight_128x128(
                    weight, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True
                )
                dg.fp8_gemm_nt((x_fp8, x_scale), (w_fp8, w_scale), output)
        _PREPARED_DEVICES.add(key)
        return

    from invariant_kernel.kernels.qwen38.linear import _load_deep_gemm

    # Neutral minimal 128-aligned 1-token BF16 GEMM triggers DeepGEMM's 32 MiB
    # process-lifetime workspace allocation without hardcoding any model hidden dim.
    x = torch.zeros((1, 128), device=device, dtype=torch.bfloat16)
    weight = torch.zeros((128, 128), device=device, dtype=torch.bfloat16)
    output = torch.empty((1, 128), device=device, dtype=torch.bfloat16)
    _load_deep_gemm().bf16_gemm_nt(x, weight, output, compiled_dims='nk')
    _PREPARED_DEVICES.add(key)


def _resolve_rollout_moe_context(
    x: torch.Tensor,
    is_padding: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.cuda.Stream | None]:
    from vllm import envs
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.utils.torch_utils import aux_stream

    if is_padding is None and envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        mask = get_forward_context().is_padding
        if mask is not None:
            is_padding = mask[:x.shape[0]]
    stream = None
    if x.is_cuda and x.shape[0] and not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM:
        # Resolve on large eager warmup too, before the first small Graph.
        shared_stream = aux_stream()
        if x.shape[0] <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD:
            stream = shared_stream
    if x.is_cuda:
        from invariant_kernel.kernels.common.arch import is_sm103

        if not is_sm103(x.device):
            _prepare_native_workspace(x.device)
    return is_padding, stream


@torch.library.custom_op('invariant_kernel::qwen38_rollout_moe', mutates_args=())
def qwen38_rollout_moe(x: torch.Tensor, router: torch.Tensor, w13: torch.Tensor,
                       w2: torch.Tensor, gate: torch.Tensor, up: torch.Tensor,
                       down: torch.Tensor, scalar: torch.Tensor, owner: int,
                       max_tokens: int, is_padding: torch.Tensor | None = None) -> torch.Tensor:
    from invariant_kernel.kernels.qwen38.moe_complete import qwen38_local_moe_forward
    is_padding, stream = _resolve_rollout_moe_context(x, is_padding)
    return qwen38_local_moe_forward(x,router,w13,w2,gate,up,down,scalar,
        owner=owner,max_tokens=max_tokens,shared_expert_stream=stream,
        is_padding=is_padding)[0]


@qwen38_rollout_moe.register_fake
def _rollout_fake(x,router,w13,w2,gate,up,down,scalar,owner,max_tokens,is_padding=None):
    _validate_rollout_fake_ep(router, w13, owner, 'Q38 rollout MoE')
    return torch.empty_like(x)


@torch.library.custom_op('invariant_kernel::qwen38_rollout_moe_split', mutates_args=())
def qwen38_rollout_moe_split(
    x: torch.Tensor,
    router: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar: torch.Tensor,
    owner: int,
    max_tokens: int,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque 0-ULP BF16 rollout MoE returning un-added ``(routed, shared)`` for fused P2P pre-add."""
    from invariant_kernel.kernels.qwen38.moe_complete import qwen38_local_moe_forward

    is_padding, stream = _resolve_rollout_moe_context(x, is_padding)
    routed, shared, _, _, _ = qwen38_local_moe_forward(
        x,
        router,
        w13,
        w2,
        gate,
        up,
        down,
        scalar,
        owner=owner,
        max_tokens=max_tokens,
        shared_expert_stream=stream,
        is_padding=is_padding,
        return_split_parts=True,
    )
    return routed, shared


@qwen38_rollout_moe_split.register_fake
def _rollout_split_fake(x, router, w13, w2, gate, up, down, scalar, owner, max_tokens, is_padding=None):
    _validate_rollout_fake_ep(router, w13, owner, 'Q38 rollout MoE')
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op('invariant_kernel::qwen38_rollout_fp8_moe_split', mutates_args=())
def qwen38_rollout_fp8_moe_split(
    x: torch.Tensor,
    router: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    scalar: torch.Tensor,
    owner: int,
    max_tokens: int,
    use_ue8m0: bool,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque 0-ULP FP8 rollout MoE returning un-added ``(routed, shared)`` for fused P2P pre-add."""
    from invariant_kernel.kernels.qwen38.moe_fp8 import qwen38_fp8_local_moe_forward

    is_padding, stream = _resolve_rollout_moe_context(x, is_padding)
    routed, shared, _, _, _ = qwen38_fp8_local_moe_forward(
        x,
        router,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        gate,
        up,
        down,
        scalar,
        owner=owner,
        max_tokens=max_tokens,
        shared_expert_stream=stream,
        is_padding=is_padding,
        use_ue8m0=bool(use_ue8m0),
        return_split_parts=True,
    )
    return routed, shared


@qwen38_rollout_fp8_moe_split.register_fake
def _rollout_fp8_split_fake(
    x,
    router,
    w13_fp8,
    w13_scale,
    w2_fp8,
    w2_scale,
    gate,
    up,
    down,
    scalar,
    owner,
    max_tokens,
    use_ue8m0,
    is_padding=None,
):
    del w13_scale, w2_fp8, w2_scale, gate, up, down, scalar, max_tokens, use_ue8m0, is_padding
    _validate_rollout_fake_ep(router, w13_fp8, owner, 'Q38 FP8 rollout MoE')
    return torch.empty_like(x), torch.empty_like(x)


def install_qwen38_bf16_3d_routed_experts_loader(
    routed_experts: torch.nn.Module,
    *,
    owner: int,
    local_experts: int,
    global_experts: int = 512,
) -> torch.nn.Module:
    """Wrap BF16 ``RoutedExperts.load_weights`` for bulk 3D global or pre-filtered local refit.

    Upstream vLLM ``RoutedExperts.load_weights`` always indexes 3D fused tensors from
    global expert 0 (silently dropping pre-filtered local ``[E_local, ...]`` tensors on
    EP ranks ``owner > 0``) and unbinds experts one-by-one. This wrapper loads both
    full ``[E_global, ...]`` checkpoints and pre-filtered ``[E_local, ...]`` colocated
    refit tensors with a single in-place ``copy_`` preserving ``data_ptr()``, while
    delegating legacy 2D per-expert keys and all other entries to the original loader.
    """
    if getattr(routed_experts, "_qwen38_bf16_3d_loader_installed", False):
        return routed_experts

    w13_existing = getattr(routed_experts, "w13_weight", None)
    w2_existing = getattr(routed_experts, "w2_weight", None)
    if (
        not isinstance(w13_existing, torch.Tensor)
        or not isinstance(w2_existing, torch.Tensor)
        or w13_existing.ndim != 3
        or w2_existing.ndim != 3
    ):
        return routed_experts

    orig_load_weights = getattr(routed_experts, "load_weights", None)
    owner_i = int(owner)
    local_e = int(local_experts)
    global_e = int(global_experts)

    @torch.no_grad()
    def _bf16_moe_load_weights(
        self_re: torch.nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        remaining: list[tuple[str, torch.Tensor]] = []
        w13_param = self_re.w13_weight
        w2_param = self_re.w2_weight
        w13_tail = (int(w13_param.shape[1]), int(w13_param.shape[2]))
        w2_tail = (int(w2_param.shape[1]), int(w2_param.shape[2]))
        for expert_name, loaded_weight in weights:
            clean = expert_name.removeprefix("experts.")
            if loaded_weight.ndim == 3 and clean in (
                "gate_up_proj",
                "gate_up_proj.weight",
                "w13_weight",
            ):
                local_slice = slice_local_experts_3d(
                    self_re,
                    loaded_weight,
                    owner=owner_i,
                    local_experts=local_e,
                    global_experts=global_e,
                    expected_tail=w13_tail,
                    name=expert_name,
                )
                w13_param.data.copy_(local_slice)
                yield "w13_weight"
                continue
            if loaded_weight.ndim == 3 and clean in (
                "down_proj",
                "down_proj.weight",
                "w2_weight",
            ):
                local_slice = slice_local_experts_3d(
                    self_re,
                    loaded_weight,
                    owner=owner_i,
                    local_experts=local_e,
                    global_experts=global_e,
                    expected_tail=w2_tail,
                    name=expert_name,
                )
                w2_param.data.copy_(local_slice)
                yield "w2_weight"
                continue
            remaining.append((expert_name, loaded_weight))

        if remaining and callable(orig_load_weights):
            yield from orig_load_weights(remaining)
        elif remaining:
            keys = [k for k, _ in remaining]
            raise ValueError(
                f"Unhandled weight keys in Qwen3.8 BF16 RoutedExperts: {keys}"
            )

    routed_experts._qwen38_bf16_3d_loader_installed = True
    routed_experts._qwen38_bf16_owner = owner_i
    routed_experts._qwen38_bf16_local_experts = local_e
    routed_experts._qwen38_bf16_global_experts = global_e
    # _bf16_moe_load_weights copies directly into live GPU w13_weight/w2_weight storage
    # preserving data_ptr() for CUDA Graphs; skip layerwise meta-tensor replacement so
    # Step 1+ reloads never silently no-op on meta tensors.
    routed_experts._skip_layerwise_reload = True
    routed_experts.load_weights = types.MethodType(_bf16_moe_load_weights, routed_experts)  # type: ignore[method-assign]
    return routed_experts


def _resolve_moe_spec(text_config):
    from invariant_kernel.kernels.qwen38.spec import (
        resolve_qwen4_spec,
        resolve_qwen4_spec_from_dims,
    )

    try:
        return resolve_qwen4_spec(text_config)
    except ValueError:
        return resolve_qwen4_spec_from_dims(
            int(getattr(text_config, 'hidden_size', 0)),
            num_experts=getattr(text_config, 'num_experts', None),
        )


def _init(self,vllm_config,prefix='',reduce_results=True):
    if not reduce_results:
        raise RuntimeError('Q38 canonical MoE requires reduce_results=True (no HC sequence parallel)')
    p,c = vllm_config.parallel_config,vllm_config.model_config.hf_text_config
    if (p.tensor_parallel_size not in (1, 2, 4, 8)
            or (p.tensor_parallel_size > 1 and not p.enable_expert_parallel)
            or p.data_parallel_size != 1 or p.use_sequence_parallel_moe
            or p.enable_eplb or p.enable_dbo or vllm_config.quant_config is not None):
        raise RuntimeError('Q38 canonical MoE requires BF16 TP/EP in {1, 2, 4, 8}, DP1, no EPLB/DBO/sequence parallel')
    if getattr(p,'expert_placement_strategy','linear') != 'linear':
        raise RuntimeError('Q38 canonical MoE requires contiguous linear EP ownership')
    try:
        spec = _resolve_moe_spec(c)
    except ValueError as exc:
        raise RuntimeError(f'unsupported Qwen4 canonical MoE geometry/routing: {exc}') from exc
    moe_geom = spec.moe
    if (c.hidden_size,c.num_experts,c.num_experts_per_tok,c.moe_intermediate_size,
            c.shared_expert_intermediate_size) != (
            moe_geom.hidden_size,
            moe_geom.num_experts,
            moe_geom.top_k,
            moe_geom.intermediate_size,
            moe_geom.shared_intermediate,
    ) or not getattr(c, 'norm_topk_prob', True):
        raise RuntimeError('unsupported Qwen4 canonical MoE geometry/routing')
    if c.hidden_act != 'silu':
        raise RuntimeError('Q38 canonical MoE requires SiLU')
    if vllm_config.model_config.dtype != torch.bfloat16:
        raise RuntimeError('Q38 canonical MoE requires BF16')
    if vllm_config.kernel_config.moe_backend not in ('auto','triton'):
        raise RuntimeError('Q38 canonical MoE requires the native canonical Triton weight loader')
    vllm_config.kernel_config.moe_backend = 'triton'
    fp8_w8a8, fp8_use_ue8m0, _ = qwen38_fp8_policy(vllm_config)
    if fp8_w8a8:
        with fp8_routed_experts_creation_context():
            _ORIGINAL_INIT(self, vllm_config=vllm_config, prefix=prefix)
    else:
        _ORIGINAL_INIT(self, vllm_config=vllm_config, prefix=prefix)
    if self.shared_expert is None or self.replicate_shared_expert or self.is_fused_shared_expert_enabled:
        raise RuntimeError(f'Q38 requires separate TP{p.tensor_parallel_size} shared-expert Parameters')
    from vllm.distributed import get_ep_group
    group = get_ep_group()
    if group.world_size not in (1, 2, 4, 8) or group.world_size != p.tensor_parallel_size:
        raise RuntimeError('Q38 canonical MoE requires EP world_size == TP size in {1, 2, 4, 8}')
    from invariant_kernel.kernels.qwen38.moe import QWEN38_MOE_STRUCTURAL_MAX_TOKENS
    self._canonical_moe_owner = group.rank_in_group
    self._canonical_moe_hidden_size = int(moe_geom.hidden_size)
    self._canonical_moe_global_experts = int(moe_geom.num_experts)
    self._canonical_moe_max_tokens = max(
        int(vllm_config.scheduler_config.max_num_batched_tokens),
        int(vllm_config.compilation_config.max_cudagraph_capture_size or 0))
    if not 0 < self._canonical_moe_max_tokens <= QWEN38_MOE_STRUCTURAL_MAX_TOKENS:
        raise RuntimeError(
            f'Q38 canonical MoE capacity exceeds {QWEN38_MOE_STRUCTURAL_MAX_TOKENS}')
    self._qwen38_fp8_w8a8 = bool(fp8_w8a8)
    self._qwen38_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
    local_experts = int(moe_geom.num_experts) // group.world_size
    if fp8_w8a8:
        convert_qwen38_routed_experts_to_fp8(
            self.experts.routed_experts,
            owner=self._canonical_moe_owner,
            local_experts=local_experts,
            use_ue8m0=self._qwen38_fp8_use_ue8m0,
            global_experts=int(moe_geom.num_experts),
            hidden_size=int(moe_geom.hidden_size),
            intermediate_size=int(moe_geom.intermediate_size),
        )
    else:
        experts = getattr(self, "experts", None)
        routed_experts = getattr(experts, "routed_experts", None)
        if routed_experts is not None:
            install_qwen38_bf16_3d_routed_experts_loader(
                routed_experts,
                owner=self._canonical_moe_owner,
                local_experts=local_experts,
                global_experts=int(moe_geom.num_experts),
            )


def _forward(self,hidden_states,already_sequence_parallel=False):
    if already_sequence_parallel:
        raise RuntimeError('Q38 canonical MoE does not accept sequence-parallel input')
    from invariant_kernel.integrations.vllm.symm_p2p import (
        can_symm_tp_all_reduce_with_pre_addend,
        symm_tp_all_reduce_with_pre_addend,
    )
    from vllm.distributed import tensor_model_parallel_all_reduce
    experts = self.experts.routed_experts
    gate_up = self.shared_expert.gate_up_proj.weight
    half = gate_up.shape[0] // 2
    hidden_size = int(getattr(self, '_canonical_moe_hidden_size', hidden_states.shape[-1]))
    x_2d = hidden_states.reshape(-1, hidden_size).contiguous()
    use_pre_addend = can_symm_tp_all_reduce_with_pre_addend()
    if getattr(self, '_qwen38_fp8_w8a8', False):
        if not getattr(experts, '_fp8_ready', False):
            raise RuntimeError(
                'Q38 FP8 rollout MoE ran before post-load runtime preparation'
            )
        if use_pre_addend:
            routed, shared = qwen38_rollout_fp8_moe_split(
                x_2d,
                self.gate.weight,
                experts._w13_fp8,
                experts._w13_scale,
                experts._w2_fp8,
                experts._w2_scale,
                gate_up[:half],
                gate_up[half:],
                self.shared_expert.down_proj.weight,
                self.shared_expert_gate.weight,
                self._canonical_moe_owner,
                self._canonical_moe_max_tokens,
                self._qwen38_fp8_use_ue8m0,
                None,
            )
            return symm_tp_all_reduce_with_pre_addend(routed, shared).view_as(hidden_states)
        local = qwen38_rollout_fp8_moe(
            x_2d,
            self.gate.weight,
            experts._w13_fp8,
            experts._w13_scale,
            experts._w2_fp8,
            experts._w2_scale,
            gate_up[:half],
            gate_up[half:],
            self.shared_expert.down_proj.weight,
            self.shared_expert_gate.weight,
            self._canonical_moe_owner,
            self._canonical_moe_max_tokens,
            self._qwen38_fp8_use_ue8m0,
            None,
        )
    else:
        if use_pre_addend:
            routed, shared = qwen38_rollout_moe_split(
                x_2d,
                self.gate.weight,
                experts.w13_weight,
                experts.w2_weight,
                gate_up[:half],
                gate_up[half:],
                self.shared_expert.down_proj.weight,
                self.shared_expert_gate.weight,
                self._canonical_moe_owner,
                self._canonical_moe_max_tokens,
                None,
            )
            return symm_tp_all_reduce_with_pre_addend(routed, shared).view_as(hidden_states)
        local = qwen38_rollout_moe(x_2d,self.gate.weight,
            experts.w13_weight,experts.w2_weight,gate_up[:half],gate_up[half:],
            self.shared_expert.down_proj.weight,self.shared_expert_gate.weight,
            self._canonical_moe_owner,self._canonical_moe_max_tokens,None)
    # Exactly one native TP reduction (no-op for TP=1; canonical P2P tree for TP={2,4,8}).
    return tensor_model_parallel_all_reduce(local).view_as(hidden_states)


def install_qwen38_complete_moe():
    global _INSTALLED,_ORIGINAL_INIT
    from .qwen4_moe_bridge import install_vllm_qwen4_moe_bridge

    try:
        install_vllm_qwen4_moe_bridge()
    except (ImportError, ModuleNotFoundError):
        pass
    import vllm.models.qwen4_exp.nvidia.model as model
    installed_version = version('vllm')
    supported = {'0.28.1rc1.dev132+ge126687a9', '0.29.0', '0.32.0', '0.35.0rc1', '0.35.0'}
    if installed_version not in supported and installed_version.partition('+')[0] not in supported:
        raise RuntimeError('Q38 complete MoE requires pinned vLLM e126687a, v0.29.0, v0.32.0, or v0.35.0')
    expected_digests = {
        'e9ee63d7921d1fba937a3674320225a1f914e668d5a2f91dbde11dfc70e2214e',
        '57db5f72c89dcecd9f595b466e7f87cb4efc6063cf55b1c99a536fd6e5f807c5',
        '2260e898d1960a8f71bc30d0a810ac3bdedb23bab478d89a21fc5e9e2e61526a',
    }
    if hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest() not in expected_digests:
        raise RuntimeError('Q38 native model source digest differs from the declared candidate')
    if os.environ.get('VLLM_BATCH_INVARIANT') != '1':
        raise RuntimeError('Q38 complete MoE requires VLLM_BATCH_INVARIANT=1')
    algo = os.environ.get('VLLM_CUSTOM_ALLREDUCE_ALGO')
    if algo not in (None, 'symm_p2p', '1stage'):
        raise RuntimeError(f'Q38 complete MoE does not support VLLM_CUSTOM_ALLREDUCE_ALGO={algo!r}')
    cls = model.Qwen4ExpSparseMoeBlock
    if _INSTALLED:
        if cls.__init__ is not _init or cls.forward is not _forward:
            raise RuntimeError('Q38 complete MoE binding changed after installation')
        return True
    _ORIGINAL_INIT = cls.__init__
    cls.__init__,cls.forward = _init,_forward
    _INSTALLED = True
    return True
