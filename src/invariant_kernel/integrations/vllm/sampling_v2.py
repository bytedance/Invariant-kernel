# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared vLLM Model Runner V2 0-ULP sampler & prompt-logprob wrapper.

Parameterizes per-model 0-ULP selected-token logprob reductions alongside exact
IEEE FP32 temperature scaling (``tl.div_rn``) in one shared V2 sampler and
prompt-logprob implementation:

- **Qwen3.5** (vocab ``248320``): SM100 ``launch_sm100_selected_logprobs`` with
  ``max_contiguous_4=True`` and ``scalar_topk=True`` for single-token queries.
- **GLM-5.3** (vocab ``154880``): SM100 ``launch_sm100_selected_logprobs`` with
  ``max_contiguous_4=True`` and ``scalar_topk=True`` for single-token queries.
- **Qwen3.8** / **Qwen4-35B** (vocab ``248320``): SM100
  ``launch_sm100_selected_logprobs`` with ``max_contiguous_4=False`` and
  ``scalar_topk=False``.
- **Gemma 4** (vocab ``262144``): SM100 ``gemma4_log_softmax`` with multimodal
  placeholder suppression ``(258880, 258884)``.

Active runtime wiring today: **Qwen3.5** (:mod:`integrations.vllm.qwen3_5.native_gdn`)
and **GLM-5.3** (:mod:`integrations.vllm.glm5.config`) wrap both ``self.sampler``
(:func:`wrap_v2_sampler`) and ``self.prompt_logprobs_worker``
(:func:`wrap_v2_prompt_logprobs_worker`) on ``GPUModelRunner.load_model``;
**Qwen3.8** / **Qwen4-35B** and **Gemma 4** define canonical
:class:`InvariantV2SamplerConfig` contracts here for direct use and future V2
runner wiring without yet hooking ``GPUModelRunner``. Requests asking for V2
``prompt_logprobs`` / ``prompt_logprob_token_ids`` fail closed with
``RuntimeError`` unless :class:`InvariantV2PromptLogprobsWorker` is explicitly
wired, preventing silent fallback to upstream non-0-ULP kernels.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
import threading
from types import MethodType
from typing import Any

import numpy as np
import torch
import triton

from invariant_kernel.kernels.common.logprob.vocab_ops import (
    _invariant_exact_temperature_kernel,
    apply_exact_temperature,
)


QWEN_V2_VOCAB_SIZE = 248_320
GEMMA4_V2_VOCAB_SIZE = 262_144
GLM5_V2_VOCAB_SIZE = 154_880
GEMMA4_SUPPRESSED_TOKEN_IDS: tuple[int, ...] = (258880, 258884)


@dataclass(frozen=True)
class InvariantV2SamplerConfig:
    """Per-model arithmetic contract for vLLM V2 0-ULP sampling & logprobs."""

    model_name: str
    vocab_size: int
    max_contiguous_4: bool = True
    scalar_topk_when_single: bool = True
    suppress_token_ids: tuple[int, ...] = ()
    use_gemma4_log_softmax: bool = False
    allow_prompt_logprobs: bool = False


QWEN35_V2_SAMPLER_CONFIG = InvariantV2SamplerConfig(
    model_name="qwen35",
    vocab_size=QWEN_V2_VOCAB_SIZE,
    max_contiguous_4=True,
    scalar_topk_when_single=True,
)

QWEN38_V2_SAMPLER_CONFIG = InvariantV2SamplerConfig(
    model_name="qwen38",
    vocab_size=QWEN_V2_VOCAB_SIZE,
    max_contiguous_4=False,
    scalar_topk_when_single=False,
)

QWEN4_35B_V2_SAMPLER_CONFIG = InvariantV2SamplerConfig(
    model_name="qwen4_35b",
    vocab_size=QWEN_V2_VOCAB_SIZE,
    max_contiguous_4=False,
    scalar_topk_when_single=False,
)

GEMMA4_V2_SAMPLER_CONFIG = InvariantV2SamplerConfig(
    model_name="gemma4",
    vocab_size=GEMMA4_V2_VOCAB_SIZE,
    max_contiguous_4=False,
    scalar_topk_when_single=False,
    suppress_token_ids=GEMMA4_SUPPRESSED_TOKEN_IDS,
    use_gemma4_log_softmax=True,
)

GLM5_V2_SAMPLER_CONFIG = InvariantV2SamplerConfig(
    model_name="glm5",
    vocab_size=GLM5_V2_VOCAB_SIZE,
    max_contiguous_4=True,
    scalar_topk_when_single=True,
)

_V2_SAMPLER_CONFIGS: dict[str, InvariantV2SamplerConfig] = {
    "qwen35": QWEN35_V2_SAMPLER_CONFIG,
    "qwen38": QWEN38_V2_SAMPLER_CONFIG,
    "qwen4_35b": QWEN4_35B_V2_SAMPLER_CONFIG,
    "gemma4": GEMMA4_V2_SAMPLER_CONFIG,
    "glm5": GLM5_V2_SAMPLER_CONFIG,
}


def get_v2_sampler_config(model_name: str) -> InvariantV2SamplerConfig:
    """Return the canonical V2 0-ULP sampler config for a supported model."""
    key = model_name.strip().lower()
    cfg = _V2_SAMPLER_CONFIGS.get(key)
    if cfg is None:
        supported = ", ".join(sorted(_V2_SAMPLER_CONFIGS))
        raise ValueError(
            f"Unsupported invariant V2 sampler model {model_name!r}; expected one of: {supported}"
        )
    return cfg


def compute_invariant_v2_token_logprobs(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    config: InvariantV2SamplerConfig,
    workspace: dict[str, torch.Tensor] | None = None,
    strict_0ulp: bool = True,
) -> torch.Tensor:
    """Compute exact 0-ULP selected-token logprobs matching training on SM100."""
    from invariant_kernel.kernels.common.arch import is_sm100

    batch_size, vocab_size = logits.shape
    num_logprobs = int(token_ids.shape[1])
    if logits.is_cuda and vocab_size == config.vocab_size and is_sm100(logits.device):
        ids = token_ids.to(torch.int64)
        if not ids.is_contiguous():
            ids = ids.contiguous()
        if config.use_gemma4_log_softmax:
            from invariant_kernel.kernels.gemma4.head.log_softmax import (
                gemma4_log_softmax,
            )

            logprobs = gemma4_log_softmax(
                logits.float(),
                dim=-1,
                suppress_token_ids=config.suppress_token_ids,
            )
            return logprobs.gather(-1, ids).to(torch.float32)

        from invariant_kernel.kernels.common.logprob.sm100_selected import (
            launch_sm100_selected_logprobs,
        )

        logits_2d = logits if logits.is_contiguous() else logits.contiguous()
        output = logits.new_empty((batch_size, num_logprobs), dtype=torch.float32)
        if num_logprobs == 1 and config.scalar_topk_when_single:
            launch_sm100_selected_logprobs(
                logits_2d,
                ids.view(-1),
                output.view(-1),
                num_token_ids=1,
                max_contiguous_4=config.max_contiguous_4,
                scalar_topk=True,
                workspace=workspace,
            )
        else:
            launch_sm100_selected_logprobs(
                logits_2d,
                ids,
                output,
                num_token_ids=num_logprobs,
                max_contiguous_4=config.max_contiguous_4,
                scalar_topk=False,
                workspace=workspace,
            )
        return output

    if strict_0ulp:
        raise RuntimeError(
            f"Invariant V2 0-ULP logprobs for {config.model_name} require SM100 CUDA "
            f"logits with vocab_size={config.vocab_size}, got device={logits.device}, "
            f"vocab_size={vocab_size}"
        )

    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    return compute_token_logprobs(logits, token_ids)


def compute_invariant_v2_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state: Any = None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
    *,
    config: InvariantV2SamplerConfig,
    workspace: dict[str, torch.Tensor] | None = None,
    strict_0ulp: bool = True,
) -> Any:
    """Compute vLLM V2 ``LogprobsTensors`` using the model's 0-ULP logprob core."""
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.sample.logprob import (
        _fill_logprob_token_ids_kernel,
        _ranks_kernel,
    )

    assert num_logprobs >= 0
    batch_size, vocab_size = logits.shape

    if max_per_req_token_ids == 0:
        logprob_token_ids = sampled_token_ids.unsqueeze(-1)
        if num_logprobs > 0:
            topk_indices = torch.topk(logits, num_logprobs, dim=-1).indices
            logprob_token_ids = torch.cat((logprob_token_ids, topk_indices), dim=1)
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
        else:
            scores = compute_invariant_v2_token_logprobs(
                logits,
                logprob_token_ids,
                config=config,
                workspace=workspace,
                strict_0ulp=strict_0ulp,
            )
    else:
        assert logprob_token_ids_state is not None
        assert expanded_idx_mapping is not None
        if num_logprobs > 0:
            topk_token_ids = torch.topk(logits, num_logprobs, dim=-1).indices
            topk_token_ids = topk_token_ids.to(torch.int32)
        else:
            topk_token_ids = logprob_token_ids_state.token_ids.gpu
        num_cols = max(num_logprobs, max_per_req_token_ids)
        logprob_token_ids = sampled_token_ids.new_zeros((batch_size, 1 + num_cols))
        valid_mask = torch.zeros_like(logprob_token_ids, dtype=torch.bool)
        _fill_logprob_token_ids_kernel[(batch_size,)](
            logprob_token_ids,
            logprob_token_ids.stride(0),
            valid_mask,
            valid_mask.stride(0),
            sampled_token_ids,
            topk_token_ids,
            topk_token_ids.stride(0),
            expanded_idx_mapping,
            logprob_token_ids_state.num_token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu.stride(0),
            NUM_TOPK=num_logprobs,
            PADDED_COLS=triton.next_power_of_2(num_cols),
        )
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
        else:
            scores = compute_invariant_v2_token_logprobs(
                logits,
                logprob_token_ids,
                config=config,
                workspace=workspace,
                strict_0ulp=strict_0ulp,
            )
        scores = scores.masked_fill(~valid_mask, float("-inf"))

    token_ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
    _ranks_kernel[(batch_size,)](
        token_ranks,
        logits,
        logits.stride(0),
        sampled_token_ids,
        vocab_size,
        BLOCK_SIZE=8192,
    )
    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=token_ranks,
        cu_num_generated_tokens=None if is_tensor else cu_num_logits,
        cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
    )


def _install_exact_temperature(base_sampler: Any) -> None:
    """Replace approximate Triton division in V2 temperature scaling with IEEE ``div_rn``."""
    sampling_states = getattr(base_sampler, "sampling_states", None)
    if sampling_states is None or getattr(
        sampling_states, "_invariant_exact_temp_installed", False
    ):
        return

    def _exact_apply_temperature(
        state_self: Any,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> None:
        temp_np = state_self.temperature.np[idx_mapping_np]
        if np.all((temp_np == 0.0) | (temp_np == 1.0)):
            return
        apply_exact_temperature(
            logits, expanded_idx_mapping, state_self.temperature.gpu
        )

    sampling_states.apply_temperature = MethodType(
        _exact_apply_temperature, sampling_states
    )
    sampling_states._invariant_exact_temp_installed = True


_WARMUP_SCOPE_STATE = threading.local()


@contextmanager
def _vllm_sampler_warmup_scope():
    """Mark thread-local vLLM startup warmup where ``SamplingParams.for_sampler_warmup()`` runs.

    ``vllm>=0.35`` sets ``prompt_logprobs=1`` inside ``SamplingParams.for_sampler_warmup()``
    for ``GPUModelRunner._dummy_sampler_run`` and ``vllm.v1.worker.gpu.warmup._warmup_kernels``.
    Scoping bypass strictly to those two startup-only warmup entry points lets models without
    ``wrap_v2_prompt_logprobs_worker()`` complete profiling/warmup while keeping all real
    requests strictly fail-closed.
    """
    depth = int(getattr(_WARMUP_SCOPE_STATE, "depth", 0))
    _WARMUP_SCOPE_STATE.depth = depth + 1
    try:
        yield
    finally:
        _WARMUP_SCOPE_STATE.depth = depth


def _in_vllm_sampler_warmup() -> bool:
    return int(getattr(_WARMUP_SCOPE_STATE, "depth", 0)) > 0


def _install_vllm_warmup_guard() -> None:
    """Idempotently wrap vLLM V2 startup warmup hooks with ``_vllm_sampler_warmup_scope``."""
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except Exception:
        GPUModelRunner = None

    if GPUModelRunner is not None:
        orig_dummy = getattr(GPUModelRunner, "_dummy_sampler_run", None)
        if orig_dummy is not None and not getattr(
            orig_dummy, "_batch_invariant_warmup_guarded", False
        ):
            @wraps(orig_dummy)
            def _guarded_dummy_sampler_run(self: Any, *args: Any, **kwargs: Any) -> Any:
                with _vllm_sampler_warmup_scope():
                    return orig_dummy(self, *args, **kwargs)

            _guarded_dummy_sampler_run._batch_invariant_warmup_guarded = True  # type: ignore[attr-defined]
            GPUModelRunner._dummy_sampler_run = _guarded_dummy_sampler_run  # type: ignore[method-assign]

    try:
        from vllm.v1.worker.gpu import warmup as gpu_warmup
    except Exception:
        gpu_warmup = None

    if gpu_warmup is not None:
        for fn_name in (
            "_warmup_kernels",
            "run_mixed_prefill_decode_warmup",
            "run_kv_cache_sizing_warmup",
        ):
            orig_warmup = getattr(gpu_warmup, fn_name, None)
            if orig_warmup is not None and not getattr(
                orig_warmup, "_batch_invariant_warmup_guarded", False
            ):
                @wraps(orig_warmup)
                def _guarded_warmup(*args: Any, _orig: Any = orig_warmup, **kwargs: Any) -> Any:
                    with _vllm_sampler_warmup_scope():
                        return _orig(*args, **kwargs)

                _guarded_warmup._batch_invariant_warmup_guarded = True  # type: ignore[attr-defined]
                setattr(gpu_warmup, fn_name, _guarded_warmup)


class InvariantV2Sampler:
    """Shared vLLM V2 sampler wrapper preserving 0-ULP logprobs & temperature.

    Fails closed with ``RuntimeError`` on any non-0-ULP device or vocabulary,
    symmetrically with :class:`InvariantV2PromptLogprobsWorker`.
    """

    def __init__(
        self,
        base_sampler: Any,
        *,
        config: InvariantV2SamplerConfig,
    ) -> None:
        self._base = base_sampler
        self._config = config
        self._workspace: dict[str, torch.Tensor] = {}
        self._prompt_logprobs_wired = bool(config.allow_prompt_logprobs)
        # Never dispatch to FlashInfer rejection sampling in batch-invariant mode.
        if hasattr(base_sampler, "use_flashinfer"):
            base_sampler.use_flashinfer = False
        _install_exact_temperature(base_sampler)
        _install_vllm_warmup_guard()

    @property
    def config(self) -> InvariantV2SamplerConfig:
        return self._config

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def clear_workspace(self) -> None:
        """Release cached per-step logprob scratch buffers (safe across sleep/wake)."""
        self._workspace.clear()

    def clear(self) -> None:
        self.clear_workspace()

    def add_request(self, req_idx: int, sampling_params: Any) -> None:
        wants_prompt_lp = getattr(sampling_params, "prompt_logprobs", None) is not None
        wants_prompt_tid = (
            getattr(sampling_params, "prompt_logprob_token_ids", None) is not None
        )
        if (
            (wants_prompt_lp or wants_prompt_tid)
            and not self._prompt_logprobs_wired
            and not _in_vllm_sampler_warmup()
        ):
            raise RuntimeError(
                f"vLLM V2 prompt_logprobs / prompt_logprob_token_ids is rejected for "
                f"{self._config.model_name} because upstream PromptLogprobsWorker uses a "
                "non-0-ULP logprob reduction; wire wrap_v2_prompt_logprobs_worker() to "
                "enable 0-ULP prompt logprobs."
            )
        self._base.add_request(req_idx, sampling_params)

    def __call__(self, logits: torch.Tensor, input_batch: Any) -> Any:
        from vllm.config.model import PROCESSED_LOGPROBS_MODES
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.metrics.logits import get_num_nans
        from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors

        base = self._base
        expanded_idx_mapping = input_batch.expanded_idx_mapping
        idx_mapping = input_batch.idx_mapping
        idx_mapping_np = input_batch.idx_mapping_np
        cu_num_logits_np = input_batch.cu_num_logits_np
        expanded_local_pos = input_batch.expanded_local_pos
        pos = input_batch.positions[input_batch.logits_indices]
        input_ids = input_batch.input_ids[input_batch.logits_indices]
        seq_lens_upper_bound_np = input_batch.seq_lens_cpu_upper_bound.numpy()

        num_nans = get_num_nans(logits) if base.compute_nans else None
        logprobs_dims = base.get_logprobs_dims(idx_mapping_np)

        sampled, processed_logits = base.sample(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            return_logprobs=logprobs_dims is not None,
        )

        if base.trace_replay_state is not None:
            base.trace_replay_state.apply_trace(sampled, idx_mapping)

        if logprobs_dims is not None:
            num_logprobs, max_per_req_token_ids = logprobs_dims
            lp_logits = (
                processed_logits
                if base.logprobs_mode in PROCESSED_LOGPROBS_MODES
                else logits
            )
            expanded_logits = lp_logits.shape[0] != idx_mapping_np.shape[0]
            cu_num_logits = cu_num_logits_np.tolist() if expanded_logits else None
            logprobs_tensors = compute_invariant_v2_topk_scores(
                lp_logits,
                num_logprobs,
                sampled,
                cu_num_logits,
                logprob_token_ids_state=base.logprob_token_ids_state,
                expanded_idx_mapping=input_batch.expanded_idx_mapping,
                max_per_req_token_ids=max_per_req_token_ids,
                logits_mode=base.logprobs_mode in ("raw_logits", "processed_logits"),
                config=self._config,
                workspace=self._workspace,
                strict_0ulp=True,
            )
        else:
            logprobs_tensors = None

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            base.req_states.prefill_len.gpu,
        )

        sampling_mask_tensors = None
        if base.return_sampling_mask:
            max_num_kept = int(np.max(base.sampling_states.top_k.np[idx_mapping_np]))
            sampling_mask_tensors = SamplingMaskTensors.from_logits(
                processed_logits,
                input_batch.cu_num_logits,
                num_sampled,
                max_num_kept,
            )

        return SamplerOutput(
            sampled_token_ids=sampled.view(-1, 1),
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=sampling_mask_tensors,
        )


class InvariantV2PromptLogprobsWorker:
    """Strict 0-ULP wrapper for vLLM V2 ``PromptLogprobsWorker``.

    Routes both ``compute_prompt_logprobs`` and ``compute_prompt_token_id_logprobs``
    through ``compute_invariant_v2_token_logprobs(..., strict_0ulp=True)`` and
    fails closed with ``RuntimeError`` on any non-0-ULP device or vocabulary.
    """

    def __init__(
        self,
        base_worker: Any,
        *,
        config: InvariantV2SamplerConfig,
    ) -> None:
        self._base = base_worker
        self._config = config
        self._workspace: dict[str, torch.Tensor] = {}

    @property
    def config(self) -> InvariantV2SamplerConfig:
        return self._config

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def clear_workspace(self) -> None:
        """Release cached per-step logprob scratch buffers (safe across sleep/wake)."""
        self._workspace.clear()

    def clear(self) -> None:
        self.clear_workspace()

    def compute_prompt_token_id_logprobs(
        self,
        logits_fn: Callable[[torch.Tensor], torch.Tensor],
        hidden_states: torch.Tensor,
        input_batch: Any,
        prompt_lens: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        from vllm.v1.worker.gpu.sample.prompt_logprob import CHUNK_SIZE

        base = self._base
        if not base.token_id_scores:
            return {}
        logits_mode = base.logprobs_mode in ("raw_logits", "processed_logits")
        out: dict[str, torch.Tensor] = {}
        for i, req_id in enumerate(input_batch.req_ids):
            req = base.token_id_scores.get(req_id)
            if req is None:
                continue
            prompt_len = int(prompt_lens[input_batch.idx_mapping_np[i]])
            chunk_start = int(input_batch.num_computed_prefill_tokens_np[i])
            chunk_end = chunk_start + int(input_batch.num_scheduled_tokens[i])
            if chunk_start >= prompt_len or prompt_len < input_batch.prefill_len_np[i]:
                base.token_id_scores.pop(req_id, None)
                continue
            if req.scores is None:
                if chunk_start > req.start:
                    base.token_id_scores.pop(req_id, None)
                    continue
                req.scores = torch.empty_like(req.token_ids, dtype=torch.float32)
            lo = max(req.start, chunk_start)
            hi = min(chunk_end, prompt_len - 1)
            base_off = int(input_batch.query_start_loc_np[i]) - chunk_start
            for a in range(lo, hi, CHUNK_SIZE):
                b = min(a + CHUNK_SIZE, hi)
                logits = logits_fn(hidden_states[base_off + a : base_off + b])
                ids = req.token_ids[a - req.start : b - req.start]
                req.scores[a - req.start : b - req.start] = (
                    logits.gather(-1, ids)
                    if logits_mode
                    else compute_invariant_v2_token_logprobs(
                        logits,
                        ids,
                        config=self._config,
                        workspace=self._workspace,
                        strict_0ulp=True,
                    )
                )
            if chunk_end >= prompt_len:
                req.scores.masked_fill_(req.pad, float("-inf"))
                out[req_id] = req.scores
                base.token_id_scores.pop(req_id, None)
        return out

    def compute_prompt_logprobs(
        self,
        logits_fn: Callable[[torch.Tensor], torch.Tensor],
        hidden_states: torch.Tensor,
        input_batch: Any,
        all_token_ids: torch.Tensor,
        num_computed_tokens: torch.Tensor,
        prompt_lens: np.ndarray,
    ) -> dict[str, Any]:
        from vllm.v1.outputs import LogprobsTensors
        from vllm.v1.worker.gpu.sample.prompt_logprob import (
            CHUNK_SIZE,
            get_prompt_logprobs_token_ids,
        )

        base = self._base
        idx_mapping_np = input_batch.idx_mapping_np
        needs_prompt_logprobs = base.uses_prompt_logprobs[idx_mapping_np]
        if not np.any(needs_prompt_logprobs):
            return {}

        num_prompt_logprobs = base.num_prompt_logprobs[idx_mapping_np]
        req_prompt_lens = prompt_lens[idx_mapping_np]
        computed_prefill = input_batch.num_computed_prefill_tokens_np
        includes_prompt = computed_prefill < req_prompt_lens
        resumed_after_prompt = req_prompt_lens < input_batch.prefill_len_np
        needs_prompt_logprobs &= includes_prompt & ~resumed_after_prompt
        if not np.any(needs_prompt_logprobs):
            return {}

        requested_num_prompt_logprobs = num_prompt_logprobs[needs_prompt_logprobs]
        max_num_prompt_logprobs = (
            -1
            if np.any(requested_num_prompt_logprobs == -1)
            else int(requested_num_prompt_logprobs.max())
        )
        prompt_logprobs_token_ids = get_prompt_logprobs_token_ids(
            input_batch.num_tokens,
            input_batch.query_start_loc,
            input_batch.idx_mapping,
            num_computed_tokens,
            all_token_ids,
        ).to(torch.int64)

        logits_mode = base.logprobs_mode in ("raw_logits", "processed_logits")
        prompt_hidden_states = hidden_states[: input_batch.num_tokens]
        token_ids_chunks: list[torch.Tensor] = []
        scores_chunks: list[torch.Tensor] = []
        ranks_chunks: list[torch.Tensor] = []
        for start_idx in range(0, prompt_logprobs_token_ids.shape[0], CHUNK_SIZE):
            end_idx = start_idx + CHUNK_SIZE
            prompt_logits = logits_fn(prompt_hidden_states[start_idx:end_idx])
            requested_num = (
                prompt_logits.shape[-1]
                if max_num_prompt_logprobs == -1
                else max_num_prompt_logprobs
            )
            result = compute_invariant_v2_topk_scores(
                prompt_logits,
                requested_num,
                prompt_logprobs_token_ids[start_idx:end_idx],
                logits_mode=logits_mode,
                config=self._config,
                workspace=self._workspace,
                strict_0ulp=True,
            )
            token_ids_chunks.append(result.logprob_token_ids)
            scores_chunks.append(result.logprobs)
            ranks_chunks.append(result.selected_token_ranks)

        prompt_token_ids = (
            torch.cat(token_ids_chunks, dim=0)
            if len(token_ids_chunks) > 1
            else token_ids_chunks[0]
        )
        prompt_logprobs = (
            torch.cat(scores_chunks, dim=0)
            if len(scores_chunks) > 1
            else scores_chunks[0]
        )
        prompt_ranks = (
            torch.cat(ranks_chunks, dim=0)
            if len(ranks_chunks) > 1
            else ranks_chunks[0]
        )

        pos_after_step = computed_prefill + input_batch.num_scheduled_tokens
        is_prompt_chunked = pos_after_step < req_prompt_lens
        query_start_loc_np = input_batch.query_start_loc_np
        prompt_logprobs_dict: dict[str, Any] = {}
        for i, req_id in enumerate(input_batch.req_ids):
            if not needs_prompt_logprobs[i]:
                continue
            req_is_prompt_chunked = is_prompt_chunked[i]
            req_num_prompt_logprobs = int(num_prompt_logprobs[i])
            start_idx = query_start_loc_np[i]
            end_idx = query_start_loc_np[i + 1]
            assert start_idx < end_idx, (
                f"start_idx ({start_idx}) >= end_idx ({end_idx})"
            )
            if not req_is_prompt_chunked:
                end_idx -= 1
            width = (
                prompt_logprobs.shape[1]
                if req_num_prompt_logprobs == -1
                else req_num_prompt_logprobs + 1
            )
            logprobs = (
                None
                if start_idx >= end_idx
                else LogprobsTensors(
                    logprob_token_ids=prompt_token_ids[start_idx:end_idx, :width],
                    logprobs=prompt_logprobs[start_idx:end_idx, :width],
                    selected_token_ranks=prompt_ranks[start_idx:end_idx],
                )
            )
            prompt_logprobs_list = base.in_progress_prompt_logprobs[req_id]
            if logprobs is not None and (req_is_prompt_chunked or prompt_logprobs_list):
                prompt_logprobs_list.append(logprobs)
            if req_is_prompt_chunked:
                continue
            if prompt_logprobs_list:
                logprobs = LogprobsTensors.cat(prompt_logprobs_list)
                prompt_logprobs_list.clear()
            if logprobs is None:
                continue
            prompt_logprobs_dict[req_id] = logprobs
        return prompt_logprobs_dict


def wrap_v2_sampler(
    sampler: Any,
    *,
    config: InvariantV2SamplerConfig | str = QWEN35_V2_SAMPLER_CONFIG,
) -> InvariantV2Sampler:
    """Wrap a vLLM V2 Sampler with 0-ULP logprobs & exact temperature scaling."""
    resolved = get_v2_sampler_config(config) if isinstance(config, str) else config
    if isinstance(sampler, InvariantV2Sampler):
        if sampler.config != resolved:
            raise ValueError(
                f"V2 sampler already wrapped with {sampler.config.model_name!r}, "
                f"cannot re-wrap with {resolved.model_name!r}"
            )
        return sampler
    return InvariantV2Sampler(sampler, config=resolved)


def wrap_v2_prompt_logprobs_worker(
    worker: Any,
    *,
    config: InvariantV2SamplerConfig | str,
    sampler: InvariantV2Sampler | None = None,
) -> InvariantV2PromptLogprobsWorker:
    """Wrap a vLLM V2 PromptLogprobsWorker with strict 0-ULP logprob reductions."""
    resolved = get_v2_sampler_config(config) if isinstance(config, str) else config
    if isinstance(worker, InvariantV2PromptLogprobsWorker):
        if worker.config != resolved:
            raise ValueError(
                f"V2 prompt_logprobs worker already wrapped with {worker.config.model_name!r}, "
                f"cannot re-wrap with {resolved.model_name!r}"
            )
        wrapped = worker
    else:
        wrapped = InvariantV2PromptLogprobsWorker(worker, config=resolved)
    if sampler is not None:
        if sampler.config != resolved:
            raise ValueError(
                f"V2 prompt_logprobs config {resolved.model_name!r} does not match "
                f"sampler config {sampler.config.model_name!r}"
            )
        sampler._prompt_logprobs_wired = True
    return wrapped


def warmup_v2_selected_logprobs(
    device: Any,
    *,
    vocab_size: int,
    sampler_config: InvariantV2SamplerConfig,
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32),
) -> None:
    """Eagerly JIT-compile SM100 selected-logprob kernels using unpooled temporary buffers.

    Uses ``workspace=None`` so no persistent GPU allocations are captured inside
    vLLM's ``CuMemAllocator(tag='weights')`` scope during ``load_model``.
    """
    from invariant_kernel.kernels.common.arch import is_sm100
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        launch_sm100_selected_logprobs,
    )

    if device is None:
        return
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available() or not is_sm100(dev):
        return

    with torch.no_grad():
        ids_1 = torch.zeros((16,), dtype=torch.int64, device=dev)
        out_1 = torch.empty((16,), dtype=torch.float32, device=dev)
        ids_2 = torch.zeros((16, 2), dtype=torch.int64, device=dev)
        out_2 = torch.empty((16, 2), dtype=torch.float32, device=dev)
        for dtype in dtypes:
            logits_buf = torch.zeros((16, int(vocab_size)), dtype=dtype, device=dev)
            for rows in (1, 2, 16):
                launch_sm100_selected_logprobs(
                    logits_buf[:rows],
                    ids_1[:rows],
                    out_1[:rows],
                    num_token_ids=1,
                    max_contiguous_4=sampler_config.max_contiguous_4,
                    scalar_topk=sampler_config.scalar_topk_when_single,
                    workspace=None,
                )
                launch_sm100_selected_logprobs(
                    logits_buf[:rows],
                    ids_2[:rows],
                    out_2[:rows],
                    num_token_ids=2,
                    max_contiguous_4=sampler_config.max_contiguous_4,
                    scalar_topk=False,
                    workspace=None,
                )
            del logits_buf
        del ids_1, out_1, ids_2, out_2


def cleanup_v2_worker_before_sleep(
    worker: Any,
    *,
    level: int = 1,
    call_model_hook: bool = True,
) -> None:
    """Snapshot frozen model weights (when present) and clear eager sampler/FP8 scratch before sleep."""
    runner = getattr(worker, "model_runner", None)
    if call_model_hook and runner is not None:
        model = getattr(runner, "model", None)
        if model is not None and hasattr(model, "on_before_sleep"):
            model.on_before_sleep(level=int(level))

    if runner is not None:
        sampler = getattr(runner, "sampler", None)
        if sampler is not None and hasattr(sampler, "clear_workspace"):
            sampler.clear_workspace()
        prompt_worker = getattr(runner, "prompt_logprobs_worker", None)
        if prompt_worker is not None and hasattr(prompt_worker, "clear_workspace"):
            prompt_worker.clear_workspace()

    try:
        from invariant_kernel.kernels.common.fp8.quant import clear_fp8_stream_scratch

        clear_fp8_stream_scratch()
    except Exception:
        pass


def restore_v2_worker_after_wake_up(
    worker: Any,
    *,
    tags: list[str] | None = None,
) -> None:
    """Restore frozen model weights in place after vLLM ``wake_up()``."""
    runner = getattr(worker, "model_runner", None)
    model = None if runner is None else getattr(runner, "model", None)
    if model is not None and hasattr(model, "on_after_wake_up"):
        model.on_after_wake_up(tags=tags)


__all__ = [
    "GEMMA4_SUPPRESSED_TOKEN_IDS",
    "GEMMA4_V2_SAMPLER_CONFIG",
    "GLM5_V2_SAMPLER_CONFIG",
    "GLM5_V2_VOCAB_SIZE",
    "InvariantV2PromptLogprobsWorker",
    "InvariantV2Sampler",
    "InvariantV2SamplerConfig",
    "QWEN35_V2_SAMPLER_CONFIG",
    "QWEN38_V2_SAMPLER_CONFIG",
    "QWEN4_35B_V2_SAMPLER_CONFIG",
    "QWEN_V2_VOCAB_SIZE",
    "apply_exact_temperature",
    "cleanup_v2_worker_before_sleep",
    "compute_invariant_v2_token_logprobs",
    "compute_invariant_v2_topk_scores",
    "get_v2_sampler_config",
    "restore_v2_worker_after_wake_up",
    "warmup_v2_selected_logprobs",
    "wrap_v2_prompt_logprobs_worker",
    "wrap_v2_sampler",
]
