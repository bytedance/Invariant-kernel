# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations


def _patch_local_gemma4_sequence_layout_for_kernel() -> None:
    from invariant_kernel.integrations.transformers.gemma4.modeling import Gemma4ModelWithDummyMediaZeroDependency

    if Gemma4ModelWithDummyMediaZeroDependency is not None and not getattr(
        Gemma4ModelWithDummyMediaZeroDependency.forward, "_patched_for_sequence_layout", False
    ):
        original_forward = Gemma4ModelWithDummyMediaZeroDependency.forward

        def _wrapped(self, *args, **kwargs):
            from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
                _varlen_meta_from_layout,
                compute_gemma4_invariant_sequence_layout,
            )

            # Capture the physical sequence layout before Gemma4 converts the 2D
            # valid-token mask into a per-attention-kind causal-mask mapping. The
            # immutable plan follows kwargs through every decoder layer and
            # activation-checkpoint recomputation. When explicit varlen cu_seq_lens
            # are already supplied with no 2D attention_mask, skip the position_ids
            # host sync and pass varlen metadata directly to the SM100 kernels.
            attention_mask = kwargs.get("attention_mask", args[4] if len(args) > 4 else None)
            position_ids = kwargs.get("position_ids", args[6] if len(args) > 6 else None)
            raw_mask = None if isinstance(attention_mask, dict) else attention_mask
            has_explicit_varlen = (
                kwargs.get("cu_seq_lens_q") is not None
                and kwargs.get("cu_seq_lens_k") is not None
            )
            if not (has_explicit_varlen and raw_mask is None):
                sequence_layout = compute_gemma4_invariant_sequence_layout(
                    position_ids,
                    raw_mask,
                )
                if sequence_layout is not None:
                    from .row_metadata import rows_from_layout

                    rows = rows_from_layout(sequence_layout, raw_mask)
                    kwargs = dict(kwargs)
                    kwargs["_gemma4_invariant_sequence_layout"] = sequence_layout
                    kwargs["_gemma4_rows"] = rows
                    if rows is None and position_ids is not None and len(sequence_layout) == 1:
                        varlen_meta = _varlen_meta_from_layout(
                            sequence_layout,
                            int(position_ids.shape[1]),
                            position_ids.device,
                        )
                        if varlen_meta is not None:
                            kwargs["_gemma4_varlen_meta"] = varlen_meta

            return original_forward(self, *args, **kwargs)

        _wrapped._patched_for_sequence_layout = True
        _wrapped._original_forward = original_forward
        Gemma4ModelWithDummyMediaZeroDependency.forward = _wrapped

    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
    except ImportError:
        Gemma4TextModel = None
    if Gemma4TextModel is not None and not getattr(
        Gemma4TextModel.forward, "_patched_for_sequence_layout", False
    ):
        original_text_forward = Gemma4TextModel.forward

        def _wrapped_text(self, *args, **kwargs):
            has_explicit_varlen = (
                kwargs.get("cu_seq_lens_q") is not None
                and kwargs.get("cu_seq_lens_k") is not None
            )
            if (
                "_gemma4_invariant_sequence_layout" not in kwargs
                and getattr(self.config, "_attn_implementation", None) == "triton_gqa"
            ):
                attention_mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
                position_ids = kwargs.get("position_ids", args[2] if len(args) > 2 else None)
                raw_mask = None if isinstance(attention_mask, dict) else attention_mask
                if not (has_explicit_varlen and raw_mask is None):
                    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
                        _varlen_meta_from_layout,
                        compute_gemma4_invariant_sequence_layout,
                    )

                    sequence_layout = compute_gemma4_invariant_sequence_layout(
                        position_ids,
                        raw_mask,
                    )
                    if sequence_layout is not None:
                        from .row_metadata import rows_from_layout

                        rows = rows_from_layout(sequence_layout, raw_mask)
                        kwargs = dict(kwargs)
                        kwargs["_gemma4_invariant_sequence_layout"] = sequence_layout
                        kwargs["_gemma4_rows"] = rows
                        if rows is None and position_ids is not None and len(sequence_layout) == 1:
                            varlen_meta = _varlen_meta_from_layout(
                                sequence_layout,
                                int(position_ids.shape[1]),
                                position_ids.device,
                            )
                            if varlen_meta is not None:
                                kwargs["_gemma4_varlen_meta"] = varlen_meta
            return original_text_forward(self, *args, **kwargs)

        _wrapped_text._patched_for_sequence_layout = True
        _wrapped_text._original_forward = original_text_forward
        Gemma4TextModel.forward = _wrapped_text


def prepare_gemma4_attention_backend(attn_implementation: str | None) -> None:
    if attn_implementation != "triton_gqa":
        return

    from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (
        register_gemma4_invariant_frontier_attention,
    )
    import transformers.utils.import_utils as _tf_import_utils

    _pkg_mapping = getattr(_tf_import_utils, "PACKAGE_DISTRIBUTION_MAPPING", None)
    if isinstance(_pkg_mapping, dict):
        _pkg_mapping.setdefault("flash_attn", ["flash-attn"])
    register_gemma4_invariant_frontier_attention()
    _patch_local_gemma4_sequence_layout_for_kernel()


def get_gemma4_load_attn_implementation(attn_implementation: str | None) -> str | None:
    if attn_implementation == "triton_gqa":
        return "sdpa"
    return attn_implementation


def apply_gemma4_attention_backend(model, attn_implementation: str | None) -> None:
    if attn_implementation != "triton_gqa":
        return

    if hasattr(model.config, "text_config"):
        model.config.text_config._attn_implementation = "triton_gqa"
    elif hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "triton_gqa"

    inner_model = getattr(model, "model", None)
    language_model = getattr(inner_model, "language_model", None)
    if language_model is not None and hasattr(language_model, "config"):
        language_model.config._attn_implementation = "triton_gqa"


def validate_gemma4_triton_sequence_packing_compatibility(
    model_or_config,
    attn_implementation: str | None,
    sequence_packing: bool,
) -> None:
    del model_or_config
    if attn_implementation != "triton_gqa" or not sequence_packing:
        return
    raise RuntimeError(
        "Gemma 4 public training support excludes sequence packing; use "
        "ordinary dense or right-padded batches"
    )
