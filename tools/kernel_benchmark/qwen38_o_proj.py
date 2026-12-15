# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Flash-Next 4-leaf attention O-projection family: SM100 CuTe 4-leaf K=6144->2560 vs cuBLAS.

Family boundary: full-width attention output projection ``y = x @ W^T``, ``x [M, 6144]`` BF16,
``W [2560, 6144]`` BF16, ``y [M, 2560]`` BF16 across all 48 decoder layers (12 QSA ``o_proj`` + 36 GDN ``out_proj``).
* Candidate (``qwen38_o_proj``): ``qwen38_linear.qwen38_fsdp_attention_output_projection`` ->
  ``qwen38_o_projection_cute`` (4 independent ``K=1536`` FP32 accumulators in SM100 TMEM, each rounded to BF16
  and reduced via ``(leaf0 + leaf1) + (leaf2 + leaf3)`` to match TP4 ``symm_p2p`` binary-tree all-reduce).
* Baseline (``cublas_linear``): ``torch.nn.functional.linear`` (single ``[M, 6144] x [2560, 6144]^T`` cuBLAS GEMM).
* Training modes drive ``transformers/controlled_linear.ControlledLinear``: ``B`` is a ``reuse`` declaration (shared two
  ``torch.mm`` cuBLAS backward), and ``F+B`` measures the 4-leaf CuTe forward delta diluted by shared backward.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from ._bases import LinearFamilyBase, Unsupported, bind_controlled_linear, prepare_rotated_host_inputs, randn_bf16

CANDIDATE = "qwen38_o_proj"
BASELINE = "cublas_linear"
N_OUT, K_IN = 2560, 6144
DECODE_INPUT_COPIES = 16
ROTATION_BYTES = 8 << 30
CHUNK_ROWS = 1 << 24

OPROJ_SHAPES = {
    "attn_o_4leaf": {
        "n": N_OUT,
        "k": K_IN,
        "width": K_IN,
        "count": 48,
        "role": "4-leaf K=6144 (4x1536) -> 2560 CuTe O-projection (12 QSA o_proj + 36 GDN out_proj)",
        "sources": [
            "src/invariant_kernel/kernels/qwen38/o_projection_cute.py:151 (qwen38_o_projection_cute)",
            "src/invariant_kernel/kernels/qwen38/_o_projection_kernel.py:27 (Qwen38OProjectionKernel / Sm100)",
            "src/invariant_kernel/kernels/qwen38/linear.py:408-434 (qwen38_fsdp_attention_output_projection)",
            "src/invariant_kernel/integrations/transformers/qwen3_8/attention.py:151-168 (_AttentionOProjection)",
        ],
    }
}

REUSE_REASON = (
    "reuse: backward is two cuBLAS torch.mm (dX = dY W, dW = dY^T X) in BOTH arms "
    "(transformers/controlled_linear.py:61-72 ControlledLinear.backward); covered by declaration; "
    "F+B measures the 4-leaf CuTe forward delta diluted by shared backward."
)

_CAND_MODS = (
    "invariant_kernel.kernels.qwen38.o_projection_cute",
    "invariant_kernel.kernels.qwen38._o_projection_kernel",
    "invariant_kernel.kernels.qwen38.linear",
)
_WRAPPER = "invariant_kernel.integrations.transformers.controlled_linear"


_BASE = LinearFamilyBase(
    model="qwen38",
    candidate=CANDIDATE,
    shapes=OPROJ_SHAPES,
    default_instance="attn_o_4leaf",
    reuse_reason=REUSE_REASON,
    family="o_projection",
    slug="oproj",
    baseline=BASELINE,
    output_cap_bytes=None,
    decode_input_copies=DECODE_INPUT_COPIES,
    rotation_bytes=ROTATION_BYTES,
    shape_label="OPROJ_SHAPES",
    use_protocol_min_for_na=True,
    y_mae=5e-3,
    y_cosine=0.9999,
    fb_include_y_dx_cosine=True,
    set_template_fidelity=True,
)

oproj_cell_id = _BASE.cell_id
oproj_cells = _BASE.cells
candidate_of = _BASE.candidate_of
validate_case = _BASE.validate_case
resource_parts = _BASE.resource_parts
expected_outputs = _BASE.expected_outputs


def oproj_fidelity(rows, mode):
    return _BASE.fidelity("attn_o_4leaf", rows, mode)


def provider_modules(provider, case):
    training = case.get("mode", "F_inference") != "F_inference"
    wrapper = (_WRAPPER,) if training else ()
    if provider.removesuffix("_twice") == BASELINE:
        return ("torch.nn.functional", *wrapper)
    return (*_CAND_MODS, *wrapper)


def _randn_bf16(shape, std, generator):
    return randn_bf16(shape, std, generator, chunk_rows=CHUNK_ROWS)


def _generate_oproj_base_tensors(m, seed):
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "x": _randn_bf16((m, K_IN), 1.0, g),
        "w_bf16": _randn_bf16((N_OUT, K_IN), K_IN ** -0.5, g),
        "dy": _randn_bf16((m, N_OUT), 1.0, g),
    }


def make_inputs(case, seed):
    import torch
    from ._input_cache import load_or_build_cached_dict

    m, mode = case["length"] * case["concurrency"], case["mode"]
    stem = f"qwen38_oproj_inputs_v1_M{m}_N{N_OUT}_K{K_IN}_s{seed}"
    base = load_or_build_cached_dict(torch, stem, lambda: _generate_oproj_base_tensors(m, seed), mmap=True)
    inputs = {"x": base["x"], "weight": base["w_bf16"].float() if mode != "F_inference" else base["w_bf16"]}
    if mode == "F+B":
        inputs["dy"] = base["dy"]
    return inputs


def bind_oproj(provider, case, modules, inputs, route):
    import torch
    mode, x, weight, dy = case["mode"], inputs["x"], inputs["weight"], inputs.get("dy")
    if mode == "B":
        raise Unsupported("B is a reuse declaration (identical cuBLAS backward in both arms)")
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
    out_buf = None
    if provider == BASELINE:
        forward_kernel, call = torch.nn.functional.linear, "torch.nn.functional.linear (cuBLAS)"
    else:
        fn = named["linear"].qwen38_fsdp_attention_output_projection
        out_buf = torch.empty((x.shape[0], N_OUT), dtype=torch.bfloat16, device=x.device)
        forward_kernel = lambda a, w, _o=out_buf: fn(a, w, output=_o)
        call = "qwen38_fsdp_attention_output_projection (qwen38_o_projection_cute)"
    route.update(
        call=call,
        workspace_bytes=0,
        configuration={
            "n": N_OUT, "k": K_IN, "m": x.shape[0], "leaves": 4, "leaf_k": 1536,
            "tree": "(leaf0 + leaf1) + (leaf2 + leaf3)" if provider != BASELINE else "single K=6144 GEMM",
            "master_weight": "FP32 (BF16-representable)" if mode != "F_inference" else None,
        },
    )
    run = bind_controlled_linear(
        mode, named, x, weight, dy, forward_kernel, route,
        backward_desc="ControlledLinear.backward: torch.mm(dY, W), torch.mm(dY^T, X).to(FP32)",
    )
    if out_buf is not None:
        run._prepared_buffers = (out_buf,)
    return run


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    base = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=make_inputs,
        bind_fn=lambda _idx, d, route: bind_oproj(base, c, modules, d, route), tag="qwen38_oproj",
    )


OPROJ_CONTROLS = tuple(
    {"tag": tag, "control": control, "mode": mode, "instance": "attn_o_4leaf", "n": n, "phase": phase}
    for tag, control, mode, n, phase in (
        ("aa", "aa", "F_inference", 16384, "prefill"),
        ("aa", "aa", "F+B", 16384, "prefill"),
        ("2x", "known_2x", "F_inference", 16384, "prefill"),
        ("2x", "known_2x", "F+B", 16384, "prefill"),
        ("aa", "aa", "F_inference", 1, "decode"),
        ("2x", "known_2x", "F_inference", 1, "decode"),
    )
)

template = _BASE.template
measurement = _BASE.measurement
manifest_fidelity = _BASE.manifest_fidelity
report_describe = _BASE.report_describe


def report_info(*, fam, instance, mode, phase, baseline="", version="", extra="", **_):
    del phase, baseline
    blurb = (
        f"Baseline: {fam['baseline_name']} (`{fam['baseline']}`, single `torch.nn.functional.linear` "
        f"on `[M, 6144] x [2560, 6144]^T`) torch {version}" + (f"; {extra}" if extra else "") + "."
    )
    reuse = None
    if mode == "F+B":
        reuse = (
            "F+B: both arms share `ControlledLinear.backward` (two cuBLAS `torch.mm`), isolating "
            "the 4-leaf SM100 CuTe O-projection forward delta; B is declared reuse."
        )
    return {"describe": report_describe(instance), "blurb": blurb, "reuse": reuse}
