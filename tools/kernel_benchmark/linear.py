# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.5 dense BF16 linear family: candidate DeepGEMM `bf16_gemm_nt` vs cuBLAS (`torch.nn.functional.linear`).

Family boundary: one bias-free linear `y = x @ W^T`, x `[M, K]` BF16, W `[N, K]` BF16, y `[M, N]` BF16 (every per-call
`torch.empty` stays inside the timed body, in both arms). The candidate is `qwen35_linear.qwen35_bf16_linear_forward`
(DeepGEMM for N > 1, a fixed Triton matmul for N == 1); the baseline is the native cuBLAS path vLLM and HF use.
Training modes drive the repo's shared autograd wrapper (`transformers/controlled_linear.ControlledLinear`, program-identical to
`transformers/qwen3_5/modeling._SharedLinear`) with each arm's forward kernel plugged in; the backward is the same two `torch.mm`
(cuBLAS) in both arms, so B is a *reuse* declaration (no ratio) and F+B differs only by the forward kernel.

Importing this module is CPU-only and imports no torch; torch is imported inside functions.
"""
from __future__ import annotations

from . import registry
from ._bases import LinearFamilyBase, Unsupported, bind_controlled_linear, prepare_rotated_host_inputs, randn_bf16
from ._input_cache import load_or_build_cached_dict
from .contract import CONCURRENCIES

LINEAR_CANDIDATE = "qwen35_linear"
LINEAR_BASELINE = "cublas_linear"
LINEAR_PROVIDERS = (LINEAR_CANDIDATE, LINEAR_CANDIDATE + "_twice", LINEAR_BASELINE)
LINEAR_BASELINE_SLUG = {LINEAR_BASELINE: "cublas", LINEAR_CANDIDATE: "self"}
LINEAR_DECODE_INPUT_COPIES = 16           # decode is hot L2: rotate separately allocated weight copies so a small weight is not L2-resident
LINEAR_ROTATION_BYTES = 8 << 30
# Single-call output cap: the sum of the declared output bytes of a cell (y, plus dx and the FP32 dW in F+B) must stay at or
# below this, because round-0 outputs of both arms are saved for full-population fidelity and the eager/graph checks clone them.
LINEAR_OUTPUT_CAP_BYTES = 16 << 30
LINEAR_CHUNK_ROWS = 1 << 24               # elements per CPU fill chunk: fixed, part of the definition of the byte stream
_C = registry._C                          # chunked_output.py, cited by the single-call output-cap declaration below

# The sourced (N, K) table lives in `registry`, keyed by (family, model); this is the dense-linear view of it.
LINEAR_SHAPES = registry.value(registry.entry("linear", "qwen35"), "shapes")
TRAINING_INSTANCES = tuple(k for k, v in LINEAR_SHAPES.items() if v["training"])
SHAPE_TABLE = {(v["n"], v["k"]) for v in LINEAR_SHAPES.values() if v["candidate_site"]}

REUSE_REASON = ("reuse: backward is two cuBLAS torch.mm (dX = dY W, dW = dY^T X) in BOTH arms "
                "(transformers/qwen3_5/modeling.py:262-271 _SharedLinear.backward; transformers/controlled_linear.py:61-72 ControlledLinear.backward); "
                "the programs are identical, so a ratio would be 1 by construction. Covered by declaration; F+B measures the forward-kernel delta")


_BASE = LinearFamilyBase(
    model="qwen35",
    candidate=LINEAR_CANDIDATE,
    shapes=LINEAR_SHAPES,
    default_instance="n12352k2048",
    reuse_reason=REUSE_REASON,
    baseline=LINEAR_BASELINE,
    output_cap_bytes=LINEAR_OUTPUT_CAP_BYTES,
    output_cap_note=(
        f"single-call cap (round-0 outputs of both arms are saved and cloned); production never "
        f"materialises it: training scores the head in {1024}-row blocks ({_C}:38,74), rollout "
        "computes logits only for sampled rows; TODO chunked"
    ),
    decode_input_copies=LINEAR_DECODE_INPUT_COPIES,
    rotation_bytes=LINEAR_ROTATION_BYTES,
    shape_label="LINEAR_SHAPES",
    candidate_label="the dense-linear family",
    use_protocol_min_for_na=False,
)

instance_n_k = _BASE.instance_n_k
output_bytes = _BASE.output_bytes
linear_fidelity = _BASE.fidelity
linear_cell_id = _BASE.cell_id
applicability = _BASE.applicability
qwen35_linear_cells = _BASE.cells
candidate_of = _BASE.candidate_of
validate_case = _BASE.validate_case
resource_parts = _BASE.resource_parts
expected_outputs_linear = _BASE.expected_outputs


# --------------------------------------------------------------------------- providers and inputs
_CANDIDATE = "invariant_kernel.kernels.qwen35.linear"
_SM100 = "invariant_kernel.kernels.qwen35.linear_sm100"
_SM100_CORE = "invariant_kernel.kernels.common.linear.sm100_core"
_WRAPPER = "invariant_kernel.integrations.transformers.controlled_linear"


def provider_modules(provider, case):
    """Modules whose files are pinned; the first is the reported provider_file. deep_gemm is not executed for N == 1."""
    training = case.get("mode", "F_inference") != "F_inference"
    wrapper = (_WRAPPER,) if training else ()
    instance = case.get("instance")
    if provider == LINEAR_BASELINE:
        return ("torch.nn.functional", *wrapper)
    needs_deep_gemm = instance is None or LINEAR_SHAPES[instance]["n"] != 1
    sm100 = (_SM100, _SM100_CORE) if needs_deep_gemm else ()
    return (_CANDIDATE, *sm100, *wrapper, *(("deep_gemm",) if needs_deep_gemm else ()))


def _randn_bf16(shape, std, generator):
    return randn_bf16(shape, std, generator, chunk_rows=LINEAR_CHUNK_ROWS)


def _generate_linear_base_tensors(torch, m, n, k, seed, need_dy):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = _randn_bf16((m, k), 1.0, g)
    weight = _randn_bf16((n, k), k ** -0.5, g)
    payload = {"x": x, "weight": weight}
    if need_dy:
        payload["dy"] = _randn_bf16((m, n), 1.0, g)
    return payload


def _load_or_build_linear_base_tensors(torch, m, n, k, seed, need_dy):
    stem = f"linear_inputs_v1_M{m}_N{n}_K{k}_dy{int(need_dy)}_s{seed}"
    req = ("x", "weight", "dy") if need_dy else ("x", "weight")
    return load_or_build_cached_dict(
        torch,
        stem,
        lambda: _generate_linear_base_tensors(torch, m, n, k, seed, need_dy),
        required_keys=req,
        mmap=True,
    )


def make_linear_inputs(case, seed):
    """Host tensors. F_training/F+B weights are FP32 masters of BF16-representable values (like the RMS/MoE families)."""
    import torch
    n, k = instance_n_k(case["instance"])
    m, mode = case["length"] * case["concurrency"], case["mode"]
    need_dy = mode == "F+B"
    base = _load_or_build_linear_base_tensors(torch, m, n, k, seed, need_dy)
    x, weight = base["x"], base["weight"]
    inputs = {"x": x, "weight": weight.float() if mode != "F_inference" else weight}
    if need_dy:
        inputs["dy"] = base["dy"]
    return inputs


def bind_linear(provider, case, modules, inputs, route):
    """One bound call per mode. Bodies allocate fresh outputs and never accumulate into persistent buffers (Graph replay-safe)."""
    import torch
    mode, x, weight, dy = case["mode"], inputs["x"], inputs["weight"], inputs.get("dy")
    if mode == "B":
        raise Unsupported("B is a reuse declaration (identical cuBLAS backward in both arms); no adapter exists")
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
    if provider == LINEAR_BASELINE:
        forward_kernel, call = torch.nn.functional.linear, "torch.nn.functional.linear (cuBLAS)"
    else:
        forward_kernel, call = named["linear"].qwen35_bf16_linear_forward, "qwen35_bf16_linear_forward"
        if getattr(named.get("deep_gemm"), "__version__", None) is not None:
            route["deep_gemm_version"] = named["deep_gemm"].__version__
    n, k = instance_n_k(case["instance"])
    route.update(call=call, workspace_bytes=None, configuration={
        "n": n, "k": k, "m": x.shape[0], "x_dtype": str(x.dtype), "output_dtype": "torch.bfloat16",
        "kernel": ("fixed Triton matmul (N == 1)" if n == 1 and provider != LINEAR_BASELINE
                   else "DeepGEMM bf16_gemm_nt compiled_dims=nk" if provider != LINEAR_BASELINE else "cuBLAS (torch default heuristic)"),
        "master_weight": "FP32 (BF16-representable)" if mode != "F_inference" else None,
        "wire_cast": "inside the timed body (ControlledLinear.forward weight.to(bf16))" if mode != "F_inference" else None})
    return bind_controlled_linear(
        mode, named, x, weight, dy, forward_kernel, route,
        backward_desc="ControlledLinear.backward: torch.mm(dY, W), torch.mm(dY^T, X).to(FP32) (cuBLAS, both arms)",
    )


def extra_copy_bytes(case):
    return 0


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    prov = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest,
        arm,
        provider=provider,
        repeat=repeat,
        source=source,
        copies=copies,
        rotation_bytes=rotation_bytes,
        Prepared=Prepared,
        build_inputs_fn=make_linear_inputs,
        bind_fn=lambda _idx, d, route: bind_linear(prov, c, modules, d, route),
        tag="qwen35_linear",
        warmup_inference_mode=True,
    )


# --------------------------------------------------------------------------- manifests
# Mid shape, candidate vs itself. Decode (M = 1, hot L2 + rotated weights) gates the decode cells.
LINEAR_CONTROLS = tuple(
    {"tag": tag, "control": control, "mode": mode, "instance": instance, "n": n, "phase": phase}
    for tag, control, mode, instance, n, phase in (
        ("aa", "aa", "F_inference", "n8192k2048", 16384, "prefill"), ("aa", "aa", "F+B", "n8192k2048", 16384, "prefill"),
        ("2x", "known_2x", "F_inference", "n8192k2048", 16384, "prefill"), ("2x", "known_2x", "F+B", "n8192k2048", 16384, "prefill"),
        ("aa", "aa", "F_inference", "n12352k2048", 1, "decode"), ("2x", "known_2x", "F_inference", "n12352k2048", 1, "decode")))


template = _BASE.template
measurement = _BASE.measurement
manifest_fidelity = _BASE.manifest_fidelity


# --------------------------------------------------------------------------- campaign helpers
FB_NOTE = ("F+B: both arms run the same ControlledLinear (cast, forward kernel, then the same two cuBLAS `torch.mm` backward), so the ratio is the "
           "forward-kernel delta diluted by the shared backward; B is a reuse declaration.")
report_describe = _BASE.report_describe
