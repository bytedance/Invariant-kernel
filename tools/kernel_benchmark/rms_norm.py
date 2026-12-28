# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""RMSNorm benchmark adapters for Qwen3.5, Gemma 4, Qwen3.8, GLM-5.3, Inkling-2, and DeepSeek-V4.1 (CPU-only module imports)."""
from __future__ import annotations

import inspect

from . import leaves, registry
from ._bases import Unsupported, prepare_rotated_host_inputs
from .contract import case_rows

QWEN35_EPS = 1e-6   # QWEN35_SHAPES eps; the repo's own fallback (transformers/qwen3_5/modeling.py:308)
GLM5_EPS = 1e-5     # GLM5_RMS_SHAPES eps (config.rms_norm_eps = 1e-5; transformers/glm5/modeling.py:552)
INKLING2_EPS = 1e-6  # INKLING2_RMS_SHAPES eps (config.text_config.rms_norm_eps = 1e-6)
DSV41_EPS = 1e-20    # DSV41_RMS_SHAPES eps (spec.rms_norm_eps = 1e-20)
_NORM = "invariant_kernel.kernels.qwen35.norm_rope"
_SM100_RMS = "invariant_kernel.kernels.common.rms_norm"
_HF_NORM = "invariant_kernel.integrations.transformers.qwen3_5.modeling"            # default training backward
_LIGER_RMS = "liger_kernel.ops.rms_norm"
_QUACK_RMS = "quack.rmsnorm"
_GEMMA_RMS = "invariant_kernel.kernels.gemma4.rms_norm"


class _Ctx:
    """Stand-in for torch.autograd's ctx so the real Function.forward/backward bodies run unchanged."""

    def __init__(self):
        self.needs_input_grad, self.saved_tensors = (True, True, False), ()

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors


def qwen35_rms_provider_modules(provider, case):
    """Modules whose files must be pinned for Qwen3.5 zero-centered RMSNorm."""
    prov = provider.removesuffix("_twice")
    if prov == "liger_rms":
        return (_LIGER_RMS,)
    if prov == "quack_rms":
        return (_QUACK_RMS,)
    if prov == "qwen35_rms":
        return (_NORM, _SM100_RMS) if case.get("mode", "F_inference") == "F_inference" else (_HF_NORM, _NORM, _SM100_RMS)
    raise ValueError(f"unknown qwen35 RMSNorm provider {provider!r}")


def gemma4_rms_provider_modules(provider, case):
    """Modules whose files must be pinned for Gemma 4 RMSNorm."""
    prov = provider.removesuffix("_twice")
    if prov == "liger_rms":
        return (_LIGER_RMS,)
    if prov == "quack_rms":
        return (_QUACK_RMS,)
    mode = case.get("mode", "F_inference")
    if prov == "gemma_rms":
        if mode == "F_inference":
            return (_GEMMA_RMS, _SM100_RMS)
        return ("invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm",
                _GEMMA_RMS,
                _SM100_RMS)
    raise ValueError(f"unknown gemma4 RMSNorm provider {provider!r}")


def qwen38_rms_provider_modules(provider, case):
    """Modules whose files must be pinned for Qwen3.8 zero-centered SM100 RMSNorm."""
    del case
    prov = provider.removesuffix("_twice")
    if prov == "liger_rms":
        return (_LIGER_RMS,)
    if prov == "quack_rms":
        return (_QUACK_RMS,)
    if prov == "qwen38_rms":
        return (_SM100_RMS,)
    raise ValueError(f"unknown qwen38 RMSNorm provider {provider!r}")


def glm5_rms_provider_modules(provider, case):
    """Modules whose files must be pinned for GLM-5.3 standard SM100 RMSNorm."""
    del case
    prov = provider.removesuffix("_twice")
    if prov == "liger_rms":
        return (_LIGER_RMS,)
    if prov == "quack_rms":
        return (_QUACK_RMS,)
    if prov == "glm5_rms":
        return (_SM100_RMS,)
    raise ValueError(f"unknown glm5 RMSNorm provider {provider!r}")


def inkling2_rms_provider_modules(provider, case):
    """Modules whose files must be pinned for Inkling-2-Small standard SM100 RMSNorm."""
    del case
    prov = provider.removesuffix("_twice")
    if prov == "liger_rms":
        return (_LIGER_RMS,)
    if prov == "quack_rms":
        return (_QUACK_RMS,)
    if prov == "inkling2_rms":
        return (_SM100_RMS,)
    raise ValueError(f"unknown inkling2 RMSNorm provider {provider!r}")


def dsv41_rms_provider_modules(provider, case):
    """Modules whose files must be pinned for DeepSeek-V4.1 standard SM100 RMSNorm."""
    del case
    prov = provider.removesuffix("_twice")
    if prov == "liger_rms":
        return (_LIGER_RMS,)
    if prov == "quack_rms":
        return (_QUACK_RMS,)
    if prov == "dsv41_rms":
        return (_SM100_RMS,)
    raise ValueError(f"unknown deepseek_v41 RMSNorm provider {provider!r}")


def _bind_quack_rms(mode, modules, inputs, route, *, eps, weight_offset):
    """Bind Dao-AILab QuACK SM100 CuTe RMSNorm (`quack.rmsnorm.{rmsnorm_fwd,rmsnorm_bwd}`)."""
    import torch

    x, w, dy = inputs["x"], inputs.get("weight"), inputs.get("dy")
    weightless = w is None
    fwd, bwd = modules[0].rmsnorm_fwd, modules[0].rmsnorm_bwd
    fwd_params = set(inspect.signature(fwd).parameters)
    bwd_params = set(inspect.signature(bwd).parameters)
    if not {"eps", "store_rstd", "weight_offset"} <= fwd_params or "weight_offset" not in bwd_params:
        raise Unsupported("QuACK rmsnorm forward/backward ABI differs from the pinned adapter")
    wire = lambda: (None if weightless else (w if mode == "F_inference" else w.to(torch.bfloat16)))
    if mode == "F_inference":
        run = lambda: (fwd(x, wire(), eps=eps, store_rstd=False, weight_offset=weight_offset)[0],)
    elif mode == "F_training":
        run = lambda: (fwd(x, wire(), eps=eps, store_rstd=True, weight_offset=weight_offset)[0],)
    elif mode == "B":
        # Saved rstd from QuACK's own forward, computed outside the timed body.
        # Backward receives FP32 master weight w (when weighted) so dw remains FP32 without BF16 quantization.
        _, _, rstd0 = fwd(x, wire(), eps=eps, store_rstd=True, weight_offset=weight_offset)
        if weightless:
            run = lambda: (bwd(x, None, dy, rstd0, weight_offset=weight_offset)[0],)
        else:
            run = lambda: tuple(bwd(x, w, dy, rstd0, weight_offset=weight_offset)[:2])
        run._saved_state = (rstd0,)
    else:
        if weightless:
            def run():
                y, _, rstd = fwd(x, None, eps=eps, store_rstd=True, weight_offset=weight_offset)
                dx = bwd(x, None, dy, rstd, weight_offset=weight_offset)[0]
                return y, dx
        else:
            def run():
                y, _, rstd = fwd(x, wire(), eps=eps, store_rstd=True, weight_offset=weight_offset)
                dx, dw = bwd(x, w, dy, rstd, weight_offset=weight_offset)[:2]
                return y, dx, dw
    route.update(
        call="quack.rmsnorm.rmsnorm_fwd" + ("/rmsnorm_bwd" if mode in ("B", "F+B") else ""),
        workspace_bytes=0 if mode in ("F_inference", "F_training") else None,
        configuration={
            "eps": eps,
            "weight_offset": weight_offset,
            "weightless": weightless,
            "store_rstd": mode != "F_inference",
            "weight": (
                "none"
                if weightless
                else ("BF16" if mode == "F_inference" else "BF16 wire copy to forward, FP32 master to backward")
            ),
        },
    )
    return run


def bind_qwen35(provider, mode, modules, inputs, route):
    """One bound call per mode. B prepares the arm's own saved state here, outside the timed body.

    Bodies allocate fresh outputs and never accumulate into persistent buffers (Graph replay-safe).
    """
    import torch

    x, w, dy, eps = inputs["x"], inputs["weight"], inputs.get("dy"), QWEN35_EPS
    if provider == "quack_rms":
        return _bind_quack_rms(mode, modules, inputs, route, eps=eps, weight_offset=1.0)
    wire = lambda: w if mode == "F_inference" else w.to(torch.bfloat16)   # training forward casts the master
    if provider == "liger_rms":
        fwd, bwd = modules[0].rms_norm_forward, modules[0].rms_norm_backward
        if (list(inspect.signature(fwd).parameters) != ["X", "W", "eps", "offset", "casting_mode", "row_mode"]
                or list(inspect.signature(bwd).parameters)[:10] != [
                    "dY", "X", "W", "RSTD", "offset", "casting_mode", "BLOCK_SIZE", "num_warps", "in_place", "row_mode"]):
            raise Unsupported("Liger rms_norm forward/backward ABI differs from the pinned adapter")
        forward = lambda: fwd(x, wire(), eps, 1.0, "gemma", None)
        backward = lambda r: bwd(dy, r[1], w, r[2], 1.0, r[5], r[3], r[4], False, None)   # in_place=False keeps dY
        probe = forward()
        saved = (None, *probe[1:]) if mode == "B" else None     # RSTD/BLOCK/warps from Liger's own forward (drop unused Y)
        if mode in ("F_inference", "F_training"):
            run = lambda: (forward()[0],)
        elif mode == "B":
            run = lambda: tuple(backward(saved))
            run._saved_state = saved
        else:
            def run():
                r = forward()
                return (r[0], *backward(r))
        block_size, num_warps = int(probe[3]), int(probe[4])
        del probe
        route.update(call="rms_norm_forward" + ("/rms_norm_backward" if mode in ("B", "F+B") else ""),
                     workspace_bytes=None, configuration={
                         "eps": eps, "offset": 1.0, "casting_mode": "gemma", "row_mode": None, "in_place": False,
                         "block_size": block_size, "num_warps": num_warps, "native_dispatch": True,
                         "weight": "BF16 wire copy to forward, FP32 master to backward" if mode != "F_inference" else "BF16",
                         "extra_output": "native RSTD store retained"})
        return run
    if mode == "F_inference":
        fwd = modules[0].qwen35_zero_centered_rms_norm_forward
        route.update(call="qwen35_zero_centered_rms_norm_forward", workspace_bytes=0,
                     configuration={"eps": eps, "direct_weight": True, "weight": "BF16"})
        return lambda: (fwd(x, w, eps),)
    function = modules[0]._ZeroCenteredNorm   # the exact training autograd Function

    def backward(ctx):
        # Autograd math (default backward) needs grad mode, which inference_mode would disable.
        with torch.inference_mode(False):
            return function.backward(ctx, dy)[:2]

    def forward(ctx):
        return function.forward(ctx, x, w, eps)

    ctx0 = _Ctx()
    if mode == "B":
        forward(ctx0)           # saved state of this arm's own forward, built outside the timed body
    if mode == "F_training":
        run = lambda: (forward(_Ctx()),)
    elif mode == "B":
        run = lambda: tuple(backward(ctx0))
        run._saved_state = ctx0
    else:
        def run():
            ctx = _Ctx()
            return (forward(ctx), *backward(ctx))
    route.update(call=f"{function.__name__}.forward/backward", workspace_bytes=None, configuration={
        "eps": eps, "backward": "fused SM100 Triton VJP (training default)",
        "master_weight": "FP32", "wire_weight": "BF16 cast per call",
        "saved": "x, master weight"})
    return run


def bind_qwen38_rms(provider, case, modules, inputs, route):
    """Bind Qwen3.8 zero-centered SM100 RMSNorm (widths 2560, 256) vs Liger/QuACK offset=1.0."""
    import torch

    mode = case["mode"]
    if provider in ("liger_rms", "quack_rms"):
        return bind_qwen35(provider, mode, modules, inputs, route)
    sm100 = modules[0]
    x, w, dy, eps = inputs["x"], inputs["weight"], inputs.get("dy"), QWEN35_EPS
    wire = (lambda: w) if mode == "F_inference" else (lambda: w.to(torch.bfloat16))
    forward = lambda: sm100.sm100_rms_norm_forward(
        x, wire(), eps, zero_centered=True, use_rsqrt=True, use_gemma_sum=True
    )
    backward = lambda: sm100.sm100_rms_norm_backward(
        x, dy, w, eps,
        needs_input_grad=True, needs_weight_grad=True,
        zero_centered=True, round_weight_to_input=(mode != "F_inference"),
    )
    if mode in ("F_inference", "F_training"):
        run = lambda: (forward(),)
    elif mode == "B":
        run = lambda: tuple(backward())
    else:
        run = lambda: (forward(), *backward())
    route.update(
        call="sm100_rms_norm_forward" + ("/sm100_rms_norm_backward" if mode in ("B", "F+B") else ""),
        workspace_bytes=None if mode in ("B", "F+B") else 0,
        configuration={
            "eps": eps, "zero_centered": True, "use_rsqrt": True, "use_gemma_sum": True,
            "width": case["width"],
            "master_weight": "BF16" if mode == "F_inference" else "FP32",
            "wire_weight": "BF16" if mode == "F_inference" else "BF16 cast per call",
        },
    )
    return run


def _bind_standard_sm100_rms(provider, case, modules, inputs, route, *, eps):
    """Bind standard (offset=0.0, zero_centered=False) SM100 RMSNorm vs Liger/QuACK."""
    import torch

    mode = case["mode"]
    x, w, dy = inputs["x"], inputs["weight"], inputs.get("dy")
    if provider == "quack_rms":
        return _bind_quack_rms(mode, modules, inputs, route, eps=eps, weight_offset=0.0)
    wire = (lambda: w) if mode == "F_inference" else (lambda: w.to(torch.bfloat16))
    if provider == "liger_rms":
        fwd, bwd = modules[0].rms_norm_forward, modules[0].rms_norm_backward
        if (list(inspect.signature(fwd).parameters) != ["X", "W", "eps", "offset", "casting_mode", "row_mode"]
                or list(inspect.signature(bwd).parameters)[:10] != [
                    "dY", "X", "W", "RSTD", "offset", "casting_mode", "BLOCK_SIZE", "num_warps", "in_place", "row_mode"]):
            raise Unsupported("Liger rms_norm forward/backward ABI differs from the pinned adapter")
        forward = lambda: fwd(x, wire(), eps, 0.0, "gemma", None)
        backward = lambda r: bwd(dy, r[1], w, r[2], 0.0, r[5], r[3], r[4], False, None)
        probe = forward()
        saved = (None, *probe[1:]) if mode == "B" else None
        if mode in ("F_inference", "F_training"):
            run = lambda: (forward()[0],)
        elif mode == "B":
            run = lambda: tuple(backward(saved))
            run._saved_state = saved
        else:
            def run():
                r = forward()
                return (r[0], *backward(r))
        block_size, num_warps = int(probe[3]), int(probe[4])
        del probe
        route.update(call="rms_norm_forward" + ("/rms_norm_backward" if mode in ("B", "F+B") else ""),
                     workspace_bytes=None, configuration={
                         "eps": eps, "offset": 0.0, "casting_mode": "gemma", "row_mode": None, "in_place": False,
                         "block_size": block_size, "num_warps": num_warps, "native_dispatch": True})
        return run

    sm100 = modules[0]
    forward = lambda: sm100.sm100_rms_norm_forward(
        x, wire(), eps, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
    )
    backward = lambda: sm100.sm100_rms_norm_backward(
        x, dy, w, eps,
        needs_input_grad=True, needs_weight_grad=True,
        zero_centered=False, round_weight_to_input=False, cast_dw_to_input_dtype=False,
    )
    if mode in ("F_inference", "F_training"):
        run = lambda: (forward(),)
    elif mode == "B":
        run = lambda: tuple(backward())
    else:
        run = lambda: (forward(), *backward())
    route.update(
        call="sm100_rms_norm_forward" + ("/sm100_rms_norm_backward" if mode in ("B", "F+B") else ""),
        workspace_bytes=None if mode in ("B", "F+B") else 0,
        configuration={
            "eps": eps, "zero_centered": False, "use_rsqrt": True, "use_gemma_sum": True,
            "width": case["width"],
            "master_weight": "BF16" if mode == "F_inference" else "FP32",
            "wire_weight": "BF16" if mode == "F_inference" else "BF16 cast per call",
        },
    )
    return run


def bind_glm5_rms(provider, case, modules, inputs, route):
    """Bind GLM-5.3 standard SM100 RMSNorm (widths 6144, 2048, 512; eps=1e-5) vs Liger/QuACK offset=0.0."""
    return _bind_standard_sm100_rms(provider, case, modules, inputs, route, eps=GLM5_EPS)


def bind_inkling2_rms(provider, case, modules, inputs, route):
    """Bind Inkling-2-Small standard SM100 RMSNorm (width 4608; eps=1e-6) vs Liger/QuACK offset=0.0."""
    return _bind_standard_sm100_rms(provider, case, modules, inputs, route, eps=INKLING2_EPS)


def bind_dsv41_rms(provider, case, modules, inputs, route):
    """Bind DeepSeek-V4.1 standard SM100 RMSNorm (widths 5120, 1280, 512, 128; eps=1e-20) vs Liger/QuACK offset=0.0."""
    shape = registry.shapes(registry.entry("rms_norm", "deepseek_v41")).get(case.get("instance"))
    eps = float(shape.get("eps", DSV41_EPS)) if shape else DSV41_EPS
    return _bind_standard_sm100_rms(provider, case, modules, inputs, route, eps=eps)


def bind_gemma4_rms(provider, case, modules, inputs, route):
    """Bind Gemma 4 RMSNorm weighted and weightless instances across inference and training modes."""
    import torch

    mode = case["mode"]
    x, w, dy, eps = inputs["x"], inputs.get("weight"), inputs.get("dy"), 1e-6
    weightless = w is None
    if provider == "quack_rms":
        return _bind_quack_rms(mode, modules, inputs, route, eps=eps, weight_offset=0.0)
    if provider == "liger_rms":
        fwd, bwd = modules[0].rms_norm_forward, modules[0].rms_norm_backward
        if (list(inspect.signature(fwd).parameters) != ["X", "W", "eps", "offset", "casting_mode", "row_mode"]
                or list(inspect.signature(bwd).parameters)[:10] != [
                    "dY", "X", "W", "RSTD", "offset", "casting_mode", "BLOCK_SIZE", "num_warps", "in_place", "row_mode"]):
            raise Unsupported("Liger rms_norm forward/backward ABI differs from the pinned adapter")
        wire = lambda: (None if weightless else (w if mode == "F_inference" else w.to(torch.bfloat16)))
        forward = lambda: fwd(x, wire(), eps, 0.0, "gemma", None)
        backward = lambda r: bwd(dy, r[1], None if weightless else w, r[2], 0.0, r[5], r[3], r[4], False, None)
        probe = forward()
        saved = (None, *probe[1:]) if mode == "B" else None
        if mode in ("F_inference", "F_training"):
            run = lambda: (forward()[0],)
        elif mode == "B":
            run = (lambda: (backward(saved)[0],)) if weightless else (lambda: tuple(backward(saved)))
            run._saved_state = saved
        else:
            if weightless:
                def run():
                    r = forward()
                    return (r[0], backward(r)[0])
            else:
                def run():
                    r = forward()
                    return (r[0], *backward(r))
        block_size, num_warps = int(probe[3]), int(probe[4])
        del probe
        route.update(call="rms_norm_forward" + ("/rms_norm_backward" if mode in ("B", "F+B") else ""),
                     workspace_bytes=None, configuration={
                         "eps": eps, "offset": 0.0, "casting_mode": "gemma", "row_mode": None, "in_place": False,
                         "weightless": weightless, "block_size": block_size, "num_warps": num_warps,
                         "native_dispatch": True})
        return run

    mods = {getattr(m, "__name__", f"m{i}"): m for i, m in enumerate(modules)}
    if mode == "F_inference":
        fwd = mods[_GEMMA_RMS].gemma4_26b_a4b_rms_norm_forward
        route.update(call="gemma4_26b_a4b_rms_norm_forward", workspace_bytes=0,
                     configuration={"eps": eps, "direct_weight": not weightless, "weightless": weightless,
                                    "block_size": 4096 if case["width"] > 1024 else 1024})
        return lambda: (fwd(x, w, eps),)

    fn_cls = mods["invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm"]._InvariantRMSNorm
    bwd_desc = "fused SM100 Triton VJP (default)"

    class _G4RmsCtx:
        def __init__(self):
            self.needs_input_grad = (True, not weightless, False, False)
            self.saved_tensors = ()
            self.has_weight = not weightless
            self.eps = eps

        def save_for_backward(self, *tensors):
            self.saved_tensors = tensors

    def forward(ctx):
        return fn_cls.forward(ctx, x, w, eps, False)

    def backward(ctx):
        with torch.inference_mode(False):
            dx, dw = fn_cls.backward(ctx, dy)[:2]
        return (dx,) if weightless else (dx, dw)

    ctx0 = _G4RmsCtx()
    if mode == "B":
        forward(ctx0)
    if mode == "F_training":
        run = lambda: (forward(_G4RmsCtx()),)
    elif mode == "B":
        run = lambda: backward(ctx0)
        run._saved_state = ctx0
    else:
        def run():
            ctx = _G4RmsCtx()
            return (forward(ctx), *backward(ctx))
    route.update(call=f"{fn_cls.__name__}.forward/backward", workspace_bytes=None, configuration={
        "eps": eps, "backward": bwd_desc, "weightless": weightless,
        "master_weight": "none" if weightless else "FP32",
        "wire_weight": "none" if weightless else "BF16 cast per call"})
    return run


def bind_rms(provider, case, modules, inputs, route):
    """The HEADS instances are strided 3-D q/k views with their own adapter; the 2-D rows path is the shared one."""
    if leaves.is_heads(case):
        return leaves.bind(provider, case, modules, inputs, route)
    return bind_qwen35(provider, case["mode"], modules, inputs, route)


def make_rms_inputs(case, seed):
    """Deterministic host inputs for Qwen3.5, Gemma 4, and Qwen3.8 RMSNorm instances."""
    import torch

    if leaves.handles(case):
        return leaves.make_inputs(case, seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def rand(shape):
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(torch.bfloat16)

    x = rand((case_rows(case), case["width"]))
    shape = registry.shapes(registry.entry("rms_norm", case.get("model", "qwen35"))).get(case.get("instance"))
    weightless = bool(shape and shape.get("weightless"))
    built = {"x": x}
    if not weightless:
        w = rand((case["width"],))
        # Training: FP32 master weight (BF16-representable, so the BF16 wire copy loses nothing and
        # both arms see identical values); B/F+B add the shared upstream gradient dY.
        built["weight"] = w if case["mode"] == "F_inference" else w.float()
    if case["mode"] in ("B", "F+B"):
        built["dy"] = rand(tuple(x.shape))
    return built


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    """Shared rotated-copy prepare() for RMSNorm across qwen35, gemma4, qwen38, glm5, and inkling2."""
    c = manifest["case"]
    model = c.get("model", "qwen35")
    prov = provider.removesuffix("_twice")
    binder = {
        "gemma4": bind_gemma4_rms,
        "qwen38": bind_qwen38_rms,
        "glm5": bind_glm5_rms,
        "inkling2": bind_inkling2_rms,
        "deepseek_v41": bind_dsv41_rms,
    }.get(model, bind_rms)
    return prepare_rotated_host_inputs(
        manifest,
        arm,
        provider=provider,
        repeat=repeat,
        source=source,
        copies=copies,
        rotation_bytes=rotation_bytes,
        Prepared=Prepared,
        build_inputs_fn=make_rms_inputs,
        bind_fn=lambda _idx, d, route: binder(prov, c, modules, d, route),
        mut_key_fn=lambda case, d: leaves.mutable(case, d) if leaves.handles(case) else d["x"],
        tag=f"{model}_rms_norm",
        warmup_inference_mode=True,
    )
