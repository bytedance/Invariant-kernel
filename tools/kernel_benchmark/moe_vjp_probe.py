# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""GPU pre-check: the routed-only VJP replica is byte-identical to native_moe_vjp (contract O4).

The candidate's B/F+B arms time `moe.candidate_routed_vjp`, a replica of the routed part of
`integrations/transformers/moe_native_backward.native_moe_vjp` (which cannot take external route weights and always adds the
router and shared-expert VJPs). This probe feeds both the same case and compares bytes. It runs once, before any
B / F+B matrix cell (campaign pre-check `moe_vjp_bytecheck`).

Cases (per token count; 1024 exercises the materialised-rows path, 8192 the gather-M/K path):
  random_router: real router logits -> top-8 ids -> BF16 renormalised weights exactly as native_moe_vjp recomputes
                 them; shared expert zeroed. dW13 and dW2 are pure grouped-GEMM outputs and must match to the bit.
                 (dx here also holds the router's x-gradient and is NOT compared.)
  zero_router:   router and shared expert zeroed, so router_dx = shared_dx = 0 and native dx == routed dx. dx, dW13
                 and dW2 are compared (dx by value, with the bit pattern reported: signed zeros may differ).
droute is consumed inside native_moe_vjp by the router autograd and is not returned, so it is excluded.

`make_case` and `compare_exact` are CPU-only and unit-tested; `run_probe` needs an SM100 GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contract import write_json

TOKENS = (1024, 8192)
SEED = 90210


def make_case(tokens, seed, router, *, with_weights=True):
    """CPU tensors. router: "random" | "zero". ids = top-8 of the router probabilities (distinct, descending)."""
    import torch
    import torch.nn.functional as F
    if router not in ("random", "zero"):
        raise ValueError(router)
    g = torch.Generator(device="cpu").manual_seed(seed)
    randn = lambda shape, std: (torch.randn(shape, generator=g) * std).to(torch.bfloat16)
    x = randn((tokens, 2048), 1.0)
    router_w = randn((256, 2048), 0.05) if router == "random" else torch.zeros((256, 2048), dtype=torch.bfloat16)
    w13, w2 = (torch.empty((256, 1024, 2048), dtype=torch.bfloat16), torch.empty((256, 2048, 512), dtype=torch.bfloat16))
    for e in range(256 if with_weights else 0):    # per-expert fill bounds the FP32 temporaries
        w13[e], w2[e] = randn((1024, 2048), 2048 ** -0.5), randn((2048, 512), 512 ** -0.5)
    dy = randn((tokens, 2048), 1.0)
    logits = F.linear(x, router_w)
    probability = F.softmax(logits, dim=-1, dtype=torch.float32)
    ids = probability.topk(8, dim=-1).indices
    weights = probability.gather(1, ids)
    weights = (weights / weights.sum(-1, keepdim=True)).to(logits.dtype)   # BF16, as native_moe_vjp recomputes
    shared = (torch.zeros((512, 2048), dtype=torch.bfloat16), torch.zeros((512, 2048), dtype=torch.bfloat16),
              torch.zeros((2048, 512), dtype=torch.bfloat16), torch.zeros((1, 2048), dtype=torch.bfloat16))
    return {"x": x, "router": router_w, "w13": w13, "w2": w2, "shared": shared, "dy": dy,
            "ids": ids.to(torch.int32), "weights": weights.float()}      # FP32 holder of the exact BF16 values


def compare_exact(native, replica):
    """{name: {bit_equal, value_equal, mismatched, total, dtype, shape}} for same-named tensors."""
    import torch
    out = {}
    for name, a in native.items():
        b = replica[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            out[name] = {"bit_equal": False, "value_equal": False, "mismatched": None, "total": a.numel(),
                         "error": f"shape/dtype {tuple(a.shape)}/{a.dtype} vs {tuple(b.shape)}/{b.dtype}"}
            continue
        bits_a, bits_b = (t.contiguous().view(torch.int16).reshape(-1) if t.element_size() == 2
                          else t.contiguous().view(torch.uint8).reshape(-1) for t in (a, b))
        mismatched = int((bits_a != bits_b).sum())
        out[name] = {"bit_equal": mismatched == 0, "value_equal": bool(torch.equal(a, b)), "mismatched": mismatched,
                     "total": a.numel(), "dtype": str(a.dtype), "shape": list(a.shape)}
    return out


def verdict(compared, required):
    """passed iff every `required` tensor is bit-equal and every other compared tensor is value-equal."""
    return all(c["bit_equal"] if name in required else c["value_equal"] for name, c in compared.items())


def run_probe(tokens_list=TOKENS, seed=SEED):
    import torch
    from invariant_kernel.integrations.transformers import moe_native_backward as native
    from invariant_kernel.kernels.common.moe import (
        sm100_swiglu as _sm100_moe,
        sm100_swiglu_backward as _sm100_moe_backward,
    )
    from invariant_kernel.kernels.qwen35 import moe_cute as qwen35_moe_cute
    from .moe import candidate_routed_vjp_from_state
    modules = {"moe_native_backward": native, "sm100_swiglu": _sm100_moe,
               "sm100_swiglu_backward": _sm100_moe_backward}
    cases = []
    for tokens in tokens_list:
        for router in ("random", "zero"):
            c = {k: ([t.cuda() for t in v] if k == "shared" else v.cuda()) for k, v in make_case(tokens, seed, router).items()}
            _, _, weights_fp32, ids_cuda, routed_state = qwen35_moe_cute.qwen35_canonical_moe_forward_with_state(
                c["x"], c["router"], c["w13"], c["w2"], *c["shared"],
            )
            saved = (c["x"], c["router"], c["w13"], c["w2"], *c["shared"])
            needs = (True,) * 8
            with torch.inference_mode(False):
                grads = native.native_moe_vjp(saved, needs, c["dy"], ids_cuda, routed_state=routed_state)
            _, state_replica = _sm100_moe.sm100_swiglu_moe_forward_with_state(
                c["x"], c["w13"], c["w2"], weights_fp32, ids_cuda,
            )
            dx, dw13, dw2, droute = candidate_routed_vjp_from_state(
                modules, state_replica, c["dy"], release_state=True,
            )
            torch.cuda.synchronize()
            names = {"dw13": (grads[2], dw13), "dw2": (grads[3], dw2)}
            if router == "zero":
                names["dx"] = (grads[0], dx)
            compared = compare_exact({k: v[0] for k, v in names.items()}, {k: v[1] for k, v in names.items()})
            cases.append({"tokens": tokens, "router": router, "compared": compared,
                          "passed": verdict(compared, required={"dw13", "dw2"})})
            del c, saved, grads, dx, dw13, dw2, droute, routed_state, state_replica
            torch.cuda.empty_cache()
    return {"schema_version": 1, "passed": all(c["passed"] for c in cases), "cases": cases,
            "criterion": "dW13/dW2 bit-identical; dx (zero-router case only) value-identical",
            "excluded": ["droute (consumed by the router autograd inside native_moe_vjp)", "router and shared-expert gradients",
                         "dx of random_router (includes router_dx)"],
            "device": torch.cuda.get_device_name()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, help="new directory; result.json is written inside")
    p.add_argument("--tokens", type=int, nargs="+", default=list(TOKENS))
    a = p.parse_args(argv)
    import torch
    if not torch.cuda.is_available():
        print("moe_vjp_probe: no CUDA device (this check needs an SM100 GPU)", file=sys.stderr)
        raise SystemExit(2)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = run_probe(tuple(a.tokens))
    except Exception as exc:   # a crashed probe is a failed pre-check, durably recorded
        result = {"schema_version": 1, "passed": False, "error": repr(exc)}
    write_json(out / "result.json", result)
    print(json.dumps({"passed": result["passed"]}))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
