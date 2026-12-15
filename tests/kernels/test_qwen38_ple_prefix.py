# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gate 1 0-ULP parity and contract tests for Qwen3.8 vectorized PLE prefix-cache copy."""

from __future__ import annotations

import pytest
import torch

from invariant_kernel.kernels.qwen38.ple_prefix import (
    ple_prefix_compute_rels,
    ple_prefix_needs_previous,
    qwen38_ple_write_prefix_conv_state,
)
from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp


def _reference_ple_prefix_write(
    x_p: torch.Tensor,
    conv_state: torch.Tensor,
    pages: torch.Tensor,
    starts: list[int],
    ends: list[int],
    offsets: list[int],
    width: int,
    previous: torch.Tensor | None,
) -> None:
    for i, (start, end, off) in enumerate(zip(starts, ends, offsets, strict=True)):
        boundary = ((end - 1) // 64) * 64
        rel = boundary - start
        page = int(pages[i].item())
        if rel <= 0 or page < 0:
            continue
        if rel >= width:
            conv_state[page, :, :width] = x_p[off + rel - width : off + rel].T
        else:
            assert previous is not None
            conv_state[page, :, :width] = torch.cat(
                [previous[i, :, :width], x_p[off : off + rel].T], dim=-1
            )[:, -width:]


def _run_ple_prefix_cases(device: torch.device, channels: int, width: int) -> None:
    cases = (
        ("all_ge_width", [(0, 256, 0), (0, 128, 256), (64, 320, 384), (0, 65, 640)]),
        (
            "mixed_lt_and_skip",
            [(60, 120, 0), (0, 64, 60), (55, 70, 124), (58, 129, 139), (10, 200, 210), (63, 128, 400)],
        ),
        ("all_skip", [(0, 64, 0), (64, 128, 64), (128, 192, 128)]),
    )
    for dtype in (torch.bfloat16, torch.float32):
        for transposed in (False, True):
            for case_name, specs in cases:
                n_req = len(specs)
                starts = [s[0] for s in specs]
                ends = [s[1] for s in specs]
                offsets = [s[2] for s in specs]
                total_tok = max(o + (e - s) for s, e, o in specs) + 16

                gen = torch.Generator(device="cpu").manual_seed(1700 + len(case_name) + int(transposed))
                x_p = torch.randn((total_tok, channels), generator=gen, dtype=dtype).to(device)
                if transposed:
                    raw_ref = torch.randn((n_req + 8, width + 2, channels), generator=gen, dtype=dtype).to(device)
                    cs_ref = raw_ref.transpose(-1, -2)
                    raw_got = raw_ref.clone()
                    cs_got = raw_got.transpose(-1, -2)
                else:
                    cs_ref = torch.randn((n_req + 8, channels, width + 2), generator=gen, dtype=dtype).to(device)
                    cs_got = cs_ref.clone()

                pages = torch.tensor(
                    [i + 1 if i != 2 else -1 for i in range(n_req)],
                    dtype=torch.int32,
                    device=device,
                )
                prev = cs_ref[torch.arange(n_req, dtype=torch.long, device=device)].clone()
                needs_prev = ple_prefix_needs_previous(starts, ends, width)
                _reference_ple_prefix_write(x_p, cs_ref, pages, starts, ends, offsets, width, prev)
                qwen38_ple_write_prefix_conv_state(
                    x_p,
                    cs_got,
                    pages,
                    starts,
                    ends,
                    offsets,
                    width,
                    previous=(prev if needs_prev else None),
                )
                assert_zero_ulp(
                    cs_got.contiguous(),
                    cs_ref.contiguous(),
                    label=f"ple_prefix {device.type} {dtype} transposed={transposed} {case_name}",
                )


def test_qwen38_ple_prefix_helpers_and_cpu_0ulp() -> None:
    assert ple_prefix_compute_rels([0, 60, 0], [256, 120, 64]) == [192, 4, 0]
    assert ple_prefix_needs_previous([0, 0], [256, 128], width=9) is False
    assert ple_prefix_needs_previous([60, 0], [120, 256], width=9) is True
    assert ple_prefix_needs_previous([0], [64], width=9) is False
    assert ple_prefix_needs_previous([60], [120], width=0) is False

    _run_ple_prefix_cases(torch.device("cpu"), channels=32, width=9)

    # Fail-closed validation checks on CPU.
    x = torch.zeros((16, 16), dtype=torch.bfloat16)
    cs = torch.zeros((4, 16, 9), dtype=torch.bfloat16)
    pages = torch.tensor([1], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="previous conv_state"):
        qwen38_ple_write_prefix_conv_state(x, cs, pages, [60], [120], [0], 9, previous=None)
    with pytest.raises(ValueError, match="identical length"):
        qwen38_ple_write_prefix_conv_state(x, cs, pages, [0, 0], [128], [0], 9)
    with pytest.raises(ValueError, match="Incompatible PLE shapes"):
        qwen38_ple_write_prefix_conv_state(x, cs, pages, [0], [128], [0], 10)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.full
def test_qwen38_ple_prefix_triton_sm100_0ulp() -> None:
    require_sm100("SM100 CUDA required for Qwen3.8 PLE prefix Triton kernel")
    device = torch.device("cuda:0")
    _run_ple_prefix_cases(device, channels=10240, width=9)

    # Production bs=96 prompt=256 (C=10240, W=9) exact 0-ULP check with previous=None.
    n_req, channels, width = 96, 10240, 9
    gen = torch.Generator(device="cpu").manual_seed(9600)
    x_p = torch.randn((n_req * 256, channels), generator=gen, dtype=torch.bfloat16).to(device)
    cs_ref = torch.randn((n_req + 8, channels, width), generator=gen, dtype=torch.bfloat16).to(device)
    cs_got = cs_ref.clone()
    pages = torch.arange(1, n_req + 1, dtype=torch.int32, device=device)
    starts = [0] * n_req
    ends = [256] * n_req
    offsets = [i * 256 for i in range(n_req)]
    assert ple_prefix_needs_previous(starts, ends, width) is False
    _reference_ple_prefix_write(x_p, cs_ref, pages, starts, ends, offsets, width, None)
    qwen38_ple_write_prefix_conv_state(x_p, cs_got, pages, starts, ends, offsets, width, previous=None)
    torch.cuda.synchronize(device)
    assert_zero_ulp(cs_got, cs_ref, label="ple_prefix sm100 bs96 p256 C=10240 W=9")
