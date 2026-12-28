# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 0-ULP Engram N-Gram Hash Lookup, FP8 UE8M0 Dequant, and Gate for DeepSeek-V4.1.

Implements the complete DeepSeek-V4.1-Flash Engram subsystem (``layer_ids=(1, 14)``,
``max_ngram_size=4``, ``n_heads=8``, ``n_hash_cols=24``, ``head_dim=256``,
``engram_vocab_size=16000000``, ``num_embeddings=(384006168, 384016682)``,
``engram_pad_id=2``, ``compressed_vocab_size=99092``, ``block_size=32`` UE8M0 FP8):

1. **Deterministic Tokenizer Compression & Bucket Layout**:
   - :func:`build_compressed_token_map`, :func:`compute_hash_multipliers`,
     :class:`EngramLayout` match the official DeepSeek-V4.1 Engram spec and VeOmni
     ``deepseek_v41_ngram`` bit-for-bit (zero external ``sympy`` runtime dependency).
2. **Rolling Hash (``0-ULP`` Packed Training == Streaming Prefill/Decode)**:
   - :func:`engram_rolling_hash_packed` handles packed training sequences where
     ``position_ids`` resets at sample boundaries plus ``DEAD=-1`` image spans.
   - :class:`EngramHashCache` maintains compact ``[max_batch, max_ngram_size - 1]``
     history slots for both batched ``[B, L]`` and vLLM ragged varlen chunked
     prefill/decode (CUDA-Graph safe, zero host sync), producing ``0-ULP`` identical
     ``int64`` hash IDs against full-sequence packed training across arbitrary splits.
3. **Frozen FP8 (``1x32`` UE8M0) Lookup + Fused SM100 Dequant + Sharded ``emb_parallel``**:
   - :func:`engram_fp8_lookup_dequant` and :func:`engram_fp8_dequant` perform single-pass
     64-bit-addressed (``384M * 256 = 98.3B >> 2^31``) FP8 + bit-exact UE8M0 decode
     directly into BF16 with zero intermediate FP8/FP32 buffers and ``None`` gradient
     to the frozen table.
   - :func:`engram_fp8_sharded_lookup` supports both ``mode="all_to_all"`` (VeOmni
     ``emb_parallel``) and ``mode="all_reduce"`` (vLLM TP-sharded masked-zero with
     ``-0.0 -> +0.0`` canonicalization) so ``emb=1 == emb=8 == emb=32`` is ``0-ULP``.
4. **Fused SM100 ``engram_gate`` Forward (``0-ULP``) & Exact Backward**:
   - :func:`engram_gate`: per-``(token, hc)`` normalized dot product with ``eps=1e-20``,
     ``clamp_min=1e-6``, IEEE ``copysign`` signed-sqrt sigmoid gate, optional
     ``token_mask``, and fused residual write ``h + gate * value`` (``0-ULP`` across
     ``T=1 == T=17 == T=4096``), paired with deterministic atomic-free analytical
     backward w.r.t. ``(h, key, value, q_weight, k_weight)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from torch.autograd.function import once_differentiable
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

from ..common.arch import sm_count
from ..common.dummy_buf import get_dummy_out_buf


# ---------------------------------------------------------------------------
# Frozen DeepSeek-V4.1-Flash Engram constants
# ---------------------------------------------------------------------------

DSV41_ENGRAM_LAYER_IDS: tuple[int, ...] = (1, 14)
DSV41_ENGRAM_NUM_EMBEDDINGS: tuple[int, ...] = (384006168, 384016682)
DSV41_ENGRAM_VOCAB_SIZE: int = 16000000
DSV41_ENGRAM_MAX_NGRAM_SIZE: int = 4
DSV41_ENGRAM_N_HEADS: int = 8
DSV41_ENGRAM_N_HASH_COLS: int = (DSV41_ENGRAM_MAX_NGRAM_SIZE - 1) * DSV41_ENGRAM_N_HEADS  # 24
DSV41_ENGRAM_HEAD_DIM: int = 256
DSV41_ENGRAM_PAD_ID: int = 2
DSV41_ENGRAM_COMPRESSED_VOCAB_SIZE: int = 99092
DSV41_ENGRAM_TOKENIZER_VOCAB_SIZE: int = 129280
DSV41_ENGRAM_FP8_BLOCK_SIZE: int = 32
DSV41_ENGRAM_CLAMP_VALUE: float = 1e-6
DSV41_ENGRAM_NORM_EPS: float = 1e-20
DSV41_ENGRAM_DEAD: int = -1

_GATE_BLOCK_D: int = 512
_GATE_BWD_S1_BLOCK_D: int = 1024
_GATE_BWD_S2_BLOCK_D: int = 512
_GATE_BWD_DW_BLOCK_D: int = 128
_GATE_D5120: int = 5120


# ---------------------------------------------------------------------------
# Prime bucket layout & deterministic tokenizer compression
# ---------------------------------------------------------------------------


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    factor = 3
    while factor * factor <= n:
        if n % factor == 0:
            return False
        factor += 2
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    """Return the smallest prime strictly above ``start`` not present in ``seen_primes``."""
    candidate = int(start) + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


_ENGRAM_NORMALIZER_TOKENIZER_JSON = (
    '{"version":"1.0","normalizer":{"type":"Sequence","normalizers":['
    '{"type":"NFKC"},'
    '{"type":"NFD"},'
    '{"type":"StripAccents"},'
    '{"type":"Lowercase"},'
    '{"type":"Replace","pattern":{"Regex":"[ \\t\\r\\n]+"},"content":" "},'
    '{"type":"Replace","pattern":{"Regex":"^ $"},"content":"\\ue000"},'
    '{"type":"Strip","strip_left":true,"strip_right":true},'
    '{"type":"Replace","pattern":{"String":"\\ue000"},"content":" "}'
    ']},"model":{"type":"BPE","vocab":{},"merges":[]}}'
)


def build_compressed_token_map(tokenizer: Any) -> tuple[list[int], int]:
    """Map every tokenizer id onto the canonical normalized compressed vocab id space.

    Matches the official DeepSeek-V4.1 ``build_compressed_token_map`` bit-for-bit.
    Accepts either an HF fast tokenizer exposing ``.backend_tokenizer`` or a raw
    ``tokenizers.Tokenizer`` instance.
    """
    from tokenizers import Tokenizer

    normalizer = Tokenizer.from_str(_ENGRAM_NORMALIZER_TOKENIZER_JSON).normalizer

    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    vocab_len = len(tokenizer) if hasattr(tokenizer, "__len__") else int(backend.get_vocab_size())
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_len
    for token_id in range(vocab_len):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: Sequence[int],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> torch.Tensor:
    """Return odd int64 multipliers ``[n_layers, max_ngram_size]`` bounded against overflow."""
    if compressed_vocab_size <= 0:
        raise ValueError(f"compressed_vocab_size must be positive, got {compressed_vocab_size}")
    if max_ngram_size < 2:
        raise ValueError(f"max_ngram_size must be >= 2, got {max_ngram_size}")
    max_long = int(np.iinfo(np.int64).max)
    multiplier_bound = max(1, (max_long // int(compressed_vocab_size)) // 2)
    rows: list[torch.Tensor] = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * int(layer_id))
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(int(max_ngram_size),),
            dtype=np.int64,
        )
        rows.append(torch.tensor(values * 2 + 1, dtype=torch.int64))
    if not rows:
        return torch.empty((0, int(max_ngram_size)), dtype=torch.int64)
    return torch.stack(rows, dim=0)


@dataclass(frozen=True)
class EngramLayout:
    """Disjoint prime-sized bucket layout for DeepSeek-V4.1 Engram n-gram hash tables."""

    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][ngram_idx][head]
    n_heads: int
    head_dim: int

    @property
    def n_layers(self) -> int:
        return len(self.layer_ids)

    @property
    def n_hash_cols(self) -> int:
        return (self.max_ngram_size - 1) * self.n_heads

    @classmethod
    def build(
        cls,
        *,
        layer_ids: Sequence[int] = DSV41_ENGRAM_LAYER_IDS,
        max_ngram_size: int = DSV41_ENGRAM_MAX_NGRAM_SIZE,
        n_heads: int = DSV41_ENGRAM_N_HEADS,
        head_dim: int = DSV41_ENGRAM_HEAD_DIM,
        vocab_size: int = DSV41_ENGRAM_VOCAB_SIZE,
        num_embeddings: Sequence[int] | None = None,
    ) -> "EngramLayout":
        layers = tuple(int(i) for i in layer_ids)
        if max_ngram_size < 2 or n_heads <= 0 or head_dim <= 0 or vocab_size <= 1:
            raise ValueError(
                f"Invalid EngramLayout parameters: max_ngram_size={max_ngram_size}, "
                f"n_heads={n_heads}, head_dim={head_dim}, vocab_size={vocab_size}"
            )
        primes: list[tuple[tuple[int, ...], ...]] = []
        derived_rows: list[int] = []
        seen: set[int] = set()
        for _ in layers:
            per_ngram: list[tuple[int, ...]] = []
            layer_sum = 0
            for _ in range(max_ngram_size - 1):
                sizes: list[int] = []
                current = int(vocab_size) - 1
                for _ in range(n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                    layer_sum += current
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
            derived_rows.append(layer_sum)

        if num_embeddings is None:
            resolved_rows = tuple(derived_rows)
        else:
            resolved_rows = tuple(int(r) for r in num_embeddings)
            if len(resolved_rows) != len(layers):
                raise ValueError(
                    f"num_embeddings length {len(resolved_rows)} != layer_ids length {len(layers)}"
                )
            for idx, (need, got) in enumerate(zip(derived_rows, resolved_rows)):
                if got < need:
                    raise ValueError(
                        f"Engram table {idx} num_embeddings={got} is smaller than prime sum {need}"
                    )
        return cls(
            max_ngram_size=int(max_ngram_size),
            layer_ids=layers,
            num_embeddings=resolved_rows,
            primes=tuple(primes),
            n_heads=int(n_heads),
            head_dim=int(head_dim),
        )

    @classmethod
    def default_dsv41(cls) -> "EngramLayout":
        return cls.build(
            layer_ids=DSV41_ENGRAM_LAYER_IDS,
            max_ngram_size=DSV41_ENGRAM_MAX_NGRAM_SIZE,
            n_heads=DSV41_ENGRAM_N_HEADS,
            head_dim=DSV41_ENGRAM_HEAD_DIM,
            vocab_size=DSV41_ENGRAM_VOCAB_SIZE,
            num_embeddings=DSV41_ENGRAM_NUM_EMBEDDINGS,
        )

    def primes_tensor(self, device: torch.device | str | None = None) -> torch.Tensor:
        t = torch.tensor(self.primes, dtype=torch.int64)
        return t if device is None else t.to(device)

    def offsets_tensor(self, device: torch.device | str | None = None) -> torch.Tensor:
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in self.primes]
        offsets = np.array([np.cumsum([0, *sizes[:-1]], dtype=np.int64) for sizes in flat], dtype=np.int64)
        t = torch.from_numpy(offsets)
        return t if device is None else t.to(device)


# ---------------------------------------------------------------------------
# Rolling Hash: Packed Training + Streaming Prefill/Decode (0-ULP Identical)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["B", "L", "vocab_size", "pad_id"])
def _engram_packed_hash_kernel(
    INPUT_IDS_PTR,
    TOKEN_MASK_PTR,
    POS_IDS_PTR,
    TOKEN_MAP_PTR,
    MULT_PTR,
    PRIMES_PTR,
    OFFSETS_PTR,
    OUT_PTR,
    B,
    L,
    vocab_size,
    pad_id,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    N_LAYERS: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    N_HEADS: tl.constexpr,
):
    """Fused int64 rolling hash kernel for packed ``[B, L]`` sequences (with sample resets & DEAD)."""
    pid = tl.program_id(0).to(tl.int64)
    b64 = B.to(tl.int64)
    l64 = L.to(tl.int64)
    if pid >= b64 * l64:
        return
    batch_idx = pid // l64
    seq_idx = pid - batch_idx * l64
    row_base = batch_idx * l64
    v64 = vocab_size.to(tl.int64)
    pad64 = pad_id.to(tl.int64)

    if HAS_POS:
        cur_pos = tl.load(POS_IDS_PTR + pid).to(tl.int64)
    else:
        cur_pos = seq_idx

    # Gather [MAX_NGRAM] lookback compressed ids with monotonic blocking latch.
    # For MAX_NGRAM=4 this stays completely in 4 int64 registers.
    n_hash_cols: tl.constexpr = (MAX_NGRAM - 1) * N_HEADS
    out_base = pid * (N_LAYERS * n_hash_cols)

    # First read shift=0..MAX_NGRAM-1 tokens into scalar registers.
    t0 = pad64
    t1 = pad64
    t2 = pad64
    t3 = pad64
    blocked = False
    for shift in tl.static_range(MAX_NGRAM):
        src_idx = tl.maximum(seq_idx - shift, 0)
        flat_src = row_base + src_idx
        tok_id = tl.load(INPUT_IDS_PTR + flat_src).to(tl.int64)
        tl.device_assert((tok_id >= 0) & (tok_id < v64), "engram input_id out of range")
        comp = tl.load(TOKEN_MAP_PTR + tok_id).to(tl.int64)
        if HAS_MASK:
            m_ok = tl.load(TOKEN_MASK_PTR + flat_src) != 0
            comp = tl.where(m_ok, comp, -1)
        is_dead = comp == -1
        blocked = blocked | (cur_pos < shift) | is_dead
        val = tl.where(blocked, pad64, comp)
        if shift == 0:
            t0 = val
        elif shift == 1:
            t1 = val
        elif shift == 2:
            t2 = val
        elif shift == 3:
            t3 = val

    h_offs = tl.arange(0, N_HEADS).to(tl.int64)
    for layer in tl.static_range(N_LAYERS):
        mult_base = MULT_PTR + layer * MAX_NGRAM
        m0 = tl.load(mult_base + 0).to(tl.int64)
        m1 = tl.load(mult_base + 1).to(tl.int64)
        rolling = t0 * m0

        layer_out = out_base + layer * n_hash_cols
        layer_off_base = OFFSETS_PTR + layer * n_hash_cols
        layer_prime_base = PRIMES_PTR + layer * n_hash_cols

        # i = 1 (2-gram)
        rolling = rolling ^ (t1 * m1)
        p1 = tl.load(layer_prime_base + h_offs).to(tl.int64)
        o1 = tl.load(layer_off_base + h_offs).to(tl.int64)
        tl.store(OUT_PTR + layer_out + h_offs, (rolling % p1) + o1)

        if MAX_NGRAM >= 3:
            m2 = tl.load(mult_base + 2).to(tl.int64)
            rolling = rolling ^ (t2 * m2)
            p2 = tl.load(layer_prime_base + N_HEADS + h_offs).to(tl.int64)
            o2 = tl.load(layer_off_base + N_HEADS + h_offs).to(tl.int64)
            tl.store(OUT_PTR + layer_out + N_HEADS + h_offs, (rolling % p2) + o2)

        if MAX_NGRAM >= 4:
            m3 = tl.load(mult_base + 3).to(tl.int64)
            rolling = rolling ^ (t3 * m3)
            p3 = tl.load(layer_prime_base + 2 * N_HEADS + h_offs).to(tl.int64)
            o3 = tl.load(layer_off_base + 2 * N_HEADS + h_offs).to(tl.int64)
            tl.store(OUT_PTR + layer_out + 2 * N_HEADS + h_offs, (rolling % p3) + o3)


def _rolling_hash_from_tokens(
    tokens: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Pure tensor rolling hash ``tokens [..., max_ngram] -> [..., n_layers, n_hash_cols]``."""
    max_ngram = int(tokens.shape[-1])
    products = tokens.unsqueeze(-2) * multipliers  # [..., n_layers, max_ngram]
    rolling = products[..., 0]
    hashes: list[torch.Tensor] = []
    for i in range(1, max_ngram):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % primes[:, i - 1])
    return torch.cat(hashes, dim=-1) + offsets


@torch.no_grad()
def engram_rolling_hash_packed(
    input_ids: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
    *,
    token_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact int64 Engram hash ids for packed training ``[T]`` or ``[B, L]`` inputs.

    ``position_ids`` resets to ``0`` at each packed sample boundary so lookback never
    crosses samples; ``token_mask=False`` marks image spans (``DEAD=-1``).
    """
    if input_ids.ndim not in (1, 2):
        raise ValueError(f"input_ids must be 1D or 2D, got {tuple(input_ids.shape)}")
    squeeze_1d = input_ids.ndim == 1
    ids_2d = input_ids.unsqueeze(0) if squeeze_1d else input_ids
    b, seqlen = int(ids_2d.shape[0]), int(ids_2d.shape[1])
    n_layers = int(multipliers.shape[0])
    max_ngram = int(multipliers.shape[1])
    n_heads = int(primes.shape[2])
    n_hash_cols = (max_ngram - 1) * n_heads
    device = input_ids.device

    if token_mask is not None:
        mask_2d = token_mask.unsqueeze(0) if (squeeze_1d and token_mask.ndim == 1) else token_mask
        if tuple(mask_2d.shape) != (b, seqlen):
            raise ValueError(f"token_mask shape {tuple(token_mask.shape)} != input_ids {tuple(input_ids.shape)}")
    else:
        mask_2d = None

    if position_ids is not None:
        pos_2d = position_ids.unsqueeze(0) if (squeeze_1d and position_ids.ndim == 1) else position_ids
        if tuple(pos_2d.shape) != (b, seqlen):
            raise ValueError(
                f"position_ids shape {tuple(position_ids.shape)} != input_ids {tuple(input_ids.shape)}"
            )
    else:
        pos_2d = None

    if b == 0 or seqlen == 0 or n_layers == 0:
        out_shape = (seqlen, n_layers, n_hash_cols) if squeeze_1d else (b, seqlen, n_layers, n_hash_cols)
        return torch.empty(out_shape, dtype=torch.int64, device=device)

    is_pow2_heads = n_heads > 0 and (n_heads & (n_heads - 1)) == 0
    if input_ids.is_cuda and 2 <= max_ngram <= 4 and is_pow2_heads:
        ids_c = ids_2d.to(torch.int64).contiguous()
        tmap_c = token_map.to(device=device, dtype=torch.int64).contiguous()
        mult_c = multipliers.to(device=device, dtype=torch.int64).contiguous()
        primes_c = primes.to(device=device, dtype=torch.int64).reshape(n_layers, n_hash_cols).contiguous()
        offsets_c = offsets.to(device=device, dtype=torch.int64).reshape(n_layers, n_hash_cols).contiguous()
        mask_c = (
            mask_2d.to(device=device, dtype=torch.uint8).contiguous()
            if mask_2d is not None
            else get_dummy_out_buf(device, torch.uint8)
        )
        pos_c = (
            pos_2d.to(device=device, dtype=torch.int64).contiguous()
            if pos_2d is not None
            else get_dummy_out_buf(device, torch.int64)
        )
        out = torch.empty((b, seqlen, n_layers, n_hash_cols), dtype=torch.int64, device=device)
        with torch.cuda.device(device):
            _engram_packed_hash_kernel[(b * seqlen,)](
                ids_c,
                mask_c,
                pos_c,
                tmap_c,
                mult_c,
                primes_c,
                offsets_c,
                out,
                b,
                seqlen,
                int(tmap_c.shape[0]),
                int(pad_id),
                HAS_MASK=mask_2d is not None,
                HAS_POS=pos_2d is not None,
                N_LAYERS=n_layers,
                MAX_NGRAM=max_ngram,
                N_HEADS=n_heads,
                num_warps=4,
            )
        return out.squeeze(0) if squeeze_1d else out

    # General CPU / arbitrary max_ngram reference path.
    tmap = token_map.to(device=device, dtype=torch.int64)
    compressed = tmap[ids_2d.to(torch.int64)]
    if mask_2d is not None:
        compressed = torch.where(mask_2d.to(device=device, dtype=torch.bool), compressed, DSV41_ENGRAM_DEAD)
    row_positions = torch.arange(seqlen, device=device, dtype=torch.int64).unsqueeze(0).expand(b, seqlen)
    sample_positions = row_positions if pos_2d is None else pos_2d.to(device=device, dtype=torch.int64)
    tokens: list[torch.Tensor] = []
    blocked = torch.zeros((b, seqlen), dtype=torch.bool, device=device)
    for shift in range(max_ngram):
        idx = (row_positions - shift).clamp_min(0)
        src = compressed.gather(1, idx)
        blocked = blocked | (sample_positions < shift) | (src == DSV41_ENGRAM_DEAD)
        tokens.append(torch.where(blocked, int(pad_id), src))
    tok_stack = torch.stack(tokens, dim=-1)
    out = _rolling_hash_from_tokens(
        tok_stack,
        multipliers.to(device=device, dtype=torch.int64),
        primes.to(device=device, dtype=torch.int64),
        offsets.to(device=device, dtype=torch.int64),
    )
    return out.squeeze(0) if squeeze_1d else out


@triton.jit(do_not_specialize=["T", "num_reqs", "max_batch", "vocab_size", "pad_id"])
def _engram_varlen_hash_kernel(
    INPUT_IDS_PTR,
    TOKEN_MASK_PTR,
    CU_LENS_PTR,
    REQ_SLOTS_PTR,
    START_POS_PTR,
    HISTORY_PTR,
    TOKEN_MAP_PTR,
    MULTIPLIERS_PTR,
    PRIMES_PTR,
    OFFSETS_PTR,
    OUT_PTR,
    T,
    num_reqs,
    max_batch,
    vocab_size,
    pad_id,
    HAS_MASK: tl.constexpr,
    N_LAYERS: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    N_HEADS: tl.constexpr,
):
    """Zero-host-sync CUDA-Graph-safe ragged varlen Engram rolling hash kernel."""
    tok_idx = tl.program_id(0).to(tl.int64)
    t64 = T.to(tl.int64)
    if tok_idx >= t64:
        return

    num_reqs64 = num_reqs.to(tl.int64)
    cu_last = tl.load(CU_LENS_PTR + num_reqs64).to(tl.int64)
    v64 = vocab_size.to(tl.int64)
    dead = tl.full((), -1, dtype=tl.int64)
    pad64 = pad_id.to(tl.int64)
    hist_len: tl.constexpr = MAX_NGRAM - 1
    n_hash_cols: tl.constexpr = hist_len * N_HEADS
    head_offs = tl.arange(0, N_HEADS).to(tl.int64)

    if tok_idx >= cu_last:
        # CUDA Graph bucket-padded tail beyond cu[-1]: emit valid in-bounds pad hashes
        # without touching REQ_SLOTS, HISTORY, or INPUT_IDS.
        toks = tl.full((MAX_NGRAM,), pad64, dtype=tl.int64)
    else:
        # Binary search request index req_i such that cu[req_i] <= tok_idx < cu[req_i + 1].
        # Upper-bound search automatically skips q_len == 0 dummy requests.
        lo = tl.zeros((), dtype=tl.int64)
        hi = num_reqs64 - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            c_mid = tl.load(CU_LENS_PTR + mid).to(tl.int64)
            if c_mid <= tok_idx:
                lo = mid
            else:
                hi = mid - 1
        req_i = lo

        req_start = tl.load(CU_LENS_PTR + req_i).to(tl.int64)
        local_off = tok_idx - req_start
        start_pos = tl.load(START_POS_PTR + req_i).to(tl.int64)
        abs_pos = start_pos + local_off
        slot = tl.load(REQ_SLOTS_PTR + req_i).to(tl.int64)
        tl.device_assert((slot >= 0) & (slot < max_batch.to(tl.int64)), "req_slot out of range")

        toks = tl.zeros((MAX_NGRAM,), dtype=tl.int64)
        blocked = tl.zeros((), dtype=tl.int1)
        for shift in tl.static_range(MAX_NGRAM):
            if local_off >= shift:
                src_pos = tok_idx - shift
                raw_id = tl.load(INPUT_IDS_PTR + src_pos).to(tl.int64)
                tl.device_assert((raw_id >= 0) & (raw_id < v64), "input_id out of token_map range")
                comp = tl.load(TOKEN_MAP_PTR + raw_id).to(tl.int64)
                if HAS_MASK:
                    m_val = tl.load(TOKEN_MASK_PTR + src_pos)
                    comp = tl.where(m_val != 0, comp, dead)
            else:
                if start_pos == 0:
                    comp = dead
                else:
                    h_col = hist_len + local_off - shift
                    comp = tl.load(HISTORY_PTR + slot * hist_len + h_col).to(tl.int64)
            blocked = blocked | (abs_pos < shift) | (comp == dead)
            val = tl.where(blocked, pad64, comp)
            toks = tl.where(tl.arange(0, MAX_NGRAM) == shift, val, toks)

    out_base = tok_idx * (N_LAYERS * n_hash_cols)
    for layer_idx in tl.static_range(N_LAYERS):
        m0 = tl.load(MULTIPLIERS_PTR + layer_idx * MAX_NGRAM + 0).to(tl.int64)
        t0 = tl.sum(tl.where(tl.arange(0, MAX_NGRAM) == 0, toks, 0), axis=0)
        rolling = t0 * m0
        for ng_idx in tl.static_range(1, MAX_NGRAM):
            m_ng = tl.load(MULTIPLIERS_PTR + layer_idx * MAX_NGRAM + ng_idx).to(tl.int64)
            t_ng = tl.sum(tl.where(tl.arange(0, MAX_NGRAM) == ng_idx, toks, 0), axis=0)
            rolling = rolling ^ (t_ng * m_ng)
            col_start = (ng_idx - 1) * N_HEADS
            p_base = (layer_idx * hist_len + (ng_idx - 1)) * N_HEADS
            primes_v = tl.load(PRIMES_PTR + p_base + head_offs).to(tl.int64)
            offs_v = tl.load(OFFSETS_PTR + layer_idx * n_hash_cols + col_start + head_offs).to(tl.int64)
            h_ids = (rolling % primes_v) + offs_v
            tl.store(OUT_PTR + out_base + layer_idx * n_hash_cols + col_start + head_offs, h_ids)


@triton.jit(do_not_specialize=["num_reqs", "max_batch", "vocab_size"])
def _engram_varlen_update_history_kernel(
    INPUT_IDS_PTR,
    TOKEN_MASK_PTR,
    CU_LENS_PTR,
    REQ_SLOTS_PTR,
    START_POS_PTR,
    HISTORY_PTR,
    TOKEN_MAP_PTR,
    num_reqs,
    max_batch,
    vocab_size,
    HAS_MASK: tl.constexpr,
    HIST_LEN: tl.constexpr,
    HIST_PAD: tl.constexpr,
):
    """Update per-slot trailing compressed token history after varlen hashing (zero host sync)."""
    req_i = tl.program_id(0).to(tl.int64)
    if req_i >= num_reqs.to(tl.int64):
        return
    req_start = tl.load(CU_LENS_PTR + req_i).to(tl.int64)
    req_end = tl.load(CU_LENS_PTR + req_i + 1).to(tl.int64)
    q_len = req_end - req_start
    slot = tl.load(REQ_SLOTS_PTR + req_i).to(tl.int64)
    # CUDA Graph padded dummy request (q_len <= 0, slot < 0): skip without trapping assert.
    if (q_len <= 0) & (slot < 0):
        return
    tl.device_assert((slot >= 0) & (slot < max_batch.to(tl.int64)), "req_slot out of range")
    start_pos = tl.load(START_POS_PTR + req_i).to(tl.int64)

    v64 = vocab_size.to(tl.int64)
    dead = tl.full((), -1, dtype=tl.int64)
    h_base = slot * HIST_LEN
    h_idx = tl.arange(0, HIST_PAD)

    prev_h = tl.full((HIST_PAD,), -1, dtype=tl.int64)
    if start_pos != 0:
        for i in tl.static_range(HIST_LEN):
            v_old = tl.load(HISTORY_PTR + h_base + i).to(tl.int64)
            prev_h = tl.where(h_idx == i, v_old, prev_h)

    if q_len <= 0:
        if start_pos == 0:
            for i in tl.static_range(HIST_LEN):
                tl.store(HISTORY_PTR + h_base + i, dead)
        return

    for i in tl.static_range(HIST_LEN):
        win_idx = q_len + i
        if win_idx < HIST_LEN:
            new_val = tl.sum(tl.where(h_idx == win_idx, prev_h, 0), axis=0)
        else:
            src_tok = req_start + (win_idx - HIST_LEN)
            raw_id = tl.load(INPUT_IDS_PTR + src_tok).to(tl.int64)
            tl.device_assert((raw_id >= 0) & (raw_id < v64), "input_id out of token_map range")
            comp = tl.load(TOKEN_MAP_PTR + raw_id).to(tl.int64)
            if HAS_MASK:
                m_val = tl.load(TOKEN_MASK_PTR + src_tok)
                comp = tl.where(m_val != 0, comp, dead)
            new_val = comp
        tl.store(HISTORY_PTR + h_base + i, new_val)


class EngramHashCache:
    """Compact streaming Engram rolling-hash cache for vLLM chunked prefill and decode.

    Stores only the trailing ``max_ngram_size - 1`` compressed token ids per active
    sequence slot (initialized to ``DEAD=-1``), yielding bit-identical ``int64`` hash
    ids against :func:`engram_rolling_hash_packed` across arbitrary chunk splits,
    single-token decode steps, and image spans.
    """

    def __init__(
        self,
        *,
        layout: EngramLayout,
        token_map: torch.Tensor,
        compressed_vocab_size: int = DSV41_ENGRAM_COMPRESSED_VOCAB_SIZE,
        engram_pad_id: int = DSV41_ENGRAM_PAD_ID,
        max_batch_size: int = 256,
        device: torch.device | str = "cpu",
    ) -> None:
        target_device = torch.device(device)
        self.layout = layout
        self.max_ngram_size = layout.max_ngram_size
        self.history_len = layout.max_ngram_size - 1
        self.max_batch_size = int(max_batch_size)
        self.token_map = token_map.to(device=target_device, dtype=torch.int64).contiguous()
        self.pad_id = int(self.token_map[int(engram_pad_id)].item())
        self.primes = layout.primes_tensor(target_device).contiguous()
        self.offsets = layout.offsets_tensor(target_device).contiguous()
        self.multipliers = compute_hash_multipliers(
            layout.layer_ids, layout.max_ngram_size, int(compressed_vocab_size)
        ).to(device=target_device, dtype=torch.int64).contiguous()
        self.history = torch.full(
            (self.max_batch_size, self.history_len),
            DSV41_ENGRAM_DEAD,
            dtype=torch.int64,
            device=target_device,
        )

    @property
    def device(self) -> torch.device:
        return self.history.device

    @torch.no_grad()
    def reset(self, req_slots: torch.Tensor | Sequence[int] | None = None) -> None:
        if req_slots is None:
            self.history.fill_(DSV41_ENGRAM_DEAD)
            return
        slots = (
            req_slots.to(device=self.device, dtype=torch.int64)
            if isinstance(req_slots, torch.Tensor)
            else torch.tensor(list(req_slots), dtype=torch.int64, device=self.device)
        )
        if slots.numel() > 0:
            self.history.index_fill_(0, slots, DSV41_ENGRAM_DEAD)

    @torch.no_grad()
    def forward_batch(
        self,
        input_ids: torch.Tensor,
        *,
        start_pos: int = 0,
        token_mask: torch.Tensor | None = None,
        batch_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hash a ``[B, L]`` streaming chunk/decode step and update per-slot history.

        When ``start_pos == 0``, clears the targeted slots before hashing so a new
        sequence never sees stale history from a prior request.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"forward_batch expects [B, L] input_ids, got {tuple(input_ids.shape)}")
        batch, seqlen = int(input_ids.shape[0]), int(input_ids.shape[1])
        device = self.device
        ids = input_ids.to(device=device, dtype=torch.int64)
        if batch_slots is None:
            if batch > self.max_batch_size:
                raise ValueError(f"batch={batch} exceeds max_batch_size={self.max_batch_size}")
            slots = torch.arange(batch, dtype=torch.int64, device=device)
        else:
            slots = batch_slots.to(device=device, dtype=torch.int64)
            if tuple(slots.shape) != (batch,):
                raise ValueError(f"batch_slots shape {tuple(slots.shape)} != ({batch},)")

        if start_pos == 0 and batch > 0:
            self.history.index_fill_(0, slots, DSV41_ENGRAM_DEAD)

        compressed = self.token_map[ids]
        if token_mask is not None:
            m = token_mask.to(device=device, dtype=torch.bool)
            if tuple(m.shape) != (batch, seqlen):
                raise ValueError(f"token_mask shape {tuple(m.shape)} != {(batch, seqlen)}")
            compressed = torch.where(m, compressed, DSV41_ENGRAM_DEAD)

        prev = self.history.index_select(0, slots)  # [B, H_hist]
        window = torch.cat((prev, compressed), dim=1)  # [B, H_hist + L]
        if seqlen > 0:
            self.history.index_copy_(0, slots, window[:, -self.history_len :].contiguous())

        h_len = self.history_len
        local_idx = torch.arange(h_len, h_len + seqlen, device=device, dtype=torch.int64).unsqueeze(0).expand(
            batch, seqlen
        )
        abs_pos = torch.arange(start_pos, start_pos + seqlen, device=device, dtype=torch.int64).unsqueeze(0).expand(
            batch, seqlen
        )
        tokens: list[torch.Tensor] = []
        blocked = torch.zeros((batch, seqlen), dtype=torch.bool, device=device)
        for shift in range(self.max_ngram_size):
            src = window.gather(1, (local_idx - shift).clamp_min(0))
            blocked = blocked | (abs_pos < shift) | (src == DSV41_ENGRAM_DEAD)
            tokens.append(torch.where(blocked, self.pad_id, src))
        tok_stack = torch.stack(tokens, dim=-1)
        return _rolling_hash_from_tokens(tok_stack, self.multipliers, self.primes, self.offsets)

    @torch.no_grad()
    def forward_varlen(
        self,
        input_ids: torch.Tensor,
        cu_query_lens: torch.Tensor,
        req_slots: torch.Tensor,
        start_positions: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hash ragged vLLM continuous-batching chunks ``[T]`` -> ``[T, n_layers, n_hash_cols]``.

        On CUDA, runs zero-host-sync Triton kernels (fully CUDA-Graph capturable) with no
        per-request Python loop; on CPU, delegates cleanly per request.
        """
        if input_ids.ndim != 1:
            raise ValueError(f"forward_varlen expects 1D input_ids, got {tuple(input_ids.shape)}")
        t_total = int(input_ids.shape[0])
        num_reqs = int(req_slots.shape[0])
        n_layers = self.layout.n_layers
        n_hash_cols = self.layout.n_hash_cols
        device = self.device
        if t_total == 0 or num_reqs == 0:
            return torch.empty((t_total, n_layers, n_hash_cols), dtype=torch.int64, device=device)

        ids_dev = input_ids.to(device=device, dtype=torch.int64).contiguous()
        has_mask = token_mask is not None
        if has_mask:
            assert token_mask is not None
            if tuple(token_mask.shape) != (t_total,):
                raise ValueError(f"token_mask shape {tuple(token_mask.shape)} != ({t_total},)")

        if (
            device.type == "cuda"
            and (self.layout.n_heads & (self.layout.n_heads - 1)) == 0
            and (self.max_ngram_size & (self.max_ngram_size - 1)) == 0
        ):
            cu_dev = cu_query_lens.to(device=device, dtype=torch.int64).contiguous()
            slots_dev = req_slots.to(device=device, dtype=torch.int64).contiguous()
            starts_dev = start_positions.to(device=device, dtype=torch.int64).contiguous()
            mask_dev = (
                token_mask.to(device=device, dtype=torch.uint8).contiguous()
                if has_mask
                else get_dummy_out_buf(device, torch.uint8)
            )
            out = torch.empty((t_total, n_layers, n_hash_cols), dtype=torch.int64, device=device)
            vocab_size = int(self.token_map.shape[0])
            hist_pad = max(1, triton.next_power_of_2(self.history_len))
            with torch.cuda.device(device):
                _engram_varlen_hash_kernel[(t_total,)](
                    ids_dev,
                    mask_dev,
                    cu_dev,
                    slots_dev,
                    starts_dev,
                    self.history,
                    self.token_map,
                    self.multipliers,
                    self.primes,
                    self.offsets,
                    out,
                    t_total,
                    num_reqs,
                    self.max_batch_size,
                    vocab_size,
                    self.pad_id,
                    HAS_MASK=has_mask,
                    N_LAYERS=n_layers,
                    MAX_NGRAM=self.max_ngram_size,
                    N_HEADS=self.layout.n_heads,
                    num_warps=1,
                )
                _engram_varlen_update_history_kernel[(num_reqs,)](
                    ids_dev,
                    mask_dev,
                    cu_dev,
                    slots_dev,
                    starts_dev,
                    self.history,
                    self.token_map,
                    num_reqs,
                    self.max_batch_size,
                    vocab_size,
                    HAS_MASK=has_mask,
                    HIST_LEN=self.history_len,
                    HIST_PAD=hist_pad,
                    num_warps=1,
                )
            return out

        cu_cpu = cu_query_lens.detach().cpu().tolist()  # host-sync-ok: CPU-only fallback branch
        slots_cpu = req_slots.detach().cpu().tolist()  # host-sync-ok: CPU-only fallback branch
        starts_cpu = start_positions.detach().cpu().tolist()  # host-sync-ok: CPU-only fallback branch
        mask_dev = None if token_mask is None else token_mask.to(device=device, dtype=torch.bool)

        parts: list[torch.Tensor] = []
        for req_i in range(num_reqs):
            s_tok, e_tok = int(cu_cpu[req_i]), int(cu_cpu[req_i + 1])
            slot_i = int(slots_cpu[req_i])
            if e_tok <= s_tok:
                if slot_i >= 0 and int(starts_cpu[req_i]) == 0:
                    self.history[slot_i].fill_(DSV41_ENGRAM_DEAD)
                continue
            slot_t = torch.tensor([slot_i], dtype=torch.int64, device=device)
            sub_ids = ids_dev[s_tok:e_tok].unsqueeze(0)
            sub_mask = None if mask_dev is None else mask_dev[s_tok:e_tok].unsqueeze(0)
            hashed = self.forward_batch(
                sub_ids,
                start_pos=int(starts_cpu[req_i]),
                token_mask=sub_mask,
                batch_slots=slot_t,
            )
            parts.append(hashed.squeeze(0))
        cu_last = int(cu_cpu[-1])
        if cu_last < t_total:
            pad_len = t_total - cu_last
            pad_ids = torch.full((1, pad_len), self.pad_id, dtype=torch.int64, device=device)
            pad_mask = torch.zeros((1, pad_len), dtype=torch.bool, device=device)
            pad_hashes = engram_rolling_hash_packed(
                pad_ids,
                self.token_map,
                self.multipliers,
                self.primes,
                self.offsets,
                self.pad_id,
                token_mask=pad_mask,
            ).squeeze(0)
            parts.append(pad_hashes)
        return torch.cat(parts, dim=0) if parts else torch.empty((0, n_layers, n_hash_cols), dtype=torch.int64, device=device)


# ---------------------------------------------------------------------------
# Frozen FP8 (1x32 UE8M0) Table Lookup + Fused SM100 Dequant + Sharded Lookup
# ---------------------------------------------------------------------------


@triton.jit
def _ue8m0_u8_to_f32(scale_u8):
    """Bit-exact UE8M0 (float8_e8m0fnu) uint8 -> FP32 decode across all 256 byte values.

    - ``0``   -> ``2^-127`` (FP32 subnormal ``0x00400000``)
    - ``1..254`` -> ``2^(u - 127)`` (``u << 23``)
    - ``255`` -> ``NaN`` (``0x7FC00000``)
    """
    u32 = scale_u8.to(tl.uint32)
    bits = tl.where(
        u32 == 0,
        tl.full(u32.shape, 0x00400000, dtype=tl.uint32),
        tl.where(
            u32 == 255,
            tl.full(u32.shape, 0x7FC00000, dtype=tl.uint32),
            u32 << 23,
        ),
    )
    return bits.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["num_ids", "local_rows", "vocab_start", "vocab_end"])
def _engram_fp8_lookup_dequant_kernel(
    INDICES_PTR,
    WEIGHT_FP8_PTR,
    SCALE_U8_PTR,
    OUT_PTR,
    num_ids,
    local_rows,
    vocab_start,
    vocab_end,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    SHARDED_MASK: tl.constexpr,
    CANONICALIZE_ZERO: tl.constexpr,
):
    """Single-pass 64-bit-addressed FP8 table gather + UE8M0 dequant -> BF16."""
    row = tl.program_id(0).to(tl.int64)
    if row >= (num_ids + tl.zeros((), dtype=tl.int64)):
        return

    idx = tl.load(INDICES_PTR + row).to(tl.int64)
    v_start = vocab_start + tl.zeros((), dtype=tl.int64)
    v_end = vocab_end + tl.zeros((), dtype=tl.int64)
    head_dim64 = tl.full((), HEAD_DIM, tl.int64)
    out_row = OUT_PTR + row * head_dim64

    g_offs = tl.arange(0, NUM_GROUPS).to(tl.int64)
    b_offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    col_2d = g_offs[:, None] * BLOCK_SIZE + b_offs[None, :]

    if SHARDED_MASK:
        in_range = (idx >= v_start) & (idx < v_end)
        if not in_range:
            tl.store(out_row + col_2d, tl.zeros((NUM_GROUPS, BLOCK_SIZE), dtype=tl.bfloat16))
            return
        local_idx = idx - v_start
    else:
        local_idx = idx

    tl.device_assert(
        (local_idx >= 0) & (local_idx < (local_rows + tl.zeros((), dtype=tl.int64))),
        "engram local embedding index out of range",
    )

    w_row = WEIGHT_FP8_PTR + local_idx * head_dim64
    s_row = SCALE_U8_PTR + local_idx * tl.full((), NUM_GROUPS, tl.int64)

    w_f32 = tl.load(w_row + col_2d).to(tl.float32)
    s_u8 = tl.load(s_row + g_offs)
    s_f32 = _ue8m0_u8_to_f32(s_u8)
    val = w_f32 * s_f32[:, None]
    if CANONICALIZE_ZERO:
        val = val + 0.0
    tl.store(out_row + col_2d, val.to(tl.bfloat16))


@triton.jit(do_not_specialize=["num_rows"])
def _engram_fp8_dequant_kernel(
    VALUES_FP8_PTR,
    SCALES_U8_PTR,
    OUT_PTR,
    num_rows,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    CANONICALIZE_ZERO: tl.constexpr,
):
    """Fused SM100 FP8 (1x32 UE8M0) -> BF16 dequant kernel for already-gathered rows."""
    row = tl.program_id(0).to(tl.int64)
    if row >= (num_rows + tl.zeros((), dtype=tl.int64)):
        return
    head_dim64 = tl.full((), HEAD_DIM, tl.int64)
    g_offs = tl.arange(0, NUM_GROUPS).to(tl.int64)
    b_offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    col_2d = g_offs[:, None] * BLOCK_SIZE + b_offs[None, :]

    w_f32 = tl.load(VALUES_FP8_PTR + row * head_dim64 + col_2d).to(tl.float32)
    s_u8 = tl.load(SCALES_U8_PTR + row * tl.full((), NUM_GROUPS, tl.int64) + g_offs)
    s_f32 = _ue8m0_u8_to_f32(s_u8)
    val = w_f32 * s_f32[:, None]
    if CANONICALIZE_ZERO:
        val = val + 0.0
    tl.store(OUT_PTR + row * head_dim64 + col_2d, val.to(tl.bfloat16))


def _as_ue8m0_uint8(scales: torch.Tensor) -> torch.Tensor:
    if scales.dtype is torch.uint8:
        return scales
    if hasattr(torch, "float8_e8m0fnu") and scales.dtype is torch.float8_e8m0fnu:
        return scales.view(torch.uint8)
    raise ValueError(f"Expected float8_e8m0fnu or uint8 UE8M0 scales, got {scales.dtype}")


def _decode_ue8m0_cpu_f32(scales: torch.Tensor) -> torch.Tensor:
    u8 = _as_ue8m0_uint8(scales).contiguous()
    if hasattr(torch, "float8_e8m0fnu"):
        return u8.view(torch.float8_e8m0fnu).to(torch.float32)
    u32 = u8.to(torch.int32)
    bits = torch.where(
        u32 == 0,
        torch.full_like(u32, 0x00400000),
        torch.where(u32 == 255, torch.full_like(u32, 0x7FC00000), u32 << 23),
    )
    return bits.view(torch.float32)


@torch.no_grad()
def engram_fp8_dequant(
    values_fp8: torch.Tensor,
    scales_ue8m0: torch.Tensor,
    *,
    block_size: int = DSV41_ENGRAM_FP8_BLOCK_SIZE,
    canonicalize_zero: bool = False,
) -> torch.Tensor:
    """Dequantize ``values_fp8 [..., head_dim]`` + ``scales_ue8m0 [..., head_dim // block_size]`` -> BF16."""
    if values_fp8.dtype is not torch.float8_e4m3fn:
        raise ValueError(f"values_fp8 must be float8_e4m3fn, got {values_fp8.dtype}")
    head_dim = int(values_fp8.shape[-1])
    if block_size <= 0 or head_dim % block_size != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by block_size={block_size}")
    num_groups = head_dim // block_size
    expected_scale = (*values_fp8.shape[:-1], num_groups)
    if tuple(scales_ue8m0.shape) != expected_scale:
        raise ValueError(f"scales shape {tuple(scales_ue8m0.shape)} != expected {expected_scale}")
    if scales_ue8m0.device != values_fp8.device:
        raise ValueError("values_fp8 and scales_ue8m0 must share one device")
    scales_u8 = _as_ue8m0_uint8(scales_ue8m0)

    if values_fp8.numel() == 0:
        return torch.empty(values_fp8.shape, dtype=torch.bfloat16, device=values_fp8.device)

    is_pow2_b = (block_size & (block_size - 1)) == 0
    is_pow2_g = (num_groups & (num_groups - 1)) == 0
    if values_fp8.is_cuda and is_pow2_b and is_pow2_g:
        num_rows = values_fp8.numel() // head_dim
        v_c = values_fp8.reshape(num_rows, head_dim).contiguous()
        s_c = scales_u8.reshape(num_rows, num_groups).contiguous()
        out = torch.empty((num_rows, head_dim), dtype=torch.bfloat16, device=values_fp8.device)
        with torch.cuda.device(values_fp8.device):
            _engram_fp8_dequant_kernel[(num_rows,)](
                v_c,
                s_c,
                out,
                num_rows,
                HEAD_DIM=head_dim,
                BLOCK_SIZE=block_size,
                NUM_GROUPS=num_groups,
                CANONICALIZE_ZERO=canonicalize_zero,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out.reshape(values_fp8.shape)

    v_f32 = values_fp8.to(torch.float32).unflatten(-1, (num_groups, block_size))
    s_f32 = _decode_ue8m0_cpu_f32(scales_u8).unsqueeze(-1)
    val = (v_f32 * s_f32).flatten(-2)
    if canonicalize_zero:
        val = val + 0.0
    return val.to(torch.bfloat16)


@torch.no_grad()
def engram_fp8_lookup_dequant(
    indices: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    vocab_start_idx: int = 0,
    vocab_end_idx: int | None = None,
    block_size: int = DSV41_ENGRAM_FP8_BLOCK_SIZE,
    canonicalize_zero: bool = False,
) -> torch.Tensor:
    """Frozen FP8 table lookup + fused SM100 UE8M0 dequant -> BF16 (zero table grad).

    When ``vocab_start_idx > 0`` or ``vocab_end_idx is not None``, indices outside
    ``[vocab_start_idx, vocab_end_idx)`` output exact ``0.0`` BF16 without accessing
    the table (supporting TP-sharded masked-zero ``all_reduce``).
    """
    if weight_fp8.ndim != 2 or weight_fp8.dtype is not torch.float8_e4m3fn:
        raise ValueError(f"weight_fp8 must be 2D float8_e4m3fn, got {tuple(weight_fp8.shape)} {weight_fp8.dtype}")
    local_rows, head_dim = int(weight_fp8.shape[0]), int(weight_fp8.shape[1])
    if block_size <= 0 or head_dim % block_size != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by block_size={block_size}")
    num_groups = head_dim // block_size
    if tuple(weight_scale.shape) != (local_rows, num_groups):
        raise ValueError(
            f"weight_scale shape {tuple(weight_scale.shape)} != expected {(local_rows, num_groups)}"
        )
    if weight_scale.device != weight_fp8.device:
        raise ValueError("weight_fp8 and weight_scale must share one device")
    scales_u8 = _as_ue8m0_uint8(weight_scale)

    out_shape = (*indices.shape, head_dim)
    out_device = indices.device
    if indices.numel() == 0:
        return torch.empty(out_shape, dtype=torch.bfloat16, device=out_device)

    sharded_mask = vocab_start_idx != 0 or vocab_end_idx is not None
    v_start = int(vocab_start_idx)
    v_end = (v_start + local_rows) if vocab_end_idx is None else int(vocab_end_idx)
    if v_end - v_start > local_rows:
        raise ValueError(
            f"Shard span [{v_start}, {v_end}) exceeds local_rows={local_rows}"
        )

    is_pow2_b = (block_size & (block_size - 1)) == 0
    is_pow2_g = (num_groups & (num_groups - 1)) == 0
    if indices.is_cuda and weight_fp8.is_cuda and indices.device == weight_fp8.device and is_pow2_b and is_pow2_g:
        idx_flat = indices.reshape(-1).to(torch.int64).contiguous()
        num_ids = int(idx_flat.shape[0])
        w_c = weight_fp8.contiguous()
        s_c = scales_u8.contiguous()
        out = torch.empty((num_ids, head_dim), dtype=torch.bfloat16, device=out_device)
        with torch.cuda.device(out_device):
            _engram_fp8_lookup_dequant_kernel[(num_ids,)](
                idx_flat,
                w_c,
                s_c,
                out,
                num_ids,
                local_rows,
                v_start,
                v_end,
                HEAD_DIM=head_dim,
                BLOCK_SIZE=block_size,
                NUM_GROUPS=num_groups,
                SHARDED_MASK=sharded_mask,
                CANONICALIZE_ZERO=canonicalize_zero,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out.reshape(out_shape)

    # CPU / CPU-offloaded table fallback with exact identical arithmetic.
    idx_tbl = indices.to(device=weight_fp8.device, dtype=torch.int64)
    if sharded_mask:
        out_of_range = (idx_tbl < v_start) | (idx_tbl >= v_end)
        local_idx = (idx_tbl - v_start).masked_fill(out_of_range, 0)
    else:
        out_of_range = None
        local_idx = idx_tbl

    gathered_w = F.embedding(local_idx, weight_fp8.view(torch.uint8)).view(torch.float8_e4m3fn)
    gathered_s = F.embedding(local_idx, scales_u8)
    if weight_fp8.device != out_device:
        gathered_w = gathered_w.to(out_device, non_blocking=True)
        gathered_s = gathered_s.to(out_device, non_blocking=True)
        if out_of_range is not None:
            out_of_range = out_of_range.to(out_device, non_blocking=True)
    deq = engram_fp8_dequant(
        gathered_w,
        gathered_s,
        block_size=block_size,
        canonicalize_zero=canonicalize_zero,
    )
    if out_of_range is not None:
        deq = deq.masked_fill(out_of_range.unsqueeze(-1), 0.0)
    return deq


@torch.no_grad()
def engram_fp8_sharded_lookup(
    indices: torch.Tensor,
    local_weight_fp8: torch.Tensor,
    local_weight_scale: torch.Tensor,
    *,
    num_embeddings: int,
    emb_group: dist.ProcessGroup | None = None,
    mode: str = "all_to_all",
    block_size: int = DSV41_ENGRAM_FP8_BLOCK_SIZE,
    rank: int | None = None,
    world_size: int | None = None,
) -> torch.Tensor:
    """Sharded ``emb_parallel`` frozen FP8 lookup guaranteeing ``0-ULP`` across ``emb=1, 8, 32``.

    Supports:
    - ``mode="all_to_all"``: packs FP8 bytes + UE8M0 scales once over ``emb_group``
      (VeOmni ``emb_parallel`` contract), then dequantizes with :func:`engram_fp8_dequant`.
    - ``mode="all_reduce"``: TP-sharded masked-zero local lookup via
      :func:`engram_fp8_lookup_dequant` with ``canonicalize_zero=True`` + ``all_reduce(SUM)``.
    """
    if mode not in ("all_to_all", "all_reduce"):
        raise ValueError(f"Unsupported sharded lookup mode {mode!r}; expected 'all_to_all' or 'all_reduce'")

    if world_size is None:
        world_size = 1 if (emb_group is None and not dist.is_initialized()) else dist.get_world_size(emb_group)
    if rank is None:
        rank = 0 if (emb_group is None and not dist.is_initialized()) else dist.get_rank(emb_group)

    part_rows = int(local_weight_fp8.shape[0])
    head_dim = int(local_weight_fp8.shape[1])
    num_groups = head_dim // block_size
    if part_rows * world_size < int(num_embeddings):
        raise ValueError(
            f"Sharded table capacity {part_rows} * {world_size} < num_embeddings={num_embeddings}"
        )

    if world_size == 1:
        return engram_fp8_lookup_dequant(
            indices,
            local_weight_fp8,
            local_weight_scale,
            vocab_start_idx=0,
            vocab_end_idx=part_rows,
            block_size=block_size,
            canonicalize_zero=(mode == "all_reduce"),
        )

    if mode == "all_reduce":
        vocab_start = rank * part_rows
        vocab_end = min(vocab_start + part_rows, int(num_embeddings))
        out = engram_fp8_lookup_dequant(
            indices,
            local_weight_fp8,
            local_weight_scale,
            vocab_start_idx=vocab_start,
            vocab_end_idx=vocab_end,
            block_size=block_size,
            canonicalize_zero=True,
        )
        dist.all_reduce(out, group=emb_group)  # p2p-exempt: sparse one-hot shard sum across inter-node emb_parallel (0-ULP with +0.0 canonicalization)
        return out

    # mode == "all_to_all": single packed (FP8 + UE8M0) byte exchange, then fused dequant.
    raw_shape = indices.shape
    flat_ids = indices.reshape(-1).to(torch.int64)
    n_ids = int(flat_ids.shape[0])
    device = flat_ids.device
    vocab_cap = part_rows * world_size
    packed_dim = head_dim + num_groups

    in_range = (flat_ids >= 0) & (flat_ids < vocab_cap)
    id_rank = torch.where(in_range, flat_ids // part_rows, 0)
    sort_order = torch.argsort(id_rank, stable=True)
    send_counts = torch.zeros(world_size, dtype=torch.int64, device=device)
    send_counts.scatter_add_(0, id_rank, torch.ones_like(id_rank, dtype=torch.int64))
    send_meta = torch.stack((send_counts, (~in_range).any().long().expand(world_size)), dim=1)

    recv_meta = torch.empty_like(send_meta)
    dist.all_to_all_single(recv_meta, send_meta, group=emb_group)  # p2p-exempt: pure int64 metadata exchange across inter-node emb_parallel (zero FP reduction)
    send_list, recv_list = torch.stack((send_meta, recv_meta)).tolist()
    if any(bad for _, bad in recv_list):
        raise RuntimeError(f"engram_fp8_sharded_lookup: indices out of valid range [0, {vocab_cap})")
    send_splits = [int(c) for c, _ in send_list]
    recv_splits = [int(c) for c, _ in recv_list]

    send_ids = flat_ids[sort_order].contiguous()
    recv_ids = torch.empty(sum(recv_splits), dtype=torch.int64, device=device)
    dist.all_to_all_single(  # p2p-exempt: pure int64 index routing across inter-node emb_parallel (zero FP reduction)
        recv_ids,
        send_ids,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=emb_group,
    )

    local_idx = recv_ids - rank * part_rows
    if local_weight_fp8.device != device:
        local_idx = local_idx.to(local_weight_fp8.device)
    w_u8 = local_weight_fp8.view(torch.uint8)
    s_u8 = _as_ue8m0_uint8(local_weight_scale)
    rows_local = F.embedding(local_idx, w_u8)
    scales_local = F.embedding(local_idx, s_u8)
    packed_local = torch.cat((rows_local, scales_local), dim=-1).contiguous()
    if packed_local.device != device:
        packed_local = packed_local.to(device, non_blocking=True)

    packed_recv = torch.empty((n_ids, packed_dim), dtype=torch.uint8, device=device)
    dist.all_to_all_single(  # p2p-exempt: pure uint8 FP8+UE8M0 row gather across inter-node emb_parallel (zero FP reduction)
        packed_recv,
        packed_local,
        output_split_sizes=send_splits,
        input_split_sizes=recv_splits,
        group=emb_group,
    )

    restored = torch.empty((n_ids, packed_dim), dtype=torch.uint8, device=device)
    if n_ids > 0:
        restored[sort_order] = packed_recv
    gathered_w = restored[:, :head_dim].contiguous().view(torch.float8_e4m3fn).reshape(*raw_shape, head_dim)
    gathered_s = restored[:, head_dim:].contiguous().reshape(*raw_shape, num_groups)
    return engram_fp8_dequant(gathered_w, gathered_s, block_size=block_size, canonicalize_zero=False)


# ---------------------------------------------------------------------------
# Fused SM100 Engram Gate Forward (0-ULP) & Analytical Backward
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T", "eps", "clamp_min", "inv_sqrt_d"])
def _engram_gate_fwd_d5120_kernel(
    H_PTR,
    K_PTR,
    V_PTR,
    WPROD_PTR,
    MASK_PTR,
    OUT_PTR,
    RSTD_H_PTR,
    RSTD_K_PTR,
    DOT_PTR,
    GATE_PTR,
    T,
    eps,
    clamp_min,
    inv_sqrt_d,
    HC: tl.constexpr,
    HAS_MASK: tl.constexpr,
    SAVE_STATES: tl.constexpr,
):
    """Single-pass zero-padding-waste SM100 5x1024 ``engram_gate`` forward for ``D == 5120``."""
    pid = tl.program_id(0).to(tl.int64)
    if pid >= T.to(tl.int64) * HC:
        return
    t_idx = pid // HC
    c_idx = pid - t_idx * HC
    d64 = tl.full((), 5120, tl.int64)
    o = tl.arange(0, 1024).to(tl.int64)
    hb = pid * d64
    vb = t_idx * d64
    wb = c_idx * d64

    is_active = True
    if HAS_MASK:
        is_active = tl.load(MASK_PTR + t_idx) != 0

    h0 = tl.load(H_PTR + hb + o + 0, eviction_policy="evict_first")
    h1 = tl.load(H_PTR + hb + o + 1024, eviction_policy="evict_first")
    h2 = tl.load(H_PTR + hb + o + 2048, eviction_policy="evict_first")
    h3 = tl.load(H_PTR + hb + o + 3072, eviction_policy="evict_first")
    h4 = tl.load(H_PTR + hb + o + 4096, eviction_policy="evict_first")

    if is_active:
        h0f = h0.to(tl.float32)
        k0 = tl.load(K_PTR + hb + o + 0, eviction_policy="evict_first").to(tl.float32)
        w0 = tl.load(WPROD_PTR + wb + o + 0).to(tl.float32)
        s_h2 = tl.sum(h0f * h0f, axis=0)
        s_k2 = tl.sum(k0 * k0, axis=0)
        s_hk = tl.sum((h0f * w0) * k0, axis=0)

        h1f = h1.to(tl.float32)
        k1 = tl.load(K_PTR + hb + o + 1024, eviction_policy="evict_first").to(tl.float32)
        w1 = tl.load(WPROD_PTR + wb + o + 1024).to(tl.float32)
        s_h2 = s_h2 + tl.sum(h1f * h1f, axis=0)
        s_k2 = s_k2 + tl.sum(k1 * k1, axis=0)
        s_hk = s_hk + tl.sum((h1f * w1) * k1, axis=0)

        h2f = h2.to(tl.float32)
        k2 = tl.load(K_PTR + hb + o + 2048, eviction_policy="evict_first").to(tl.float32)
        w2 = tl.load(WPROD_PTR + wb + o + 2048).to(tl.float32)
        s_h2 = s_h2 + tl.sum(h2f * h2f, axis=0)
        s_k2 = s_k2 + tl.sum(k2 * k2, axis=0)
        s_hk = s_hk + tl.sum((h2f * w2) * k2, axis=0)

        h3f = h3.to(tl.float32)
        k3 = tl.load(K_PTR + hb + o + 3072, eviction_policy="evict_first").to(tl.float32)
        w3 = tl.load(WPROD_PTR + wb + o + 3072).to(tl.float32)
        s_h2 = s_h2 + tl.sum(h3f * h3f, axis=0)
        s_k2 = s_k2 + tl.sum(k3 * k3, axis=0)
        s_hk = s_hk + tl.sum((h3f * w3) * k3, axis=0)

        h4f = h4.to(tl.float32)
        k4 = tl.load(K_PTR + hb + o + 4096, eviction_policy="evict_first").to(tl.float32)
        w4 = tl.load(WPROD_PTR + wb + o + 4096).to(tl.float32)
        s_h2 = s_h2 + tl.sum(h4f * h4f, axis=0)
        s_k2 = s_k2 + tl.sum(k4 * k4, axis=0)
        s_hk = s_hk + tl.sum((h4f * w4) * k4, axis=0)

        rh = tl.math.rsqrt(tl.div_rn(s_h2, 5120.0) + eps)
        rk = tl.math.rsqrt(tl.div_rn(s_k2, 5120.0) + eps)
        dot = (s_hk * (rh * rk)) * inv_sqrt_d
        mag = tl.sqrt(tl.maximum(tl.abs(dot), clamp_min))
        is_neg = dot.to(tl.int32, bitcast=True) < 0
        gate = tl.sigmoid(tl.where(is_neg, -mag, mag))

        if SAVE_STATES:
            tl.store(RSTD_H_PTR + pid, rh)
            tl.store(RSTD_K_PTR + pid, rk)
            tl.store(DOT_PTR + pid, dot)
            tl.store(GATE_PTR + pid, gate)

        v0 = tl.load(V_PTR + vb + o + 0, eviction_policy="evict_last").to(tl.float32)
        tl.store(OUT_PTR + hb + o + 0, (h0.to(tl.float32) + gate * v0).to(OUT_PTR.dtype.element_ty))
        v1 = tl.load(V_PTR + vb + o + 1024, eviction_policy="evict_last").to(tl.float32)
        tl.store(OUT_PTR + hb + o + 1024, (h1.to(tl.float32) + gate * v1).to(OUT_PTR.dtype.element_ty))
        v2 = tl.load(V_PTR + vb + o + 2048, eviction_policy="evict_last").to(tl.float32)
        tl.store(OUT_PTR + hb + o + 2048, (h2.to(tl.float32) + gate * v2).to(OUT_PTR.dtype.element_ty))
        v3 = tl.load(V_PTR + vb + o + 3072, eviction_policy="evict_last").to(tl.float32)
        tl.store(OUT_PTR + hb + o + 3072, (h3.to(tl.float32) + gate * v3).to(OUT_PTR.dtype.element_ty))
        v4 = tl.load(V_PTR + vb + o + 4096, eviction_policy="evict_last").to(tl.float32)
        tl.store(OUT_PTR + hb + o + 4096, (h4.to(tl.float32) + gate * v4).to(OUT_PTR.dtype.element_ty))
    else:
        if SAVE_STATES:
            tl.store(RSTD_H_PTR + pid, 0.0)
            tl.store(RSTD_K_PTR + pid, 0.0)
            tl.store(DOT_PTR + pid, 0.0)
            tl.store(GATE_PTR + pid, 0.0)
        tl.store(OUT_PTR + hb + o + 0, h0.to(OUT_PTR.dtype.element_ty))
        tl.store(OUT_PTR + hb + o + 1024, h1.to(OUT_PTR.dtype.element_ty))
        tl.store(OUT_PTR + hb + o + 2048, h2.to(OUT_PTR.dtype.element_ty))
        tl.store(OUT_PTR + hb + o + 3072, h3.to(OUT_PTR.dtype.element_ty))
        tl.store(OUT_PTR + hb + o + 4096, h4.to(OUT_PTR.dtype.element_ty))


@triton.jit(do_not_specialize=["T", "eps", "clamp_min", "inv_sqrt_d"])
def _engram_gate_fwd_kernel(
    H_PTR,
    K_PTR,
    V_PTR,
    WPROD_PTR,
    MASK_PTR,
    OUT_PTR,
    RSTD_H_PTR,
    RSTD_K_PTR,
    DOT_PTR,
    GATE_PTR,
    T,
    D,
    eps,
    clamp_min,
    inv_sqrt_d,
    HC: tl.constexpr,
    HAS_MASK: tl.constexpr,
    SAVE_STATES: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """General per-(token, hc) 0-ULP Engram gate forward for arbitrary ``D != 5120``."""
    pid = tl.program_id(0).to(tl.int64)
    total_rows = T.to(tl.int64) * HC
    if pid >= total_rows:
        return
    t_idx = pid // HC
    c_idx = pid - t_idx * HC
    d64 = D + tl.zeros((), dtype=tl.int64)

    hc_row_base = pid * d64
    v_row_base = t_idx * d64
    w_row_base = c_idx * d64
    offs_d = tl.arange(0, BLOCK_D).to(tl.int64)

    is_active = True
    if HAS_MASK:
        is_active = tl.load(MASK_PTR + t_idx) != 0

    sum_h2 = tl.zeros((), dtype=tl.float32)
    sum_k2 = tl.zeros((), dtype=tl.float32)
    sum_hk = tl.zeros((), dtype=tl.float32)

    if is_active:
        for off in range(0, D, BLOCK_D):
            cols = off.to(tl.int64) + offs_d
            mask = cols < d64
            h = tl.load(H_PTR + hc_row_base + cols, mask=mask, other=0.0).to(tl.float32)
            k = tl.load(K_PTR + hc_row_base + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(WPROD_PTR + w_row_base + cols, mask=mask, other=0.0).to(tl.float32)
            sum_h2 = sum_h2 + tl.sum(h * h, axis=0)
            sum_k2 = sum_k2 + tl.sum(k * k, axis=0)
            sum_hk = sum_hk + tl.sum((h * w) * k, axis=0)

        d_f32 = D + tl.zeros((), dtype=tl.float32)
        rstd_h = tl.math.rsqrt(tl.div_rn(sum_h2, d_f32) + eps)
        rstd_k = tl.math.rsqrt(tl.div_rn(sum_k2, d_f32) + eps)
        dot = (sum_hk * (rstd_h * rstd_k)) * inv_sqrt_d
        mag = tl.sqrt(tl.maximum(tl.abs(dot), clamp_min))
        is_neg = dot.to(tl.int32, bitcast=True) < 0
        signed_sqrt = tl.where(is_neg, -mag, mag)
        gate = tl.sigmoid(signed_sqrt)
    else:
        rstd_h = tl.zeros((), dtype=tl.float32)
        rstd_k = tl.zeros((), dtype=tl.float32)
        dot = tl.zeros((), dtype=tl.float32)
        gate = tl.zeros((), dtype=tl.float32)

    if SAVE_STATES:
        tl.store(RSTD_H_PTR + pid, rstd_h)
        tl.store(RSTD_K_PTR + pid, rstd_k)
        tl.store(DOT_PTR + pid, dot)
        tl.store(GATE_PTR + pid, gate)

    for off in range(0, D, BLOCK_D):
        cols = off.to(tl.int64) + offs_d
        mask = cols < d64
        h = tl.load(H_PTR + hc_row_base + cols, mask=mask, other=0.0).to(tl.float32)
        if is_active:
            v = tl.load(V_PTR + v_row_base + cols, mask=mask, other=0.0).to(tl.float32)
            out = h + gate * v
        else:
            out = h
        tl.store(OUT_PTR + hc_row_base + cols, out.to(OUT_PTR.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T"])
def _engram_gate_bwd_s1_dv_dg_kernel(
    GO_PTR,
    V_PTR,
    GATE_PTR,
    MASK_PTR,
    DV_PTR,
    DG_PARTIAL_PTR,
    T,
    D,
    HC: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NEED_DV: tl.constexpr,
    NEED_DG: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Stage-1 coalesced 1D backward: single-read ``dv`` + per-tile ``dg`` partials."""
    t_idx = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    if t_idx >= T.to(tl.int64):
        return
    num_d = tl.num_programs(1).to(tl.int64)
    d64 = D + tl.zeros((), dtype=tl.int64)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < d64

    is_active = True
    if HAS_MASK:
        is_active = tl.load(MASK_PTR + t_idx) != 0

    dg_base = (t_idx * num_d + pid_d) * HC
    if not is_active:
        if NEED_DV:
            tl.store(DV_PTR + t_idx * d64 + cols, tl.zeros((BLOCK_D,), dtype=DV_PTR.dtype.element_ty), mask=mask)
        if NEED_DG:
            for c in tl.static_range(HC):
                tl.store(DG_PARTIAL_PTR + dg_base + c, 0.0)
        return

    v = (
        tl.load(V_PTR + t_idx * d64 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if NEED_DG
        else tl.zeros((BLOCK_D,), dtype=tl.float32)
    )
    dv_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for c in tl.static_range(HC):
        tc_idx = t_idx * HC + c
        go = tl.load(GO_PTR + tc_idx * d64 + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if NEED_DV:
            g_val = tl.load(GATE_PTR + tc_idx).to(tl.float32)
            dv_acc = dv_acc + g_val * go
        if NEED_DG:
            tl.store(DG_PARTIAL_PTR + dg_base + c, tl.sum(go * v, axis=0))
    if NEED_DV:
        tl.store(DV_PTR + t_idx * d64 + cols, dv_acc.to(DV_PTR.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T", "clamp_min", "inv_sqrt_d"])
def _engram_gate_bwd_scalars_kernel(
    DG_PARTIAL_PTR,
    MASK_PTR,
    RSTD_H_PTR,
    RSTD_K_PTR,
    DOT_PTR,
    GATE_PTR,
    ALPHA_PTR,
    BH_PTR,
    BK_PTR,
    T,
    D,
    clamp_min,
    inv_sqrt_d,
    HC: tl.constexpr,
    NUM_D: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Fold ``[T, NUM_D, HC]`` ``dg`` partials into per-(token, hc) ``(alpha, beta_h, beta_k)``."""
    t_offs = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < T.to(tl.int64)
    inv_d = tl.div_rn(1.0, D + tl.zeros((), dtype=tl.float32))
    is_active = tl.full((BLOCK_T,), 1, dtype=tl.int1)
    if HAS_MASK:
        is_active = tl.load(MASK_PTR + t_offs, mask=t_mask, other=0) != 0

    for c in tl.static_range(HC):
        dg = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for d_i in tl.static_range(NUM_D):
            dg = dg + tl.load(DG_PARTIAL_PTR + (t_offs * NUM_D + d_i) * HC + c, mask=t_mask, other=0.0)
        tc = t_offs * HC + c
        gate = tl.load(GATE_PTR + tc, mask=t_mask, other=0.0).to(tl.float32)
        dot = tl.load(DOT_PTR + tc, mask=t_mask, other=0.0).to(tl.float32)
        rh = tl.load(RSTD_H_PTR + tc, mask=t_mask, other=0.0).to(tl.float32)
        rk = tl.load(RSTD_K_PTR + tc, mask=t_mask, other=0.0).to(tl.float32)
        d_s = dg * gate * (1.0 - gate)
        abs_dot = tl.abs(dot)
        unclamped = (abs_dot > clamp_min) & is_active
        d_dot = tl.where(unclamped, tl.div_rn(d_s, 2.0 * tl.sqrt(tl.maximum(abs_dot, clamp_min))), 0.0)
        tl.store(ALPHA_PTR + tc, d_dot * (rh * rk) * inv_sqrt_d, mask=t_mask)
        tl.store(BH_PTR + tc, d_dot * dot * (rh * rh) * inv_d, mask=t_mask)
        tl.store(BK_PTR + tc, d_dot * dot * (rk * rk) * inv_d, mask=t_mask)


@triton.jit(do_not_specialize=["T", "T_CHUNK"])
def _engram_gate_bwd_s2_fused_kernel(
    GO_PTR,
    H_PTR,
    K_PTR,
    WPROD_PTR,
    ALPHA_PTR,
    BH_PTR,
    BK_PTR,
    DH_PTR,
    DK_PTR,
    DW_PARTIAL_PTR,
    T,
    D,
    T_CHUNK,
    HC: tl.constexpr,
    NEED_DH: tl.constexpr,
    NEED_DK: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Wave-balanced Stage-2 backward computing ``(d_h, d_key, d_weight_partial)`` in ONE read."""
    pid_s = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)

    t64 = T.to(tl.int64)
    d64 = D + tl.zeros((), dtype=tl.int64)
    t_start = pid_s * T_CHUNK.to(tl.int64)
    t_end = tl.minimum(t_start + T_CHUNK.to(tl.int64), t64)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask_d = cols < d64

    w = (
        tl.load(WPROD_PTR + pid_c * d64 + cols, mask=mask_d, other=0.0).to(tl.float32)
        if (NEED_DH or NEED_DK)
        else tl.zeros((BLOCK_D,), dtype=tl.float32)
    )
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    t = t_start
    while t < t_end:
        tc_idx = t * HC + pid_c
        base = tc_idx * d64 + cols
        a = tl.load(ALPHA_PTR + tc_idx).to(tl.float32)
        h = tl.load(H_PTR + base, mask=mask_d, other=0.0, eviction_policy="evict_first").to(tl.float32)
        k = tl.load(K_PTR + base, mask=mask_d, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if NEED_DH:
            bh = tl.load(BH_PTR + tc_idx).to(tl.float32)
            go = tl.load(GO_PTR + base, mask=mask_d, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dh = go + a * (w * k) - bh * h
            tl.store(DH_PTR + base, dh.to(DH_PTR.dtype.element_ty), mask=mask_d)
        if NEED_DK:
            bk = tl.load(BK_PTR + tc_idx).to(tl.float32)
            dk = a * (w * h) - bk * k
            tl.store(DK_PTR + base, dk.to(DK_PTR.dtype.element_ty), mask=mask_d)
        if NEED_DW:
            dw_acc = dw_acc + a * (h * k)
        t = t + 1

    if NEED_DW:
        tl.store(DW_PARTIAL_PTR + (pid_s * HC + pid_c) * d64 + cols, dw_acc, mask=mask_d)


class _EngramGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        token_mask: torch.Tensor | None,
        eps: float,
        clamp_min: float,
    ) -> torch.Tensor:
        hc = int(h.shape[-2])
        d = int(h.shape[-1])
        leading = h.shape[:-2]
        t_rows = 1
        for dim in leading:
            t_rows *= int(dim)
        device = h.device

        h_c = h.reshape(t_rows, hc, d).contiguous()
        k_c = key.reshape(t_rows, hc, d).contiguous()
        v_c = value.reshape(t_rows, d).contiguous()
        qw_c = q_weight.contiguous()
        kw_c = k_weight.contiguous()
        w_prod = (qw_c.to(torch.float32) * kw_c.to(torch.float32)).contiguous()
        has_mask = token_mask is not None
        mask_c = (
            token_mask.reshape(t_rows).to(device=device, dtype=torch.uint8).contiguous()
            if has_mask
            else get_dummy_out_buf(device, torch.uint8)
        )

        save_states = bool(any(ctx.needs_input_grad[:5]))
        out = torch.empty_like(h_c)
        if save_states:
            rstd_h = torch.empty((t_rows, hc), dtype=torch.float32, device=device)
            rstd_k = torch.empty((t_rows, hc), dtype=torch.float32, device=device)
            dot = torch.empty((t_rows, hc), dtype=torch.float32, device=device)
            gate = torch.empty((t_rows, hc), dtype=torch.float32, device=device)
        else:
            dummy = get_dummy_out_buf(device, torch.float32)
            rstd_h = rstd_k = dot = gate = dummy

        inv_sqrt_d = float(d) ** -0.5
        if t_rows > 0:
            with torch.cuda.device(device):
                if d == _GATE_D5120:
                    _engram_gate_fwd_d5120_kernel[(t_rows * hc,)](
                        h_c,
                        k_c,
                        v_c,
                        w_prod,
                        mask_c,
                        out,
                        rstd_h,
                        rstd_k,
                        dot,
                        gate,
                        t_rows,
                        float(eps),
                        float(clamp_min),
                        inv_sqrt_d,
                        HC=hc,
                        HAS_MASK=has_mask,
                        SAVE_STATES=save_states,
                        num_warps=4,
                        maxnreg=64,
                        enable_fp_fusion=False,
                    )
                else:
                    _engram_gate_fwd_kernel[(t_rows * hc,)](
                        h_c,
                        k_c,
                        v_c,
                        w_prod,
                        mask_c,
                        out,
                        rstd_h,
                        rstd_k,
                        dot,
                        gate,
                        t_rows,
                        d,
                        float(eps),
                        float(clamp_min),
                        inv_sqrt_d,
                        HC=hc,
                        HAS_MASK=has_mask,
                        SAVE_STATES=save_states,
                        BLOCK_D=_GATE_BLOCK_D,
                        num_warps=4,
                        enable_fp_fusion=False,
                    )

        ctx.h_shape = h.shape
        ctx.key_shape = key.shape
        ctx.val_shape = value.shape
        ctx.dtypes = (h.dtype, key.dtype, value.dtype, q_weight.dtype, k_weight.dtype)
        ctx.hc = hc
        ctx.d = d
        ctx.has_mask = has_mask
        ctx.clamp_min = float(clamp_min)
        ctx.inv_sqrt_d = inv_sqrt_d
        if save_states:
            ctx.save_for_backward(h_c, k_c, v_c, qw_c, kw_c, w_prod, mask_c, rstd_h, rstd_k, dot, gate)
        return out.reshape(h.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_h, need_k, need_v, need_qw, need_kw = (bool(ctx.needs_input_grad[i]) for i in range(5))
        if not (need_h or need_k or need_v or need_qw or need_kw):
            return None, None, None, None, None, None, None, None

        h_c, k_c, v_c, qw_c, kw_c, w_prod, mask_c, rstd_h, rstd_k, dot, gate = ctx.saved_tensors
        t_rows, hc, d = int(h_c.shape[0]), ctx.hc, ctx.d
        device = h_c.device
        h_dtype, k_dtype, v_dtype, qw_dtype, kw_dtype = ctx.dtypes

        if t_rows == 0:
            return (
                torch.zeros(ctx.h_shape, dtype=h_dtype, device=device) if need_h else None,
                torch.zeros(ctx.key_shape, dtype=k_dtype, device=device) if need_k else None,
                torch.zeros(ctx.val_shape, dtype=v_dtype, device=device) if need_v else None,
                torch.zeros((hc, d), dtype=qw_dtype, device=device) if need_qw else None,
                torch.zeros((hc, d), dtype=kw_dtype, device=device) if need_kw else None,
                None,
                None,
                None,
            )

        go_c = grad_output.reshape(t_rows, hc, d).contiguous()
        need_dw = need_qw or need_kw
        need_s2 = need_h or need_k or need_dw
        dv = torch.empty((t_rows, d), dtype=v_dtype, device=device) if need_v else get_dummy_out_buf(device, v_dtype)
        dh = torch.empty((t_rows, hc, d), dtype=h_dtype, device=device) if need_h else get_dummy_out_buf(device, h_dtype)
        dk = torch.empty((t_rows, hc, d), dtype=k_dtype, device=device) if need_k else get_dummy_out_buf(device, k_dtype)

        dqw: torch.Tensor | None = None
        dkw: torch.Tensor | None = None
        with torch.cuda.device(device):
            num_d1 = triton.cdiv(d, _GATE_BWD_S1_BLOCK_D)
            dg_partial = (
                torch.empty((t_rows, num_d1, hc), dtype=torch.float32, device=device)
                if need_s2
                else get_dummy_out_buf(device, torch.float32)
            )
            if need_v or need_s2:
                _engram_gate_bwd_s1_dv_dg_kernel[(t_rows, num_d1)](
                    go_c,
                    v_c,
                    gate,
                    mask_c,
                    dv,
                    dg_partial,
                    t_rows,
                    d,
                    HC=hc,
                    HAS_MASK=ctx.has_mask,
                    NEED_DV=need_v,
                    NEED_DG=need_s2,
                    BLOCK_D=_GATE_BWD_S1_BLOCK_D,
                    num_warps=4,
                )

            if need_s2:
                alpha = torch.empty((t_rows, hc), dtype=torch.float32, device=device)
                bh = torch.empty((t_rows, hc), dtype=torch.float32, device=device)
                bk = torch.empty((t_rows, hc), dtype=torch.float32, device=device)
                _engram_gate_bwd_scalars_kernel[(triton.cdiv(t_rows, 64),)](
                    dg_partial,
                    mask_c,
                    rstd_h,
                    rstd_k,
                    dot,
                    gate,
                    alpha,
                    bh,
                    bk,
                    t_rows,
                    d,
                    ctx.clamp_min,
                    ctx.inv_sqrt_d,
                    HC=hc,
                    NUM_D=num_d1,
                    HAS_MASK=ctx.has_mask,
                    BLOCK_T=64,
                    num_warps=4,
                )

                # Wave-balanced split-T across hardware SMs (e.g. 37 splits * 4 * 10 = 1480 = 10x148 on B200).
                target_splits = max(1, sm_count(device) // max(hc, 1))
                num_splits = min(t_rows, target_splits)
                t_chunk = triton.cdiv(t_rows, num_splits)
                num_splits = triton.cdiv(t_rows, t_chunk)
                dw_partial = (
                    torch.empty((num_splits, hc, d), dtype=torch.float32, device=device)
                    if need_dw
                    else get_dummy_out_buf(device, torch.float32)
                )
                num_d2 = triton.cdiv(d, _GATE_BWD_S2_BLOCK_D)
                _engram_gate_bwd_s2_fused_kernel[(num_splits, hc, num_d2)](
                    go_c,
                    h_c,
                    k_c,
                    w_prod,
                    alpha,
                    bh,
                    bk,
                    dh,
                    dk,
                    dw_partial,
                    t_rows,
                    d,
                    t_chunk,
                    HC=hc,
                    NEED_DH=need_h,
                    NEED_DK=need_k,
                    NEED_DW=need_dw,
                    BLOCK_D=_GATE_BWD_S2_BLOCK_D,
                    num_warps=4,
                )
                if need_dw:
                    d_weight = dw_partial.sum(dim=0)
                    if need_qw:
                        dqw = (d_weight * kw_c.to(torch.float32)).to(qw_dtype)
                    if need_kw:
                        dkw = (d_weight * qw_c.to(torch.float32)).to(kw_dtype)

        return (
            dh.reshape(ctx.h_shape) if need_h else None,
            dk.reshape(ctx.key_shape) if need_k else None,
            dv.reshape(ctx.val_shape) if need_v else None,
            dqw,
            dkw,
            None,
            None,
            None,
        )


def engram_gate(
    h: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    *,
    token_mask: torch.Tensor | None = None,
    eps: float = DSV41_ENGRAM_NORM_EPS,
    clamp_min: float = DSV41_ENGRAM_CLAMP_VALUE,
) -> torch.Tensor:
    """Fused ``0-ULP`` Engram signed-sqrt normalized-dot gate + residual stream update.

    Matches the official DeepSeek-V4.1 ``Engram.forward`` contract:
    ``h: [..., hc, D]``, ``key: [..., hc, D]``, ``value: [..., D]``,
    ``q_weight / k_weight: [hc, D]``, optional ``token_mask: [...]`` bool.
    """
    if h.ndim < 3:
        raise ValueError(f"h must have ndim >= 3 ([..., hc, D]), got {tuple(h.shape)}")
    leading = h.shape[:-2]
    hc, d = int(h.shape[-2]), int(h.shape[-1])
    if hc <= 0 or d <= 0:
        raise ValueError(f"Invalid h shape {tuple(h.shape)}")
    if tuple(key.shape) != tuple(h.shape):
        raise ValueError(f"key shape {tuple(key.shape)} != h shape {tuple(h.shape)}")
    if tuple(value.shape) != (*leading, d):
        raise ValueError(f"value shape {tuple(value.shape)} != expected {(*leading, d)}")
    if tuple(q_weight.shape) != (hc, d) or tuple(k_weight.shape) != (hc, d):
        raise ValueError(
            f"q_weight/k_weight must have shape {(hc, d)}, got "
            f"{tuple(q_weight.shape)} and {tuple(k_weight.shape)}"
        )
    if token_mask is not None and tuple(token_mask.shape) != tuple(leading):
        raise ValueError(f"token_mask shape {tuple(token_mask.shape)} != leading shape {tuple(leading)}")
    if (
        key.device != h.device
        or value.device != h.device
        or q_weight.device != h.device
        or k_weight.device != h.device
        or (token_mask is not None and token_mask.device != h.device)
    ):
        raise ValueError("All engram_gate tensors must share one device")

    if h.is_cuda and h.dtype is not torch.float64:
        if not torch.is_grad_enabled():
            h, key, value = h.detach(), key.detach(), value.detach()
            q_weight, k_weight = q_weight.detach(), k_weight.detach()
        return _EngramGateFn.apply(
            h, key, value, q_weight, k_weight, token_mask, float(eps), float(clamp_min)
        )

    # Exact FP32/FP64 CPU (and FP64 gradcheck) reference.
    compute_dtype = torch.float64 if h.dtype is torch.float64 else torch.float32
    hf = h.to(compute_dtype)
    kf = key.to(compute_dtype)
    vf = value.to(compute_dtype)
    wf = q_weight.to(compute_dtype) * k_weight.to(compute_dtype)
    rstd = torch.rsqrt(hf.square().mean(dim=-1) + float(eps)) * torch.rsqrt(
        kf.square().mean(dim=-1) + float(eps)
    )
    dot = (hf * wf * kf).sum(dim=-1) * rstd * (float(d) ** -0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(float(clamp_min)).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.to(torch.bool).unsqueeze(-1), 0.0)
    return (hf + gate.unsqueeze(-1) * vf.unsqueeze(-2)).to(h.dtype)


# ---------------------------------------------------------------------------
# Stateless CUDA-Graph-Safe vLLM Engram Rolling Hash & Lookback Gather
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_reqs",
        "pad_id",
        "vocab_limit",
        "lookback_rows",
        "lookback_depth",
    ]
)
def _dsv41_vllm_engram_hash_kernel(
    input_ids_ptr,
    token_map_ptr,
    dead_mask_ptr,
    positions_ptr,
    query_start_loc_ptr,
    multipliers_ptr,
    primes_ptr,
    offsets_ptr,
    lookback_ids_ptr,
    lookback_dead_ptr,
    out_ptr,
    num_tokens,
    num_reqs,
    pad_id,
    vocab_limit,
    lookback_rows,
    lookback_depth,
    lb_stride_r,
    NUM_LAYERS: tl.constexpr,
    MAX_NGRAM: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_LOOKBACK: tl.constexpr,
) -> None:
    """Zero-host-sync CUDA-Graph-safe rolling n-gram hash matching ``engram_rolling_hash_packed``."""
    tok = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    n_tok = num_tokens + tl.zeros((), dtype=tl.int64)
    n_req = num_reqs + tl.zeros((), dtype=tl.int64)
    v_lim = vocab_limit + tl.zeros((), dtype=tl.int64)
    lb_r = lookback_rows + tl.zeros((), dtype=tl.int64)
    lb_d = lookback_depth + tl.zeros((), dtype=tl.int64)
    lb_sr = lb_stride_r + tl.zeros((), dtype=tl.int64)

    cu_last = tl.load(query_start_loc_ptr + n_req, mask=n_req > 0, other=0).to(tl.int64)
    in_bounds = tok < n_tok
    live = in_bounds & (tok < cu_last) & (n_req > 0)

    lo = tl.zeros((BLOCK_T,), dtype=tl.int64)
    hi = tl.full((BLOCK_T,), num_reqs, dtype=tl.int64)
    for _ in range(16):
        active = lo < hi
        mid = (lo + hi) // 2
        end = tl.load(query_start_loc_ptr + mid + 1, mask=active & (mid < n_req), other=cu_last).to(
            tl.int64
        )
        right = tok >= end
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    req = tl.minimum(lo, tl.maximum(n_req - 1, 0))
    tl.device_assert(
        (~live) | ((req >= 0) & (req < n_req)),
        "engram_hash: req index out of bounds",
    )
    chunk_idx = tl.load(query_start_loc_ptr + req, mask=live, other=0).to(tl.int64)
    chunk_idx = tl.minimum(tl.maximum(chunk_idx, 0), tl.maximum(n_tok - 1, 0))
    tl.device_assert(
        (~live) | ((chunk_idx >= 0) & (chunk_idx < n_tok)),
        "engram_hash: chunk_idx out of bounds",
    )
    chunk_start = tl.load(positions_ptr + chunk_idx, mask=live, other=0).to(tl.int64)
    position = tl.load(positions_ptr + tok, mask=live, other=0).to(tl.int64)

    head = tl.arange(0, BLOCK_H).to(tl.int64)
    head_mask = head < NUM_HEADS
    blocked = tl.full((BLOCK_T,), False, tl.int1)
    rolling = tl.zeros((BLOCK_T,), dtype=tl.int64)
    pad64 = pad_id + tl.zeros((), dtype=tl.int64)
    cols_per_layer = (MAX_NGRAM - 1) * NUM_HEADS

    for shift in tl.static_range(MAX_NGRAM):
        lookback_pos = position - shift
        in_batch = lookback_pos >= chunk_start
        b_active = live & in_batch
        batch_idx = tl.minimum(tl.maximum(tok - shift, 0), tl.maximum(n_tok - 1, 0))
        tl.device_assert(
            (~b_active) | ((batch_idx >= 0) & (batch_idx < n_tok)),
            "engram_hash: batch_idx out of bounds",
        )
        b_tok = tl.load(input_ids_ptr + batch_idx, mask=b_active, other=0).to(tl.int64)
        b_dead = tl.load(dead_mask_ptr + batch_idx, mask=b_active, other=0) != 0
        b_tok_ok = b_active & (~b_dead) & (b_tok >= 0) & (b_tok < v_lim)
        b_tok_idx = tl.where(b_tok_ok, b_tok, 0)
        tl.device_assert(
            (~b_tok_ok) | ((b_tok_idx >= 0) & (b_tok_idx < v_lim)),
            "engram_hash: batch token_map index out of bounds",
        )
        b_src = tl.load(token_map_ptr + b_tok_idx, mask=b_tok_ok, other=pad64).to(tl.int64)
        b_src = tl.where(b_dead, -1, b_src)

        if HAS_LOOKBACK:
            lb_col = chunk_start - 1 - lookback_pos
            in_win = live & (~in_batch) & (req < lb_r) & (lb_col >= 0) & (lb_col < lb_d)
            safe_col = tl.minimum(tl.maximum(lb_col, 0), tl.maximum(lb_d - 1, 0))
            tl.device_assert(
                (~in_win) | ((req >= 0) & (req < lb_r) & (safe_col >= 0) & (safe_col < lb_d)),
                "engram_hash: lookback index out of bounds",
            )
            lb_off = req * lb_sr + safe_col
            w_tok = tl.load(lookback_ids_ptr + lb_off, mask=in_win, other=-1).to(tl.int64)
            # Load image-sentinel dead flag unconditionally under in_win so
            # IMAGE_SENTINEL_BASE_ID (129264) latches blocked=True even when vocab_limit <= 129264.
            w_dead = tl.load(lookback_dead_ptr + lb_off, mask=in_win, other=0) != 0
            w_known = in_win & (~w_dead) & (w_tok >= 0) & (w_tok < v_lim)
            w_tok_idx = tl.where(w_known, w_tok, 0)
            tl.device_assert(
                (~w_known) | ((w_tok_idx >= 0) & (w_tok_idx < v_lim)),
                "engram_hash: lookback token_map index out of bounds",
            )
            w_src = tl.load(token_map_ptr + w_tok_idx, mask=w_known, other=pad64).to(tl.int64)
            w_src = tl.where(w_dead, -1, w_src)
            src = tl.where(in_batch, b_src, tl.where(in_win, w_src, pad64))
        else:
            src = tl.where(in_batch, b_src, pad64)

        blocked = blocked | (lookback_pos < 0) | (src == -1) | (~live)
        val = tl.where(blocked, pad64, src)
        mult = tl.load(multipliers_ptr + layer * MAX_NGRAM + shift).to(tl.int64)
        rolling = rolling ^ (val * mult)

        if shift > 0:
            col = (shift - 1) * NUM_HEADS + head
            p_off = layer * cols_per_layer + col
            prime = tl.load(primes_ptr + p_off, mask=head_mask, other=1).to(tl.int64)
            offset = tl.load(offsets_ptr + p_off, mask=head_mask, other=0).to(tl.int64)
            # Python/Triton non-negative modulo matching int64 rolling hash.
            rem = rolling[:, None] % prime[None, :]
            rem = tl.where(rem < 0, rem + prime[None, :], rem)
            hashed = rem + offset[None, :]
            hashed = tl.where(live[:, None], hashed, -1)
            out_off = (tok * NUM_LAYERS + layer)[:, None] * cols_per_layer + col[None, :]
            tl.store(out_ptr + out_off, hashed, mask=in_bounds[:, None] & head_mask[None, :])


def dsv41_vllm_engram_hash(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    dead_mask: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    hashes_out: torch.Tensor,
    *,
    num_reqs: int,
    pad_id: int,
    num_engram_layers: int,
    max_ngram_size: int,
    n_heads: int,
    lookback_token_ids: torch.Tensor | None = None,
    lookback_dead_mask: torch.Tensor | None = None,
) -> None:
    """Compute CUDA-Graph-safe rolling Engram hash IDs into ``hashes_out`` in place."""
    ids_1d = input_ids.reshape(-1)
    pos_1d = positions.reshape(-1)
    t_len = int(ids_1d.shape[0])
    if t_len == 0:
        return
    if ids_1d.is_cuda:
        has_lb = lookback_token_ids is not None and lookback_token_ids.numel() > 0
        if has_lb:
            assert lookback_token_ids is not None
            lb_ids = lookback_token_ids.contiguous()
            if lookback_dead_mask is not None:
                lb_dead = lookback_dead_mask.contiguous()
            else:
                lb_dead = lb_ids == 129264
            lb_rows = int(lb_ids.shape[0])
            lb_depth = int(lb_ids.shape[1])
            lb_stride = int(lb_ids.stride(0))
        else:
            lb_ids = ids_1d
            lb_dead = dead_mask
            lb_rows = 0
            lb_depth = 0
            lb_stride = 1
        grid = (triton.cdiv(t_len, 128), int(num_engram_layers))
        _dsv41_vllm_engram_hash_kernel[grid](
            ids_1d,
            token_map,
            dead_mask,
            pos_1d,
            query_start_loc,
            multipliers,
            primes,
            offsets,
            lb_ids,
            lb_dead,
            hashes_out,
            t_len,
            int(num_reqs),
            int(pad_id),
            int(token_map.shape[0]),
            lb_rows,
            lb_depth,
            lb_stride,
            NUM_LAYERS=int(num_engram_layers),
            MAX_NGRAM=int(max_ngram_size),
            NUM_HEADS=int(n_heads),
            BLOCK_T=128,
            BLOCK_H=triton.next_power_of_2(int(n_heads)),
            HAS_LOOKBACK=has_lb,
        )
        return

    # CPU exact reference path
    hashes_out.fill_(DSV41_ENGRAM_DEAD)
    qsl = query_start_loc[: int(num_reqs) + 1].tolist()  # host-sync-ok: CPU-only fallback
    tmap = token_map.tolist()  # host-sync-ok: CPU-only fallback
    v_lim = len(tmap)
    mults = multipliers.tolist()  # host-sync-ok: CPU-only fallback
    primes_list = primes.tolist()  # host-sync-ok: CPU-only fallback
    offsets_list = offsets.tolist()  # host-sync-ok: CPU-only fallback
    lb_list = (
        lookback_token_ids.tolist() if lookback_token_ids is not None else None  # host-sync-ok: CPU-only fallback
    )
    lb_dead_list = (
        lookback_dead_mask.tolist() if lookback_dead_mask is not None else None  # host-sync-ok: CPU-only fallback
    )
    for r in range(int(num_reqs)):
        s_tok = int(qsl[r])  # host-sync-ok: CPU-only fallback
        e_tok = min(int(qsl[r + 1]), t_len)  # host-sync-ok: CPU-only fallback
        if e_tok <= s_tok:
            continue
        chunk_start = int(pos_1d[s_tok].item())  # host-sync-ok: CPU-only fallback
        for t in range(s_tok, e_tok):
            pos = int(pos_1d[t].item())  # host-sync-ok: CPU-only fallback
            for l_idx in range(int(num_engram_layers)):
                rolling = 0
                blocked = False
                for shift in range(int(max_ngram_size)):
                    lb_pos = pos - shift
                    if lb_pos >= chunk_start:
                        b_idx = t - shift
                        tok_id = int(ids_1d[b_idx].item())  # host-sync-ok: CPU-only fallback
                        is_dead = bool(dead_mask[b_idx].item())  # host-sync-ok: CPU-only fallback
                        src = (
                            DSV41_ENGRAM_DEAD
                            if is_dead
                            else (tmap[tok_id] if 0 <= tok_id < v_lim else int(pad_id))
                        )
                    elif lb_list is not None and r < len(lb_list):
                        col = chunk_start - 1 - lb_pos
                        if 0 <= col < len(lb_list[r]) and lb_list[r][col] >= 0:
                            w_id = int(lb_list[r][col])  # host-sync-ok: CPU-only fallback
                            w_is_dead = (
                                bool(lb_dead_list[r][col])
                                if lb_dead_list is not None
                                else (w_id == 129264)
                            )
                            if w_is_dead:
                                src = DSV41_ENGRAM_DEAD
                            else:
                                src = tmap[w_id] if 0 <= w_id < v_lim else int(pad_id)
                        else:
                            src = int(pad_id)
                    else:
                        src = int(pad_id)
                    if lb_pos < 0 or src == DSV41_ENGRAM_DEAD:
                        blocked = True
                    val = int(pad_id) if blocked else src
                    rolling ^= val * int(mults[l_idx][shift])  # host-sync-ok: CPU-only fallback
                    if shift > 0:
                        base_c = (shift - 1) * int(n_heads)
                        for h in range(int(n_heads)):
                            c = base_c + h
                            p = int(primes_list[l_idx][c])  # host-sync-ok: CPU-only fallback
                            o = int(offsets_list[l_idx][c])  # host-sync-ok: CPU-only fallback
                            hashes_out[t, l_idx, c] = (rolling % p) + o


@triton.jit(
    do_not_specialize=[
        "all_token_ids_rows",
        "positions_len",
        "num_reqs",
    ]
)
def _dsv41_gather_lookback_kernel(
    lookback_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    positions_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    all_token_ids_rows,
    all_token_ids_cols,
    positions_len,
    num_reqs,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
):
    """Gather ``DEPTH`` tokens preceding each request's chunk start (``-1`` when absent)."""
    batch_idx = tl.program_id(0).to(tl.int64)
    n_reqs = num_reqs + tl.zeros((), dtype=tl.int64)
    in_batch = batch_idx < n_reqs
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx, mask=in_batch, other=0).to(tl.int64)
    begin = tl.load(query_start_loc_ptr + batch_idx, mask=in_batch, other=0).to(tl.int64)
    end = tl.load(query_start_loc_ptr + batch_idx + 1, mask=in_batch, other=0).to(tl.int64)
    pos_lim = positions_len + tl.zeros((), dtype=tl.int64)
    in_batch = in_batch & (end > begin) & (begin >= 0) & (begin < pos_lim)
    safe_begin = tl.where(in_batch, begin, 0)
    tl.device_assert(
        (~in_batch) | ((safe_begin >= 0) & (safe_begin < pos_lim)),
        "dsv41_gather_lookback: begin out of bounds",
    )
    num_computed = tl.load(positions_ptr + safe_begin, mask=in_batch, other=0).to(tl.int64)

    offs = tl.arange(0, BLOCK_DEPTH).to(tl.int64)
    pos = num_computed - 1 - offs
    stride64 = all_token_ids_stride + tl.zeros((), dtype=tl.int64)
    rows64 = all_token_ids_rows + tl.zeros((), dtype=tl.int64)
    cols64 = all_token_ids_cols + tl.zeros((), dtype=tl.int64)
    valid = (
        in_batch
        & (offs < DEPTH)
        & (pos >= 0)
        & (pos < cols64)
        & (req_state_idx >= 0)
        & (req_state_idx < rows64)
    )
    safe_req = tl.where(valid, req_state_idx, 0)
    safe_pos = tl.where(valid, pos, 0)
    tl.device_assert(
        (~valid) | ((safe_req >= 0) & (safe_req < rows64) & (safe_pos >= 0) & (safe_pos < cols64)),
        "dsv41_gather_lookback: all_token_ids index out of bounds",
    )
    ids = tl.load(
        all_token_ids_ptr + safe_req * stride64 + safe_pos,
        mask=valid,
        other=-1,
    ).to(tl.int32)
    tl.store(lookback_ptr + batch_idx * DEPTH + offs, ids, mask=offs < DEPTH)


def dsv41_gather_engram_lookback(
    window: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    all_token_ids: torch.Tensor,
    *,
    num_reqs: int | None = None,
) -> None:
    """Populate persistent ``window: [max_num_reqs, depth]`` with preceding tokens in place."""
    depth = int(window.shape[1])
    n_reqs = (
        min(int(idx_mapping.shape[0]), int(window.shape[0]))
        if num_reqs is None
        else min(int(num_reqs), int(window.shape[0]))
    )
    if window.is_cuda:
        _dsv41_gather_lookback_kernel[(int(window.shape[0]),)](
            window,
            idx_mapping,
            query_start_loc,
            positions,
            all_token_ids,
            int(all_token_ids.stride(0)),
            int(all_token_ids.shape[0]),
            int(all_token_ids.shape[1]),
            int(positions.shape[0]),
            n_reqs,
            DEPTH=depth,
            BLOCK_DEPTH=triton.next_power_of_2(depth),
        )
        return

    window.fill_(-1)
    idx_map = idx_mapping[:n_reqs].tolist()  # host-sync-ok: CPU-only fallback
    qsl = query_start_loc[: n_reqs + 1].tolist()  # host-sync-ok: CPU-only fallback
    pos_list = positions.tolist()  # host-sync-ok: CPU-only fallback
    all_rows = int(all_token_ids.shape[0])
    all_cols = int(all_token_ids.shape[1])
    for b_idx in range(n_reqs):
        begin = int(qsl[b_idx])
        end = int(qsl[b_idx + 1])
        req_idx = int(idx_map[b_idx])
        if end <= begin or begin < 0 or begin >= len(pos_list) or not (0 <= req_idx < all_rows):
            continue
        num_computed = int(pos_list[begin])
        for off in range(depth):
            p = num_computed - 1 - off
            if 0 <= p < all_cols:
                window[b_idx, off] = int(all_token_ids[req_idx, p].item())  # host-sync-ok: CPU-only fallback


__all__ = [
    "DSV41_ENGRAM_CLAMP_VALUE",
    "DSV41_ENGRAM_COMPRESSED_VOCAB_SIZE",
    "DSV41_ENGRAM_DEAD",
    "DSV41_ENGRAM_FP8_BLOCK_SIZE",
    "DSV41_ENGRAM_HEAD_DIM",
    "DSV41_ENGRAM_LAYER_IDS",
    "DSV41_ENGRAM_MAX_NGRAM_SIZE",
    "DSV41_ENGRAM_N_HASH_COLS",
    "DSV41_ENGRAM_N_HEADS",
    "DSV41_ENGRAM_NORM_EPS",
    "DSV41_ENGRAM_NUM_EMBEDDINGS",
    "DSV41_ENGRAM_PAD_ID",
    "DSV41_ENGRAM_TOKENIZER_VOCAB_SIZE",
    "DSV41_ENGRAM_VOCAB_SIZE",
    "EngramHashCache",
    "EngramLayout",
    "build_compressed_token_map",
    "compute_hash_multipliers",
    "dsv41_gather_engram_lookback",
    "dsv41_vllm_engram_hash",
    "engram_fp8_dequant",
    "engram_fp8_lookup_dequant",
    "engram_fp8_sharded_lookup",
    "engram_gate",
    "engram_rolling_hash_packed",
    "find_next_prime",
]
