# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Keep vLLM's Mamba partial-tail prefix entry from being re-registered on a live page.

Pinned vLLM 0.28 registers a prompt's last hash boundary as a partial prefix
entry on the Mamba page that holds it, and copies the page on write (COW) on
the request's next allocation, because the request keeps writing its running
state into that same page. Registration runs from ``cache_blocks``, whose token
count is capped by ``request.num_tokens``. Under async scheduling that count
excludes in-flight sampled tokens. When a prompt ends exactly on a hash boundary
(for example 128 tokens with ``prefix_match_unit=128``), the count therefore
lands on the boundary a second time, after the first COW has already moved the
entry: once from ``allocate_slots`` of the first decode step, and once from
``AsyncScheduler._update_request_with_output`` when t0 returns. Each time the
entry is re-registered on the running page, and the next allocation copies that
page into a new block after decode has advanced it. The copy is published under
the prompt's hash.

The stale entry is read by any request whose prefix hit ends on that boundary
without a longer hit behind it. One reader is a producer preempted before its
COW and resumed with prompt + t0; at high concurrency with a full KV cache,
that is exactly what happens to such producers. Another, with no preemption, is
a later prompt that extends the aligned prompt within the same hash unit
(eight 704-token prompts at unit 64, then a 766-token prompt with the same
first 704 tokens). Either way it restores conv and running state from a later
position. Entry state still matches, because it moves only at C64.

A valid registration always happens while the step that computes the boundary
is being scheduled, when ``num_computed_tokens`` is still below it. Skipping
every call with ``num_computed_tokens >= num_tokens`` removes only duplicates of
an entry that already exists, and it also skips the redundant second COW block
and copy.
"""

from __future__ import annotations

_installed = False


def install_partial_tail_registration_guard() -> None:
    """Wrap ``MambaManager._cache_partial_tail_block``. Idempotent; fails closed."""

    global _installed
    if _installed:
        return
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    original = getattr(MambaManager, "_cache_partial_tail_block", None)
    if original is None:
        raise RuntimeError(
            "Qwen3.5 prefix caching expects vLLM's MambaManager._cache_partial_tail_block; "
            "this vLLM runtime is unsupported. Disable prefix caching."
        )

    def _cache_partial_tail_block(self, request, num_tokens, *args, **kwargs):
        if request.num_computed_tokens >= num_tokens:
            return None
        return original(self, request, num_tokens, *args, **kwargs)

    _cache_partial_tail_block.__wrapped__ = original
    MambaManager._cache_partial_tail_block = _cache_partial_tail_block
    _installed = True


__all__ = ["install_partial_tail_registration_guard"]
