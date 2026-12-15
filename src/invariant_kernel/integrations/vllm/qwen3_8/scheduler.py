# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Keep the accepted Q38 native async scheduler's whole-image prefill seam.

Extracted from the v10 model-gate scheduler, with diagnostic logging removed.
Native no-chunk scheduling can otherwise emit a partial text prefix when the
encoder budget cannot accommodate its image; the Q38 GDN route cannot resume it.
"""
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class WholePrefillAsyncScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.scheduler_config.async_scheduling
        assert not self.scheduler_config.enable_chunked_prefill
        assert self.cache_config.enable_prefix_caching
        assert self.ec_connector is None

    def _try_schedule_encoder_inputs(self, request, num_computed_tokens,
                                     num_new_tokens, encoder_compute_budget,
                                     shift_computed_tokens=0):
        result = super()._try_schedule_encoder_inputs(
            request, num_computed_tokens, num_new_tokens,
            encoder_compute_budget, shift_computed_tokens)
        scheduled, n, budget, external, *extra = result
        if 0 < n < num_new_tokens:
            assert len(request.mm_features) == 1
            assert shift_computed_tokens == 0
            assert not scheduled and not external and budget == encoder_compute_budget
            if extra:
                return [], 0, encoder_compute_budget, [], *([[] for _ in extra])
            return [], 0, encoder_compute_budget, []
        return result
