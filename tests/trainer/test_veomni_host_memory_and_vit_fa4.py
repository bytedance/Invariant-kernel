# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU unit tests for Wave 2B shared VeOmni host-memory & SM100 ViT FA4 helpers."""

from __future__ import annotations

from collections import OrderedDict, deque
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from invariant_kernel.integrations.veomni import (
    activation_offload,
    fp8_all_gather,
    fsdp2_cpu_offload_opt as offload_opt,
    host_memory,
)
from invariant_kernel.kernels.common import vit_fa4
from invariant_kernel.kernels.deepseek_v41 import vision as dsv41_vision
from invariant_kernel.kernels.inkling2 import vision as inkling2_vision

_GIB = 1024**3

# Verbatim /proc/meminfo captured on a 3.9 TiB Linux 5.15 node during a transient
# THP watermark boost (vm.watermark_scale_factor=500 & boost=15000):
# MemFree=797.70 GiB, MemAvailable=446.55 GiB (-338.5 GiB transient drop).
_VERBATIM_NODE3_WATERMARK_BOOST_MEMINFO = """\
MemTotal:       4094514400 kB
MemFree:        836445060 kB
MemAvailable:   468245052 kB
Buffers:         3883452 kB
Cached:         816504772 kB
SwapCached:            0 kB
Active:         50429564 kB
Inactive:       3153707696 kB
Active(anon):     385916 kB
Inactive(anon): 3123688512 kB
Active(file):   50043648 kB
Inactive(file): 30019184 kB
Unevictable:       47564 kB
Mlocked:           47564 kB
SwapTotal:             0 kB
SwapFree:              0 kB
AnonPages:      2383797720 kB
Mapped:         719869892 kB
Shmem:          740336640 kB
KReclaimable:    6313100 kB
Slab:           14236772 kB
SReclaimable:    6313100 kB
SUnreclaim:      7923672 kB
"""


def _write_custom_meminfo(
    path: Path,
    *,
    total_gib: float,
    free_gib: float,
    avail_gib: float,
    buffers_gib: float = 2.0,
    active_file_gib: float = 20.0,
    inactive_file_gib: float = 20.0,
    dirty_gib: float = 0.0,
    writeback_gib: float = 0.0,
    anon_pages_gib: float = 2200.0,
    sreclaimable_gib: float = 4.0,
    shmem_gib: float = 700.0,
) -> None:
    def _kb(g: float) -> int:
        return int(round(g * 1024 * 1024))

    path.write_text(
        f"MemTotal:       {_kb(total_gib)} kB\n"
        f"MemFree:        {_kb(free_gib)} kB\n"
        f"MemAvailable:   {_kb(avail_gib)} kB\n"
        f"Buffers:        {_kb(buffers_gib)} kB\n"
        f"Cached:         {_kb(active_file_gib + inactive_file_gib + shmem_gib)} kB\n"
        f"Active(file):   {_kb(active_file_gib)} kB\n"
        f"Inactive(file): {_kb(inactive_file_gib)} kB\n"
        f"Dirty:          {_kb(dirty_gib)} kB\n"
        f"Writeback:      {_kb(writeback_gib)} kB\n"
        f"AnonPages:      {_kb(anon_pages_gib)} kB\n"
        f"Shmem:          {_kb(shmem_gib)} kB\n"
        f"SReclaimable:   {_kb(sreclaimable_gib)} kB\n"
        f"Unevictable:    47564 kB\n"
        f"Mlocked:        47564 kB\n",
        encoding="utf-8",
    )


class TestSharedVeomniHostMemory:
    def test_reexports_and_ssot_identity(self) -> None:
        assert callable(host_memory.HostRamGuardrail)
        assert callable(host_memory.compute_effective_avail_bytes)
        assert callable(host_memory.compute_host_ram_drift_warmup_steps)
        assert callable(host_memory.read_proc_meminfo)
        assert "Dirty" in host_memory.HOST_RAM_MEMINFO_KEYS
        assert "Writeback" in host_memory.HOST_RAM_MEMINFO_KEYS
        assert "AnonPages" in host_memory.HOST_RAM_MEMINFO_KEYS

        assert isinstance(host_memory.DEFAULT_PINNED_H2D_STAGE, host_memory.ReusablePinnedH2DStage)
        assert callable(host_memory.release_pinned_h2d_stage)

        assert fp8_all_gather._pop_best_fit_host_buf is host_memory.pop_best_fit_buffer
        assert offload_opt._pop_best_fit_buffer is host_memory.pop_best_fit_buffer

        # ReusablePinnedH2DStage CPU passthrough preserves exact bytes and releases cleanly.
        payload = torch.randn((8, 16), dtype=torch.bfloat16)
        stage = host_memory.ReusablePinnedH2DStage()
        staged = stage.stage_to_device(payload, device=torch.device("cpu"))
        assert torch.equal(staged, payload)
        stage.release()
        assert stage._buf is None

    def test_speculative_budget_uses_watermark_immune_effective_avail(self, tmp_path: Path) -> None:
        gib = 1024**3
        gib_kb = 1024 * 1024
        # Simulate Linux 5.15 THP watermark boost + post-checkpoint clean file page cache:
        # MemTotal=3999 GiB, raw MemAvailable artificially depressed to 700 GiB (< 800 GiB reserve!),
        # while MemFree=600 GiB + clean Inactive(file)=1200 GiB (Dirty=20 GiB) ->
        # clean_reclaim=1180 GiB -> eff_avail = 600 + floor(1180 * 0.85) = 1603 GiB!
        meminfo = tmp_path / "meminfo_post_ckpt"
        meminfo.write_text(
            "\n".join(
                [
                    f"MemTotal:       {3999 * gib_kb} kB",
                    f"MemFree:        {600 * gib_kb} kB",
                    f"MemAvailable:   {700 * gib_kb} kB",
                    "Buffers:               0 kB",
                    "Active(file):          0 kB",
                    f"Inactive(file): {1200 * gib_kb} kB",
                    "SReclaimable:          0 kB",
                    f"Dirty:          {20 * gib_kb} kB",
                    "Writeback:             0 kB",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        total_b, eff_b = host_memory.read_host_effective_meminfo_bytes(meminfo)
        assert total_b == 3999 * gib
        assert eff_b == 600 * gib + (1180 * gib * 85) // 100

        # Wire into _resolve_speculative_budget_bytes_per_rank: raw MemAvailable (700 GiB) would
        # have yielded 0 B budget (< 800 GiB reserve), whereas eff_avail (1603 GiB) yields ~100.375 GiB/rank.
        with mock.patch.object(
            offload_opt,
            "read_host_effective_meminfo_bytes",
            side_effect=lambda: host_memory.read_host_effective_meminfo_bytes(meminfo),
        ):
            per_rank_b = offload_opt._resolve_speculative_budget_bytes_per_rank(local_world_size=8)
        expected_node_b = min(950 * gib, max(0, eff_b - 800 * gib))
        assert per_rank_b == expected_node_b // 8
        assert per_rank_b > 95 * gib

        # Dirty pages are strictly excluded from clean_reclaim (fail-safe!).
        meminfo_dirty = tmp_path / "meminfo_dirty"
        meminfo_dirty.write_text(
            "\n".join(
                [
                    f"MemTotal:       {3999 * gib_kb} kB",
                    f"MemFree:        {400 * gib_kb} kB",
                    f"MemAvailable:   {450 * gib_kb} kB",
                    f"Inactive(file): {1000 * gib_kb} kB",
                    f"Dirty:          {950 * gib_kb} kB",
                    "Writeback:             0 kB",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        _, eff_dirty_b = host_memory.read_host_effective_meminfo_bytes(meminfo_dirty)
        # clean_reclaim = 50 GiB -> 400 + 42.5 = 442.5 < raw 450 -> falls back to max(450, 442.5) = 450 GiB.
        assert eff_dirty_b == 450 * gib

    def test_pop_best_fit_buffer_and_capacity_bucket_semantics(self) -> None:
        t64 = torch.empty((64,), dtype=torch.float32)
        t256 = torch.empty((256,), dtype=torch.float32)
        t128 = torch.empty((128,), dtype=torch.float32)
        pool: list[torch.Tensor | None] = [None, t256, t64, t128]

        # Smallest fit >= 100 is t128 (NOT t256).
        chosen = host_memory.pop_best_fit_buffer(pool, 100)
        assert chosen is t128
        assert len(pool) == 3

        # Request > all buffers pops the smallest slot (None) and returns None to trigger fresh alloc.
        grown = host_memory.pop_best_fit_buffer(pool, 512)
        assert grown is None
        assert len(pool) == 2 and None not in pool

        # Next miss pops smallest existing buffer (t64).
        grown2 = host_memory.pop_best_fit_buffer(pool, 512)
        assert grown2 is None
        assert pool == [t256]

        # Capacity bucket best-fit preserves LRU ordering and bounds.
        b100 = torch.empty((100,), dtype=torch.uint8)
        b200_a = torch.empty((200,), dtype=torch.uint8)
        b200_b = torch.empty((200,), dtype=torch.uint8)
        b500 = torch.empty((500,), dtype=torch.uint8)
        buckets: OrderedDict[int, deque[torch.Tensor]] = OrderedDict(
            [
                (100, deque([b100])),
                (200, deque([b200_a, b200_b])),
                (500, deque([b500])),
            ]
        )
        hit = host_memory.pop_best_fit_capacity_bucket(buckets, 150, 300)
        assert hit is not None
        cap, buf = hit
        assert cap == 200 and buf is b200_b
        # Remaining bucket 200 moved to MRU end.
        assert list(buckets.keys()) == [100, 500, 200]
        # Second pop empties bucket 200 and removes its key.
        hit2 = host_memory.pop_best_fit_capacity_bucket(buckets, 150, 300)
        assert hit2 is not None and hit2[0] == 200 and hit2[1] is b200_a
        assert 200 not in buckets
        # Out-of-range request returns None without mutating buckets.
        assert host_memory.pop_best_fit_capacity_bucket(buckets, 150, 300) is None
        assert list(buckets.keys()) == [100, 500]

        # Exercise CapacityReusingPinnedBufferPool end-to-end on CPU (best-fit reuse, zero leak).
        pool_obj = activation_offload.CapacityReusingPinnedBufferPool(
            max_cached_bytes=4096, slot_capacity_bytes=512, planned_num_slots=2
        )
        t_big = torch.empty((128,), dtype=torch.float32)  # 512 B
        t_small = torch.empty((64,), dtype=torch.float32)  # 256 B
        buf1, key1 = pool_obj.acquire(t_big)
        assert buf1.shape == t_big.shape
        pool_obj.release(buf1, key1)
        buf2, key2 = pool_obj.acquire(t_small)
        assert buf2.shape == t_small.shape
        assert pool_obj.capacity_reuses >= 1
        pool_obj.release(buf2, key2)
        assert pool_obj._in_use_bytes == 0


class TestSharedSm100VitFa4And2DRope:
    def test_dsv41_and_inkling2_share_pinned_fa4_config_and_inv_freq(self) -> None:
        assert dsv41_vision._dsv41_vit_sm100_fa4_config is vit_fa4.sm100_vit_fa4_config
        cfg = vit_fa4.sm100_vit_fa4_config()
        assert cfg.device_capacity == 10
        assert (cfg.tile_m, cfg.tile_n) == (128, 128)
        assert cfg.num_splits == 1 and cfg.pack_gqa is False

        # Exact 0-ULP CPU-FP32 inv_freq parity across both models.
        inv_common = vit_fa4.compute_vit_rope_inv_freq_cpu_fp32(rope_dim=32, rope_theta=10000.0)
        inv_dsv41 = dsv41_vision.compute_dsv41_vit_rope_inv_freq()
        inv_ink2 = inkling2_vision.compute_inkling2_vit_rope_inv_freq()
        assert torch.equal(inv_common.view(torch.int32), inv_dsv41.view(torch.int32))
        assert torch.equal(inv_common.view(torch.int32), inv_ink2.view(torch.int32))

    def test_inkling2_vit_attention_routes_to_sm100_fa4_and_prewarms_both_regimes(self) -> None:
        q = torch.randn((16, 16, 64), dtype=torch.bfloat16)
        k = torch.randn((16, 16, 64), dtype=torch.bfloat16)
        v = torch.randn((16, 16, 64), dtype=torch.bfloat16)
        assert inkling2_vision._can_use_sm100_vit_fa4(q, k, v, head_dim=64) is False
        assert inkling2_vision.prewarm_inkling2_vit_sm100_fa4(torch.device("cpu")) == ()

        class _FakeCudaTensor:
            def __init__(self, data: torch.Tensor, *, requires_grad: bool = False) -> None:
                self._data = data
                self.shape = data.shape
                self.ndim = data.ndim
                self.dtype = data.dtype
                self.is_cuda = True
                self.device = torch.device("cuda", 0)
                self.requires_grad = requires_grad

            def to(self, *args, **kwargs):
                del args, kwargs
                return self

            def contiguous(self):
                return self

        cq = _FakeCudaTensor(q)
        ck = _FakeCudaTensor(k)
        cv = _FakeCudaTensor(v)
        cu = _FakeCudaTensor(torch.tensor([0, 8, 16], dtype=torch.int32))

        with mock.patch.object(inkling2_vision, "is_sm100", return_value=True):
            assert inkling2_vision._can_use_sm100_vit_fa4(cq, ck, cv, head_dim=64) is True  # type: ignore[arg-type]
            assert inkling2_vision._can_use_sm100_vit_fa4(cq, ck, cv, head_dim=72) is False  # type: ignore[arg-type]
            assert (
                inkling2_vision._can_use_sm100_vit_fa4(
                    _FakeCudaTensor(q, requires_grad=True), ck, cv, head_dim=64  # type: ignore[arg-type]
                )
                is False
            )

            fa4_calls: list[tuple[int, float]] = []
            sentinel = torch.zeros_like(q)

            def _spy_fa4(qb, kb, vb, cu_b, *, max_seqlen, softmax_scale, out=None):
                del qb, kb, vb, cu_b, out
                fa4_calls.append((int(max_seqlen), float(softmax_scale)))
                return sentinel

            orig_empty = torch.empty

            def _cpu_empty(*args, **kwargs):
                kwargs["device"] = "cpu"
                return orig_empty(*args, **kwargs)

            with (
                mock.patch.object(inkling2_vision, "sm100_vit_fa4_varlen_forward", side_effect=_spy_fa4),
                mock.patch.object(torch, "empty", side_effect=_cpu_empty),
            ):
                out = inkling2_vision.inkling2_vit_attention_varlen(
                    cq, ck, cv, cu, max_seqlen=8  # type: ignore[arg-type]
                )
            assert out is sentinel
            assert fa4_calls == [(8, pytest.approx(0.125))]

        # Verify prewarm_inkling2_vit_sm100_fa4 warms both B <= 256 and B > 256 regimes.
        warm_calls: list[tuple[tuple[int, ...], int, int]] = []

        def _fake_ink2_attn(qb, kb, vb, cu_b, *, max_seqlen=None, softmax_scale=None):
            del softmax_scale
            assert qb.data_ptr() != kb.data_ptr() and kb.data_ptr() != vb.data_ptr()
            assert not torch.is_grad_enabled()
            warm_calls.append((tuple(qb.shape), int(cu_b.shape[0]) - 1, int(max_seqlen or 0)))
            return qb

        orig_empty = torch.empty
        orig_zeros = torch.zeros
        orig_arange = torch.arange

        def _cpu_empty(*args, **kwargs):
            kwargs["device"] = "cpu"
            return orig_empty(*args, **kwargs)

        def _cpu_zeros(*args, **kwargs):
            kwargs["device"] = "cpu"
            return orig_zeros(*args, **kwargs)

        def _cpu_arange(*args, **kwargs):
            kwargs["device"] = "cpu"
            return orig_arange(*args, **kwargs)

        with (
            mock.patch.object(inkling2_vision, "_can_use_sm100_vit_fa4", return_value=True),
            mock.patch.object(inkling2_vision, "inkling2_vit_attention_varlen", side_effect=_fake_ink2_attn),
            mock.patch.object(torch, "empty", side_effect=_cpu_empty),
            mock.patch.object(torch, "zeros", side_effect=_cpu_zeros),
            mock.patch.object(torch, "arange", side_effect=_cpu_arange),
        ):
            regimes = inkling2_vision.prewarm_inkling2_vit_sm100_fa4(torch.device("cuda:0"))
        assert len(regimes) == 2
        assert regimes[0] <= 256 < regimes[1]
        assert len(warm_calls) == 2
        assert warm_calls[0][1] == regimes[0] and warm_calls[1][1] == regimes[1]
        assert all(c[0][1] == 16 and c[0][2] == 64 for c in warm_calls)


class TestHostRamGuardrailWatermarkAndCheckpointSafety:
    def test_verbatim_node3_watermark_boost_does_not_false_abort(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo_node3"
        meminfo.write_text(_VERBATIM_NODE3_WATERMARK_BOOST_MEMINFO, encoding="utf-8")
        info = host_memory.read_proc_meminfo(meminfo)

        raw_avail_gib = info["MemAvailable"] / _GIB
        memfree_gib = info["MemFree"] / _GIB
        eff_avail_gib = host_memory.compute_effective_avail_bytes(info) / _GIB
        assert raw_avail_gib == pytest.approx(446.553, abs=0.01)
        assert memfree_gib == pytest.approx(797.696, abs=0.01)
        assert eff_avail_gib == pytest.approx(870.862, abs=0.05)

        guard = host_memory.HostRamGuardrail(
            min_avail_gib=550.0,
            drift_window_steps=20,
            max_drift_gib=25.0,
            drift_warmup_steps=2,
            meminfo_path=meminfo,
            log_tag="test-watermark",
        )
        out_dir = tmp_path / "out"
        pre = guard.check_pre_microbatch(
            step=83, mb_idx=0, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=3
        )
        assert pre["local_avail_gib"] == pytest.approx(raw_avail_gib, rel=1e-4)
        assert pre["local_eff_avail_gib"] == pytest.approx(eff_avail_gib, rel=1e-4)
        assert pre["memfree_gib"] == pytest.approx(memfree_gib, rel=1e-4)

        post = guard.check_post_step(
            step=83, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=3, world_size=1
        )
        assert post["min_avail_gib"] == pytest.approx(raw_avail_gib, rel=1e-4)
        assert post["min_eff_avail_gib"] == pytest.approx(eff_avail_gib, rel=1e-4)
        assert post["min_memfree_gib"] == pytest.approx(memfree_gib, rel=1e-4)
        assert not (out_dir / "host_ram_guard_rank3.log").exists()

    def test_transient_watermark_boost_does_not_trip_20step_drift_while_real_oom_aborts(
        self, tmp_path: Path
    ) -> None:
        meminfo = tmp_path / "meminfo_drift"
        out_dir = tmp_path / "out_drift"
        guard = host_memory.HostRamGuardrail(
            min_avail_gib=550.0,
            drift_window_steps=20,
            max_drift_gib=25.0,
            drift_warmup_steps=2,
            meminfo_path=meminfo,
            log_tag="test-drift",
        )
        for step_idx in range(3, 23):
            _write_custom_meminfo(
                meminfo,
                total_gib=3904.8,
                free_gib=797.7,
                avail_gib=785.0,
                buffers_gib=3.7,
                active_file_gib=47.7,
                inactive_file_gib=28.6,
                sreclaimable_gib=6.0,
            )
            st = guard.check_post_step(
                step=step_idx,
                model=None,
                device=torch.device("cpu"),
                output_dir=out_dir,
                rank=0,
                world_size=1,
            )
            assert st["drift_gib"] == pytest.approx(0.0, abs=0.2)

        meminfo.write_text(_VERBATIM_NODE3_WATERMARK_BOOST_MEMINFO, encoding="utf-8")
        st23 = guard.check_post_step(
            step=23, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=0, world_size=1
        )
        assert st23["min_eff_avail_gib"] > 830.0
        assert abs(st23["drift_gib"]) < 2.0

        _write_custom_meminfo(
            meminfo,
            total_gib=3904.8,
            free_gib=350.0,
            avail_gib=400.0,
            buffers_gib=4.0,
            active_file_gib=26.0,
            inactive_file_gib=26.0,
            sreclaimable_gib=4.0,
        )
        with pytest.raises(SystemExit) as pre_exc:
            guard.check_pre_microbatch(
                step=24, mb_idx=0, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=0
            )
        assert pre_exc.value.code == 137
        pre_dump = (out_dir / "host_ram_guard_rank0.log").read_text(encoding="utf-8")
        assert "local_eff_avail_gib" in pre_dump
        assert "memfree_gib" in pre_dump

        with pytest.raises(SystemExit) as post_exc:
            guard.check_post_step(
                step=24, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=0, world_size=1
            )
        assert post_exc.value.code == 137
        post_dump = (out_dir / "host_ram_guard_rank0.log").read_text(encoding="utf-8")
        assert "post_step_min_avail_breach" in post_dump
        assert "cluster_min_eff_avail_gib" in post_dump
        assert "cluster_min_memfree_gib" in post_dump

    def test_checkpoint_file_cache_burst_and_dirty_writeback_exclusion(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo_ckpt"
        _write_custom_meminfo(
            meminfo,
            total_gib=3904.8,
            free_gib=250.0,
            avail_gib=420.0,
            buffers_gib=4.0,
            active_file_gib=291.0,
            inactive_file_gib=300.0,
            dirty_gib=22.0,
            writeback_gib=0.0,
            anon_pages_gib=2263.0,
            sreclaimable_gib=6.0,
            shmem_gib=708.0,
        )
        info = host_memory.read_proc_meminfo(meminfo)
        eff_gib = host_memory.compute_effective_avail_bytes(info) / _GIB
        assert eff_gib == pytest.approx(742.15, abs=0.1)

        out_dir = tmp_path / "out_ckpt"
        guard = host_memory.HostRamGuardrail(
            min_avail_gib=550.0,
            drift_window_steps=20,
            max_drift_gib=25.0,
            drift_warmup_steps=2,
            meminfo_path=meminfo,
            log_tag="test-ckpt-safe",
        )
        st = guard.check_post_step(
            step=500, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=0, world_size=1
        )
        assert st["min_eff_avail_gib"] == pytest.approx(742.15, abs=0.1)

        _write_custom_meminfo(
            meminfo,
            total_gib=3904.8,
            free_gib=250.0,
            avail_gib=260.0,
            buffers_gib=4.0,
            active_file_gib=291.0,
            inactive_file_gib=300.0,
            dirty_gib=480.0,
            writeback_gib=100.0,
            anon_pages_gib=2263.0,
            sreclaimable_gib=6.0,
            shmem_gib=708.0,
        )
        info_dirty = host_memory.read_proc_meminfo(meminfo)
        assert host_memory.compute_effective_avail_bytes(info_dirty) / _GIB == pytest.approx(267.85, abs=0.1)
        with pytest.raises(SystemExit) as exc:
            guard.check_pre_microbatch(
                step=501, mb_idx=0, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=0
            )
        assert exc.value.code == 137
        dump = (out_dir / "host_ram_guard_rank0.log").read_text(encoding="utf-8")
        assert "Dirty:" in dump
        assert "Writeback:" in dump
        assert "AnonPages:" in dump

    def test_on_checkpoint_saved_prevents_post_save_drift_false_abort_but_keeps_leak_check(
        self, tmp_path: Path
    ) -> None:
        meminfo = tmp_path / "meminfo_post_ckpt"
        out_dir = tmp_path / "out_post_ckpt"
        guard = host_memory.HostRamGuardrail(
            min_avail_gib=550.0,
            drift_window_steps=20,
            max_drift_gib=25.0,
            drift_warmup_steps=5,
            meminfo_path=meminfo,
            log_tag="test-post-ckpt",
        )
        for s in range(480, 501):
            _write_custom_meminfo(
                meminfo,
                total_gib=3904.8,
                free_gib=800.0,
                avail_gib=850.0,
                buffers_gib=4.0,
                active_file_gib=40.0,
                inactive_file_gib=34.0,
                sreclaimable_gib=4.0,
            )
            guard.check_post_step(
                step=s, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=0, world_size=1
            )

        guard.on_checkpoint_saved(step=500)

        for s in (501, 502):
            _write_custom_meminfo(
                meminfo,
                total_gib=3904.8,
                free_gib=250.0,
                avail_gib=420.0,
                buffers_gib=4.0,
                active_file_gib=291.0,
                inactive_file_gib=300.0,
                dirty_gib=22.0,
                sreclaimable_gib=6.0,
            )
            st = guard.check_post_step(
                step=s, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=0, world_size=1
            )
            assert st["drift_gib"] == 0.0

        for s in range(503, 524):
            _write_custom_meminfo(
                meminfo,
                total_gib=3904.8,
                free_gib=750.0,
                avail_gib=800.0,
                buffers_gib=4.0,
                active_file_gib=25.0,
                inactive_file_gib=25.0,
                sreclaimable_gib=4.0,
            )
            st = guard.check_post_step(
                step=s, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=0, world_size=1
            )
            assert st["drift_gib"] <= 1.0

        _write_custom_meminfo(
            meminfo,
            total_gib=3904.8,
            free_gib=715.0,
            avail_gib=760.0,
            buffers_gib=4.0,
            active_file_gib=25.0,
            inactive_file_gib=25.0,
            sreclaimable_gib=4.0,
        )
        with pytest.raises(SystemExit) as exc:
            guard.check_post_step(
                step=524, model=None, device=torch.device("cpu"), output_dir=out_dir, rank=0, world_size=1
            )
        assert exc.value.code == 137

    def test_compute_host_ram_drift_warmup_steps_resume_with_profile_step(self) -> None:
        assert host_memory.compute_host_ram_drift_warmup_steps(
            start_step=0, enable_speculative_bwd=False, profile_step=0
        ) == 2
        assert host_memory.compute_host_ram_drift_warmup_steps(
            start_step=0, enable_speculative_bwd=True, profile_step=0
        ) == 5
        assert host_memory.compute_host_ram_drift_warmup_steps(
            start_step=0, enable_speculative_bwd=True, profile_step=4
        ) == 5
        assert host_memory.compute_host_ram_drift_warmup_steps(
            start_step=0, enable_speculative_bwd=True, profile_step=8
        ) == 9
        assert host_memory.compute_host_ram_drift_warmup_steps(
            start_step=500, enable_speculative_bwd=True, profile_step=505
        ) == 506
        assert host_memory.compute_host_ram_drift_warmup_steps(
            start_step=500, enable_speculative_bwd=True, profile_step=4
        ) == 505


class TestTinyFp32UnshardedAfterForward:
    def test_only_tiny_le_4mib_fp32_groups_kept_unsharded_and_zero_coalesce(self) -> None:
        from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy

        class _StubParam:
            def __init__(
                self,
                shape: tuple[int, ...],
                dtype: torch.dtype | None,
                name: str,
                *,
                is_expert: bool = False,
            ) -> None:
                self._orig_size = torch.Size(shape)
                self._orig_dtype = torch.float32
                self.param_dtype = dtype
                self.mp_policy = MixedPrecisionPolicy(param_dtype=dtype)
                self._param_fqn = name
                self.post_forward_mesh_info = object()
                self.sharded_param = SimpleNamespace(
                    _local_tensor=SimpleNamespace(device=torch.device("cpu"))
                )
                self.offload_to_cpu = True
                if is_expert:
                    self._glm5_fp8_ag_hook = object()

            def init_dtype_attrs(self, mp) -> None:
                self.mp_policy = mp

        class _StubGroup:
            def __init__(self, params: list[_StubParam], dtype: torch.dtype | None) -> None:
                self.fsdp_params = params
                self.mp_policy = MixedPrecisionPolicy(param_dtype=dtype)
                self.post_forward_mesh_info = object()
                self.reshard_after_backward = True
                self.reduce_scatter_comm = SimpleNamespace()
                self.modules = ()
                self._reset_sharded_params = False

        class _StubFSDP(FSDPModule, nn.Module):
            def __new__(cls, *args, **kwargs):
                return nn.Module.__new__(cls)

            def __init__(self, groups: list[_StubGroup]) -> None:
                super().__init__()
                self._state = SimpleNamespace(_fsdp_param_groups=groups)

            def _get_fsdp_state(self):
                return self._state

        dense_grp = _StubGroup(
            [_StubParam((2048, 2048), torch.bfloat16, "wq_a.weight")], torch.bfloat16
        )
        expert_grp = _StubGroup(
            [_StubParam((64, 512, 512), torch.bfloat16, "gate_up_proj", is_expert=True)],
            torch.bfloat16,
        )
        hc_grp = _StubGroup(
            [
                _StubParam((24, 256), torch.float32, "hc_attn_fn"),
                _StubParam((128,), torch.float32, "attn_sink"),
            ],
            None,
        )
        gate_grp = _StubGroup([_StubParam((256, 2048), torch.float32, "gate.weight")], None)
        big_fp32_grp = _StubGroup(
            [_StubParam((2048, 2048), torch.float32, "big_table.weight")], None
        )

        layer0 = _StubFSDP([dense_grp, hc_grp])
        layer0.gate = _StubFSDP([gate_grp])
        layer0.experts = _StubFSDP([expert_grp])
        root = _StubFSDP([big_fp32_grp])
        root.config = SimpleNamespace(model_type="deepseek_v41")
        root.model = nn.Module()
        root.model.layers = nn.ModuleList([layer0])

        summary = fp8_all_gather.configure_glm5_fsdp2_comm_overlap(
            root,
            keep_dense_unsharded_after_forward=False,
            coalesce_small_fp32_groups=False,
            coalesce_per_layer_fp32_groups=False,
        )
        assert summary["fp32_groups_coalesced_from"] == 0
        assert summary["fp32_groups_coalesced_to"] == 0
        assert summary["dense_groups_kept_unsharded_after_forward"] == 0
        assert summary["fp32_groups_kept_unsharded_after_forward"] == 2
        expected_tiny_bytes = (24 * 256 + 128 + 256 * 2048) * 4
        assert summary["fp32_groups_kept_unsharded_bytes"] == expected_tiny_bytes

        assert hc_grp.post_forward_mesh_info is None
        assert all(fp.post_forward_mesh_info is None for fp in hc_grp.fsdp_params)
        assert gate_grp.post_forward_mesh_info is None
        assert all(fp.post_forward_mesh_info is None for fp in gate_grp.fsdp_params)

        assert dense_grp.post_forward_mesh_info is not None
        assert expert_grp.post_forward_mesh_info is not None
        assert big_fp32_grp.post_forward_mesh_info is not None
