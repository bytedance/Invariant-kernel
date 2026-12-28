# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Shared CPU-only test helpers for `tests/kernels/test_kernel_benchmark*.py`."""
from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
import types

from tools.kernel_benchmark import campaign, manifests
from tools.kernel_benchmark.__main__ import template
from tools.kernel_benchmark.contract import digest, sha256
from tools.kernel_benchmark.runner import DTYPE_BYTES, expected_outputs

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "tools" / "kernel_benchmark"

_SYNTHETIC_QWEN35_TOML = """\
[campaign]
name = "qwen35_synthetic"
runs_dir = "{root}/runs/q35"
manifests_dir = "{root}/manifests/q35"
artifact_dir = "{root}/artifacts"
results_dir = "{root}/results/q35"
cache_dir = "{root}/cache"
log_dir = "{root}/logs"
cell_timeout_s = 7200
live_window_s = 1800
max_retries = 1
retry_statuses = ["gpu_contended", "timeout"]
retry_errors = ["need at least three finite positive device samples"]
gpu_wait_s = 30
aa_expect = "unresolved"
known_2x_band = [0.49, 0.51]

[env.golden]
python = "${{KBENCH_ROOT}}/golden/bin/python"
imports = ["torch", "triton"]
build = ["uv sync --frozen --extra kernels --extra test --no-install-project --no-install-package deep-gemm"]

[env.liger]
python = "${{KBENCH_ROOT}}/liger/bin/python"
imports = ["torch", "triton", "liger_kernel.ops.rms_norm"]
build = ["uv pip install --no-deps liger-kernel==0.8.5"]

[env.sonicmoe]
python = "${{KBENCH_ROOT}}/sonicmoe/bin/python"
imports = ["torch", "triton", "quack.gemm_interface", "sonicmoe.functional"]
build = ["bash ${{KBENCH_ROOT}}/moe/env-build.sh"]

[env.deepgemm]
python = "${{KBENCH_ROOT}}/deepgemm/bin/python"
imports = ["torch", "triton", "deep_gemm"]
build = ["bash tools/kernel_benchmark/campaigns/deepgemm-env-build.sh"]

[env.fla]
python = "${{KBENCH_ROOT}}/fla/bin/python"
imports = ["torch", "triton", "fla.modules.fused_norm_gate"]
build = ["git checkout --detach ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0"]

[env.flashinfer]
python = "${{KBENCH_ROOT}}/flashinfer/bin/python"
imports = ["torch", "triton", "flash_attn.cute.interface", "flashinfer.decode"]
build = ["uv pip install 'flashinfer-python[cu13]==0.6.16.post3'"]

[[family]]
name = "qwen35_rms_norm"
family = "rms_norm"
model = "qwen35"
enabled = true
candidate_env = "liger"
baseline_env = "liger"
baseline = "liger_rms"
baseline_name = "Liger-Kernel"
baseline_package = "liger-kernel"
runs_dir = "{root}/runs/q35-rms"
manifests_dir = "{root}/manifests/q35-rms"
results_dir = "{root}/results/q35-rms"
rounds = "auto"
max_output_bytes = 17179869184
controls = ["aa", "known_2x"]
controls_first = true

[[family]]
name = "qwen35_moe"
family = "moe"
model = "qwen35"
enabled = true
candidate_env = "sonicmoe"
baseline_env = "sonicmoe"
baseline = "sonic_moe"
baseline_name = "SonicMoE"
baseline_package = "sonic-moe"
runs_dir = "{root}/runs/q35-moe"
manifests_dir = "{root}/manifests/q35-moe"
results_dir = "{root}/results/q35-moe"
rounds = "auto"
max_output_bytes = 8589934592
controls = ["aa", "known_2x"]
controls_first = true
prechecks = ["moe_vjp_bytecheck"]

[[family]]
name = "qwen35_linear"
family = "linear"
model = "qwen35"
enabled = true
candidate_env = "deepgemm"
baseline_env = "deepgemm"
baseline = "cublas_linear"
baseline_name = "cuBLAS"
baseline_package = "torch"
runs_dir = "{root}/runs/q35-linear"
manifests_dir = "{root}/manifests/q35-linear"
results_dir = "{root}/results/q35-linear"
rounds = "auto"
max_output_bytes = 17179869184
controls = ["aa", "known_2x"]
controls_first = true

[[family]]
name = "qwen35_gdn_gated_norm"
family = "gdn_gated_norm"
model = "qwen35"
enabled = true
candidate_env = "fla"
baseline_env = "fla"
baseline = "fla_gated_norm"
baseline_name = "FLA fused_norm_gate"
baseline_package = "flash-linear-attention"
runs_dir = "{root}/runs/q35-gnorm"
manifests_dir = "{root}/manifests/q35-gnorm"
results_dir = "{root}/results/q35-gnorm"
rounds = "auto"
max_output_bytes = 17179869184
controls = ["aa", "known_2x"]
controls_first = true
pythonpath = ["{root}/fla-source"]

[[family]]
name = "qwen35_moe_route"
family = "moe_route"
model = "qwen35"
enabled = true
candidate_env = "golden"
baseline_env = "golden"
baseline = "torch_route"
baseline_name = "torch softmax+topk"
baseline_package = "torch"
runs_dir = "{root}/runs/q35-route"
manifests_dir = "{root}/manifests/q35-route"
results_dir = "{root}/results/q35-route"
rounds = "auto"
max_output_bytes = 17179869184
controls = ["aa", "known_2x"]
controls_first = true

[[family]]
name = "qwen35_fused_add_norm"
family = "fused_add_norm"
model = "qwen35"
enabled = true
candidate_env = "liger"
baseline_env = "liger"
baseline = "liger_add_norm"
baseline_name = "Liger-Kernel fused_add_rms_norm"
baseline_package = "liger-kernel"
runs_dir = "{root}/runs/q35-addnorm"
manifests_dir = "{root}/manifests/q35-addnorm"
results_dir = "{root}/results/q35-addnorm"
rounds = "auto"
max_output_bytes = 17179869184
controls = ["aa", "known_2x"]
controls_first = true

[[family]]
name = "qwen35_gdn"
family = "gdn"
model = "qwen35"
enabled = true
candidate_env = "fla"
baseline_env = "fla"
baseline = "fla_gdn"
baseline_name = "FLA"
baseline_package = "flash-linear-attention"
runs_dir = "{root}/runs/q35-gdn"
manifests_dir = "{root}/manifests/q35-gdn"
results_dir = "{root}/results/q35-gdn"
rounds = "auto"
max_output_bytes = 17179869184
controls = ["aa", "known_2x"]
controls_first = true
pythonpath = ["{root}/fla-source"]

[[family]]
name = "qwen35_attention"
family = "attention"
model = "qwen35"
enabled = true
candidate_env = "flashinfer"
baseline_env = "flashinfer"
baseline = "fa4_gated_attention"
baseline_name = "stock FA4 / FlashInfer"
baseline_package = "flash-attn-4"
runs_dir = "{root}/runs/q35-attn"
manifests_dir = "{root}/manifests/q35-attn"
results_dir = "{root}/results/q35-attn"
rounds = "auto"
max_output_bytes = 17179869184
controls = ["aa", "known_2x"]
controls_first = true
"""


def write_synthetic_qwen35_toml(tmp_path: Path) -> Path:
    """Write an inline synthetic multi-family Qwen3.5 campaign TOML fixture under `tmp_path`."""
    path = tmp_path / "synthetic_qwen35.toml"
    path.write_text(_SYNTHETIC_QWEN35_TOML.format(root=tmp_path))
    return path

_FULL_STUB_MODULES = (
    "torch/__init__.py",
    "torch/nn/__init__.py",
    "torch/nn/functional.py",
    "torch/nn/attention/__init__.py",
    "torch/nn/attention/flex_attention.py",
    "triton/__init__.py",
    "liger_kernel/ops/rms_norm.py",
    "liger_kernel/ops/fused_add_rms_norm.py",
    "liger_kernel/ops/geglu.py",
    "liger_kernel/ops/rope.py",
    "liger_kernel/ops/cross_entropy.py",
    "liger_kernel/ops/fused_linear_cross_entropy.py",
    "deep_gemm/__init__.py",
    "quack/gemm_interface.py",
    "quack/autotuner.py",
    "quack/rmsnorm.py",
    "quack/cross_entropy.py",
    "quack/rotary.py",
    "quack/topk.py",
    "cudnn/__init__.py",
    "vllm/_custom_ops.py",
    "sonicmoe/functional/__init__.py",
    "sonicmoe/functional/triton_kernels/__init__.py",
    "sonicmoe/functional/forward.py",
    "sonicmoe/functional/backward.py",
    "sonicmoe/functional/reduction_over_k_gather.py",
    "sonicmoe/enums.py",
    "flash_attn/cute/interface.py",
    "flashinfer/prefill.py",
    "flashinfer/decode.py",
    "flashinfer/fused_moe.py",
    "tilelang/__init__.py",
    "flash_qla/__init__.py",
    "flash_qla/ops/gated_delta_rule/chunk/__init__.py",
    "flash_qla/ops/gated_delta_rule/chunk/blackwell/fused_fwd.py",
    "flash_qla/ops/gated_delta_rule/chunk/blackwell/fused_bwd.py",
    "flash_qla/ops/gated_delta_rule/chunk/blackwell/kkt_solve.py",
    "flash_qla/ops/gated_delta_rule/chunk/blackwell/prepare_h.py",
    "flash_qla/utils/math.py",
    "veomni/ops/kernels/dsa/vendor/tilelang_sparse_mla.py",
    "veomni/ops/kernels/dsa/indexer/deepseek_v41/tilelang.py",
    "veomni/ops/kernels/dsa/vendor/tilelang_indexer_bwd.py",
    "veomni/ops/kernels/mhc/vendor/triton_mhc.py",
)

_FLA_STUB_MODULES = (
    "fla/modules/fused_norm_gate.py",
    "fla/modules/l2norm.py",
    "fla/ops/gated_delta_rule/chunk.py",
    "fla/ops/gated_delta_rule/chunk_fwd.py",
    "fla/ops/gated_delta_rule/gate.py",
    "fla/ops/gated_delta_rule/wy_fast.py",
    "fla/ops/gated_delta_rule/fused_recurrent.py",
    "fla/ops/common/chunk_delta_h.py",
    "fla/ops/common/chunk_o.py",
    "fla/ops/common/gate.py",
    "fla/ops/utils/cumsum.py",
)


def repo_src() -> Path | None:
    """Return the `src/` root of `invariant_kernel` if importable."""
    spec = importlib.util.find_spec("invariant_kernel")
    return Path(spec.origin).parents[1] if spec and spec.origin else None


def stub_site(tmp_path: Path) -> Path:
    """Minimal site-packages stub covering torch/triton/SonicMoE/QuACK."""
    site = tmp_path / "site"
    for rel in (
        "torch/__init__.py",
        "triton/__init__.py",
        "sonicmoe/functional/__init__.py",
        "sonicmoe/functional/triton_kernels/__init__.py",
        "sonicmoe/functional/forward.py",
        "sonicmoe/functional/backward.py",
        "sonicmoe/functional/reduction_over_k_gather.py",
        "sonicmoe/enums.py",
        "quack/gemm_interface.py",
        "quack/autotuner.py",
    ):
        p = site / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# stub {rel}\n")
    return site


def stub_full_site_and_fla(tmp_path: Path, monkeypatch=None) -> tuple[Path, Path]:
    """Deterministic site-packages + FLA tree so every Qwen3.5/Gemma4/Qwen3.8 provider pin resolves offline."""
    site = tmp_path / "site-packages"
    fla = tmp_path / "fla-source"
    for rel in _FULL_STUB_MODULES:
        p = site / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# stub {rel}\n")
    for rel in _FLA_STUB_MODULES:
        p = fla / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# stub fla {rel}\n")
    if monkeypatch is not None:
        monkeypatch.setenv("KBENCH_FLA_SOURCE", str(fla))
        monkeypatch.setattr(manifests, "site_packages", lambda _python: site)
    return site, fla


def dry_run_host(*, revision: str = "deadbeef", now: float = 1000.0, smi=None) -> campaign.Host:
    """Read-only `campaign.Host` that refuses execution (for dry-run tests)."""
    return campaign.Host(
        execute=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("dry_run must not execute")),
        smi=(lambda: {0: []}) if smi is None else smi,
        run_command=lambda *_a, **_kw: (0, ""),
        sleep=lambda _s: None,
        now=lambda: now,
        revision=lambda _repo: revision,
    )


def dry_run_args(config: str | Path, **overrides) -> types.SimpleNamespace:
    """Default `campaign_main` namespace for dry-run tests."""
    defaults = {
        "config": str(config),
        "family": None,
        "gpus": None,
        "tier": None,
        "dry_run": True,
        "report_only": False,
        "report_output": None,
        "controls_only": False,
        "accept_pin_changes": False,
    }
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


def assert_no_module_level_imports(files, forbidden_roots: tuple[str, ...]):
    """Assert none of the given files import any of `forbidden_roots` at module top level."""
    for path in files:
        tree = ast.parse(Path(path).read_text())
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for root in forbidden_roots:
                        assert alias.name != root and not alias.name.startswith(root + "."), (path, alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for root in forbidden_roots:
                    assert mod != root and not mod.startswith(root + "."), (path, mod)


camp = campaign


def manifest():
    m = template("rms_norm")
    m["measurement"].update(rounds=4, samples=3, warmup=3, bootstrap_draws=200, invocations_per_sample=1)
    return m


def sizes(case, provider):
    return [math.prod(o["shape"]) * DTYPE_BYTES[o["dtype"]] for o in expected_outputs(case, provider)]


def receipt(m, arm, i, tmp_path, *, saved=True):
    output = tmp_path / f"{i}-{arm}.pt"
    output.write_bytes(b"test output")
    k = m["measurement"]["invocations_per_sample"]
    extra = ({"output_path": str(output), "output_sha256": sha256(output), "output_validation": "saved_for_fidelity"}
             if i == 0 and saved else
             {"output_validation": "digest_only" if i else "output_budget_exceeded"})
    return {**extra, "output_digest": ("c" if arm == "candidate" else "b") * 64,
            "schema_version": 1, "status": "measured", "manifest_sha256": digest(m), "arm": arm, "round": i,
            "stage": "complete", "case": m["case"], "scope": "CPU fixture", "route": {}, "loaded_sources": {},
            "cache_policy": "cold_l2", "input_sha256": "1" * 64, "output_contract": expected_outputs(m["case"], m["arms"][arm]["provider"]),
            "verified_files": m["arms"][arm]["files"], "provider_file": next(iter(m["arms"][arm]["files"])),
            "runtime": {k: "same" for k in ("python", "versions", "torch_path", "torch_sha256", "cuda", "device", "capability", "visible_devices")},
            "measurement": {"samples_ms": [2. if arm == "candidate" else 1.] * 3,
                            "invocations_per_sample": k, "graph_exact_required": arm == "candidate",
                            "timing_scope": "test", "memory": {k: 0 for k in
                                ("pre_capture_allocated", "capture_peak_allocated", "post_capture_allocated", "reserved_bytes", "scope")},
                            "kernel_names": [arm], "changed_input_graph": [{"exact": True, "equal": n, "total": n}
                                for n in sizes(m["case"], m["arms"][arm]["provider"])],
                            "cache": {"policy": "cold_l2", "flush_bytes": 200, "l2_bytes": 100}}}


def qwen_manifest(mode="F_inference", instance="hidden", provider="qwen35_rms", phase="prefill", length=1024,
                  concurrency=1, control="none"):
    m = manifest()
    m["case"] = {**template("rms_norm", mode=mode, instance=instance)["case"], "phase": phase,
                 "length": length, "concurrency": concurrency}
    m["arms"]["candidate"]["provider"] = provider
    m["arms"]["baseline"]["provider"] = {"none": "liger_rms", "aa": provider, "known_2x": provider + "_twice"}[control]
    if control != "none":
        m["control"] = control
    return m
