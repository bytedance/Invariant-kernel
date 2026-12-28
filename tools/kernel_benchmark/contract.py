# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Portable workloads, strict manifests, resource lower bounds, atomic receipts."""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from . import registry

PREFILL_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 163840, 196608, 262144, 327680, 393216, 458752, 524288)
# vLLM CUDA-graph capture sizes <= 512 (decode batches are padded to one of these); also vLLM benchmark_moe batch sizes.
CONCURRENCIES = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512)
# Decode follows the vLLM kernel-benchmark convention: hot L2 (no eviction sweep). Cold-L2 graph difference is
# nonlinear at ~2 us (known-2x read 0.5605); hot reads 0.5002. MoE decode still rotates weight copies, so expert
# weights are not re-hit across calls (vLLM's benchmark varies routing per iteration for the same effect).
DECODE_CACHE_POLICY = "hot"
MOE_DECODE_INPUT_COPIES = 16
KV_LENGTHS = registry.KV_LENGTHS            # the inherited axis; one model's own comes from `registry.axes(model)`
# ---- tiers. `full` is the whole axis and the only tier a result may be cited at; `fast` is the single-process
# L0 development sweep across representative points plus shared power-of-two length milestones. Every fast tuple
# is pinned here, in one place, and a test asserts it against `fast_subset` of its full axis, so changing an axis
# cannot silently move the representative set. Two properties are what make the tier safe rather than merely shorter:
#   - every fast `cell_id` is one the full matrix also requires, so a fast run is a strict subset of the
#     full matrix and can never invent a cell that no claim would ever cover;
#   - fast keeps each axis's minimum, which is the representative point a whole-axis `not_applicable`
#     declaration uses, so whole-axis declarations are identical at both tiers.
# A per-point declaration (a resource ceiling, MoE's single-call cap) exists only at the points that are
# actually visited, so the fast tier carries fewer of them. That is not a gap: coverage derives the
# required cells from the full axis, never from a run.
TIERS = ("fast", "full")
FAST_PREFILL_LENGTHS = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 327680, 393216, 524288)  # subset of PREFILL_LENGTHS
# Decode kernel cells execute in microseconds; `--tier fast` runs the full 16-point decode concurrency ladder (1..512).
FAST_CONCURRENCIES = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512)  # full decode concurrency axis
FAST_KV_LENGTHS = (512, 4096, 8192, 16384, 32768, 65536, 131072, 262144)                # subset of the inherited KV axis
FAST_MOE_PREFILL_LENGTHS = (1024, 4096, 8192, 16384, 32768, 65536, 98304)               # subset of MOE_PREFILL_LENGTHS (its cap excludes >=131072)
PROVIDERS = {"gemma_rms", "liger_rms", "quack_rms",
             "gemma_rms_twice",
             "gemma4_fused_add_norm", "gemma4_fused_add_norm_twice", "liger_add_norm", "quack_add_norm",
             "gemma4_swa", "gemma4_swa_twice",
             "flashinfer_swa_prefill", "flashinfer_swa_decode", "flex_swa", "cudnn_swa",
             "gemma4_moe", "gemma4_moe_twice", "flashinfer_cutlass_moe",
             "gemma4_linear", "gemma4_linear_twice",
             "gemma4_selected_head", "gemma4_selected_head_twice", "liger_fused_ce", "quack_fused_ce",
             "gemma4_gated_gelu", "gemma4_gated_gelu_twice", "liger_geglu",
             "gemma4_rope", "gemma4_rope_twice", "liger_rope", "quack_rope",
             "gemma4_moe_route", "gemma4_moe_route_twice", "torch_gemma4_route", "quack_topk",
             "gemma4_attention", "gemma4_attention_twice",
             "flashinfer_gemma4_prefill", "flashinfer_gemma4_decode", "sdpa_gemma4_attn",
             "qwen35_rms", "qwen35_rms_twice",
             "qwen35_moe", "qwen35_moe_twice", "sonic_moe", "sonic_moe_public", "trtllm_moe",
             "qwen35_linear", "qwen35_linear_twice", "cublas_linear",
             "qwen35_gdn", "qwen35_gdn_pool", "qwen35_gdn_eagerbwd", "qwen35_gdn_twice", "qwen35_gdn_pool_twice",
             "qwen35_gdn_eagerbwd_twice", "fla_gdn", "vllm_gdn", "flash_qla_gdn",
             "qwen35_attention", "qwen35_attention_twice", "fa4_gated_attention", "flashinfer_decode_gated", "fa4_decode_gated",
             "qwen38_rms", "qwen38_rms_twice",
             "qwen38_linear", "qwen38_linear_twice",
             "qwen38_o_proj", "qwen38_o_proj_twice",
             "qwen38_gr", "qwen38_gr_twice", "pytorch_gr", "quack_hc_norm",
             "qwen38_moe", "qwen38_moe_twice",
             "qwen38_gdn", "qwen38_gdn_twice",
             "qwen38_qsa", "qwen38_qsa_twice", "flex_qsa", "flashinfer_qsa_decode",
             "qwen38_selected_head", "qwen38_selected_head_twice",
             "qwen38_route", "qwen38_route_twice", "torch_qwen38_route", "vllm_route",
             "qwen38_qk_gate", "qwen38_qk_gate_twice", "torch_qwen38_qk_gate",
             "glm5_rms", "glm5_rms_twice",
             "glm5_selected_head", "glm5_selected_head_twice",
             "inkling2_rms", "inkling2_rms_twice",
             "dsv41_rms", "dsv41_rms_twice",
             "dsv41_selected_head", "dsv41_selected_head_twice",
             "dsv41_sparse_mqa", "dsv41_sparse_mqa_twice", "veomni_tilelang_sparse_mqa",
             "dsv41_indexer", "dsv41_indexer_twice", "veomni_tilelang_indexer",
             "dsv41_mhc", "dsv41_mhc_twice", "veomni_triton_mhc",
             "dsv41_engram", "dsv41_engram_twice", "torch_dsv41_engram",
             "dsv41_rope", "dsv41_rope_twice", "torch_dsv41_rope",
             "dsv41_route", "dsv41_route_twice", "torch_dsv41_route",
             "dsv41_fp8_moe", "dsv41_fp8_moe_twice", "dsv41_fp8_moe_unclamped"}
MODES = ("F_inference", "F_training", "B", "F+B")
TRAINING_MODES = ("F_training", "B", "F+B")      # training only: no decode phase
OUTPUT_NAMES = {"F_inference": ("y",), "F_training": ("y",), "B": ("dx", "dw"), "F+B": ("y", "dx", "dw")}
# Routed-MoE outputs: dW13/dW2 are the expert-weight gradients, droute the route-weight gradient [T, 8].
MOE_OUTPUT_NAMES = {"F_inference": ("y",), "F_training": ("y",), "B": ("dx", "dw13", "dw2", "droute"),
                    "F+B": ("y", "dx", "dw13", "dw2", "droute")}
# Qwen3.5 routed-MoE family: candidate = invariant CuTe expert path, baselines = SonicMoE (two separate variants).
QWEN35_MOE_CANDIDATE = "qwen35_moe"
MOE_BASELINES = ("sonic_moe", "sonic_moe_public")      # fixed-K composition (primary) / public moe_general_routing_inputs
MOE_INFER_BASELINES = (*MOE_BASELINES, "trtllm_moe")   # F_inference adds FlashInfer TRTLLM BF16 MoE (vLLM 0.32 baseline)
MOE_BASELINE_SLUG = {"sonic_moe": "sonic", "sonic_moe_public": "sonicpub",
                     "trtllm_moe": "trtllm",
                     "flashinfer_cutlass_moe": "ficutlass", "qwen35_moe": "self", "gemma4_moe": "self",
                     "qwen38_moe": "self",
                     "dsv41_fp8_moe": "self", "dsv41_fp8_moe_unclamped": "unclamped"}   # self: harness controls
ROUTINGS = ("uniform", "skewed")
MOE_PREFILL_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 98304)
MOE_NOT_APPLICABLE_LENGTHS = (131072, 163840, 196608, 262144, 327680, 393216, 458752, 524288)
MOE_CALL_CAP = 131071                                   # (2**31 - 1) // (8 * 2048): candidate structural single-call cap
MOE_NOT_APPLICABLE_REASON = "candidate single-call cap 131071 tokens; rollout max_num_batched_tokens <= 64K; TODO"
MOE_ZIPF_EXPONENT = 1.0
# Route-weight gradient dtype is native per provider (candidate BF16 kernel output; SonicMoE FP32 `ds`).
DROUTE_DTYPE = {"qwen35_moe": "torch.bfloat16", "qwen38_moe": "torch.bfloat16", "gemma4_moe": "torch.float32",
                "sonic_moe": "torch.float32", "sonic_moe_public": "torch.float32",
                "trtllm_moe": "torch.float32",
                "flashinfer_cutlass_moe": "torch.float32",
                "dsv41_fp8_moe": "torch.float32", "dsv41_fp8_moe_unclamped": "torch.float32"}
QWEN35_RMS_CANDIDATES = registry.ENTRIES[("rms_norm", "qwen35")]["candidates"]   # per mode; see the registry entry
BACKWARD_VARIANT = {"qwen35_rms": "default"}
# Native dW dtype per provider (training master weight is FP32; Liger and QuACK keep W.dtype). Fidelity is
# compared in FP32 when arms differ; each arm is checked against its own declared dtype.
QUACK_RMS_BASELINE = "quack_rms"
RMS_BASELINES = ("liger_rms", QUACK_RMS_BASELINE)
DW_DTYPE = {"qwen35_rms": "torch.float32",
            "qwen38_rms": "torch.float32", "gemma_rms": "torch.float32",
            "glm5_rms": "torch.float32",
            "inkling2_rms": "torch.float32",
            "dsv41_rms": "torch.float32",
            "liger_rms": "torch.float32", QUACK_RMS_BASELINE: "torch.float32"}
RESOURCE_REVIEW_BYTES = 150 << 30
# What a lower bound never covers. Families with their own workspaces name them in `registry.ENTRIES`.
RESOURCE_CAVEAT = "workspace; SWA uses full physical KV capacity"
MOE_ROTATION_BYTES = 12 << 30       # weights are 1.5 GiB (BF16) / 3 GiB (FP32 masters); rotate several copies per process
# Sourced per-model instance tables (every call-site citation they carry) live in `registry`, keyed by
# (family, model); these names are the Qwen3.5 views of them. `QWEN35_SHAPES` already carries the four
# HEADS-layout q/k instances (registry merges them: one family, one instance set).
QWEN35_SHAPES = registry.QWEN35_SHAPES
QWEN35_MOE_SHAPES = registry.QWEN35_MOE_SHAPES
LEAF_FAMILIES = registry.LEAF_FAMILIES
CONTROLS = ("none", "aa", "known_2x")
STATUSES = {"running", "measured", "unsupported", "failed", "oom", "timeout", "budget_exceeded", "gpu_contended"}
SWA_SATURATION_KV = (8192, 131072)


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def case_rows(case):
    """Logical RMSNorm rows M = concurrency x length x rows-per-token."""
    return case["concurrency"] * case["length"] * case.get("rows_per_token", 1)


def rms_output_names(case):
    names = OUTPUT_NAMES[case.get("mode", "F_inference")]
    shape = registry.shapes(registry.entry("rms_norm", case.get("model", "qwen35"))).get(case.get("instance"))
    return tuple(n for n in names if n != "dw") if shape and shape.get("weightless") else names


def moe_output_names(case):
    return MOE_OUTPUT_NAMES[case.get("mode", "F_inference")]


def output_names(case):
    """Declared output names, per the cell's (family, model) entry."""
    hook = registry.hook(registry.entry(case["family"], case.get("model")), "output_names")
    if hook is None:
        raise ValueError(f"no output_names hook registered for {case['family']}/{case.get('model')}")
    return hook(case)


def fidelity_thresholds(case, fidelity):
    """Per-output {mae, cosine}. Precedence: `output_mae`/`output_cosine` (by output name), `dw_mae` for the summed
    RMSNorm weight gradient, then the global `mae`/`cosine`."""
    mae_by, cos_by = fidelity.get("output_mae", {}), fidelity.get("output_cosine", {})
    return [{"mae": mae_by.get(n, fidelity["dw_mae"] if n == "dw" and "dw_mae" in fidelity else fidelity["mae"]),
             "cosine": cos_by.get(n, fidelity["cosine"])} for n in output_names(case)]


def moe_fidelity(tokens, mode):
    """Declared routed-MoE tolerances (calibrated on SM100 BF16 SonicMoE pilot; see runbook).

    Inputs are x ~ N(0,1), W13 std 2048^-1/2, W2 std 512^-1/2, so mean|y| ~ 0.24, mean|dx| ~ 0.2, mean|droute| ~ 16.
    The arms round differently by design (candidate: BF16 activation and BF16 weighted route before the FP32 fold;
    SonicMoE: BF16 y once; observed forward MAE ~8.4e-4..1.025e-3, cos >= 0.999987). Tolerances bound expected
    cross-arm BF16 rounding noise. dW13/dW2 sum ~tokens*8/256 rows per expert, so their MAE limit grows with
    sqrt(rows per expert) like the RMSNorm `dw_mae` rule.
    """
    fidelity = {"mae": 2e-3, "cosine": 0.9999}
    if mode in ("B", "F+B"):
        scale = math.sqrt(tokens * 8 / 256)
        fidelity["output_mae"] = {"dx": 2e-3, "dw13": 5e-3 * scale, "dw2": 2e-3 * scale, "droute": 0.1}
        fidelity["output_cosine"] = {"dw13": 0.999, "dw2": 0.999}
    return fidelity


def positive(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label}: expected a positive integer")


@functools.lru_cache(maxsize=None)
def _load_schema(filename):
    return json.loads(Path(__file__).with_name(filename).read_text())


@functools.lru_cache(maxsize=None)
def _compiled_regex(pattern):
    return re.compile(pattern)


def _schema_check(value, schema, path="manifest"):
    """Validate the small JSON Schema vocabulary used by our checked-in schema.

    No new runtime dependency is needed. External JSON Schema validators can
    consume the same file. Unknown vocabulary must be added here deliberately.
    """
    kind = schema.get("type")
    valid = {"object": lambda: isinstance(value, dict), "array": lambda: isinstance(value, list),
             "string": lambda: isinstance(value, str),
             "integer": lambda: type(value) is int,
             "number": lambda: type(value) in (int, float) and math.isfinite(value)}
    if kind and not valid[kind]():
        raise ValueError(f"{path}: expected {kind}")
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        raise ValueError(f"{path}: incorrect constant")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: unsupported value {value!r}")
    for key, comparison in (("minimum", lambda x, y: x >= y), ("maximum", lambda x, y: x <= y),
                            ("exclusiveMinimum", lambda x, y: x > y), ("exclusiveMaximum", lambda x, y: x < y)):
        if key in schema and not comparison(value, schema[key]):
            raise ValueError(f"{path}: fails {key}")
    if kind == "string":
        if len(value) < schema.get("minLength", 0) or (
            "pattern" in schema and not _compiled_regex(schema["pattern"]).search(value)
        ):
            raise ValueError(f"{path}: invalid string")
    if kind == "array":
        if len(value) < schema.get("minItems", 0):
            raise ValueError(f"{path}: insufficient array entries")
        for i, item in enumerate(value):
            _schema_check(item, schema.get("items", {}), f"{path}[{i}]")
    if kind == "object" or (kind is None and isinstance(value, dict)):
        if set(schema.get("required", [])) - value.keys() or len(value) < schema.get("minProperties", 0):
            raise ValueError(f"{path}: missing required fields")
        properties = schema.get("properties", {})
        for key, item in value.items():
            if "propertyNames" in schema:
                _schema_check(key, {"type": "string", **schema["propertyNames"]}, path)
            rule = properties.get(key, schema.get("additionalProperties", {}))
            if rule is False:
                raise ValueError(f"{path}.{key}: unknown field")
            if isinstance(rule, dict):
                _schema_check(item, rule, f"{path}.{key}")
    if "if" in schema:
        try:
            _schema_check(value, schema["if"], path)
        except ValueError:
            pass
        else:
            _schema_check(value, schema.get("then", {}), path)


# --------------------------------------------------------------------------- per-entry manifest checks
def no_training_decode(c):
    if c["mode"] in TRAINING_MODES and c["phase"] != "prefill":
        raise ValueError(f"{c['mode']} is a training mode: no decode phase")


def validate_rms_case(c, m=None):
    """Instance/width/rows-per-token of an RMSNorm case against its model's table (any model)."""
    e = registry.entry("rms_norm", c["model"])
    shape = registry.shapes(e).get(c.get("instance"))
    if shape is None or (c["width"], c.get("rows_per_token")) != (shape["width"], shape["rows_per_token"]):
        raise ValueError(f"{c['model']} RMSNorm instance/width/rows_per_token must match {e['shape_label']}")
    if c["mode"] not in shape.get("modes", MODES):
        raise ValueError(f"rms_norm/{c['instance']}: mode {c['mode']} is not_applicable ({shape['na'][c['mode']]})")
    no_training_decode(c)


def rms_candidate_of(c, m):
    candidate = m["arms"]["candidate"]["provider"]
    candidates = registry.entry("rms_norm", c["model"]).get("candidates")
    allowed = candidates[c["mode"]] if candidates is not None else QWEN35_RMS_CANDIDATES[c["mode"]]
    if candidate not in allowed:
        raise ValueError(f"candidate provider {candidate!r} is not valid for mode {c['mode']}")
    return candidate


def rms_baseline_of(c, m):
    """RMSNorm baselines: Liger-Kernel (default) or Dao-AILab QuACK (`quack.rmsnorm`)."""
    del c
    provider = m["arms"]["baseline"]["provider"]
    return provider if provider in RMS_BASELINES else None


def validate_moe_case(c, m=None):
    if c.get("instance") != "routed" or c["width"] != QWEN35_MOE_SHAPES["routed"]["width"] or "rows_per_token" in c:
        raise ValueError("qwen35 routed-MoE instance/width must match QWEN35_MOE_SHAPES")
    if c.get("routing") not in ROUTINGS:
        raise ValueError(f"routing must be one of {ROUTINGS}")
    if c["length"] * c["concurrency"] > MOE_CALL_CAP:
        raise ValueError(f"routed MoE call exceeds the candidate single-call cap of {MOE_CALL_CAP} tokens "
                         "(declared not_applicable in the matrix; no manifest exists)")
    no_training_decode(c)


def moe_candidate_of(c, m):
    candidate = m["arms"]["candidate"]["provider"]
    if candidate != QWEN35_MOE_CANDIDATE:
        raise ValueError(f"candidate provider {candidate!r} is not valid for the routed-MoE family")
    return candidate


def moe_baseline_of(c, m):
    """SonicMoE variants apply to all modes; trtllm_moe applies to F_inference only."""
    provider = m["arms"]["baseline"]["provider"]
    allowed = MOE_INFER_BASELINES if c.get("mode") == "F_inference" else MOE_BASELINES
    return provider if provider in allowed else None


def _manifest_candidate(c, m):
    return m["arms"]["candidate"]["provider"]


def validate_record(record):
    _schema_check(record, _load_schema("record.schema.json"), "record")
    return record


def validate_manifest(m):
    _schema_check(m, _load_schema("manifest.schema.json"))
    if m.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    c, t = m["case"], m["measurement"]
    for k in ("length", "concurrency"):
        positive(c[k], k)
    if c["phase"] not in ("prefill", "decode"):
        raise ValueError("invalid phase")
    if c["phase"] == "prefill" and c["concurrency"] != 1:
        raise ValueError("prefill is one logical sequence, B=1")
    if c["phase"] == "decode" and c["length"] != 1:
        raise ValueError("decode has one query per request")
    e = registry.entry(c["family"], c["model"])     # an unregistered (family, model) is rejected here, not inferred
    check = registry.hook(e, "validate_case")
    if check is not None:
        check(c, m)
    if c["priority"] not in ("P0", "P1", "P2"):
        raise ValueError("invalid priority")
    if t["cache_policy"] not in ("cold_l2", "hot"):
        raise ValueError("cache_policy must be cold_l2 or hot")
    for k in ("rounds", "samples", "warmup", "timeout_s", "bootstrap_draws"):
        positive(t[k], k)
    if t["rounds"] < 4 or t["samples"] < 3 or t["warmup"] < 3:
        raise ValueError("need >=4 process pairs, >=3 samples and >=3 exact-shape warmups")
    for k in ("cv_limit", "drift_limit"):
        if not math.isfinite(t[k]) or not 0 < t[k] < 1:
            raise ValueError(f"invalid {k}")
    if t.get("flush_bytes", 0) < 0 or t.get("l2_bytes", 0) < 0:
        raise ValueError("cache sizes cannot be negative")
    if m["comparison"] not in ("same_runtime", "cross_runtime"):
        raise ValueError("invalid runtime comparison")
    f = m["fidelity"]
    if not math.isfinite(f["mae"]) or f["mae"] < 0 or not math.isfinite(f["cosine"]) or not -1 <= f["cosine"] <= 1:
        raise ValueError("declare finite MAE and cosine tolerances before measurement")
    if "dw_mae" in f and (not math.isfinite(f["dw_mae"]) or f["dw_mae"] < 0):
        raise ValueError("dw_mae must be finite and non-negative")
    for key, low, high in (("output_mae", 0, math.inf), ("output_cosine", -1, 1)):
        for name, value in f.get(key, {}).items():
            if name not in output_names(c) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"fidelity.{key}.{name}: unknown output or non-finite/out-of-range value")
    # The candidate the manifest is checked against (a family may pin it, validate it, or accept the manifest's),
    # and the baseline a control-free run must declare. Both are entry properties.
    candidate = registry.hook(e, "candidate_of", _manifest_candidate)(c, m)
    control = m.get("control", "none")
    if control not in CONTROLS:
        raise ValueError("invalid control")
    # Harness self-checks reuse the candidate kernel in both arms; they are never
    # an OSS comparison. known_2x expects candidate/baseline close to 0.5.
    default_baseline = registry.hook(e, "baseline_of", registry.declared_baseline)(c, m)
    expected = {"none": (candidate, default_baseline),
                "aa": (candidate, candidate), "known_2x": (candidate, candidate + "_twice")}[control]
    if control != "none" and m["comparison"] != "same_runtime":
        raise ValueError("harness controls must be same_runtime")
    for arm, provider in zip(("candidate", "baseline"), expected):
        a = m["arms"][arm]
        if a["provider"] != provider or not a["python"] or not a["revision"]:
            raise ValueError(f"{arm}: provider, interpreter and immutable revision required")
        if not a["files"]:
            raise ValueError(f"{arm}: pin provider and runtime source files before running")
        for p, h in a["files"].items():
            if not Path(p).is_absolute() or len(h) != 64 or any(v not in "0123456789abcdef" for v in h):
                raise ValueError(f"{arm}: expected absolute path and SHA256")
    if m["comparison"] == "same_runtime":
        a, b = m["arms"]["candidate"], m["arms"]["baseline"]
        if Path(a["python"]).absolute() != Path(b["python"]).absolute():
            raise ValueError("same_runtime requires the same interpreter path")
    for k in ("max_output_bytes", "workspace_limit_bytes"):
        positive(m[k], k)
    k = t.get("invocations_per_sample", "auto")
    if k != "auto":
        positive(k, "invocations_per_sample")
        if k > 4000:
            raise ValueError("invocations_per_sample must be at most 4000")
    if not math.isfinite(t.get("target_sample_ms", 10.0)) or t.get("target_sample_ms", 10.0) <= 0:
        raise ValueError("target_sample_ms must be positive")
    if "artifact_dir" in m and not Path(m["artifact_dir"]).is_absolute():
        raise ValueError("artifact_dir must be an absolute local-disk path")
    if type(m["seed"]) is not int:
        raise ValueError("seed must be an integer")
    return m


def verify_files(files):
    actual = {p: sha256(p) for p in files}
    if actual != files:
        raise ValueError("pinned source/runtime file hash mismatch")
    return actual


def process_schedule(rounds):
    """AB then BA, fresh processes, never simultaneous resident arm weights."""
    positive(rounds, "rounds")
    return [(i, arm) for i in range(rounds) for arm in
            (("candidate", "baseline") if i % 2 == 0 else ("baseline", "candidate"))]


def rounds_for(rows):
    """Plan rule: sub-10-us cells are bimodal per process, so M <= 2048 rows gets 16 pairs, else 6."""
    return 16 if rows <= 2048 else 6


_MODE_SLUG = {"F_inference": "finf", "F_training": "ftrain", "B": "b", "F+B": "fb"}


def cell_id(cell):
    """Stable file/cell name for an RMSNorm cell (hyphen-safe; F+B -> fb). The model is the first field."""
    axis = cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
    # The backward-variant suffix exists only where a model has more than one backward candidate (Qwen3.5).
    variant = BACKWARD_VARIANT.get(cell["candidate"]) if cell["mode"] in ("B", "F+B") else None
    suffix = f"-{variant}bwd" if variant else ""
    head = f"{cell['model']}-rms-{cell['instance']}-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
    if cell.get("support") == "not_applicable":
        return head + suffix + "-na"
    base_suffix = "-quack" if cell.get("baseline") == QUACK_RMS_BASELINE else ""
    return head + suffix + base_suffix


def model_rms_cells(model, *, phase, mode=None, lengths=None, concurrencies=CONCURRENCIES, baselines=None):
    """Required RMSNorm cells of one model: per instance, mode, backward candidate and baseline.

    F_inference: prefill (B=1, M = L x rows/token) and decode (M = concurrency x rows/token).
    F_training, B, F+B: prefill only; decode for them is a contract error, not an empty set. An (instance, mode)
    that cannot exist is ONE explicit declaration (support=not_applicable, `axis`="all"), never silently absent.
    """
    e = registry.entry("rms_norm", model)
    candidates = e.get("candidates") or {md: (e["candidate"],) for md in MODES}
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    if baselines is not None and set(baselines) - set(RMS_BASELINES):
        raise ValueError(f"unknown rms_norm baseline {baselines!r}")
    active_baselines = (
        (e["baseline"],)
        if baselines is None
        else tuple(b for b in RMS_BASELINES if b in baselines)
    )
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
    for name, shape in registry.shapes(e).items():
        for md in modes:
            base = {"family": "rms_norm", "model": model, "phase": phase, "mode": md, "instance": name,
                    "width": shape["width"], "rows_per_token": shape["rows_per_token"], "kv_length": None,
                    "window": None, "priority": e["priority"], "baseline": e["baseline"]}
            if md not in shape.get("modes", MODES):       # an instance that exists in one regime only
                n, b = (PREFILL_LENGTHS[0], 1) if phase == "prefill" else (1, 1)
                rows = n * b * shape["rows_per_token"]
                cell = {**base, "candidate": candidates[md][0], "length": n, "concurrency": b, "rows": rows,
                        "rounds": rounds_for(rows), "support": "not_applicable", "reason": shape["na"][md],
                        "resource_review": False, "axis": "all"}
                cell["cell_id"] = cell_id(cell)
                yield cell
                continue
            for candidate in candidates[md]:
                for b_prov in active_baselines:
                    for n, b in ([(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]):
                        positive(n, "length"); positive(b, "concurrency")
                        cell = {**base, "baseline": b_prov, "length": n, "concurrency": b, "candidate": candidate,
                                "support": "runtime_probe_required"}
                        cell["rows"] = case_rows(cell)
                        cell["rounds"] = rounds_for(cell["rows"])
                        cell["cell_id"] = cell_id(cell)
                        cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > RESOURCE_REVIEW_BYTES
                        yield cell


def qwen35_rms_cells(**kw):
    return model_rms_cells("qwen35", **kw)


def moe_cell_id(cell):
    """Stable name of a routed-MoE cell: ...-<routing>-<sonic|sonicpub>; not_applicable declarations end in -na."""
    axis = cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
    head = f"qwen35-moe-routed-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
    if cell.get("support") == "not_applicable":
        return f"{head}-na"
    return f"{head}-{cell['routing']}-{MOE_BASELINE_SLUG[cell['baseline']]}"


def qwen35_moe_cells(*, phase, mode=None, lengths=None, concurrencies=CONCURRENCIES,
                     routings=ROUTINGS, baselines=None):
    """Routed-MoE cells: per mode, shape, routing distribution and SonicMoE variant.

    F_inference: prefill (B=1, M = tokens) and decode (M = concurrency). F_training/B/F+B: prefill only.
    A prefill length above the candidate's single-call cap is ONE declaration per mode (support=not_applicable,
    no routing/baseline): it is covered by declaration, never silently dropped, and never gets a manifest.
    """
    baselines = MOE_BASELINES if baselines is None else tuple(baselines)
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    if set(routings) - set(ROUTINGS) or set(baselines) - set(MOE_INFER_BASELINES):
        raise ValueError("unknown routing or baseline")
    if mode in TRAINING_MODES and "trtllm_moe" in baselines:
        raise ValueError("trtllm_moe only supports F_inference")
    lengths = (*MOE_PREFILL_LENGTHS, *MOE_NOT_APPLICABLE_LENGTHS) if lengths is None else lengths
    modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
    for md in modes:
        for n, b in ([(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]):
            positive(n, "length"); positive(b, "concurrency")
            base = {"family": "moe", "model": "qwen35", "phase": phase, "mode": md, "instance": "routed",
                    "width": QWEN35_MOE_SHAPES["routed"]["width"], "length": n, "concurrency": b, "kv_length": None,
                    "window": None, "priority": "P0", "candidate": QWEN35_MOE_CANDIDATE, "rows": n * b,
                    "rounds": rounds_for(n * b)}
            if n * b > MOE_CALL_CAP:
                cell = {**base, "routing": None, "baseline": None, "support": "not_applicable",
                        "reason": MOE_NOT_APPLICABLE_REASON, "resource_review": False}
                cell["cell_id"] = moe_cell_id(cell)
                yield cell
                continue
            for routing in routings:
                for baseline in baselines:
                    if baseline == "trtllm_moe" and md != "F_inference":
                        continue
                    cell = {**base, "routing": routing, "baseline": baseline, "support": "runtime_probe_required"}
                    cell["cell_id"] = moe_cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > RESOURCE_REVIEW_BYTES
                    yield cell


_FAST_MILESTONES = frozenset({4096, 8192, 16384, 32768, 65536, 131072, 262144, 327680, 393216})


def fast_subset(values):
    """The representative L0 subset: min, geometric middle, max, plus shared length milestones.

    Derived rather than listed per axis, so the subset property and the kept minimum hold for any axis a
    family restricts, and so a changed axis produces a changed representative set instead of a stale one.
    """
    vs = sorted(set(values))
    if len(vs) <= 3:
        return tuple(vs)
    target = (math.log(vs[0]) + math.log(vs[-1])) / 2
    mid = min(vs, key=lambda v: abs(math.log(v) - target))
    return tuple(sorted({vs[0], mid, vs[-1]} | (set(vs) & _FAST_MILESTONES)))


def tier_axes(family, *, model=None, tier="full"):
    """The length, concurrency and KV axes one (family, model) runs at `tier`.

    Lengths and concurrencies are protocol -- the plan's prefill buckets and the vLLM capture sizes -- which a
    family may restrict structurally (MoE's single-call cap). The KV axis is a property of the model, so it
    comes from `registry.axes` and not from a process-wide tuple: adding a model with a different context
    length must not change another model's matrix.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r} (expected one of {TIERS})")
    e = registry.entry(family, model)
    moe_lengths = MOE_PREFILL_LENGTHS[:-1] if e["model"] == "qwen38" else MOE_PREFILL_LENGTHS
    full = {"lengths": moe_lengths if e["family"] == "moe" else PREFILL_LENGTHS,
            "concurrencies": CONCURRENCIES, "kv_lengths": registry.axes(e["model"])["kv_lengths"]}
    if tier == "full":
        return full
    return {
        "lengths": fast_subset(full["lengths"]),
        "concurrencies": FAST_CONCURRENCIES,
        "kv_lengths": fast_subset(full["kv_lengths"]),
    }


def matrix(family, *, phase, tier="full", lengths=None, concurrencies=None,
           kv_lengths=None, window=1024, model=None, mode=None, routings=ROUTINGS, baselines=None):
    """Required cells of one (family, model), from its registry entry. No model is ever inferred from the family:
    `model=None` takes the family's declared default entry, and an unregistered pair is an error.

    `tier="fast"` narrows the axes to `tier_axes`; an explicit tuple overrides the tier on that axis. At the
    full tier `lengths=None` is forwarded as None, so a family that computes its own length axis (MoE's
    applicable set plus its `not_applicable` declarations) keeps doing exactly that.
    """
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    e = registry.entry(family, model)
    ax = tier_axes(family, model=model, tier=tier)
    axes = {"phase": phase, "mode": mode,
            "lengths": ax["lengths"] if lengths is None and tier == "fast" else lengths,
            "concurrencies": ax["concurrencies"] if concurrencies is None else concurrencies,
            "kv_lengths": ax["kv_lengths"] if kv_lengths is None else kv_lengths,
            "window": window, "routings": routings, "baselines": baselines}
    yield from registry.hook(e, "cells")(**{k: v for k, v in axes.items() if k in e["axes"]})


def swa_kv_lengths(window, kv_lengths=KV_LENGTHS):
    """Plan v3: below-window buckets, the window, just past it, then saturation checks.

    "Just past" is 2K, or 2 x window when the window is already >= 2K.
    """
    positive(window, "window")
    edge = 2048 if window < 2048 else 2 * window
    return sorted({kv for kv in kv_lengths if kv < window} | {window, edge, *SWA_SATURATION_KV})


def moe_resource_parts(cell, dims=None):
    t, mode = case_rows(cell), cell.get("mode", "F_inference")
    r, h = t * 8, QWEN35_MOE_SHAPES["routed"]["hidden"]
    weights = sum(math.prod(QWEN35_MOE_SHAPES["routed"][k]) for k in ("w13", "w2")) * 2   # BF16 wire weights
    # Union of both arms' per-call tensors (candidate routed_output / SonicMoE y are both R x H BF16).
    parts = {"x_out_ids_weights": 2 * t * h * 2 + t * 8 * 8, "weights_bf16": weights,
             "routed_or_y": r * h * 2, "activation": r * 512 * 2, "metadata": 3 * r * 4}
    if mode != "F_inference":
        parts["fp32_masters"] = 2 * weights
    if mode in ("F_training", "F+B"):
        parts["preact_h"] = r * 1024 * 2
    if mode in ("B", "F+B"):
        parts.update(dy=t * h * 2, dgrad_weights=weights, fc1=r * 1024 * 2, dfc1=r * 1024 * 2,
                     dx_sorted=r * h * 2, dweighted_weighted=2 * r * 512 * 2, droute=r * 4)
    return parts


def rms_resource_parts(cell, dims=None):
    rows = case_rows(cell)
    width = cell.get("width", (dims or {}).get("width", 2816))
    shape = registry.shapes(registry.entry("rms_norm", cell.get("model", "qwen35"))).get(cell.get("instance"))
    weightless = bool(shape and shape.get("weightless"))
    mode, act = cell.get("mode", "F_inference"), rows * width * 2
    if mode == "F_inference":
        parts = {"input_output_weight": (2 * rows * width + (0 if weightless else width)) * 2}
    else:   # FP32 master weight + BF16 wire copy; B/F+B add dY, dX, FP32 dW partials (rows/256 x width)
        parts = {"x" if weightless else "x_weight_master_wire": act + (0 if weightless else width * 6)}
        if mode in ("F_training", "F+B"):
            parts["y"] = act
        if mode in ("B", "F+B"):
            parts.update(dy=act, dx=act, rstd=rows * 4)
            if not weightless:
                parts["dw_partials"] = -(-rows // 256) * width * 4
    if cell.get("instance") in registry.RMS_HEADS_SHAPES:
        from .leaves import rms_heads_backing_bytes   # the physical packed buffer is larger than the logical rows read
        parts["packed_backing_buffer"] = rms_heads_backing_bytes(cell)
    return parts


def resource_estimate(cell, *, q_heads=16, kv_heads=2, head_dim=512, width=2816,
                      page_size=32, value_heads=32, state_dim=128):
    """Single invocation lower bound; no claim that unknown workspace fits. The per-family arithmetic is the
    `resource_parts` hook of the cell's (family, model) entry; a family without one declares nothing known."""
    dims = {"q_heads": q_heads, "kv_heads": kv_heads, "head_dim": head_dim, "width": width,
            "page_size": page_size, "value_heads": value_heads, "state_dim": state_dim}
    for x in (cell["concurrency"], cell["length"], *dims.values()):
        positive(x, "resource dimension")
    e = registry.entry(cell["family"], cell.get("model"))
    hook = registry.hook(e, "resource_parts")
    parts = hook(cell, dims) if hook is not None else {}
    return {"known_bytes": parts, "lower_bound_bytes": sum(parts.values()),
            "workspace_bytes": None, "graph_pool_bytes": None, "fits": "unknown",
            "caveat": "excludes validation copies, flush buffer, graph pool, " + e.get("resource_caveat", RESOURCE_CAVEAT)}
