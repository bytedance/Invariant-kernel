# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU checks of the shared in-run RL Gate 1 that blocks the optimizer update.

The comparison reads only VeRL's own batch keys, so every case here builds a
small CPU batch by hand. `verl` itself is absent from the CPU test extra, so
the wrapper tests stub `verl.utils.debug.metrics`, which is the one module
`install_rl_gate1_capture` touches.
"""
import hashlib
import json
import struct
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from invariant_kernel.integrations.verl.gate1 import (
    DEFAULT_TERMINAL_RECEIPT_FILENAME,
    GATE1_MODELS,
    Gate1Model,
    _write_gate1_artifact,
    default_terminal_receipt_path,
    extract_gate1_config_kwargs,
    get_rl_gate1_trajectory_state,
    install_rl_gate1_capture,
    resolve_model,
    validate_rl_terminal_receipt,
    write_rl_terminal_receipt,
)


ROLLOUT = torch.tensor([[-0.5, -1.25, -2.0, -9.0], [-0.125, -3.5, -4.75, -9.0]])
# The final column is prompt padding: no gate evidence is drawn from it.
MASK = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.long)
RESPONSES = torch.tensor([[11, 12, 13, 0], [21, 22, 23, 0]], dtype=torch.long)


def _data(rollout=None, actor=None, mask=MASK, meta_info=None, **batch):
    rollout = ROLLOUT.clone() if rollout is None else rollout
    actor = rollout.clone() if actor is None else actor
    full = {
        "rollout_log_probs": rollout,
        "old_log_probs": actor,
        "responses": RESPONSES.clone(),
    }
    if mask is not None:
        full["response_mask"] = mask
    full.update(batch)
    return SimpleNamespace(batch=full, meta_info=meta_info or {})


@pytest.fixture
def debug_metrics(monkeypatch):
    """Stub the single VeRL module the installer patches, plus its parents."""
    modules = {}
    for name in ("verl", "verl.utils", "verl.utils.debug", "verl.utils.debug.metrics"):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules["verl.utils"].debug = modules["verl.utils.debug"]
    modules["verl.utils.debug"].metrics = modules["verl.utils.debug.metrics"]
    metrics = modules["verl.utils.debug.metrics"]
    metrics.calculate_debug_metrics = lambda data: {"upstream": 1}
    return metrics


@pytest.fixture
def armed(debug_metrics, tmp_path):
    """A stubbed VeRL debug_metrics module paired with a fresh artifact path."""
    from invariant_kernel.kernels.common.degradation import reset_degradations

    reset_degradations()
    output = tmp_path / "step0-rollout-vs-old-logprob.json"
    try:
        yield debug_metrics, output
    finally:
        reset_degradations()


def test_identical_bytes_pass_and_write_the_three_raw_sidecars(tmp_path):
    output = tmp_path / "gate1.json"
    artifact = _write_gate1_artifact(_data(), output, resolve_model("qwen35"))

    assert artifact["gate1_passed"] is True
    assert artifact["first_mismatch"] is None
    assert artifact["schema_version"] == 3
    assert artifact["model"] == "qwen35"
    assert artifact["setting"] is None
    assert artifact["valid_token_count"] == 6
    assert artifact["bitwise_equal_token_count"] == 6
    assert artifact["bitwise_mismatch_token_count"] == 0
    assert artifact["dtype"] == "torch.float32"
    assert artifact["source_shape"] == [2, 4]
    assert json.loads(output.read_text()) == artifact

    raw = artifact["raw"]
    assert set(raw) == {"rollout_logprobs", "actor_old_logprobs", "token_ids"}
    assert raw["rollout_logprobs"]["path"] == str(tmp_path / "gate1.rollout.f32le.bin")
    assert raw["actor_old_logprobs"]["path"] == str(tmp_path / "gate1.actor.f32le.bin")
    assert raw["token_ids"]["path"] == str(tmp_path / "gate1.tokens.i64le.bin")
    assert raw["rollout_logprobs"]["size"] == 6 * 4
    assert raw["actor_old_logprobs"]["size"] == 6 * 4
    assert raw["token_ids"]["size"] == 6 * 8
    for entry in raw.values():
        payload = (tmp_path / entry["path"]).read_bytes()
        assert len(payload) == entry["size"]
        assert hashlib.sha256(payload).hexdigest() == entry["sha256"]
    # The sidecars carry the masked tokens in row-major order, not the padding.
    assert struct.unpack("<6f", (tmp_path / "gate1.rollout.f32le.bin").read_bytes()) == (
        -0.5, -1.25, -2.0, -0.125, -3.5, -4.75)
    assert struct.unpack("<6q", (tmp_path / "gate1.tokens.i64le.bin").read_bytes()) == (
        11, 12, 13, 21, 22, 23)


def test_one_differing_token_fails_and_localizes_the_first_mismatch(tmp_path):
    actor = ROLLOUT.clone()
    actor[1, 2] = torch.nextafter(actor[1, 2], torch.tensor(0.0))
    artifact = _write_gate1_artifact(
        _data(actor=actor), tmp_path / "gate1.json", resolve_model("gemma4")
    )

    assert artifact["gate1_passed"] is False
    assert artifact["bitwise_equal_token_count"] == 5
    assert artifact["bitwise_mismatch_token_count"] == 1
    mismatch = artifact["first_mismatch"]
    assert mismatch["valid_index"] == 5
    assert mismatch["row"] == 1
    assert mismatch["response_column"] == 2
    assert mismatch["token_id"] == 23
    assert mismatch["rollout_value"] == -4.75
    assert mismatch["rollout_bytes_hex"] == struct.pack("<f", -4.75).hex()
    assert mismatch["actor_bytes_hex"] == struct.pack("<f", float(actor[1, 2])).hex()
    assert mismatch["rollout_bytes_hex"] != mismatch["actor_bytes_hex"]


def test_response_mask_absent_falls_back_to_the_attention_mask_tail(tmp_path):
    attention = torch.cat([torch.ones(2, 3, dtype=torch.long), MASK], dim=1)
    artifact = _write_gate1_artifact(
        _data(mask=None, attention_mask=attention),
        tmp_path / "gate1.json",
        resolve_model("qwen35"),
    )
    assert artifact["gate1_passed"] is True
    assert artifact["valid_token_count"] == 6


def test_meta_info_is_recorded_as_json_safe_values(tmp_path):
    artifact = _write_gate1_artifact(
        _data(meta_info={"global_steps": 1, "temperature": 1.0, "obj": object()}),
        tmp_path / "gate1.json",
        resolve_model("qwen35"),
    )
    meta = artifact["batch_meta_info"]
    assert meta["global_steps"] == 1 and meta["temperature"] == 1.0
    assert meta["obj"].startswith("<object object at")


def test_shape_and_dtype_mismatch_raise_with_the_model_display_name(tmp_path):
    qwen = resolve_model("qwen35")
    with pytest.raises(RuntimeError, match=r"^Qwen3\.5 RL Gate 1 shape mismatch: "):
        _write_gate1_artifact(
            _data(actor=ROLLOUT[:, :3].clone()), tmp_path / "a.json", qwen
        )
    with pytest.raises(RuntimeError, match=r"^Qwen3\.5 RL Gate 1 dtype mismatch: "):
        _write_gate1_artifact(
            _data(actor=ROLLOUT.double()), tmp_path / "b.json", qwen
        )
    with pytest.raises(RuntimeError, match=r"^Gemma 4 RL Gate 1 dtype mismatch: "):
        _write_gate1_artifact(
            _data(actor=ROLLOUT.double()), tmp_path / "c.json", resolve_model("gemma4")
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_an_all_padding_batch_has_no_evidence_to_offer(tmp_path):
    with pytest.raises(RuntimeError, match="no valid response tokens"):
        _write_gate1_artifact(
            _data(mask=torch.zeros_like(MASK)), tmp_path / "gate1.json",
            resolve_model("qwen35"),
        )


@pytest.mark.parametrize("missing", ["rollout_log_probs", "old_log_probs", "responses"])
def test_a_missing_batch_key_names_the_bypass_mode_override(tmp_path, missing):
    data = _data()
    del data.batch[missing]
    with pytest.raises(RuntimeError) as error:
        _write_gate1_artifact(data, tmp_path / "gate1.json", resolve_model("gemma4"))
    message = str(error.value)
    assert f"needs batch key {missing!r}" in message
    assert "algorithm.rollout_correction.bypass_mode=false" in message
    assert "actor_rollout_ref.actor.calculate_entropy=true" in message
    assert "artifact_path" in message
    # A key present but None is the same vacuous comparison as a key absent.
    none_data = _data()
    none_data.batch[missing] = None
    with pytest.raises(RuntimeError, match="bypass_mode"):
        _write_gate1_artifact(none_data, tmp_path / "gate1.json", resolve_model("gemma4"))


def test_resolve_model_accepts_slugs_and_rejects_anything_else():
    assert resolve_model("qwen35") is GATE1_MODELS["qwen35"]
    assert resolve_model("qwen38") is GATE1_MODELS["qwen38"]
    assert resolve_model("gemma4").name == "Gemma 4"
    assert resolve_model("glm5").name == "GLM-5.3"
    assert resolve_model("inkling2") is GATE1_MODELS["inkling2"]
    assert resolve_model("inkling2").name == "Inkling-2-Small"
    assert resolve_model("deepseek_v41") is GATE1_MODELS["deepseek_v41"]
    assert resolve_model("deepseek_v41").name == "DeepSeek-V4.1-Flash"
    assert resolve_model("qwen4_35b") is GATE1_MODELS["qwen4_35b"]
    custom = Gate1Model("custom", "Custom")
    assert resolve_model(custom) is custom
    with pytest.raises(
        ValueError,
        match="unknown RL Gate 1 model 'nope'; known models: deepseek_v41, gemma4, glm5, inkling2, qwen35, qwen38, qwen4_35b",
    ):
        resolve_model("nope")


def test_installing_is_inert_until_artifact_path_names_a_path(debug_metrics, tmp_path):
    install_rl_gate1_capture("gemma4")
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    install_rl_gate1_capture("gemma4", artifact_path="   ")
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    assert list(tmp_path.iterdir()) == []


def test_an_existing_output_path_is_left_alone(armed):
    debug_metrics, output = armed
    output.write_text("earlier evidence\n")
    install_rl_gate1_capture("qwen35", artifact_path=output)
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    assert output.read_text() == "earlier evidence\n"
    assert not (output.parent / "step0-rollout-vs-old-logprob.rollout.f32le.bin").exists()


def test_the_wrapper_passes_and_prints_the_qwen_prefix_verbatim(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen35", artifact_path=output)
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}

    line = capsys.readouterr().out.strip()
    prefix, payload = line.split(" ", 1)
    assert prefix == "QWEN35_RL_GATE1"
    artifact = json.loads(payload)
    assert artifact == json.loads(output.read_text())
    assert artifact["kind"] == "qwen35_rl_step0_rollout_vs_fsdp_old_logprob"
    assert artifact["boundary"] == "same-weight selected response-token logprobs"
    assert artifact["gate1_passed"] is True


def test_gemma4_gets_its_own_prefix_and_kind(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("gemma4", artifact_path=output)
    debug_metrics.calculate_debug_metrics(_data())

    assert capsys.readouterr().out.startswith("GEMMA4_RL_GATE1 {")
    artifact = json.loads(output.read_text())
    assert artifact["kind"] == "gemma4_rl_step0_rollout_vs_fsdp_old_logprob"
    assert artifact["model"] == "gemma4"


@pytest.mark.parametrize("required", [None, True])
def test_a_mismatch_blocks_the_optimizer_update_by_default(armed, required):
    debug_metrics, output = armed
    if required is None:
        install_rl_gate1_capture("qwen35", artifact_path=output)
    else:
        install_rl_gate1_capture("qwen35", required=required, artifact_path=output)

    actor = ROLLOUT.clone()
    actor[0, 1] = torch.nextafter(actor[0, 1], torch.tensor(0.0))
    with pytest.raises(RuntimeError) as error:
        debug_metrics.calculate_debug_metrics(_data(actor=actor))
    assert str(error.value) == (
        f"Qwen3.5 RL Gate 1 failed; optimizer update is blocked. See {output}."
    )
    # The evidence survives the raise, so the failure is diagnosable.
    assert json.loads(output.read_text())["gate1_passed"] is False


def test_the_gate_can_be_demoted_to_evidence_only(armed):
    debug_metrics, output = armed
    install_rl_gate1_capture("gemma4", required=False, artifact_path=output)

    actor = ROLLOUT.clone()
    actor[0, 1] = torch.nextafter(actor[0, 1], torch.tensor(0.0))
    assert debug_metrics.calculate_debug_metrics(_data(actor=actor)) == {"upstream": 1}
    assert json.loads(output.read_text())["gate1_passed"] is False


def test_reinstalling_is_idempotent_per_model_and_refuses_a_second_model(debug_metrics):
    upstream = debug_metrics.calculate_debug_metrics
    install_rl_gate1_capture("qwen35")
    wrapped = debug_metrics.calculate_debug_metrics
    assert wrapped is not upstream
    assert wrapped._original_calculate_debug_metrics is upstream
    assert wrapped._invariant_kernel_gate1_model == "qwen35"

    install_rl_gate1_capture("qwen35")
    install_rl_gate1_capture(GATE1_MODELS["qwen35"])
    assert debug_metrics.calculate_debug_metrics is wrapped

    with pytest.raises(RuntimeError, match="already installed for 'qwen35'"):
        install_rl_gate1_capture("gemma4")
    assert debug_metrics.calculate_debug_metrics is wrapped


def test_the_qwen_gate1_entry_point_and_strings(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen35")
    install_rl_gate1_capture("qwen35", artifact_path=output)
    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    assert capsys.readouterr().out.startswith("QWEN35_RL_GATE1 {")
    assert json.loads(output.read_text())["kind"] == (
        "qwen35_rl_step0_rollout_vs_fsdp_old_logprob"
    )


def test_the_setting_arg_records_the_matrix_row_the_run_is_evidence_for(tmp_path):
    output = tmp_path / "gate1.json"
    artifact = _write_gate1_artifact(
        _data(), output, resolve_model("gemma4"), setting="rollout_temperature_0_7_and_1_3"
    )

    assert artifact["setting"] == "rollout_temperature_0_7_and_1_3"
    assert json.loads(output.read_text())["setting"] == "rollout_temperature_0_7_and_1_3"


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_a_blank_setting_is_no_setting(tmp_path, blank):
    artifact = _write_gate1_artifact(
        _data(), tmp_path / "gate1.json", resolve_model("qwen35"), setting=blank
    )

    assert artifact["setting"] is None


@pytest.mark.parametrize("bad", [
    "Reference recipe",          # the table's label instead of the id
    "reference recipe",          # an unquoted two-word shell value
    "reference_recipe ;",        # shell punctuation
    "_reference_recipe",         # ids start with a letter
    "9_lives",
])
def test_a_malformed_setting_is_rejected_before_anything_is_written(tmp_path, bad):
    output = tmp_path / "gate1.json"
    with pytest.raises(RuntimeError) as excinfo:
        _write_gate1_artifact(_data(), output, resolve_model("qwen35"), setting=bad)

    message = str(excinfo.value)
    assert "setting=" in message
    # A bad id costs the run nothing: no artifact, no raw sidecar, nothing to clean up.
    assert list(tmp_path.iterdir()) == []


def test_step0_gate1_pass_records_evidence_and_preserves_across_passing_steps(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen4_35b", artifact_path=output, setting="reference_recipe")

    # Step 0: records artifact + raw sidecars and emits single stdout capture line.
    assert debug_metrics.calculate_debug_metrics(_data(meta_info={"global_steps": 0})) == {
        "upstream": 1
    }
    step0_out = capsys.readouterr().out.strip()
    assert step0_out.startswith("QWEN4_35B_RL_GATE1 {")
    step0_bytes = output.read_bytes()
    step0_artifact = json.loads(step0_bytes.decode("utf-8"))
    assert step0_artifact["gate1_passed"] is True
    assert step0_artifact["model"] == "qwen4_35b"
    assert step0_artifact["setting"] == "reference_recipe"
    assert step0_artifact["bitwise_mismatch_token_count"] == 0
    assert step0_artifact["valid_token_count"] == 6

    sidecar_hashes = {
        name: hashlib.sha256(json_entry["path"].encode("utf-8") and open(json_entry["path"], "rb").read()).hexdigest()
        for name, json_entry in step0_artifact["raw"].items()
    }
    for name, digest in sidecar_hashes.items():
        assert digest == step0_artifact["raw"][name]["sha256"]

    # Step 1: distinct valid batch passes in-memory check without clobbering Step-0 files.
    step1_rollout = ROLLOUT - 0.375
    assert debug_metrics.calculate_debug_metrics(
        _data(rollout=step1_rollout, actor=step1_rollout.clone(), meta_info={"global_steps": 1})
    ) == {"upstream": 1}
    assert capsys.readouterr().out == ""
    assert output.read_bytes() == step0_bytes
    for name, json_entry in step0_artifact["raw"].items():
        with open(json_entry["path"], "rb") as fh:
            assert hashlib.sha256(fh.read()).hexdigest() == sidecar_hashes[name]


def test_step2_mismatch_raises_after_step0_passed_without_clobbering_step0_evidence(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen35", artifact_path=output)

    # Step 0 passes and writes Step-0 evidence.
    assert debug_metrics.calculate_debug_metrics(_data(meta_info={"global_steps": 0})) == {
        "upstream": 1
    }
    step0_json_bytes = output.read_bytes()
    step0_artifact = json.loads(step0_json_bytes.decode("utf-8"))
    assert step0_artifact["gate1_passed"] is True
    capsys.readouterr()

    # Step 1 passes after first optimizer update + weight publication.
    step1_lp = ROLLOUT - 0.125
    assert debug_metrics.calculate_debug_metrics(
        _data(rollout=step1_lp, actor=step1_lp.clone(), meta_info={"global_steps": 1})
    ) == {"upstream": 1}
    assert capsys.readouterr().out == ""

    # Step 2 introduces a 1-ULP rollout-vs-trainer mismatch: must raise and block update!
    step2_rollout = ROLLOUT - 0.25
    step2_actor = step2_rollout.clone()
    step2_actor[1, 0] = torch.nextafter(step2_actor[1, 0], torch.tensor(0.0))
    with pytest.raises(RuntimeError) as excinfo:
        debug_metrics.calculate_debug_metrics(
            _data(rollout=step2_rollout, actor=step2_actor, meta_info={"global_steps": 2})
        )

    msg = str(excinfo.value)
    assert "Qwen3.5 RL Gate 1 failed on step 2" in msg
    assert "1/6 valid response tokens differed bitwise" in msg
    assert "optimizer update is blocked" in msg

    mismatch_line = capsys.readouterr().out.strip()
    prefix, payload = mismatch_line.split(" ", 1)
    assert prefix == "QWEN35_RL_GATE1_STEP_MISMATCH"
    summary = json.loads(payload)
    assert summary["step_call_index"] == 2
    assert summary["bitwise_mismatch_token_count"] == 1
    assert summary["first_mismatch"]["row"] == 1
    assert summary["first_mismatch"]["response_column"] == 0
    assert summary["first_mismatch"]["token_id"] == 21

    # Frozen Step-0 evidence on disk must remain untouched (still gate1_passed=True).
    assert output.read_bytes() == step0_json_bytes
    assert json.loads(output.read_text(encoding="utf-8"))["gate1_passed"] is True


def test_step2_mismatch_with_required_false_logs_without_raising_or_clobbering_step0(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("qwen38", required=False, artifact_path=output)

    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    step0_bytes = output.read_bytes()
    capsys.readouterr()

    assert debug_metrics.calculate_debug_metrics(_data()) == {"upstream": 1}
    bad_actor = ROLLOUT.clone()
    bad_actor[0, 2] = torch.nextafter(bad_actor[0, 2], torch.tensor(0.0))
    assert debug_metrics.calculate_debug_metrics(_data(actor=bad_actor)) == {"upstream": 1}

    out = capsys.readouterr().out.strip()
    assert out.startswith("QWEN38_RL_GATE1_STEP_MISMATCH {")
    assert output.read_bytes() == step0_bytes


def test_reusing_existing_passed_gate1_evidence_path_succeeds_and_still_checks_live_batches(
    monkeypatch, tmp_path
):
    output = tmp_path / "reused_step0_gate1.json"
    step0_artifact = _write_gate1_artifact(
        _data(meta_info={"global_steps": 0}),
        output,
        resolve_model("qwen35"),
        setting="reference_recipe",
    )
    assert step0_artifact["gate1_passed"] is True
    original_json_bytes = output.read_bytes()
    original_rollout_bin = (tmp_path / "reused_step0_gate1.rollout.f32le.bin").read_bytes()

    # Simulate a fresh driver process resuming / reusing the existing Gate 1 evidence path.
    modules = {}
    for name in ("verl", "verl.utils", "verl.utils.debug", "verl.utils.debug.metrics"):
        modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules["verl.utils"].debug = modules["verl.utils.debug"]
    modules["verl.utils.debug"].metrics = modules["verl.utils.debug.metrics"]
    metrics_mod = modules["verl.utils.debug.metrics"]
    metrics_mod.calculate_debug_metrics = lambda data: {"upstream": 1}

    install_rl_gate1_capture("qwen35", artifact_path=output)

    # Valid resumed batch passes cleanly and does not overwrite Step-0 artifact or sidecars.
    resumed_lp = ROLLOUT - 0.5
    assert metrics_mod.calculate_debug_metrics(
        _data(rollout=resumed_lp, actor=resumed_lp.clone(), meta_info={"global_steps": 50})
    ) == {"upstream": 1}
    assert output.read_bytes() == original_json_bytes
    assert (tmp_path / "reused_step0_gate1.rollout.f32le.bin").read_bytes() == original_rollout_bin

    # Live mismatch on reused evidence path MUST still fail closed (never false-pass!).
    bad_actor = resumed_lp.clone()
    bad_actor[0, 0] = torch.nextafter(bad_actor[0, 0], torch.tensor(0.0))
    with pytest.raises(RuntimeError, match="RL Gate 1 failed on step 1"):
        metrics_mod.calculate_debug_metrics(_data(rollout=resumed_lp, actor=bad_actor))
    assert output.read_bytes() == original_json_bytes


def test_reusing_existing_failed_or_foreign_or_corrupt_gate1_evidence_fails_closed(
    debug_metrics, tmp_path
):
    # 1. Existing failed Gate 1 artifact (gate1_passed=False) must block reuse even if new batch matches.
    failed_output = tmp_path / "failed_gate1.json"
    bad_actor = ROLLOUT.clone()
    bad_actor[0, 0] = torch.nextafter(bad_actor[0, 0], torch.tensor(0.0))
    failed_art = _write_gate1_artifact(_data(actor=bad_actor), failed_output, resolve_model("qwen35"))
    assert failed_art["gate1_passed"] is False

    install_rl_gate1_capture("qwen35", artifact_path=failed_output)
    with pytest.raises(RuntimeError, match="gate1_passed=False"):
        debug_metrics.calculate_debug_metrics(_data())

    # 2. Existing foreign-model artifact (model='gemma4') reused under 'qwen35' must fail closed.
    foreign_output = tmp_path / "foreign_gate1.json"
    _write_gate1_artifact(_data(), foreign_output, resolve_model("gemma4"))
    install_rl_gate1_capture("qwen35", artifact_path=foreign_output)
    with pytest.raises(RuntimeError, match="belongs to model 'gemma4', expected 'qwen35'"):
        debug_metrics.calculate_debug_metrics(_data())

    # 3. Existing truncated/corrupt JSON object must fail closed instead of silently skipping.
    corrupt_output = tmp_path / "corrupt_gate1.json"
    corrupt_output.write_text('{"schema_version": 3, "gate1_passed": ', encoding="utf-8")
    install_rl_gate1_capture("qwen35", artifact_path=corrupt_output)
    with pytest.raises(RuntimeError, match="malformed JSON"):
        debug_metrics.calculate_debug_metrics(_data())

    # 4. Existing empty file (e.g. touch / NamedTemporaryFile) or unrelated JSON dict lacking
    #    boolean 'gate1_passed' must fail closed instead of silently suppressing Step-0 capture.
    empty_output = tmp_path / "empty_gate1.json"
    empty_output.write_text("   \n", encoding="utf-8")
    install_rl_gate1_capture("qwen35", artifact_path=empty_output)
    with pytest.raises(RuntimeError, match="is empty"):
        debug_metrics.calculate_debug_metrics(_data())

    untyped_json_output = tmp_path / "unrelated_dict.json"
    untyped_json_output.write_text('{"other_config": true}\n', encoding="utf-8")
    install_rl_gate1_capture("qwen35", artifact_path=untyped_json_output)
    with pytest.raises(RuntimeError, match="missing boolean 'gate1_passed'"):
        debug_metrics.calculate_debug_metrics(_data())


def test_multi_step_cadence_reuse_and_missing_key_edge_cases_with_gate1(armed, capsys):
    debug_metrics, output = armed
    install_rl_gate1_capture("gemma4", artifact_path=output)

    # Step 1 (recomputed old_log_probs): writes Step-0 artifact.
    assert debug_metrics.calculate_debug_metrics(_data(meta_info={"global_steps": 1})) == {
        "upstream": 1
    }
    step0_bytes = output.read_bytes()
    assert capsys.readouterr().out.startswith("GEMMA4_RL_GATE1 {")

    # Steps 2..4 (old_logprob_cadence reuse where old_log_probs == rollout.float() or aliases rollout):
    # must pass cleanly without false crashes or clobbering Step-0 artifact.
    for step in (2, 3, 4):
        step_rollout = ROLLOUT - (0.125 * step)
        reused_actor = step_rollout.float() if step % 2 == 0 else step_rollout
        assert debug_metrics.calculate_debug_metrics(
            _data(rollout=step_rollout, actor=reused_actor, meta_info={"global_steps": step})
        ) == {"upstream": 1}
    assert capsys.readouterr().out == ""
    assert output.read_bytes() == step0_bytes

    # Post-Step-0 batch missing rollout_log_probs or old_log_probs must still fail closed (never false-pass)
    # while leaving the frozen Step-0 artifact untouched.
    for missing_key in ("rollout_log_probs", "old_log_probs"):
        incomplete = _data()
        del incomplete.batch[missing_key]
        with pytest.raises(RuntimeError, match=f"needs batch key {missing_key!r}"):
            debug_metrics.calculate_debug_metrics(incomplete)
    assert output.read_bytes() == step0_bytes


def test_step0_artifact_is_marked_non_terminal_and_rejected_by_terminal_validator(armed):
    debug_metrics, output = armed
    install_rl_gate1_capture(
        "qwen35",
        artifact_path=output,
        run_id="run-step0-only",
        target_steps=20,
        checkpoint_id="ckpt-sha-abc",
    )
    debug_metrics.calculate_debug_metrics(_data())

    step0 = json.loads(output.read_text(encoding="utf-8"))
    assert step0["evidence_scope"] == "step0_only"
    assert step0["is_terminal_receipt"] is False
    assert step0["gate1_step"] == 0
    assert step0["run_id"] == "run-step0-only"

    # Step-0 Gate 1 artifact alone MUST NEVER certify a completed RL run.
    ok, errors = validate_rl_terminal_receipt(
        output,
        expected_model="qwen35",
        expected_target_steps=20,
        expected_checkpoint_id="ckpt-sha-abc",
    )
    assert not ok
    assert any("not a terminal RL receipt" in e for e in errors)


def test_terminal_receipt_binds_run_and_validates_complete_vs_incomplete_or_mismatched_runs(armed):
    debug_metrics, output = armed
    term_path = default_terminal_receipt_path(output)
    assert term_path.name == DEFAULT_TERMINAL_RECEIPT_FILENAME

    install_rl_gate1_capture(
        "qwen35",
        artifact_path=output,
        setting="reference_recipe",
        run_id="run-001",
        target_steps=3,
        checkpoint_id="qwen35-official-sha256",
    )
    for step in range(3):
        lp = ROLLOUT - (0.125 * step)
        debug_metrics.calculate_debug_metrics(_data(rollout=lp, actor=lp.clone()))

    live_state = get_rl_gate1_trajectory_state()
    assert live_state is not None
    assert live_state["run_id"] == "run-001"
    assert live_state["evaluated_steps"] == 3
    assert live_state["passed_steps"] == 3
    assert live_state["trajectory_diff_max"] == 0.0
    assert live_state["trajectory_mismatch_steps"] == []

    # 1. Completed run with explicit worker telemetry produces a qualifying terminal receipt.
    receipt = write_rl_terminal_receipt(
        term_path,
        "qwen35",
        terminal_status="completed",
        completed_steps=3,
        exit_code=0,
        degradations=[],
        allocator_oom_retries=0,
    )
    assert receipt["is_terminal_receipt"] is True
    assert receipt["evidence_scope"] == "terminal_run"
    assert receipt["run_id"] == "run-001"
    assert receipt["checkpoint_id"] == "qwen35-official-sha256"
    assert receipt["setting"] == "reference_recipe"
    assert receipt["gate1_step"] == 0
    assert receipt["step0_gate1_passed"] is True
    assert receipt["gate1_artifact_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert receipt["completed_steps"] == 3
    assert receipt["target_steps"] == 3
    assert receipt["steps_complete"] is True
    assert receipt["independent_evaluated_steps"] == 3
    assert receipt["cadence_reused_steps"] == 0
    assert receipt["trajectory_diff_max"] == 0.0
    assert receipt["trajectory_mismatch_steps"] == []
    assert receipt["trajectory_zero_ulp_ok"] is True
    assert receipt["telemetry_scope"] == "worker_aggregated"
    assert receipt["allocator_telemetry_available"] is True
    assert receipt["allocator_oom_retries"] == 0
    assert receipt["terminal_ok"] is True
    assert receipt["qualification_ready"] is True

    ok, errors = validate_rl_terminal_receipt(
        term_path,
        expected_model="qwen35",
        expected_target_steps=3,
        expected_checkpoint_id="qwen35-official-sha256",
        expected_run_id="run-001",
    )
    assert ok, errors

    # 1b. Without explicit worker allocator telemetry on an uninitialized CPU driver,
    #     receipt marks telemetry_scope="driver_process", allocator_oom_retries=None,
    #     allocator_telemetry_available=False, and qualification_ready=False.
    cpu_driver_path = output.parent / "cpu_driver_terminal.json"
    cpu_driver_rec = write_rl_terminal_receipt(
        cpu_driver_path,
        "qwen35",
        terminal_status="completed",
        completed_steps=3,
        exit_code=0,
    )
    assert cpu_driver_rec["telemetry_scope"] == "driver_process"
    assert cpu_driver_rec["allocator_telemetry_available"] is False
    assert cpu_driver_rec["allocator_oom_retries"] is None
    assert cpu_driver_rec["terminal_ok"] is True
    assert cpu_driver_rec["trajectory_zero_ulp_ok"] is True
    assert cpu_driver_rec["qualification_ready"] is False
    ok_cpu, errs_cpu = validate_rl_terminal_receipt(
        cpu_driver_path,
        expected_model="qwen35",
        expected_target_steps=3,
        expected_checkpoint_id="qwen35-official-sha256",
        expected_run_id="run-001",
    )
    assert not ok_cpu
    assert any("allocator_telemetry_available" in e or "allocator_oom_retries" in e for e in errs_cpu)

    # 2. Interrupted / incomplete run (1/20 steps after Step-0 passed) fails validation.
    interrupted_path = output.parent / "interrupted_terminal.json"
    interrupted = write_rl_terminal_receipt(
        interrupted_path,
        "qwen35",
        terminal_status="interrupted",
        completed_steps=1,
        target_steps=20,
        exit_code=130,
        gate1_artifact_path=output,
    )
    assert interrupted["steps_complete"] is False
    assert interrupted["terminal_ok"] is False
    assert interrupted["qualification_ready"] is False
    ok_int, errs_int = validate_rl_terminal_receipt(interrupted_path, expected_target_steps=20)
    assert not ok_int
    assert any("incomplete RL run" in e for e in errs_int)
    assert any("terminal_status" in e for e in errs_int)

    # 3. Nonzero or nonfinite trajectory_diff_max (even after Step-0 passed) fails validation.
    for bad_diff in (1.0, float("nan"), float("inf")):
        bad_diff_path = output.parent / f"bad_diff_{bad_diff}.json"
        bad_rec = write_rl_terminal_receipt(
            bad_diff_path,
            "qwen35",
            terminal_status="completed",
            completed_steps=3,
            target_steps=3,
            exit_code=0,
            trajectory_diff_max=bad_diff,
        )
        assert bad_rec["trajectory_zero_ulp_ok"] is False
        assert bad_rec["qualification_ready"] is False
        ok_bad, errs_bad = validate_rl_terminal_receipt(bad_diff_path, expected_target_steps=3)
        assert not ok_bad
        assert any("trajectory_diff_max" in e or "nonfinite" in e for e in errs_bad)

    # 4. Mid-trajectory bitwise mismatch writes a failed terminal receipt when configured.
    mismatch_art = output.parent / "step_mismatch_gate1.json"
    mismatch_term = output.parent / "step_mismatch_terminal.json"
    install_rl_gate1_capture(
        "qwen35",
        artifact_path=mismatch_art,
        run_id="run-mismatch",
        target_steps=5,
        checkpoint_id="ckpt-2",
        terminal_receipt_path=mismatch_term,
    )
    debug_metrics.calculate_debug_metrics(_data())
    bad_actor = ROLLOUT.clone()
    bad_actor[0, 0] = torch.nextafter(bad_actor[0, 0], torch.tensor(0.0))
    with pytest.raises(RuntimeError, match="RL Gate 1 failed on step 1"):
        debug_metrics.calculate_debug_metrics(_data(actor=bad_actor))

    assert mismatch_term.is_file()
    failed_term = json.loads(mismatch_term.read_text(encoding="utf-8"))
    assert failed_term["run_id"] == "run-mismatch"
    assert failed_term["terminal_status"] == "failed"
    assert failed_term["exit_code"] == 1
    assert failed_term["completed_steps"] == 1
    assert failed_term["target_steps"] == 5
    assert failed_term["trajectory_mismatch_steps"] == [1]
    assert failed_term["trajectory_diff_max"] > 0.0
    assert failed_term["trajectory_zero_ulp_ok"] is False
    assert failed_term["qualification_ready"] is False
    ok_fail, _ = validate_rl_terminal_receipt(mismatch_term, expected_target_steps=5)
    assert not ok_fail

    # 5. extract_gate1_config_kwargs forwards optional terminal-receipt metadata cleanly.
    cfg = {
        "_invariant_gate1": {
            "artifact_path": str(output),
            "setting": "reference_recipe",
            "run_id": "run-xyz",
            "target_steps": 10,
            "checkpoint_id": "ckpt-xyz",
            "terminal_receipt_path": str(term_path),
        }
    }
    extracted = extract_gate1_config_kwargs(cfg, pop=True)
    assert extracted == {
        "artifact_path": str(output),
        "setting": "reference_recipe",
        "run_id": "run-xyz",
        "target_steps": 10,
        "checkpoint_id": "ckpt-xyz",
        "terminal_receipt_path": str(term_path),
    }
    assert "_invariant_gate1" not in cfg


def test_run_with_rl_terminal_receipt_success_failure_and_partial_eval_fail_closed(armed):
    """P0 + R2-P0-2: run_with_rl_terminal_receipt writes completed/failed receipts and rejects partial eval."""
    from invariant_kernel.integrations.verl.gate1 import run_with_rl_terminal_receipt

    debug_metrics, output = armed
    term_path = default_terminal_receipt_path(output)
    install_rl_gate1_capture(
        "qwen35",
        artifact_path=output,
        run_id="run-helper-ok",
        target_steps=3,
        checkpoint_id="ckpt-helper",
    )

    def _run_ok() -> str:
        for step in range(3):
            lp = ROLLOUT - (0.125 * step)
            debug_metrics.calculate_debug_metrics(_data(rollout=lp, actor=lp.clone()))
        return "done"

    assert (
        run_with_rl_terminal_receipt(
            "qwen35", _run_ok, degradations=[], allocator_oom_retries=0
        )
        == "done"
    )
    assert term_path.is_file()
    rec = json.loads(term_path.read_text(encoding="utf-8"))
    assert rec["terminal_status"] == "completed"
    assert rec["exit_code"] == 0
    assert rec["completed_steps"] == 3
    assert rec["evaluated_steps"] == 3
    assert rec["independent_evaluated_steps"] == 3
    assert rec["cadence_reused_steps"] == 0
    assert rec["total_valid_tokens"] == 18
    assert rec["telemetry_scope"] == "worker_aggregated"
    assert rec["allocator_telemetry_available"] is True
    assert rec["degradations"] == []
    assert rec["allocator_oom_retries"] == 0
    assert rec["qualification_ready"] is True
    ok, errs = validate_rl_terminal_receipt(
        term_path, expected_model="qwen35", expected_target_steps=3
    )
    assert ok, errs

    # Uninitialized CPU driver without explicit worker allocator stats reports None / unavailable.
    cpu_art = output.parent / "cpu_driver_gate1.json"
    install_rl_gate1_capture(
        "qwen35",
        artifact_path=cpu_art,
        run_id="run-helper-cpu-driver",
        target_steps=3,
        checkpoint_id="ckpt-helper",
    )
    assert run_with_rl_terminal_receipt("qwen35", _run_ok) == "done"
    cpu_rec = json.loads(default_terminal_receipt_path(cpu_art).read_text(encoding="utf-8"))
    assert cpu_rec["telemetry_scope"] == "driver_process"
    assert cpu_rec["allocator_telemetry_available"] is False
    assert cpu_rec["allocator_oom_retries"] is None
    assert cpu_rec["qualification_ready"] is False

    # R2-P0-2: Receipt claiming completed_steps=3 with only 1 evaluated step must fail validation.
    partial_path = output.parent / "partial_eval_receipt.json"
    partial_rec = dict(rec, evaluated_steps=1, passed_steps=1)
    partial_path.write_text(json.dumps(partial_rec), encoding="utf-8")
    ok_part, errs_part = validate_rl_terminal_receipt(
        partial_path, expected_model="qwen35", expected_target_steps=3
    )
    assert not ok_part
    assert any("evaluated_steps" in e for e in errs_part)

    # Unhandled exception writes terminal_status="failed" receipt and re-raises.
    fail_art = output.parent / "fail_helper_gate1.json"
    fail_term = default_terminal_receipt_path(fail_art)
    install_rl_gate1_capture(
        "qwen35",
        artifact_path=fail_art,
        run_id="run-helper-fail",
        target_steps=3,
        checkpoint_id="ckpt-helper",
    )

    def _run_boom() -> None:
        debug_metrics.calculate_debug_metrics(_data())
        raise ValueError("simulated training crash")

    with pytest.raises(ValueError, match="simulated training crash"):
        run_with_rl_terminal_receipt("qwen35", _run_boom)
    assert fail_term.is_file()
    fail_rec = json.loads(fail_term.read_text(encoding="utf-8"))
    assert fail_rec["terminal_status"] == "failed"
    assert fail_rec["exit_code"] == 1
    assert fail_rec["completed_steps"] == 1
    assert fail_rec["qualification_ready"] is False
    assert "simulated training crash" in str(fail_rec["error"])


def test_terminal_receipt_isolates_preexisting_degradations_and_flags_in_run_degradations(armed):
    """Pre-existing process degradations must not pollute a new RL run, while in-run degradations fail qualification."""
    from invariant_kernel.integrations.verl.gate1 import run_with_rl_terminal_receipt
    from invariant_kernel.kernels.common.degradation import record_degradation

    debug_metrics, output = armed
    # 1. Emit a process-global degradation BEFORE installing Gate 1 capture for the run.
    record_degradation(
        category="pre_run",
        code="stale_probe",
        bucket="init",
        message="pre-existing degradation before RL run",
    )

    install_rl_gate1_capture(
        "qwen35",
        artifact_path=output,
        run_id="run-clean-after-stale",
        target_steps=2,
        checkpoint_id="ckpt-clean",
    )

    def _run_clean() -> None:
        for step in range(2):
            lp = ROLLOUT - (0.125 * step)
            debug_metrics.calculate_debug_metrics(_data(rollout=lp, actor=lp.clone()))

    run_with_rl_terminal_receipt("qwen35", _run_clean, allocator_oom_retries=0)
    clean_rec = json.loads(default_terminal_receipt_path(output).read_text(encoding="utf-8"))
    assert clean_rec["degradations"] == []
    assert clean_rec["allocator_telemetry_available"] is True
    assert clean_rec["qualification_ready"] is True

    # 2. Emit both a new degradation and a repeat of the pre-existing key DURING a new run.
    deg_art = output.parent / "in_run_deg_gate1.json"
    install_rl_gate1_capture(
        "qwen35",
        artifact_path=deg_art,
        run_id="run-in-run-deg",
        target_steps=2,
        checkpoint_id="ckpt-deg",
    )

    def _run_with_deg() -> None:
        debug_metrics.calculate_debug_metrics(_data(meta_info={"global_steps": 0}))
        record_degradation(
            category="in_run",
            code="fallback_hit",
            bucket="step1",
            message="degradation triggered during RL run",
        )
        record_degradation(
            category="pre_run",
            code="stale_probe",
            bucket="init",
            message="same key triggered again during RL run",
        )
        debug_metrics.calculate_debug_metrics(_data(meta_info={"global_steps": 1}))

    run_with_rl_terminal_receipt("qwen35", _run_with_deg, allocator_oom_retries=0)
    deg_rec = json.loads(default_terminal_receipt_path(deg_art).read_text(encoding="utf-8"))
    by_code = {(d["category"], d["code"], d["bucket"]): d["count"] for d in deg_rec["degradations"]}
    assert by_code == {
        ("in_run", "fallback_hit", "step1"): 1,
        ("pre_run", "stale_probe", "init"): 1,
    }
    assert deg_rec["qualification_ready"] is False


def test_r3_p1_1_rerun_in_same_dir_with_fresh_run_id_replaces_stale_step0_and_resets_tracker(armed):
    """R3-P1-1: Rerunning RL into the same dir with a fresh run_id cleans stale Step-0 and resets tracker."""
    from invariant_kernel.integrations.verl.gate1 import run_with_rl_terminal_receipt

    debug_metrics, output = armed
    term_path = default_terminal_receipt_path(output)

    install_rl_gate1_capture(
        "qwen35",
        artifact_path=output,
        run_id="run-first",
        target_steps=2,
        checkpoint_id="ckpt-1",
    )
    run_with_rl_terminal_receipt(
        "qwen35",
        lambda: [debug_metrics.calculate_debug_metrics(_data()) for _ in range(2)],
        allocator_oom_retries=0,
    )
    first_step0 = json.loads(output.read_text(encoding="utf-8"))
    first_term = json.loads(term_path.read_text(encoding="utf-8"))
    assert first_step0["run_id"] == "run-first"
    assert first_term["run_id"] == "run-first"

    # Second run into the SAME artifact_path with a fresh run_id must replace stale Step-0
    # and start fresh tracker counts so run_id and SHA-256 stay coherent.
    install_rl_gate1_capture(
        "qwen35",
        artifact_path=output,
        run_id="run-second",
        target_steps=2,
        checkpoint_id="ckpt-1",
    )
    assert not output.exists()
    run_with_rl_terminal_receipt(
        "qwen35",
        lambda: [debug_metrics.calculate_debug_metrics(_data()) for _ in range(2)],
        allocator_oom_retries=0,
    )
    second_step0 = json.loads(output.read_text(encoding="utf-8"))
    second_term = json.loads(term_path.read_text(encoding="utf-8"))
    assert second_step0["run_id"] == "run-second"
    assert second_term["run_id"] == "run-second"
    assert second_term["evaluated_steps"] == 2
    assert second_term["independent_evaluated_steps"] == 2
    assert second_term["cadence_reused_steps"] == 0
    assert second_term["qualification_ready"] is True
    ok, errs = validate_rl_terminal_receipt(
        term_path, expected_model="qwen35", expected_target_steps=2, expected_run_id="run-second"
    )
    assert ok, errs


def test_cleanup_stale_run_gate1_files_never_deletes_external_raw_paths(armed, tmp_path):
    """Stale cleanup derives local sidecar paths from output and never unlinks external raw paths."""
    debug_metrics, _ = armed
    orig_dir = tmp_path / "orig_exp"
    orig_dir.mkdir()
    orig_art = orig_dir / "gate1.json"
    _write_gate1_artifact(_data(), orig_art, resolve_model("qwen35"), run_id="run-orig")
    orig_payload = json.loads(orig_art.read_text(encoding="utf-8"))
    orig_sidecars = [orig_dir / orig_payload["raw"][k]["path"] for k in orig_payload["raw"]]
    assert all(p.is_file() for p in orig_sidecars)

    # Copy gate1.json into a new directory whose JSON `raw` field still references orig_dir's files,
    # alongside its own local sidecar copies.
    copied_dir = tmp_path / "copied_exp"
    copied_dir.mkdir()
    copied_art = copied_dir / "gate1.json"
    copied_art.write_text(orig_art.read_text(encoding="utf-8"), encoding="utf-8")
    copied_local_rollout = copied_dir / "gate1.rollout.f32le.bin"
    copied_local_rollout.write_bytes(b"stale-local-copy")

    install_rl_gate1_capture("qwen35", artifact_path=copied_art, run_id="run-fresh")

    assert not copied_art.exists()
    assert not copied_local_rollout.exists()
    # Original experiment's artifact and raw sidecars must remain completely untouched.
    assert orig_art.is_file()
    assert all(p.is_file() for p in orig_sidecars)


def test_gate1_distinguishes_cadence_reused_vs_independent_evaluated_steps(armed):
    """Gate 1 tracks cadence_reused_steps vs independent_evaluated_steps in tracker & terminal receipt."""
    from invariant_kernel.integrations.verl.gate1 import run_with_rl_terminal_receipt

    debug_metrics, output = armed
    term_path = default_terminal_receipt_path(output)
    install_rl_gate1_capture(
        "gemma4",
        artifact_path=output,
        run_id="run-gemma4-cadence",
        target_steps=20,
        checkpoint_id="gemma4-ckpt",
    )

    def _run_20_cadence_steps() -> None:
        for step in range(1, 21):
            recomputed = 1 if (step == 1 or step % 10 == 0) else 0
            lp = ROLLOUT - (0.01 * step)
            debug_metrics.calculate_debug_metrics(
                _data(
                    rollout=lp,
                    actor=lp.clone(),
                    meta_info={"global_steps": step, "old_log_prob_recomputed": recomputed},
                )
            )

    run_with_rl_terminal_receipt(
        "gemma4", _run_20_cadence_steps, degradations=[], allocator_oom_retries=0
    )
    state = get_rl_gate1_trajectory_state()
    assert state is not None
    assert state["evaluated_steps"] == 20
    assert state["independent_evaluated_steps"] == 3
    assert state["cadence_reused_steps"] == 17

    receipt = json.loads(term_path.read_text(encoding="utf-8"))
    assert receipt["evaluated_steps"] == 20
    assert receipt["independent_evaluated_steps"] == 3
    assert receipt["cadence_reused_steps"] == 17
    assert receipt["qualification_ready"] is True
    ok, errs = validate_rl_terminal_receipt(
        term_path, expected_model="gemma4", expected_target_steps=20
    )
    assert ok, errs
