# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for pytest-xdist parallel-safe --contract / --update-expected-skips hooks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pluggy
import pytest

import conftest as tests_conftest


class _FakeConfig:
    """Minimal pytest Config stub supporting optional xdist worker attributes."""

    def __init__(
        self,
        *,
        contract: bool = False,
        update_expected_skips: bool = False,
        workerinput: dict[str, Any] | None = None,
        workeroutput: Any = None,
    ) -> None:
        self._options = {
            "--contract": contract,
            "--update-expected-skips": update_expected_skips,
        }
        if workerinput is not None:
            self.workerinput = workerinput
        if workeroutput is not None or workerinput is not None:
            self.workeroutput = workeroutput

    def getoption(self, name: str) -> bool:
        return bool(self._options.get(name, False))


class _FakeSession:
    def __init__(self, config: _FakeConfig, exitstatus: int = 0) -> None:
        self.config = config
        self.exitstatus = exitstatus


def _make_report(
    nodeid: str,
    *,
    skipped: bool = True,
    reason: str = "CUDA required",
    tuple_longrepr: bool = True,
) -> SimpleNamespace:
    longrepr: Any = (nodeid.split("::")[0], 1, f"Skipped: {reason}") if tuple_longrepr else f"Skipped: {reason}"
    return SimpleNamespace(nodeid=nodeid, skipped=skipped, longrepr=longrepr)


def _isolate_conftest(monkeypatch: pytest.MonkeyPatch, expected_skips_path: Path) -> set[tuple[str, str]]:
    observed: set[tuple[str, str]] = set()
    monkeypatch.setattr(tests_conftest, "_observed_skips", observed)
    monkeypatch.setattr(tests_conftest, "_EXPECTED_SKIPS", expected_skips_path)
    return observed


class TestXdistHookRegistration:
    def test_pytest_testnodedown_is_optional_hook_without_xdist(self) -> None:
        """Registering conftest without xdist hookspecs must pass pluggy validation."""
        pm = pluggy.PluginManager("pytest")

        class _CoreHookSpecs:
            hookspec = pluggy.HookspecMarker("pytest")

            @hookspec
            def pytest_addoption(self, parser): ...

            @hookspec
            def pytest_sessionstart(self, session): ...

            @hookspec
            def pytest_sessionfinish(self, session, exitstatus): ...

            @hookspec
            def pytest_runtest_makereport(self, item, call): ...

            @hookspec
            def pytest_make_collect_report(self, collector): ...

            @hookspec
            def pytest_collection_modifyitems(self, config, items): ...

            @hookspec
            def pytest_runtest_logreport(self, report): ...

            @hookspec
            def pytest_collectreport(self, report): ...

        pm.add_hookspecs(_CoreHookSpecs)
        pm.register(tests_conftest, name="tests_conftest_no_xdist")
        # Must NOT raise pluggy.PluginValidationError for pytest_testnodedown.
        pm.check_pending()

    def test_pytest_testnodedown_is_invoked_when_xdist_hookspec_present(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """When xdist defines pytest_testnodedown, pluggy dispatches to conftest."""
        observed = _isolate_conftest(monkeypatch, tmp_path / "expected_skips.txt")
        pm = pluggy.PluginManager("pytest")

        class _XdistHookSpec:
            hookspec = pluggy.HookspecMarker("pytest")

            @hookspec
            def pytest_testnodedown(self, node, error): ...

        pm.add_hookspecs(_XdistHookSpec)
        pm.register(tests_conftest, name="tests_conftest_with_xdist")
        node = SimpleNamespace(
            workeroutput={
                "contract_observed_skips": [["tests/kernels/test_demo.py", "SM100 required"]],
            }
        )
        pm.hook.pytest_testnodedown(node=node, error=None)
        assert observed == {("tests/kernels/test_demo.py", "SM100 required")}


class TestXdistWorkerSessionFinish:
    def test_worker_serializes_skips_and_skips_contract_failure(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        expected_file = tmp_path / "expected_skips.txt"
        expected_file.write_text("# header\n", encoding="utf-8")
        _isolate_conftest(monkeypatch, expected_file)

        # Observe both a collection-level skip and a test-level skip (neither recorded).
        tests_conftest.pytest_collectreport(
            _make_report("tests/verl/test_collect_skip.py", reason="optional dependency 'verl' is not installed")
        )
        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/kernels/test_gpu_skip.py::test_sm100", reason="SM100 CUDA required")
        )
        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/kernels/test_passed.py::test_ok", skipped=False, reason="ignored")
        )

        workeroutput: dict[str, Any] = {}
        cfg = _FakeConfig(
            contract=True,
            update_expected_skips=False,
            workerinput={"workerid": "gw0", "workercount": 4},
            workeroutput=workeroutput,
        )
        session = _FakeSession(cfg, exitstatus=0)
        tests_conftest.pytest_sessionfinish(session, 0)

        assert session.exitstatus == 0
        assert "CONTRACT TIER FAILED" not in capsys.readouterr().out
        assert workeroutput["contract_observed_skips"] == [
            ["tests/kernels/test_gpu_skip.py", "SM100 CUDA required"],
            ["tests/verl/test_collect_skip.py", "optional dependency 'verl' is not installed"],
        ]
        assert expected_file.read_text(encoding="utf-8") == "# header\n"

    def test_worker_never_writes_expected_skips_on_update_flag(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        expected_file = tmp_path / "expected_skips.txt"
        original_text = "# sentinel header\ntests/existing.py\tknown\n"
        expected_file.write_text(original_text, encoding="utf-8")
        _isolate_conftest(monkeypatch, expected_file)

        tests_conftest.pytest_collectreport(
            _make_report("tests/vllm/test_new_skip.py", reason="optional dependency 'vllm' is not installed")
        )

        workeroutput: dict[str, Any] = {}
        cfg = _FakeConfig(
            contract=False,
            update_expected_skips=True,
            workerinput={"workerid": "gw1", "workercount": 4},
            workeroutput=workeroutput,
        )
        session = _FakeSession(cfg, exitstatus=0)
        tests_conftest.pytest_sessionfinish(session, 0)

        assert expected_file.read_text(encoding="utf-8") == original_text
        assert workeroutput["contract_observed_skips"] == [
            ["tests/vllm/test_new_skip.py", "optional dependency 'vllm' is not installed"],
        ]

    def test_worker_handles_missing_workeroutput_gracefully(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        expected_file = tmp_path / "expected_skips.txt"
        _isolate_conftest(monkeypatch, expected_file)
        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/kernels/test_unrecorded.py::test_a", reason="CUDA required")
        )

        cfg = _FakeConfig(
            contract=True,
            update_expected_skips=True,
            workerinput={"workerid": "gw0"},
            workeroutput=None,
        )
        session = _FakeSession(cfg, exitstatus=0)
        tests_conftest.pytest_sessionfinish(session, 0)

        assert session.exitstatus == 0
        assert not expected_file.exists()


class TestXdistControllerAggregation:
    def test_controller_aggregates_multi_worker_skips_and_detects_unrecorded_collect_skip(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        expected_file = tmp_path / "expected_skips.txt"
        expected_file.write_text(
            "# expected skips\n"
            "tests/kernels/test_a.py\tCUDA required\n",
            encoding="utf-8",
        )

        # Simulate two isolated workers running pytest_sessionfinish.
        _isolate_conftest(monkeypatch, expected_file)
        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/kernels/test_a.py::test_one", reason="CUDA required")
        )
        gw0_out: dict[str, Any] = {}
        tests_conftest.pytest_sessionfinish(
            _FakeSession(_FakeConfig(contract=True, workerinput={"workerid": "gw0"}, workeroutput=gw0_out)),
            0,
        )

        _isolate_conftest(monkeypatch, expected_file)
        tests_conftest.pytest_collectreport(
            _make_report("tests/verl/test_b.py", reason="unexpected collect skip")
        )
        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/kernels/test_a.py::test_two", reason="CUDA required")
        )
        gw1_out: dict[str, Any] = {}
        tests_conftest.pytest_sessionfinish(
            _FakeSession(_FakeConfig(contract=True, workerinput={"workerid": "gw1"}, workeroutput=gw1_out)),
            0,
        )

        # Now simulate controller merging gw0, gw1, plus a crashed worker with no workeroutput.
        controller_observed = _isolate_conftest(monkeypatch, expected_file)
        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/kernels/test_a.py::test_one", reason="CUDA required")
        )
        tests_conftest.pytest_testnodedown(SimpleNamespace(workeroutput=gw0_out), error=None)
        tests_conftest.pytest_testnodedown(SimpleNamespace(workeroutput=gw1_out), error=None)
        tests_conftest.pytest_testnodedown(SimpleNamespace(workeroutput=None), error=RuntimeError("crashed"))
        tests_conftest.pytest_testnodedown(SimpleNamespace(), error=RuntimeError("no attr"))

        assert controller_observed == {
            ("tests/kernels/test_a.py", "CUDA required"),
            ("tests/verl/test_b.py", "unexpected collect skip"),
        }

        controller_session = _FakeSession(_FakeConfig(contract=True), exitstatus=0)
        tests_conftest.pytest_sessionfinish(controller_session, 0)

        out = capsys.readouterr().out
        assert controller_session.exitstatus == 1
        assert "CONTRACT TIER FAILED: 1 unrecorded skip(s)." in out
        assert "tests/verl/test_b.py: unexpected collect skip" in out

    def test_controller_passes_contract_when_all_worker_skips_are_recorded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        expected_file = tmp_path / "expected_skips.txt"
        expected_file.write_text(
            "# expected skips\n"
            "tests/kernels/test_a.py\tCUDA required\n"
            "tests/verl/test_b.py\toptional dependency 'verl' is not installed\n"
            "tests/vllm/test_not_taken_on_gpu.py\tSM100 required\n",
            encoding="utf-8",
        )
        _isolate_conftest(monkeypatch, expected_file)

        # Accept both list and tuple payloads in workeroutput.
        tests_conftest.pytest_testnodedown(
            SimpleNamespace(
                workeroutput={
                    "contract_observed_skips": [
                        ["tests/kernels/test_a.py", "CUDA required"],
                    ]
                }
            ),
            error=None,
        )
        tests_conftest.pytest_testnodedown(
            SimpleNamespace(
                workeroutput={
                    "contract_observed_skips": [
                        ("tests/verl/test_b.py", "optional dependency 'verl' is not installed"),
                    ]
                }
            ),
            error=None,
        )

        session = _FakeSession(_FakeConfig(contract=True), exitstatus=0)
        tests_conftest.pytest_sessionfinish(session, 0)

        assert session.exitstatus == 0
        assert "CONTRACT TIER FAILED" not in capsys.readouterr().out

    def test_controller_update_expected_skips_writes_sorted_deduplicated_union(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        expected_file = tmp_path / "expected_skips.txt"
        expected_file.write_text(
            "# Header line 1\n"
            "# Header line 2\n"
            "tests/stale.py\told skip\n",
            encoding="utf-8",
        )
        _isolate_conftest(monkeypatch, expected_file)

        # Duplicate skips across controller and workers plus unique collect skips.
        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/z_mod.py::test_z", reason="reason Z")
        )
        tests_conftest.pytest_testnodedown(
            SimpleNamespace(
                workeroutput={
                    "contract_observed_skips": [
                        ["tests/z_mod.py", "reason Z"],
                        ["tests/a_mod.py", "reason B"],
                    ]
                }
            ),
            error=None,
        )
        tests_conftest.pytest_testnodedown(
            SimpleNamespace(
                workeroutput={
                    "contract_observed_skips": [
                        ("tests/a_mod.py", "reason A"),
                        ("tests/a_mod.py", "reason B"),
                        ("tests/m_mod.py", "collect skip"),
                    ]
                }
            ),
            error=None,
        )

        session = _FakeSession(_FakeConfig(update_expected_skips=True), exitstatus=0)
        tests_conftest.pytest_sessionfinish(session, 0)

        assert expected_file.read_text(encoding="utf-8") == (
            "# Header line 1\n"
            "# Header line 2\n"
            "tests/a_mod.py\treason A\n"
            "tests/a_mod.py\treason B\n"
            "tests/m_mod.py\tcollect skip\n"
            "tests/z_mod.py\treason Z\n"
        )
        assert "Wrote 4 expected-skip pairs" in capsys.readouterr().out


class TestSingleProcessFallbackUnchanged:
    def test_single_process_contract_fails_on_unrecorded_and_passes_when_recorded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        expected_file = tmp_path / "expected_skips.txt"
        expected_file.write_text(
            "# header\n"
            "tests/kernels/test_known.py\tB200 required\n",
            encoding="utf-8",
        )
        _isolate_conftest(monkeypatch, expected_file)

        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/kernels/test_known.py::test_1", reason="B200 required")
        )
        pass_session = _FakeSession(_FakeConfig(contract=True), exitstatus=0)
        tests_conftest.pytest_sessionfinish(pass_session, 0)
        assert pass_session.exitstatus == 0

        # Add an unrecorded plain-string longrepr collect skip -> must fail.
        tests_conftest.pytest_collectreport(
            _make_report("tests/trainer/test_new.py", reason="missing dep", tuple_longrepr=False)
        )
        fail_session = _FakeSession(_FakeConfig(contract=True), exitstatus=0)
        tests_conftest.pytest_sessionfinish(fail_session, 0)
        assert fail_session.exitstatus == 1
        assert "tests/trainer/test_new.py: missing dep" in capsys.readouterr().out

    def test_single_process_without_flags_is_noop(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        expected_file = tmp_path / "expected_skips.txt"
        _isolate_conftest(monkeypatch, expected_file)

        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/kernels/test_any.py::test_1", reason="unrecorded")
        )
        session = _FakeSession(_FakeConfig(contract=False, update_expected_skips=False), exitstatus=0)
        tests_conftest.pytest_sessionfinish(session, 0)

        assert session.exitstatus == 0
        assert not expected_file.exists()

    def test_single_process_update_expected_skips_and_sessionstart_reset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        expected_file = tmp_path / "expected_skips.txt"
        observed = _isolate_conftest(monkeypatch, expected_file)
        observed.add(("tests/stale_from_prior_session.py", "stale"))

        tests_conftest.pytest_sessionstart(_FakeSession(_FakeConfig()))
        assert observed == set()

        tests_conftest.pytest_collectreport(
            _make_report("tests/vllm/test_x.py", reason="optional dependency 'vllm' is not installed")
        )
        tests_conftest.pytest_runtest_logreport(
            _make_report("tests/kernels/test_y.py::test_f", reason="CUDA required")
        )

        session = _FakeSession(_FakeConfig(update_expected_skips=True), exitstatus=0)
        tests_conftest.pytest_sessionfinish(session, 0)

        assert expected_file.read_text(encoding="utf-8") == (
            "tests/kernels/test_y.py\tCUDA required\n"
            "tests/vllm/test_x.py\toptional dependency 'vllm' is not installed\n"
        )
