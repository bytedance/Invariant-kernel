# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for tools/prepare_rl_assets.py (mocked network downloads).

Runs against real ``pyarrow`` / ``datasets`` / ``pandas`` / ``PIL`` whenever
installed (e.g. the RL runtime), and falls back to a faithful JSON-backed
parquet shim in minimal kernel-only environments so every CLI, schema,
cross-check, filter, and SHA-256 verification path runs with zero skips.
"""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import random
import shutil
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import prepare_rl_assets as pra


_HAS_REAL_PARQUET_STACK = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("pyarrow", "datasets", "pandas", "PIL")
)


def _install_parquet_shim_if_needed(monkeypatch: pytest.MonkeyPatch) -> bool:
    """Install a minimal file-backed pyarrow/datasets/pandas shim only when absent.

    Returns ``True`` when the real parquet stack is active, ``False`` when the
    minimal shim was installed.
    """
    if _HAS_REAL_PARQUET_STACK:
        return True

    def _encode_json(obj: Any) -> Any:
        if isinstance(obj, bytes):
            return {"__bytes_hex__": obj.hex()}
        if isinstance(obj, list):
            return [_encode_json(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _encode_json(v) for k, v in obj.items()}
        return obj

    def _decode_json(obj: Any) -> Any:
        if isinstance(obj, list):
            return [_decode_json(x) for x in obj]
        if isinstance(obj, dict):
            if set(obj.keys()) == {"__bytes_hex__"}:
                return bytes.fromhex(obj["__bytes_hex__"])
            return {k: _decode_json(v) for k, v in obj.items()}
        return obj

    class _FakeColumn:
        def __init__(self, values: list[Any]) -> None:
            self._values = list(values)

        def to_pylist(self) -> list[Any]:
            return list(self._values)

    class _FakeTable:
        def __init__(self, columns: dict[str, list[Any]]) -> None:
            self._columns = {k: list(v) for k, v in columns.items()}

        @property
        def column_names(self) -> list[str]:
            return list(self._columns.keys())

        @property
        def num_rows(self) -> int:
            if not self._columns:
                return 0
            return len(next(iter(self._columns.values())))

        def column(self, name: str) -> _FakeColumn:
            return _FakeColumn(self._columns[name])

        def slice(self, offset: int, length: int) -> _FakeTable:
            return _FakeTable({k: v[offset : offset + length] for k, v in self._columns.items()})

        def to_pylist(self) -> list[dict[str, Any]]:
            return [
                {k: self._columns[k][i] for k in self._columns}
                for i in range(self.num_rows)
            ]

        def to_pandas(self) -> _FakeDataFrame:
            return _FakeDataFrame(self.to_pylist())

        @classmethod
        def from_pylist(cls, rows: list[dict[str, Any]]) -> _FakeTable:
            if not rows:
                return cls({})
            keys = list(rows[0].keys())
            return cls({k: [r.get(k) for r in rows] for k in keys})

    class _FakeSeries:
        def __init__(self, values: list[Any]) -> None:
            self._values = list(values)

        def astype(self, typ: Any) -> _FakeSeries:
            return _FakeSeries([typ(v) for v in self._values])

        @property
        def str(self) -> _FakeStrAccessor:
            return _FakeStrAccessor(self._values)

        def between(self, lo: float, hi: float) -> list[bool]:
            return [lo <= float(v) <= hi for v in self._values]

        def __gt__(self, other: Any) -> _FakeBoolMask:
            return _FakeBoolMask([v > other for v in self._values])

        def __le__(self, other: Any) -> _FakeBoolMask:
            return _FakeBoolMask([v <= other for v in self._values])

    class _FakeBoolMask(list):
        def __and__(self, other: list[bool]) -> _FakeBoolMask:
            return _FakeBoolMask([bool(a and b) for a, b in zip(self, other, strict=True)])

    class _FakeStrAccessor:
        def __init__(self, values: list[Any]) -> None:
            self._values = values

        def strip(self) -> _FakeSeries:
            return _FakeSeries([str(v).strip() for v in self._values])

        def len(self) -> _FakeSeries:
            return _FakeSeries([len(str(v)) for v in self._values])

    class _FakeILoc:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def __getitem__(self, slc: slice) -> _FakeDataFrame:
            return _FakeDataFrame(self._rows[slc])

    class _FakeDataFrame:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = [dict(r) for r in rows]

        def __len__(self) -> int:
            return len(self._rows)

        @property
        def index(self) -> list[int]:
            return list(range(len(self._rows)))

        @property
        def iloc(self) -> _FakeILoc:
            return _FakeILoc(self._rows)

        def __getitem__(self, key: Any) -> Any:
            if isinstance(key, str):
                return _FakeSeries([r[key] for r in self._rows])
            return _FakeDataFrame([r for r, keep in zip(self._rows, key, strict=True) if keep])

        def __setitem__(self, key: str, values: Any) -> None:
            vals = values._values if isinstance(values, _FakeSeries) else list(values)
            for row, val in zip(self._rows, vals, strict=True):
                row[key] = val

        def drop_duplicates(self, col: str) -> _FakeDataFrame:
            seen: set[Any] = set()
            kept: list[dict[str, Any]] = []
            for row in self._rows:
                val = row[col]
                if val not in seen:
                    seen.add(val)
                    kept.append(row)
            return _FakeDataFrame(kept)

        def reset_index(self, drop: bool = False) -> _FakeDataFrame:
            del drop
            return _FakeDataFrame(self._rows)

        def sample(self, frac: float = 1.0, random_state: int = 0) -> _FakeDataFrame:
            del frac
            rows = list(self._rows)
            random.Random(random_state).shuffle(rows)
            return _FakeDataFrame(rows)

        def itertuples(self, index: bool = False):
            del index
            return (SimpleNamespace(**r) for r in self._rows)

        def to_parquet(self, path: Any, index: bool = False) -> None:
            del index
            _write_table(_FakeTable.from_pylist(self._rows), path)

    def _write_table(table: _FakeTable, path: Any) -> None:
        Path(path).write_text(
            json.dumps(_encode_json(table._columns), sort_keys=True),
            encoding="utf-8",
        )

    def _read_table(path: Any, columns: list[str] | None = None) -> _FakeTable:
        data = _decode_json(json.loads(Path(path).read_text(encoding="utf-8")))
        if columns is not None:
            data = {k: data[k] for k in columns}
        return _FakeTable(data)

    pa_mod = ModuleType("pyarrow")
    pa_mod.Table = _FakeTable  # type: ignore[attr-defined]
    pa_mod.table = lambda d: _FakeTable(d)  # type: ignore[attr-defined]
    pa_mod.array = lambda values, type=None: list(values)  # type: ignore[attr-defined]
    pa_mod.struct = lambda fields: ("struct", fields)  # type: ignore[attr-defined]
    pa_mod.list_ = lambda inner: ("list", inner)  # type: ignore[attr-defined]
    pa_mod.binary = lambda: "binary"  # type: ignore[attr-defined]
    pa_mod.string = lambda: "string"  # type: ignore[attr-defined]
    pa_mod.int64 = lambda: "int64"  # type: ignore[attr-defined]

    pq_mod = ModuleType("pyarrow.parquet")
    pq_mod.read_table = _read_table  # type: ignore[attr-defined]
    pq_mod.write_table = _write_table  # type: ignore[attr-defined]
    pa_mod.parquet = pq_mod  # type: ignore[attr-defined]

    pd_mod = ModuleType("pandas")
    pd_mod.DataFrame = _FakeDataFrame  # type: ignore[attr-defined]
    pd_mod.concat = lambda dfs, ignore_index=True: _FakeDataFrame(  # type: ignore[attr-defined]
        [r for df in dfs for r in df._rows]
    )

    class _FakeDataset:
        def __init__(self, table: _FakeTable) -> None:
            self._table = table

        def cast(self, features: Any) -> _FakeDataset:
            del features
            return self

        def to_parquet(self, path: str) -> None:
            _write_table(self._table, path)

        def __len__(self) -> int:
            return self._table.num_rows

        def __getitem__(self, idx: int) -> dict[str, Any]:
            row = self._table.to_pylist()[idx]
            if "images" in row:
                row = dict(row)
                row["images"] = [SimpleNamespace(size=(8, 8)) for _ in row["images"]]
            return row

    ds_mod = ModuleType("datasets")
    ds_mod.Dataset = _FakeDataset  # type: ignore[attr-defined]
    ds_mod.Features = lambda spec: spec  # type: ignore[attr-defined]
    ds_mod.Image = lambda: "image"  # type: ignore[attr-defined]
    ds_mod.Sequence = lambda inner: ("seq", inner)  # type: ignore[attr-defined]
    ds_mod.Value = lambda dtype: dtype  # type: ignore[attr-defined]
    ds_mod.load_dataset = lambda fmt, data_files, split="train": _FakeDataset(  # type: ignore[attr-defined]
        _read_table(data_files)
    )

    monkeypatch.setitem(sys.modules, "pyarrow", pa_mod)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq_mod)
    monkeypatch.setitem(sys.modules, "pandas", pd_mod)
    monkeypatch.setitem(sys.modules, "datasets", ds_mod)
    return False


def _make_png_bytes(width: int = 8, height: int = 8, color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    if importlib.util.find_spec("PIL") is None:
        return b"\x89PNG\r\n\x1a\nfake-png-payload"
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data, usedforsecurity=False).hexdigest()


def _isolate_hf_datasets_cache(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    """Redirect HF datasets parquet cache to ``tmp_path`` so tests stay fast and leave $HOME clean."""
    if not _HAS_REAL_PARQUET_STACK:
        return
    import datasets

    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(cache_dir))


def _skip_redundant_datasets_reverify(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep full PyArrow + SHA-256 verification while skipping redundant HF datasets cache reloads."""
    orig_verify = pra._verify_parquet_readable

    def _fast_verify(path: Path, *, required_columns: Any, check_datasets_load: bool = True) -> dict[str, Any]:
        del check_datasets_load
        return orig_verify(path, required_columns=required_columns, check_datasets_load=False)

    monkeypatch.setattr(pra, "_verify_parquet_readable", _fast_verify)


class TestCliAndResolution:
    def test_list_subcommand_prints_presets(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = pra.main(["list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "qwen35" in out
        assert "Qwen/Qwen3.5-35B-A3B" in out
        assert "gemma4" in out
        assert "google/gemma-4-26B-A4B-it" in out
        assert "geo3k" in out
        assert "dapo17k" in out
        assert "deepmath65" in out
        assert "mmr1_rl" in out
        assert "MMR1/MMR1-RL" in out

    def test_resolve_model_spec_presets_and_custom_repo(self, tmp_path: Path) -> None:
        preset, repo, rev, out_dir = pra.resolve_model_spec(
            "qwen35", None, None, tmp_path, None, None
        )
        assert preset is pra.MODEL_PRESETS["qwen35"]
        assert repo == "Qwen/Qwen3.5-35B-A3B"
        assert rev == pra.MODEL_PRESETS["qwen35"].default_revision
        assert out_dir == (tmp_path / "Qwen3.5-35B-A3B").resolve()

        preset_g, repo_g, rev_g, out_g = pra.resolve_model_spec(
            "gemma4", None, None, tmp_path, None, "custom-rev"
        )
        assert preset_g is pra.MODEL_PRESETS["gemma4"]
        assert repo_g == "google/gemma-4-26B-A4B-it"
        assert rev_g == "custom-rev"
        assert out_g == (tmp_path / "gemma-4-26B-A4B-it").resolve()

        preset_c, repo_c, rev_c, out_c = pra.resolve_model_spec(
            None, "org/custom-model-7B", None, tmp_path, None, None
        )
        assert preset_c is None
        assert repo_c == "org/custom-model-7B"
        assert rev_c is None
        assert out_c == (tmp_path / "custom-model-7B").resolve()

    def test_model_cli_requires_preset_or_repo_id(self) -> None:
        with pytest.raises(SystemExit) as excinfo:
            pra.main(["model"])
        assert excinfo.value.code == 2

    def test_format_hf_error_diagnostics(self) -> None:
        err_429 = RuntimeError("429 Too Many Requests")
        msg_429 = pra.format_hf_error("download model", "Qwen/Qwen3.5-35B-A3B", err_429, None)
        assert "HTTP 429" in msg_429
        assert "HF_ENDPOINT" in msg_429
        assert "--local-source" in msg_429

        err_401 = SimpleNamespace(response=SimpleNamespace(status_code=401))
        msg_401 = pra.format_hf_error("download model", "google/gemma-4-26B-A4B-it", err_401, None)  # type: ignore[arg-type]
        assert "HF_TOKEN" in msg_401


class TestModelPreparation:
    def test_model_download_mocked_snapshot_and_hub_verification(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config_bytes = json.dumps(
            {"model_type": "custom_moe", "architectures": ["CustomForCausalLM"]}
        ).encode("utf-8")
        shard_bytes = b"fake-safetensors-payload-0123456789"
        index_bytes = json.dumps(
            {
                "metadata": {"total_size": len(shard_bytes)},
                "weight_map": {"model.embed_tokens.weight": "model-00001-of-00001.safetensors"},
            }
        ).encode("utf-8")

        captured_kwargs: dict[str, Any] = {}

        def fake_snapshot_download(**kwargs: Any) -> str:
            captured_kwargs.update(kwargs)
            dest = Path(kwargs["local_dir"])
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "config.json").write_bytes(config_bytes)
            (dest / "model.safetensors.index.json").write_bytes(index_bytes)
            (dest / "model-00001-of-00001.safetensors").write_bytes(shard_bytes)
            return str(dest)

        class FakeHfApi:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            def model_info(self, repo_id: str, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    sha="abcdef1234567890",
                    siblings=[
                        SimpleNamespace(
                            rfilename="config.json",
                            size=len(config_bytes),
                            blob_id=_git_blob_sha1(config_bytes),
                            lfs=None,
                        ),
                        SimpleNamespace(
                            rfilename="model.safetensors.index.json",
                            size=len(index_bytes),
                            blob_id=_git_blob_sha1(index_bytes),
                            lfs=None,
                        ),
                        SimpleNamespace(
                            rfilename="model-00001-of-00001.safetensors",
                            size=len(shard_bytes),
                            blob_id=None,
                            lfs=SimpleNamespace(
                                size=len(shard_bytes),
                                sha256=hashlib.sha256(shard_bytes).hexdigest(),
                            ),
                        ),
                    ],
                )

        fake_hub = ModuleType("huggingface_hub")
        fake_hub.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
        fake_hub.HfApi = FakeHfApi  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

        out_dir = tmp_path / "models" / "my-model"
        rc = pra.main(
            [
                "model",
                "--repo-id",
                "org/my-model",
                "--revision",
                "abcdef1234567890",
                "--output-dir",
                str(out_dir),
                "--max-workers",
                "2",
                "--hash-workers",
                "2",
            ]
        )
        assert rc == 0
        assert captured_kwargs["repo_id"] == "org/my-model"
        assert captured_kwargs["revision"] == "abcdef1234567890"
        assert Path(captured_kwargs["local_dir"]) == out_dir.resolve()

        manifest = json.loads((out_dir / pra.MODEL_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert manifest["verified"] is True
        assert manifest["verified_against_hub"] is True
        assert manifest["file_count"] == 3
        assert manifest["structure"]["weight_shards"] == 1
        assert manifest["total_bytes"] == len(config_bytes) + len(index_bytes) + len(shard_bytes)

        # Verify-only should pass on intact files and fail closed on corruption.
        assert pra.main(
            [
                "model",
                "--repo-id",
                "org/my-model",
                "--revision",
                "abcdef1234567890",
                "--output-dir",
                str(out_dir),
                "--verify-only",
            ]
        ) == 0

        (out_dir / "model-00001-of-00001.safetensors").write_bytes(b"corrupted" + shard_bytes[9:])
        with pytest.raises(RuntimeError, match="Digest mismatch"):
            pra.prepare_model(
                repo_id="org/my-model",
                revision="abcdef1234567890",
                output_dir=out_dir,
                verify_only=True,
                log=lambda _: None,
            )

    def test_model_local_source_stages_only_official_files_and_resumes(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "nas_mirror"
        src.mkdir()
        (src / "config.json").write_text('{"model_type": "demo"}\n', encoding="utf-8")
        (src / "model-00001-of-00001.safetensors").write_bytes(b"weights-bytes")
        (src / "stray_eval_dir").mkdir()
        (src / "stray_eval_dir" / "junk.bin").write_bytes(b"ignore-me")

        dst = tmp_path / "nvme_model"
        result = pra.prepare_model(
            repo_id="org/demo",
            output_dir=dst,
            local_source=src,
            offline=True,
            log=lambda _: None,
        )
        assert result["source_mode"] == "local_source"
        assert (dst / "config.json").is_file()
        assert (dst / "model-00001-of-00001.safetensors").is_file()
        assert not (dst / "stray_eval_dir").exists()
        assert result["file_count"] == 2
        by_path = {f["path"]: f for f in result["files"]}
        assert by_path["config.json"]["content_identity_kind"] == "sha256_local"
        assert by_path["model-00001-of-00001.safetensors"]["content_identity_kind"] == "local_size"


class TestDatasetPreparation:
    @pytest.fixture(scope="class")
    def prepared_deepmath65(
        self, tmp_path_factory: pytest.TempPathFactory
    ) -> Iterator[tuple[Path, Path, dict[str, Any]]]:
        """Prepare DeepMath-65 once for schema, --verify-only, and copy-on-write tamper tests."""
        mp = pytest.MonkeyPatch()
        try:
            _install_parquet_shim_if_needed(mp)
            _skip_redundant_datasets_reverify(mp)
            import pyarrow as pa
            import pyarrow.parquet as pq

            base = tmp_path_factory.mktemp("prepared_deepmath65")
            raw_dir = base / "raw_deepmath" / "data"
            raw_dir.mkdir(parents=True)
            raw_table = pa.table(
                {
                    "question": [
                        "Q_low_diff",
                        "Q_ok_1",
                        "Q_ok_2",
                        "Q_ok_2",  # duplicate -> dropped
                        "Q_ok_3",
                        "Q_long_ans",
                        "Q_high_diff",
                        "Q_ok_4",
                    ],
                    "final_answer": [
                        "1",
                        " 42 ",
                        "7",
                        "7",
                        "13",
                        "x" * 55,  # > 50 chars -> dropped
                        "9",
                        "99",
                    ],
                    "difficulty": [5.0, 6.5, 7.0, 7.0, 7.5, 7.5, 8.5, 8.0],
                }
            )
            pq.write_table(raw_table, raw_dir / "train-00000-of-00001.parquet")

            out_dir = base / "datasets" / "deepmath65"
            res = pra.prepare_dataset(
                "deepmath65",
                output_dir=out_dir,
                local_source=base / "raw_deepmath",
                seed=0,
                val_size=1,
                log=lambda _: None,
            )
            yield base / "raw_deepmath", out_dir, res
        finally:
            mp.undo()

    def test_geo3k_parquet_schema_and_prompt_styles(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_parquet_shim_if_needed(monkeypatch)
        _isolate_hf_datasets_cache(monkeypatch, tmp_path / "hf_cache")
        import pyarrow as pa
        import pyarrow.parquet as pq
        from datasets import load_dataset

        raw_dir = tmp_path / "raw_geo3k" / "data"
        raw_dir.mkdir(parents=True)
        png = _make_png_bytes()
        img_type = pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))

        def write_raw(path: Path, count: int, prefix: str) -> None:
            tbl = pa.table(
                {
                    "images": pa.array([[{"bytes": png, "path": f"{prefix}_{i}.png"}] for i in range(count)], type=img_type),
                    "problem": pa.array([f"<image>Find x for {prefix} {i}." for i in range(count)], type=pa.string()),
                    "answer": pa.array([str(i + 1) for i in range(count)], type=pa.string()),
                }
            )
            pq.write_table(tbl, path)

        write_raw(raw_dir / "train-00000-of-00001.parquet", 4, "train")
        write_raw(raw_dir / "test-00000-of-00001.parquet", 2, "test")

        out_dir = tmp_path / "datasets" / "geo3k"
        rc = pra.main(
            [
                "dataset",
                "geo3k",
                "--local-source",
                str(tmp_path / "raw_geo3k"),
                "--output-dir",
                str(out_dir),
                "--prompt-style",
                "verl-default",
            ]
        )
        assert rc == 0

        train_tbl = pq.read_table(out_dir / "train.parquet")
        test_tbl = pq.read_table(out_dir / "test.parquet")
        assert train_tbl.num_rows == 4
        assert test_tbl.num_rows == 2
        assert set(train_tbl.column_names) == {
            "images",
            "data_source",
            "prompt",
            "ability",
            "reward_model",
            "extra_info",
        }
        row0 = train_tbl.slice(0, 1).to_pylist()[0]
        assert row0["data_source"] == "hiyouga/geometry3k"
        assert row0["ability"] == "math"
        assert row0["reward_model"] == {"ground_truth": "1", "style": "rule"}
        assert row0["extra_info"] == {
            "answer": "1",
            "index": 0,
            "question": "<image>Find x for train 0.",
            "split": "train",
        }
        assert row0["prompt"][0]["role"] == "user"
        assert "<think> </think>" in row0["prompt"][0]["content"]
        assert "\\boxed{}" in row0["prompt"][0]["content"]

        # Verify datasets decodes images into PIL.Image objects cleanly.
        ds = load_dataset("parquet", data_files=str(out_dir / "train.parquet"), split="train")
        assert len(ds) == 4
        assert ds[0]["images"][0].size == (8, 8)

        # Verify concise-boxed prompt style works via --force.
        _skip_redundant_datasets_reverify(monkeypatch)
        out_concise = tmp_path / "datasets" / "geo3k_concise"
        pra.prepare_dataset(
            "geo3k",
            output_dir=out_concise,
            local_source=tmp_path / "raw_geo3k",
            prompt_style="concise-boxed",
            log=lambda _: None,
        )
        concise_row0 = pq.read_table(out_concise / "train.parquet").slice(0, 1).to_pylist()[0]
        assert concise_row0["prompt"][0]["content"].endswith(pra.GEO3K_CONCISE_BOXED_INSTRUCTION)

    def test_dapo17k_crosscheck_and_conflict_exclusion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_parquet_shim_if_needed(monkeypatch)
        _skip_redundant_datasets_reverify(monkeypatch)
        import pyarrow as pa
        import pyarrow.parquet as pq

        src_dir = tmp_path / "raw_dapo"
        src_dir.mkdir()

        def make_row(idx: int, problem: str, gt: str, suffix: str) -> dict[str, Any]:
            return {
                "data_source": "math_dapo",
                "prompt": [{"role": "user", "content": problem + suffix}],
                "ability": "MATH",
                "reward_model": {"style": "rule-lighteval/MATH_v2", "ground_truth": gt},
                "extra_info": {"index": idx},
                "__index_level_0__": idx,
            }

        # 5 rows: 2 distinct clean rows, 1 exact non-conflicting dup, 1 conflicting pair.
        real_rows = [
            make_row(0, "Compute 1+1.", "2", pra.DAPO_REAL_SUFFIX),
            make_row(1, "Compute 2+2.", "4", pra.DAPO_REAL_SUFFIX),
            make_row(2, "Compute 2+2.", "4", pra.DAPO_REAL_SUFFIX),
            make_row(3, "Ambiguous problem.", "5", pra.DAPO_REAL_SUFFIX),
            make_row(4, "Ambiguous problem.", "6", pra.DAPO_REAL_SUFFIX),
        ]
        sppo_rows = [
            make_row(0, "Compute 1+1. ", "2", pra.DAPO_SPPO_SUFFIX),
            make_row(1, "Compute 2+2. ", "4", pra.DAPO_SPPO_SUFFIX),
            make_row(2, "Compute 2+2. ", "4", pra.DAPO_SPPO_SUFFIX),
            make_row(3, "Ambiguous problem. ", "5", pra.DAPO_SPPO_SUFFIX),
            make_row(4, "Ambiguous problem. ", "6", pra.DAPO_SPPO_SUFFIX),
        ]
        pq.write_table(pa.Table.from_pylist(real_rows), src_dir / "deduplicated-mirror.parquet")
        pq.write_table(pa.Table.from_pylist(sppo_rows), src_dir / "sppo-dedup.parquet")

        out_dedup = tmp_path / "dapo_dedup"
        res_dedup = pra.prepare_dataset(
            "dapo17k",
            output_dir=out_dedup,
            local_source=src_dir,
            policy="dedup-exclude-conflicts",
            log=lambda _: None,
        )
        assert res_dedup["rows"]["train"] == 2
        assert len(res_dedup["conflicts"]) == 1
        train_tbl = pq.read_table(out_dedup / "train.parquet")
        assert "__index_level_0__" not in train_tbl.column_names
        assert [r["extra_info"]["index"] for r in train_tbl.to_pylist()] == [0, 1]
        assert (out_dedup / "input-check.parquet").is_file()
        assert json.loads((out_dedup / "row-ids.json").read_text(encoding="utf-8")) == [0, 1]

        out_preserve = tmp_path / "dapo_preserve"
        res_preserve = pra.prepare_dataset(
            "dapo17k",
            output_dir=out_preserve,
            local_source=src_dir,
            policy="preserve",
            log=lambda _: None,
        )
        assert res_preserve["rows"]["train"] == 5

    def test_deepmath65_filtering_and_verl_schema(
        self,
        prepared_deepmath65: tuple[Path, Path, dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_parquet_shim_if_needed(monkeypatch)
        import pyarrow.parquet as pq

        _raw_dir, out_dir, res = prepared_deepmath65
        assert res["rows"] == {"raw": 8, "filtered": 4, "train": 3, "val": 1}
        train_rows = pq.read_table(out_dir / "train.parquet").to_pylist()
        val_rows = pq.read_table(out_dir / "val.parquet").to_pylist()
        assert len(train_rows) == 3
        assert len(val_rows) == 1
        all_rows = train_rows + val_rows
        assert {r["reward_model"]["ground_truth"] for r in all_rows} == {"42", "7", "13", "99"}
        assert all(r["data_source"] == "math_dapo_boxed" for r in all_rows)
        assert all(r["ability"] == "MATH" for r in all_rows)
        assert all(
            r["prompt"][0]["content"].endswith(pra.DEEPMATH_PROMPT_SUFFIX)
            for r in all_rows
        )
        assert {r["extra_info"]["index"] for r in all_rows} == {
            "deepmath-1",
            "deepmath-2",
            "deepmath-4",
            "deepmath-7",
        }

    def test_dataset_verify_only_and_corruption_detection(
        self,
        prepared_deepmath65: tuple[Path, Path, dict[str, Any]],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_parquet_shim_if_needed(monkeypatch)
        _skip_redundant_datasets_reverify(monkeypatch)
        import pyarrow as pa
        import pyarrow.parquet as pq

        _raw_dir, shared_out_dir, _res = prepared_deepmath65
        assert pra.main(
            ["dataset", "deepmath65", "--output-dir", str(shared_out_dir), "--verify-only"]
        ) == 0

        # Copy prepared output to an isolated directory before tampering so the shared fixture stays clean.
        out_dir = tmp_path / "deepmath_out"
        shutil.copytree(shared_out_dir, out_dir)

        # Overwrite val.parquet with different content -> manifest SHA mismatch must fail closed.
        pq.write_table(
            pa.table(
                {
                    "data_source": ["math_dapo_boxed"],
                    "prompt": [[{"content": "tampered", "role": "user"}]],
                    "ability": ["MATH"],
                    "reward_model": [{"ground_truth": "0", "style": "rule-lighteval/MATH_v2"}],
                    "extra_info": [{"index": "deepmath-999"}],
                }
            ),
            out_dir / "val.parquet",
        )
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            pra.prepare_dataset(
                "deepmath65",
                output_dir=out_dir,
                verify_only=True,
                log=lambda _: None,
            )

    def test_configure_hf_transfer_guards_missing_package(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_ENABLE_HF_TRANSFER", "1")
        monkeypatch.setattr(pra.importlib.util, "find_spec", lambda name: None)
        backend = pra.configure_hf_transfer()
        assert backend == "standard"
        assert pra.os.environ["HF_HUB_ENABLE_HF_TRANSFER"] == "0"

        monkeypatch.delenv("HF_HUB_ENABLE_HF_TRANSFER", raising=False)
        monkeypatch.setattr(
            pra.importlib.util,
            "find_spec",
            lambda name: object() if name == "hf_transfer" else None,
        )
        assert pra.configure_hf_transfer() == "hf_transfer"
        assert pra.os.environ["HF_HUB_ENABLE_HF_TRANSFER"] == "1"

    def test_mmr1_rl_multishard_resize_shuffle_and_verify_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_parquet_shim_if_needed(monkeypatch)
        _isolate_hf_datasets_cache(monkeypatch, tmp_path / "hf_cache")
        from PIL import Image as PILImage
        import pyarrow as pa
        import pyarrow.parquet as pq
        from datasets import load_dataset

        raw_dir = tmp_path / "raw_mmr1" / "data"
        raw_dir.mkdir(parents=True)

        # Normal image (64x64 = 4,096 <= max_pixels=16,384) -> preserved byte-for-byte.
        normal_png = _make_png_bytes(64, 64, color=(10, 80, 190))
        # Oversized 2:1 image (256x128 = 32,768 > 16,384) -> resized preserving aspect ratio to multiples of 32.
        oversized_png = _make_png_bytes(256, 128, color=(200, 40, 60))
        # Extreme aspect ratio (800x40 = 32,000 > 16,384) -> exercises while-loop decrement to <= max_pixels.
        wide_png = _make_png_bytes(800, 40, color=(40, 200, 90))
        # Second small image for a 2-image row.
        small_png_2 = _make_png_bytes(32, 32, color=(120, 120, 120))

        img_type = pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))

        shard0 = pa.table(
            {
                "images": pa.array(
                    [
                        [{"bytes": normal_png, "path": "img/normal_0.jpg"}],
                        [{"bytes": oversized_png, "path": "img/big_1.jpg"}],
                        [{"bytes": wide_png, "path": ""}],
                    ],
                    type=img_type,
                ),
                "problem": pa.array(
                    [
                        "<image>\nCompute 3 + 4.  ",
                        "Find the area of the rectangle.",  # missing <image>, 1 image -> normalized
                        f"<image>\nAlready suffixed?{pra.MMR1_RL_PROMPT_SUFFIX}",
                    ],
                    type=pa.string(),
                ),
                "answer": pa.array([" 7 ", "12", "42"], type=pa.string()),
            }
        )
        shard1 = pa.table(
            {
                "images": pa.array(
                    [
                        [
                            {"bytes": normal_png, "path": "img/pair_a.png"},
                            {"bytes": small_png_2, "path": "img/pair_b.png"},
                        ],
                        [{"bytes": normal_png, "path": "img/norm_4.png"}],
                    ],
                    type=img_type,
                ),
                "problem": pa.array(
                    [
                        "<image>Compare with <image> and find x.",
                        "<image>Solve 2x = 10.",
                    ],
                    type=pa.string(),
                ),
                "answer": pa.array(["9", "5"], type=pa.string()),
            }
        )
        pq.write_table(shard0, raw_dir / "train-00000-of-00002.parquet")
        pq.write_table(shard1, raw_dir / "train-00001-of-00002.parquet")

        max_pixels = 16_384  # 128 * 128
        orig_pil_max = PILImage.MAX_IMAGE_PIXELS
        out_dir = tmp_path / "datasets" / "mmr1_rl"
        rc = pra.main(
            [
                "dataset",
                "mmr1_rl",
                "--local-source",
                str(tmp_path / "raw_mmr1"),
                "--output-dir",
                str(out_dir),
                "--max-pixels",
                str(max_pixels),
                "--seed",
                "7",
            ]
        )
        assert rc == 0
        assert PILImage.MAX_IMAGE_PIXELS == orig_pil_max

        manifest = json.loads((out_dir / pra.DATASET_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert manifest["preset"] == "mmr1_rl"
        assert manifest["dataset"] == "MMR1-RL"
        assert manifest["source"]["repo_id"] == pra.MMR1_RL_REPO_ID
        assert manifest["source"]["revision"] == pra.MMR1_RL_DEFAULT_REVISION
        assert manifest["max_pixels"] == max_pixels
        assert manifest["seed"] == 7
        assert manifest["filter_policy"] == "rule-gradable"
        assert manifest["max_train_rows"] == pra.MMR1_RL_DEFAULT_MAX_TRAIN_ROWS
        assert manifest["dropped_ungradable"] == 0
        assert manifest["category_counts"] == {"plain_number": 5}
        assert manifest["filtered_category_counts"] == {"plain_number": 5}
        assert manifest["resized_images"] == 2
        assert manifest["prompt_suffix"] == pra.MMR1_RL_PROMPT_SUFFIX
        assert manifest["rows"] == {
            "raw": 5,
            "filtered": 5,
            "dropped_ungradable": 0,
            "train": 5,
            "input_check": 5,
        }
        assert set(manifest["files"].keys()) == {"train.parquet", "input-check.parquet"}
        assert manifest["output_dir"] == str(out_dir.resolve())
        assert manifest["created_at"]

        train_tbl = pq.read_table(out_dir / "train.parquet")
        check_tbl = pq.read_table(out_dir / "input-check.parquet")
        assert train_tbl.num_rows == 5
        assert check_tbl.num_rows == 5
        assert set(train_tbl.column_names) == {
            "images",
            "data_source",
            "prompt",
            "ability",
            "reward_model",
            "extra_info",
        }

        rows = train_tbl.to_pylist()
        # Deterministic shuffle matches random.Random(7).shuffle(range(5)).
        expected_order = list(range(5))
        random.Random(7).shuffle(expected_order)
        assert [r["extra_info"]["index"] for r in rows] == expected_order

        by_raw_idx = {r["extra_info"]["index"]: r for r in rows}

        # Row 0: normal image preserved byte-for-byte + exact prompt suffix appended.
        r0 = by_raw_idx[0]
        assert r0["data_source"] == "MMR1/MMR1-RL"
        assert r0["ability"] == "math"
        assert r0["reward_model"] == {"style": "rule", "ground_truth": "7"}
        assert r0["extra_info"]["split"] == "train"
        assert r0["extra_info"]["answer"] == "7"
        assert r0["images"][0]["bytes"] == normal_png
        assert r0["images"][0]["path"] == "img/normal_0.jpg"
        assert r0["prompt"] == [
            {"role": "user", "content": f"<image>\nCompute 3 + 4.{pra.MMR1_RL_PROMPT_SUFFIX}"}
        ]

        # Row 1: missing <image> normalized + oversized 256x128 resized to <= max_pixels & multiples of 32.
        r1 = by_raw_idx[1]
        assert r1["extra_info"]["question"].count("<image>") == 1
        assert r1["images"][0]["path"] == "img/big_1.png"
        assert r1["images"][0]["bytes"] != oversized_png
        with PILImage.open(io.BytesIO(r1["images"][0]["bytes"])) as im1:
            w1, h1 = im1.size
            assert im1.format == "PNG"
            assert w1 % 32 == 0 and h1 % 32 == 0
            assert w1 * h1 <= max_pixels
            assert w1 > h1  # 2:1 aspect preserved

        # Row 2: wide 800x40 resized to <= max_pixels & multiples of 32; empty path stays empty; suffix not duplicated.
        r2 = by_raw_idx[2]
        assert r2["images"][0]["path"] == ""
        assert r2["prompt"][0]["content"].count("\\boxed{}") == 1
        with PILImage.open(io.BytesIO(r2["images"][0]["bytes"])) as im2:
            w2, h2 = im2.size
            assert w2 % 32 == 0 and h2 % 32 == 0
            assert w2 * h2 <= max_pixels

        # Row 3: multi-image row keeps both images untouched.
        r3 = by_raw_idx[3]
        assert len(r3["images"]) == 2
        assert r3["images"][0]["bytes"] == normal_png
        assert r3["images"][1]["bytes"] == small_png_2

        # HF datasets decodes PIL images natively.
        ds = load_dataset("parquet", data_files=str(out_dir / "train.parquet"), split="train")
        assert len(ds) == 5
        assert ds[0]["images"][0].size[0] > 0

        # Non-force rerun with identical (max_pixels, seed, revision) hits verified cache.
        _skip_redundant_datasets_reverify(monkeypatch)
        cached = pra.prepare_dataset(
            "mmr1_rl",
            output_dir=out_dir,
            local_source=tmp_path / "raw_mmr1",
            max_pixels=max_pixels,
            seed=7,
            log=lambda _: None,
        )
        assert cached["status"] == "verified"

        # --verify-only succeeds cleanly.
        assert (
            pra.main(["dataset", "mmr1_rl", "--output-dir", str(out_dir), "--verify-only"])
            == 0
        )

        # Different seed produces identical row set in a different deterministic order.
        out_seed_1 = tmp_path / "datasets" / "mmr1_rl_seed1"
        pra.prepare_dataset(
            "mmr1_rl",
            output_dir=out_seed_1,
            local_source=tmp_path / "raw_mmr1",
            max_pixels=max_pixels,
            seed=1,
            log=lambda _: None,
        )
        order_seed_1 = [
            r["extra_info"]["index"] for r in pq.read_table(out_seed_1 / "train.parquet").to_pylist()
        ]
        expected_order_1 = list(range(5))
        random.Random(1).shuffle(expected_order_1)
        assert order_seed_1 == expected_order_1
        assert order_seed_1 != expected_order

        # Mismatched <image> tag count vs image count must fail closed with RuntimeError.
        bad_dir = tmp_path / "bad_mmr1"
        bad_dir.mkdir()
        bad_tbl = pa.table(
            {
                "images": pa.array(
                    [[{"bytes": normal_png, "path": "a.png"}, {"bytes": small_png_2, "path": "b.png"}]],
                    type=img_type,
                ),
                "problem": pa.array(["No image tags for two images."], type=pa.string()),
                "answer": pa.array(["1"], type=pa.string()),
            }
        )
        pq.write_table(bad_tbl, bad_dir / "train-00000-of-00001.parquet")
        with pytest.raises(RuntimeError, match="<image>"):
            pra.prepare_dataset(
                "mmr1_rl",
                output_dir=tmp_path / "bad_mmr1_out",
                local_source=bad_dir,
                max_pixels=max_pixels,
                log=lambda _: None,
            )

    def test_mmr1_rl_rule_gradable_filter_policy_and_all_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_parquet_shim_if_needed(monkeypatch)
        _skip_redundant_datasets_reverify(monkeypatch)
        import pyarrow as pa
        import pyarrow.parquet as pq

        raw_dir = tmp_path / "raw_mmr1_filter" / "data"
        raw_dir.mkdir(parents=True)
        png = _make_png_bytes(32, 32, color=(40, 100, 180))
        img_type = pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))

        raw_answers = [
            "Graph C",  # prefix_mc -> "C"
            "61°",  # num_plus_unit -> "61^\\circ"
            "0.3s",  # num_plus_unit -> "0.3 s"
            "48π (approximately 150.8).",  # clean_math_expr -> "48\\pi"
            "Yes.",  # yes_no_bool -> "yes"
            "Pinterest",  # dropped (prose false positive)
            "∠AEB = ∠ADC",  # dropped (geometry proof)
            "20–25 mg/L",  # dropped (range)
            "ρ<sub>A</sub> < ρ<sub>B</sub>",  # dropped (HTML)
        ]
        tbl = pa.table(
            {
                "images": pa.array(
                    [[{"bytes": png, "path": f"img_{i}.png"}] for i in range(len(raw_answers))],
                    type=img_type,
                ),
                "problem": pa.array(
                    [f"<image>\nProblem {i}" for i in range(len(raw_answers))],
                    type=pa.string(),
                ),
                "answer": pa.array(raw_answers, type=pa.string()),
            }
        )
        pq.write_table(tbl, raw_dir / "train-00000-of-00001.parquet")

        out_clean = tmp_path / "mmr1_clean"
        rc = pra.main(
            [
                "dataset",
                "mmr1_rl",
                "--local-source",
                str(tmp_path / "raw_mmr1_filter"),
                "--output-dir",
                str(out_clean),
                "--seed",
                "0",
            ]
        )
        assert rc == 0
        manifest = json.loads((out_clean / pra.DATASET_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert manifest["filter_policy"] == "rule-gradable"
        assert manifest["max_train_rows"] == pra.MMR1_RL_DEFAULT_MAX_TRAIN_ROWS
        assert manifest["dropped_ungradable"] == 4
        assert manifest["rows"] == {
            "raw": 9,
            "filtered": 5,
            "dropped_ungradable": 4,
            "train": 5,
            "input_check": 5,
        }
        assert manifest["category_counts"] == {
            "clean_math_expr": 1,
            "num_plus_unit": 2,
            "prefix_mc": 1,
            "yes_no_bool": 1,
        }
        assert manifest["filtered_category_counts"] == manifest["category_counts"]
        rows = pq.read_table(out_clean / "train.parquet").to_pylist()
        by_idx = {r["extra_info"]["index"]: r for r in rows}
        assert set(by_idx.keys()) == {0, 1, 2, 3, 4}
        assert by_idx[0]["reward_model"]["ground_truth"] == "C"
        assert by_idx[0]["extra_info"]["answer"] == "C"
        assert by_idx[1]["reward_model"]["ground_truth"] == r"61^\circ"
        assert by_idx[2]["reward_model"]["ground_truth"] == "0.3 s"
        assert by_idx[3]["reward_model"]["ground_truth"] == r"48\pi"
        assert by_idx[4]["reward_model"]["ground_truth"] == "yes"

        # Switching --filter-policy to "all" on the same output dir rebuilds without --force.
        res_all = pra.prepare_dataset(
            "mmr1_rl",
            output_dir=out_clean,
            local_source=tmp_path / "raw_mmr1_filter",
            seed=0,
            filter_policy="all",
            log=lambda _: None,
        )
        assert res_all["filter_policy"] == "all"
        assert res_all["dropped_ungradable"] == 0
        assert res_all["rows"] == {
            "raw": 9,
            "filtered": 9,
            "dropped_ungradable": 0,
            "train": 9,
            "input_check": 9,
        }
        assert pq.read_table(out_clean / "train.parquet").num_rows == 9

        # --verify-only must reject mismatched filter_policy ("all" vs default "rule-gradable").
        with pytest.raises(RuntimeError, match=r"filter_policy.*--force"):
            pra.prepare_dataset(
                "mmr1_rl",
                output_dir=out_clean,
                verify_only=True,
                log=lambda _: None,
            )
        # --verify-only with matching --filter-policy all succeeds cleanly.
        verified_all = pra.prepare_dataset(
            "mmr1_rl",
            output_dir=out_clean,
            filter_policy="all",
            verify_only=True,
            log=lambda _: None,
        )
        assert verified_all["filter_policy"] == "all"

        # --verify-only must also reject legacy unfiltered manifests missing the filter_policy key.
        manifest_path = out_clean / pra.DATASET_MANIFEST_FILENAME
        legacy_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        legacy_manifest.pop("filter_policy", None)
        pra.write_json_atomic(manifest_path, legacy_manifest)
        with pytest.raises(RuntimeError, match=r"filter_policy=None.*--force"):
            pra.prepare_dataset(
                "mmr1_rl",
                output_dir=out_clean,
                verify_only=True,
                log=lambda _: None,
            )

    def test_mmr1_rl_max_train_rows_downsampling_cache_and_verify_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_parquet_shim_if_needed(monkeypatch)
        _skip_redundant_datasets_reverify(monkeypatch)
        import collections
        import pyarrow as pa
        import pyarrow.parquet as pq

        assert pra.MMR1_RL_DEFAULT_MAX_TRAIN_ROWS == 2560

        raw_dir = tmp_path / "raw_mmr1_downsample" / "data"
        raw_dir.mkdir(parents=True)
        png = _make_png_bytes(32, 32, color=(60, 140, 200))
        img_type = pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))

        # 5 gradable rows across 4 distinct categories + 2 ungradable rows.
        raw_items = [
            ("Graph C", "prefix_mc"),
            ("61°", "num_plus_unit"),
            ("0.3s", "num_plus_unit"),
            ("48π (approximately 150.8).", "clean_math_expr"),
            ("Yes.", "yes_no_bool"),
            ("Pinterest", None),
            ("∠AEB = ∠ADC", None),
        ]
        tbl = pa.table(
            {
                "images": pa.array(
                    [[{"bytes": png, "path": f"img_{i}.png"}] for i in range(len(raw_items))],
                    type=img_type,
                ),
                "problem": pa.array(
                    [f"<image>\nProblem {i}" for i in range(len(raw_items))],
                    type=pa.string(),
                ),
                "answer": pa.array([ans for ans, _ in raw_items], type=pa.string()),
            }
        )
        pq.write_table(tbl, raw_dir / "train-00000-of-00001.parquet")

        # Expected deterministic shuffle order over the 5 clean rows (raw indices 0..4) under seed=0.
        expected_shuffled = [(i, raw_items[i][1]) for i in range(5)]
        random.Random(0).shuffle(expected_shuffled)
        expected_prefix_3 = expected_shuffled[:3]
        expected_kept_cats_3 = dict(
            sorted(collections.Counter(cat for _, cat in expected_prefix_3).items())
        )
        expected_filtered_cats = {
            "clean_math_expr": 1,
            "num_plus_unit": 2,
            "prefix_mc": 1,
            "yes_no_bool": 1,
        }

        out_dir = tmp_path / "mmr1_downsampled"
        rc = pra.main(
            [
                "dataset",
                "mmr1_rl",
                "--local-source",
                str(tmp_path / "raw_mmr1_downsample"),
                "--output-dir",
                str(out_dir),
                "--seed",
                "0",
                "--max-train-rows",
                "3",
            ]
        )
        assert rc == 0
        manifest = json.loads((out_dir / pra.DATASET_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        assert manifest["max_train_rows"] == 3
        assert manifest["rows"] == {
            "raw": 7,
            "filtered": 5,
            "dropped_ungradable": 2,
            "train": 3,
            "input_check": 3,
        }
        assert manifest["filtered_category_counts"] == expected_filtered_cats
        assert manifest["category_counts"] == expected_kept_cats_3
        assert sum(manifest["category_counts"].values()) == 3
        assert sum(manifest["filtered_category_counts"].values()) == 5

        train_rows = pq.read_table(out_dir / "train.parquet").to_pylist()
        assert [r["extra_info"]["index"] for r in train_rows] == [i for i, _ in expected_prefix_3]

        # Identical max_train_rows=3 hits verified cache.
        cached = pra.prepare_dataset(
            "mmr1_rl",
            output_dir=out_dir,
            local_source=tmp_path / "raw_mmr1_downsample",
            seed=0,
            max_train_rows=3,
            log=lambda _: None,
        )
        assert cached["status"] == "verified"

        # --verify-only succeeds with matching --max-train-rows 3.
        assert (
            pra.main(
                [
                    "dataset",
                    "mmr1_rl",
                    "--output-dir",
                    str(out_dir),
                    "--max-train-rows",
                    "3",
                    "--verify-only",
                ]
            )
            == 0
        )

        # --verify-only rejects mismatched max_train_rows (default 2560 vs prepared 3).
        with pytest.raises(RuntimeError, match=r"max_train_rows=3.*--force.*--max-train-rows 2560"):
            pra.prepare_dataset(
                "mmr1_rl",
                output_dir=out_dir,
                verify_only=True,
                log=lambda _: None,
            )

        # Changing max_train_rows to 0 (keep all) on same output_dir rebuilds without --force.
        res_all = pra.prepare_dataset(
            "mmr1_rl",
            output_dir=out_dir,
            local_source=tmp_path / "raw_mmr1_downsample",
            seed=0,
            max_train_rows=0,
            log=lambda _: None,
        )
        assert res_all["max_train_rows"] == 0
        assert res_all["rows"] == {
            "raw": 7,
            "filtered": 5,
            "dropped_ungradable": 2,
            "train": 5,
            "input_check": 5,
        }
        assert res_all["category_counts"] == expected_filtered_cats
        assert res_all["filtered_category_counts"] == expected_filtered_cats
        all_train_rows = pq.read_table(out_dir / "train.parquet").to_pylist()
        assert [r["extra_info"]["index"] for r in all_train_rows] == [
            i for i, _ in expected_shuffled
        ]

        # --verify-only rejects legacy manifests missing the max_train_rows key.
        manifest_path = out_dir / pra.DATASET_MANIFEST_FILENAME
        legacy_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        legacy_manifest.pop("max_train_rows", None)
        pra.write_json_atomic(manifest_path, legacy_manifest)
        with pytest.raises(RuntimeError, match=r"max_train_rows=None.*--force.*--max-train-rows"):
            pra.prepare_dataset(
                "mmr1_rl",
                output_dir=out_dir,
                verify_only=True,
                log=lambda _: None,
            )

        # Negative --max-train-rows is rejected.
        with pytest.raises(ValueError, match="--max-train-rows"):
            pra.prepare_dataset(
                "mmr1_rl",
                output_dir=out_dir,
                local_source=tmp_path / "raw_mmr1_downsample",
                max_train_rows=-1,
                log=lambda _: None,
            )


def test_prepare_model_symlink_staging_zero_copy(tmp_path: Path) -> None:
    src = tmp_path / "nas_model"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
        encoding="utf-8",
    )
    (src / "model-00001-of-00001.safetensors").write_bytes(b"fake-shard-bytes")
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 16},
                "weight_map": {"w": "model-00001-of-00001.safetensors"},
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "local_model"
    manifest = pra.prepare_model(
        repo_id="org/fake-model",
        local_source=src,
        output_dir=out,
        symlink=True,
        offline=True,
        log=lambda _: None,
    )
    assert manifest["source_mode"] == "local_source_symlink"
    assert (out / "model-00001-of-00001.safetensors").is_symlink()
    assert (out / "model-00001-of-00001.safetensors").resolve() == (src / "model-00001-of-00001.safetensors").resolve()
    shard_rec = next(f for f in manifest["files"] if f["path"] == "model-00001-of-00001.safetensors")
    assert shard_rec["content_identity_kind"] == "symlink_size"
    cfg_rec = next(f for f in manifest["files"] if f["path"] == "config.json")
    assert cfg_rec["content_identity_kind"] == "sha256_local"

    with pytest.raises(ValueError, match="--symlink requires --local-source"):
        pra.prepare_model(repo_id="org/fake-model", output_dir=out, symlink=True, log=lambda _: None)
