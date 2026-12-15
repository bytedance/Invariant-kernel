# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Opt-in installed-byte preflight for reproducible model validation."""
import hashlib
import importlib.util
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def package_inventory(root):
    """Hash a complete dependency payload, excluding generated Python caches."""
    root = Path(root)
    files = {}
    for target in sorted(root.rglob("*")):
        if "__pycache__" in target.relative_to(root).parts or target.suffix == ".pyc":
            continue
        if target.is_symlink():
            raise RuntimeError(f"runtime dependency symlink: {target}")
        if target.is_file():
            files[str(target.relative_to(root))] = sha256(target)
    return files


def _verify_canonical_dependencies(manifest, roots):
    """Opt-in fixed DeepGEMM import path; never relax other distribution checks.

    DeepGEMM includes its lexical package path in native compiler cache keys.
    A declared, byte-identical copy lets separate environments reuse those keys.
    Both the installed duplicate and canonical copy remain fully verified.
    """
    records = manifest.get("canonical_dependencies", {})
    if set(records) - {"deep-gemm"}:
        raise RuntimeError("unsupported canonical dependency")
    result = {}
    for name, record in records.items():
        dist = manifest["distributions"][name]
        if record["wheel_sha256"] != dist["wheel_sha256"]:
            raise RuntimeError("canonical dependency wheel identity mismatch")
        root = Path(record["import_root"])
        if not root.is_absolute() or root != root.resolve():
            raise RuntimeError("canonical dependency requires a stable absolute import root")
        if sorted(p.name for p in root.iterdir()) != ["deep_gemm"]:
            raise RuntimeError("canonical import root must expose only deep_gemm")
        package = root / "deep_gemm"
        if package.is_symlink():
            raise RuntimeError("canonical dependency package symlink")
        files = record["files"]
        if "__init__.py" not in files or not any(
                p.startswith("_C.") and p.endswith(".so") for p in files):
            raise RuntimeError("canonical dependency initializer/extension missing")
        identity = hashlib.sha256(json.dumps(
            files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if identity != record["package_tree_sha256"]:
            raise RuntimeError("canonical dependency tree identity mismatch")
        if package_inventory(package) != files:
            raise RuntimeError("canonical dependency bytes/inventory mismatch")
        if package_inventory(roots[name] / "deep_gemm") != files:
            raise RuntimeError("canonical dependency differs from installed package")
        spec = importlib.util.find_spec("deep_gemm")
        if spec is None or spec.origin != str(package / "__init__.py"):
            raise RuntimeError("canonical dependency import route mismatch")
        loaded = {}
        for module_name, module in tuple(sys.modules.items()):
            if module_name == "deep_gemm" or module_name.startswith("deep_gemm."):
                observed = getattr(module, "__file__", None)
                target = Path(observed) if observed else None
                if target is None or not target.is_relative_to(package):
                    raise RuntimeError(f"canonical loaded-module path mismatch: {module_name}")
                relative = str(target.relative_to(package))
                if relative not in files or str(target) != str(target.resolve()):
                    raise RuntimeError(f"canonical loaded-module identity mismatch: {module_name}")
                loaded[module_name] = str(target)
        if "deep_gemm" in loaded and "deep_gemm._C" not in loaded:
            raise RuntimeError("canonical native extension not loaded")
        result[name] = dict(import_root=str(root), package_tree_sha256=identity,
                            files=len(files), loaded_modules=loaded)
    return result


def verify_runtime(path, report_dir: str | os.PathLike[str] | None = None):
    path = Path(path).expanduser().resolve()
    manifest = json.loads(path.read_text())
    roots = {}
    for name, record in manifest["distributions"].items():
        dist = metadata.distribution(name)
        if dist.version != record["version"]:
            raise RuntimeError(f"runtime version mismatch: {name}")
        root = Path(dist.locate_file("")).resolve()
        if not root.is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError(f"runtime import outside selected environment: {name}: {root}")
        roots[name] = root
        for item in record["files"]:
            target = (root / item["path"]).resolve()
            if not target.is_relative_to(root) or sha256(target) != item["sha256"]:
                raise RuntimeError(f"runtime installed-byte mismatch: {name}/{item['path']}")
    canonical = _verify_canonical_dependencies(manifest, roots)
    loaded_modules = {}
    for module_name, record in manifest["modules"].items():
        if module_name in sys.modules:
            observed = getattr(sys.modules[module_name], "__file__", None)
            distribution = record["distribution"]
            root = (Path(canonical[distribution]["import_root"])
                    if distribution in canonical else roots[distribution])
            expected = root / record["path"]
            if observed is None or Path(observed).resolve() != expected.resolve():
                raise RuntimeError(f"runtime loaded-module path mismatch: {module_name}: {observed}")
            loaded_modules[module_name] = str(Path(observed).resolve())
    for record in canonical.values():
        loaded_modules.update(record["loaded_modules"])
    result = dict(ok=True, manifest_sha256=sha256(path), executable=sys.executable,
                  pid=os.getpid(), loaded_modules=loaded_modules,
                  files=sum(len(r["files"]) for r in manifest["distributions"].values()))
    if canonical:
        result["canonical_dependencies"] = canonical
    if report_dir:
        output = Path(report_dir).expanduser()
        output.mkdir(parents=True, exist_ok=True)
        (output / f"runtime-{os.getpid()}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


verify_runtime_manifest = verify_runtime
