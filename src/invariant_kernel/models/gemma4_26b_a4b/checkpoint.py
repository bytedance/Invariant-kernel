# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Immutable identity checks for the sole supported official checkpoint."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import MappingProxyType


CHECKPOINT_ID = "google/gemma-4-26B-A4B-it"
CHECKPOINT_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CHECKPOINT_FILE_SHA256 = MappingProxyType(
    {
        "model-00001-of-00002.safetensors": (
            "1127684971bbca40465435a5cad69d67ad603bf5e61c6dfd5561fae4a3bcfdb3"
        ),
        "model-00002-of-00002.safetensors": (
            "aab47033e1e8a492ef8e581efae1cf36478d0433567e7729b3c1728bc8970db7"
        ),
        "model.safetensors.index.json": (
            "907826a6e46ff454272bd6db1fee629d5531a2303be22986d825a0871d7dc7a7"
        ),
        "config.json": (
            "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3"
        ),
        "generation_config.json": (
            "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de"
        ),
        "tokenizer.json": (
            "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
        ),
        "tokenizer_config.json": (
            "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633"
        ),
        "processor_config.json": (
            "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c"
        ),
        "chat_template.jinja": (
            "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
        ),
    }
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(path: str | Path) -> dict[str, str]:
    """Fail closed unless every required file has the official digest.

    Hugging Face cache blobs use their SHA-256 as the resolved filename. That
    identity avoids rereading the two large shards. Ordinary copied files are
    hashed in full.
    """

    root = Path(path).resolve()
    if not root.is_dir():
        raise RuntimeError(f"checkpoint directory does not exist: {root}")
    observed: dict[str, str] = {}
    for name, expected in CHECKPOINT_FILE_SHA256.items():
        file = root / name
        if not file.is_file():
            raise RuntimeError(f"checkpoint is missing required file: {name}")
        resolved_name = file.resolve().name
        actual = resolved_name if resolved_name == expected else _sha256(file)
        if actual != expected:
            raise RuntimeError(
                f"checkpoint digest mismatch for {name}: "
                f"expected {expected}, found {actual}"
            )
        observed[name] = actual
    return observed


__all__ = [
    "CHECKPOINT_FILE_SHA256",
    "CHECKPOINT_ID",
    "CHECKPOINT_REVISION",
    "verify_checkpoint",
]
