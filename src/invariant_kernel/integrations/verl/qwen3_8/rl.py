# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL external_lib and CLI entry for the local Q38 invariant RL candidate.

Import after Ray's CUDA visibility assignment. Early worker setup belongs to
the separate, standard-library-only ``qwen3_8.worker`` module.
"""
import os

from .worker import setup_worker


def apply_qwen38_verl_patches(
    *,
    contract_path: str | os.PathLike[str] | None = None,
    contract_sha256: str | None = None,
    report_dir: str | os.PathLike[str] | None = None,
    fla_source_dir: str | os.PathLike[str] | None = None,
):
    setup_worker()
    from .rl_contract import validate_environment
    validate_environment(os.environ)
    from .fsdp import install_qwen38_fsdp
    from invariant_kernel.integrations.transformers.qwen3_8.invariant_logprob import install_qwen38_invariant_logprobs
    from .output_policy import install_qwen38_output_policy
    from .old_logprob import install_optional_old_entropy
    from .lifecycle import install_qwen38_publication_lifecycle
    from ..old_logprob_cadence import install_old_logprob_cadence
    from .._common import patch_verl_padding_without_flash_attn

    patch_verl_padding_without_flash_attn()
    install_qwen38_fsdp(
        contract_path=contract_path,
        contract_sha256=contract_sha256,
        report_dir=report_dir,
        fla_source_dir=fla_source_dir,
    )
    install_qwen38_invariant_logprobs(strict=True)
    install_qwen38_output_policy()
    install_optional_old_entropy()
    install_old_logprob_cadence()
    install_qwen38_publication_lifecycle()


apply_qwen38_verl_patches()

if __name__ == "__main__":
    from verl.trainer.main_ppo import main
    main()
