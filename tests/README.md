<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Test boundaries

The portable suite uses synthetic CPU fixtures and source contracts:

```bash
python -m pytest --contract
python tools/apply_license_headers.py --check
uv lock --check
```

Install the `test` extra as CI does. Missing optional GPU-stack dependencies
produce explicit skips recorded in `tests/expected_skips.txt`; a green CPU run
is not a kernel or model qualification. Some CPU tests use a single-rank Gloo
group and need a working loopback interface.

Kernel-benchmark unit tests use inline synthetic TOML fixtures and AST
acyclicity/reuse guardrails (`tests/contracts/test_docs_and_reuse_contract.py`). New
kernel benchmark collection follows the
[kernel benchmark campaign runbook](../docs/runbooks/kernel-benchmark-campaign.md).
