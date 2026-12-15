# Contributing to Invariant Kernel

Thank you for your interest in contributing to Invariant Kernel! We welcome bug fixes, new features, documentation improvements, and feedback.

Ways to contribute:

- Report bugs or unexpected behaviors (e.g., non-invariant outputs, memory issues).
- Suggest or implement new features (new model support, attention backends, profiling tools).
- Improve or expand documentation.
- Review pull requests and help other contributors.

## Local Verification Before Opening a Pull Request

Run the repository's CPU contract checks locally (Python 3.12) before submitting a pull request:

```bash
uv lock --check
python tools/apply_license_headers.py --check
pytest --contract
```

New first-party source files must carry the repository MIT license header (`python tools/apply_license_headers.py`). Files derived or adapted from third-party open-source projects must preserve their upstream copyright and SPDX license notices (`tools/apply_license_headers.py --modified-date YYYY-MM-DD`) and be recorded in [`NOTICE`](NOTICE) and [`provenance/license_headers.toml`](provenance/license_headers.toml).

## Contributor License Agreement (CLA)

**Before your PR can be merged, you must sign the Contributor License Agreement (CLA).** This is a one-time requirement. The CLA bot will automatically comment on your pull request with signing instructions — please complete it promptly.

## Thank You

Your contributions help make Invariant Kernel a more reliable and capable tool. Happy coding!
