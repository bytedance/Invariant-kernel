# DeepGEMM build compatibility patches

This directory is an ordered patch series against the exact DeepGEMM revision
(`559d79fb6994a58b8a15b4b93bf13ccc16edf247`) recorded in `../manifest.toml` and
`../../provenance/sources.toml`.

- `0002-Build-host-extension-with-Torch-required-CXX20.patch` selects C++20 for
  the host extension, as required by the pinned Torch 2.14.0 headers. It does
  not change device source or JIT compiler flags. Bootstrap skips the pristine
  upstream DeepGEMM build and installs the patched source build after resolving
  the frozen dependencies.
- `0003-Load-build-helper-by-source-path.patch` loads the source-local stub
  generator by its file path. VeRL's installed top-level `scripts` package
  otherwise shadows DeepGEMM's namespace directory in a clean non-isolated
  build. It changes build-helper resolution only, not runtime or device code.

`tools/init_rl_node.sh` and `tools/release/prepare_vllm_release.py` apply these
two build compatibility patches when compiling the frozen DeepGEMM wheel. All
BF16 and FP8 W8A8 MoE arithmetic uses the shared CuTe and DeepGEMM providers in
`src/invariant_kernel/kernels/common/moe/`.
