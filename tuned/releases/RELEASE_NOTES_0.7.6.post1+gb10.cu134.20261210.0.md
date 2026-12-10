# flashinfer 0.7.6.post1 — gb10 cu134 (0.7.6.post1+gb10.cu134.20261210.0)

Single-arch flashinfer wheels for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (FLASHINFER_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Release label: 20261210.0 (UTC date of the tuned commit)
- Built from commit 36d7656d6727e13628a9d7c0d48e6786fb65a817; tested at 36d7656d6727e13628a9d7c0d48e6786fb65a817
- Upstream base: upstream tag `v0.7.6.post1` (`f0f9df2bc`), merged in `03fc5c49a` (the `upstream/main` merge-base,
  `d91cc6c70`, that the generated line named is not the base: the tag is on upstream's release branch)
- Built against torch 2.15.0+gb10.cu134.20261112.0 (`tuned/repo.env`, unchanged); the wheels require only an unpinned
  `torch` (the optional extras `b12x` and `sm107` ask for torch>=2.12 and >=2.8) and none of the 943 shared
  objects links a torch library
- sha256_python: 96156635e833738450e08fc896203bfaf3ab533e477028d4ac6ebff714fef59f
- sha256_jit_cache: 3d0dca2590f1fe563a2059e83a32208eb1091ffd6a872d4371443b2decc5eed7
- sha256_jit_cache_sm121a: 5a6fd39e97000a1247e7af92907c0e757520828873d917debf2ea92fc02f8bab

## Changes since 0.7.4+gb10.cu134.20261122.0

- **Upstream `v0.7.4` -> `v0.7.6.post1`** (650 upstream commits; see upstream's release notes for v0.7.5, v0.7.6 and
  v0.7.6.post1). The merge (`03fc5c49a`) keeps every tuned change: the tuned delta against the tag is the same 65
  files as against `v0.7.4`, with the run-time download test from `c2ad09046` moved to `tests/infra/test_artifacts.py`
  because upstream moved that file. Files only upstream changed take the tag's version.
- **Tracked files that match `.gitignore` moved to `ignored_tracked/` (`521a9d900`)**: three generated CUDA sources
  under `csrc/generated/` for the all-to-all communication kernels (`dcp_alltoall`, `moe_alltoall`, SM100a/SM103a
  only). The gb10 build does not compile them (`GPU_TUNED_AOT_ADD_COMM="false"`).
- **`tuned/wheel.sh`** sources `scripts/infra/jit_cache_build_common.sh`, where upstream moved it (#8993) (`36d7656d6`).
- The AOT kernel set (`tuned/repo.env`) is unchanged since 20261122.0; the jit-cache is rebuilt from the same
  configuration against the new sources, and `jit_cache_coverage` passes against the package.
- Test tooling, committed after this release's commit (`tuned/tests/`, not in the wheels; the release commit holds the
  packaged sources plus these notes only): the xqa slice selects its cases by parameter value, since upstream's ids are
  now `case-<n>`; the acceptance run uses stock Triton, see below.

## Tests

Scope (from the attached test log): gates; tuned/tests/jit_cache_coverage.py (JIT disabled, empty workspace)
Skips by design: upstream's pytest suite (tests/) is not run (G3, proposed decision pending the owner, docs/ARCHITECTURE.md); no multi-GPU tests; the model-level check is vllm's acceptance test, run in that repo
Result: === Full test suite summary: gates + jit-cache coverage passed ===

Before release (`tuned/tests/extra_tests.sh gb10 acceptance`: these packaged wheels in the vllm 0.34.1.dev241 venv,
`FLASHINFER_DISABLE_JIT=1`, empty `FLASHINFER_WORKSPACE_BASE`, stock Triton in a scratch cache): 4 PASS
(Nemotron-3-Nano-4B-BF16, Nemotron-3-Nano-30B-A3B-NVFP4, deepseek-v4-tiny-random, qwen2-vl-tiny-random), 3 documented
SKIPs (bad-checkpoint, mla-dims-too-small, trtllm-moe-sm100-only); 0 shared objects compiled into the workspace.
With vllm dev241's shipped strict Triton cache instead, both NemotronH stand-ins are refused
(`TritonBuildBlocked: postprocess_mamba_fused_kernel`): that cache is recorded at `--max-model-len 8192` and the
acceptance test runs at 512. The published 0.7.4+gb10.cu134.20261122.0 fails the same way with the same cache keys,
so it is a vllm cache gap, not a FlashInfer change; it is for the next vllm release to close.

`tuned/tests/extra_tests.sh gb10 flashinfer`: `test_xqa_batch_decode`, the 8 cases at the shipped shapes, 8 passed,
no module compiled outside the cache; `tests/mamba/test_selective_state_update_stp.py` in the vllm venv, 93 passed,
6 skipped (JIT allowed there; 21 modules compiled).

## Install

```
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.20261210.0/flashinfer_python-0.7.6.post1%2Bgb10.cu134.20261210.0-py3-none-any.whl"
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.20261210.0/flashinfer_jit_cache-0.7.6.post1%2Bgb10.cu134.20261210.0-py3-none-any.whl"
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.20261210.0/flashinfer_jit_cache_sm121a-0.7.6.post1%2Bgb10.cu134.20261210.0-cp39-abi3-linux_aarch64.whl"
```
