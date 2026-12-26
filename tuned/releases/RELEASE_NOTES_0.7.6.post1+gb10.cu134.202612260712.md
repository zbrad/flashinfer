# flashinfer 0.7.6.post1 — gb10 cu134 (0.7.6.post1+gb10.cu134.202612260712)

Single-arch flashinfer wheels for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (FLASHINFER_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Release label: 202612260712 (UTC build time, YYYYMMDDhhmm)
- Built from commit 44908138dbca37b2f588efcbe52bcb6fea46d03d; tested at 44908138dbca37b2f588efcbe52bcb6fea46d03d
- Upstream base: upstream tag `v0.7.6.post1` (`f0f9df2bc`), merged in `03fc5c49a`, plus five commits from upstream
  `main` taken ahead of the next upstream release (prior to rev+1), unchanged since 0.7.6.post1+gb10.cu134.202612190824
  (below). The `upstream/main` merge-base the generated line named, `d91cc6c70`, is not the base
- Built against torch 2.15.0+gb10.cu134.202612260544 (`tuned/repo.env`), with the pinned nvidia-cutlass-dsl 4.8.0 and
  apache-tvm-ffi 0.1.11 (unchanged)
- sha256_python: 27af669ea8d86851f216df05dc783d0bf76b70f9fba943cf04ea0d817ccfe999
- sha256_jit_cache: 3cc288e2a9cca0c1b733c17bea45a5f83e3069c3b638259175d1d56f1680bb7a
- sha256_jit_cache_sm121a: 6597bb1c00ba0d88e5bbe33dcb8c468c4b17ef836a9a9595826dfb57841e12bc

## Changes since 0.7.6.post1+gb10.cu134.202612191439

- **Rebuilt against torch 2.15.0+gb10.cu134.202612260544** (was 20261112.0; `44908138d`): the same upstream v2.15.0
  source, now linking zbrad/nccl 2.32.3; see that torch release's notes. No flashinfer source change.
- The build preflight `gpu_tuned_check_zbrad_builds` (fatal in `build.sh`) passed with the new torch pin.
- Unchanged, and still taken before the next upstream release (prior to rev+1): upstream `main` commits `b37daecc1`
  (#9395), `68f409e0e` (#9422), `9f55d1979` (#10648), `be15e7640` (#10845, adapted: upstream's BF16 GEMM forms, KDA
  forms and cuDNN-frontend staging left out) and `ed8f87d57` (#10908); see the 202612190824 notes. The eight SM12x
  GDN prefill forms of 202612191439 are unchanged.

## Tests

Scope (from the attached test log): gates; tuned/tests/jit_cache_coverage.py (JIT disabled, empty workspace)
Skips by design: upstream's pytest suite (tests/) is not run (G3, proposed decision pending the owner, docs/ARCHITECTURE.md); no multi-GPU tests; the model-level check is vllm's acceptance test, run in that repo
Result: === Full test suite summary: gates + jit-cache coverage passed ===

Smoke test of the packaged wheels passed (2026-12-26T07:23:58Z).

Not re-run for this rebuild: the model-level check with vLLM (202612191439's notes describe the last one). The next
vLLM build against these wheels runs its gated acceptance test.

## Install

```
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.202612260712/flashinfer_python-0.7.6.post1%2Bgb10.cu134.202612260712-py3-none-any.whl"
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.202612260712/flashinfer_jit_cache-0.7.6.post1%2Bgb10.cu134.202612260712-py3-none-any.whl"
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.202612260712/flashinfer_jit_cache_sm121a-0.7.6.post1%2Bgb10.cu134.202612260712-cp39-abi3-linux_aarch64.whl"
```
