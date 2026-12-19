# flashinfer 0.7.6.post1 — gb10 cu134 (0.7.6.post1+gb10.cu134.202612191439)

Single-arch flashinfer wheels for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (FLASHINFER_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Release label: 202612191439 (UTC build time, YYYYMMDDhhmm)
- Built from commit 93cb0cc6754a3e284b8eb06856c972e9e40c4eaa; tested at 93cb0cc6754a3e284b8eb06856c972e9e40c4eaa
- Upstream base: upstream tag `v0.7.6.post1` (`f0f9df2bc`), merged in `03fc5c49a`, plus the same five commits from
  upstream `main` taken ahead of the next upstream release (prior to rev+1) as 0.7.6.post1+gb10.cu134.202612190824
  (below). The `upstream/main` merge-base the generated line named, `d91cc6c70`, is not the base
- Built against torch 2.15.0+gb10.cu134.20261112.0 (`tuned/repo.env`, unchanged), with the pinned
  nvidia-cutlass-dsl 4.8.0 and apache-tvm-ffi 0.1.11 (unchanged)
- sha256_python: efce2862d56ee313148995a877569378ae6c5e5d38a6da0a3b870da431ea9be4
- sha256_jit_cache: 757d209e364c20983346f32337234a385cc290d183c906ab26894a2aaf4bedb4
- sha256_jit_cache_sm121a: 374d6f95bc0483c3b7d490355f7b5b9dc77bceb1ef5d2aaa7031019fb76b0be0

## Changes since 0.7.6.post1+gb10.cu134.202612190824

- **Two more SM12x GDN prefill forms (`93cb0cc67`), eight in all.** vLLM 0.35.0's GDN prefill warmup
  (`_warmup_flashinfer_prefill_variants`) calls the kernel with checkpoints but no state indices, with and without
  checkpoint slots: `_FullyFusedDeltaRuleSm120_2d25968585737a0a4e4c9019` and `_200d4352aa9f36dce08b603e`. Neither
  shipped in 202612190824, so under `FLASHINFER_DISABLE_JIT=1` the warmup failed with `MissingJITCacheError` on
  every GDN layer (vLLM logs it as a warning and skips the rest of the warmup; serving passes state indices and was
  not affected). Found by replaying the warmup's six calls with JIT on into an empty staging directory.
- **Correction to the 202612190824 notes:** they say the six forms are the ones "vLLM 0.35.0 requests". They were
  recorded with vLLM 0.35.0rc1.dev990, which has no such warmup; vLLM 0.35.0 requests these two as well. The
  module's own note in `delta_rule_sm120_replay.py` had the same error and is corrected.
- Build preflight (`876043992`): tuned-common vendored at `857029a`, and `build.sh` runs
  `gpu_tuned_check_zbrad_builds` (fatal): every zbrad-published package in the build venv must be zbrad's build,
  torch at its `repo.env` pin. The build venv passed it.
- Unchanged from 202612190824, and still taken before the next upstream release (prior to rev+1): upstream `main`
  commits `b37daecc1` (#9395), `68f409e0e` (#9422), `9f55d1979` (#10648), `be15e7640` (#10845, adapted: upstream's
  BF16 GEMM forms, KDA forms and cuDNN-frontend staging left out) and `ed8f87d57` (#10908); see those notes.

## Tests

Scope (from the attached test log): gates; tuned/tests/jit_cache_coverage.py (JIT disabled, empty workspace)
Skips by design: upstream's pytest suite (tests/) is not run (G3, proposed decision pending the owner, docs/ARCHITECTURE.md); no multi-GPU tests; the model-level check is vllm's acceptance test, run in that repo
Result: === Full test suite summary: gates + jit-cache coverage passed ===

`tests/gdn/test_gdn_sm120_replay.py` (on sm_121): 4 passed, now with eight expected kernel names: the export
writes exactly those, they load strict in a fresh process with nothing compiled, outputs are bit-identical to a
fresh JIT compile, and a removed kernel fails only its own form by name. The provider wheel holds the eight
`.o` files and `meta.json` in `gdn_delta_rule_dsl_sm121a_cute_dsl/`.

Model-level check (these stamped wheels, before upload): installed `--no-deps` into a scratch venv with
zbrad/vllm 0.35.0+gb10.cu134.202612190943, `FLASHINFER_DISABLE_JIT=1`, `max_model_len=512`. Qwen/Qwen3.8-27B and
ornith-ai/Ornith-1.5-35B-A3B-NVFP4 each log `Using FlashInfer GDN prefill kernel`, 0 `MissingJITCacheError` and
0 GDN warmup failures, and answer (the same text as before). With 202612190824 the same runs logged 48 and 30
`MissingJITCacheError` lines from the warmup. vLLM's own Triton-cache and CuTe-DSL gates were opened in that
process: that vLLM release ships no recipes or units for these two models yet.

## Install

```
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.202612191439/flashinfer_python-0.7.6.post1%2Bgb10.cu134.202612191439-py3-none-any.whl"
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.202612191439/flashinfer_jit_cache-0.7.6.post1%2Bgb10.cu134.202612191439-py3-none-any.whl"
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.202612191439/flashinfer_jit_cache_sm121a-0.7.6.post1%2Bgb10.cu134.202612191439-cp39-abi3-linux_aarch64.whl"
```
