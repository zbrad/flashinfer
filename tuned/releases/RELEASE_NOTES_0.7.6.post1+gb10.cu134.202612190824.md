# flashinfer 0.7.6.post1 — gb10 cu134 (0.7.6.post1+gb10.cu134.202612190824)

Single-arch flashinfer wheels for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (FLASHINFER_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Release label: 202612190824 (UTC build time, YYYYMMDDhhmm)
- Built from commit 2f92b63a841d93a97177bc357a757f46adb69772; tested at 2f92b63a841d93a97177bc357a757f46adb69772
- Upstream base: upstream tag `v0.7.6.post1` (`f0f9df2bc`), merged in `03fc5c49a`, plus five commits from upstream
  `main` taken ahead of the next upstream release (below). The `upstream/main` merge-base that the generated line
  named, `d91cc6c70`, is not the base: the tag is on upstream's release branch
- Built against torch 2.15.0+gb10.cu134.20261112.0 (`tuned/repo.env`, unchanged), with the pinned
  nvidia-cutlass-dsl 4.8.0 and apache-tvm-ffi 0.1.11 (below)
- sha256_python: 73498de41766d2629c7ccf11fd557f460f8c2163be36e00d70ab2d3f67199b87
- sha256_jit_cache: 91a10b50503eee0593cee51d3ffcfcb2b5ebb13750e4d571d22f1f5b6d3535e2
- sha256_jit_cache_sm121a: 5779e24f75181c9287be3e85b0a6c8e85698c49743660692d95feda6bf1adc8d

## Changes since 0.7.6.post1+gb10.cu134.20261210.0

- **Upstream CuTe-DSL provider work, taken before the next upstream release (prior to rev+1).** Five upstream
  commits from `main`, cherry-picked onto the `v0.7.6.post1` base with `-x` ahead of the release that will carry
  them, an exception to following upstream release tags only. Each holds its upstream sha:
  - `f7587cb4a` = upstream `b37daecc1` (#9395): parallelize CuTe DSL builds and defer sparse MLA compilation
    (prerequisite).
  - `d8877d8f9` = upstream `68f409e0e` (#9422): persist linear-attention kernels in the CuTe-DSL disk cache
    (prerequisite).
  - `e49033fcb` = upstream `9f55d1979` (#10648): CuTe-DSL disk cache fixes (prerequisite).
  - `b22d7bb48` = upstream `be15e7640` (#10845), adapted: CuTe-DSL kernels are served from jit-cache providers,
    keyed by the installed `nvidia-cutlass-dsl*` and `apache-tvm-ffi` versions. Before this, under
    `FLASHINFER_DISABLE_JIT=1` every CuTe-DSL kernel failed because they loaded only from the mutable JIT
    directory. **Left out:** upstream's BF16 GEMM forms (`gemm_bf16_cute_dsl_aot*.py`,
    `scripts/gen_cute_dsl_aot_bf16_forms.py` and its test), its KDA forms and `kda_chunked_bt16.py` changes
    (ours kept), and the cuDNN-frontend bundle staging. `get_aot_operations()` therefore returns nothing.
    `docs/development/jit_and_build.md` still describes the BF16 forms; that text is upstream's and stale here.
  - `a513972b6` = upstream `ed8f87d57` (#10908): compile CuTe-DSL kernels in process when the cache dir is
    read-only.
- **gb10 CuTe-DSL toolchain pinned to vllm's versions (`9d0a50ec9`)**: `nvidia-cutlass-dsl[cu13]==4.8.0` and
  `apache-tvm-ffi==0.1.11`, as zbrad/vllm's `requirements/gb10.txt` pins. Shipped kernels are keyed on these
  versions, so a mismatch misses silently. `build.sh` fails if the venv resolves anything else.
- **SM12x GDN prefill kernels shipped (`2f92b63a8`)**: the six `_FullyFusedDeltaRuleSm120` forms that vLLM
  0.35.0 requests for Qwen3.5-family linear attention (measured with Qwen3.8-27B and Ornith-1.5-35B-A3B-NVFP4, prefix
  caching on and off), in `gdn_delta_rule_dsl_sm121a_cute_dsl/`. They are compiled at build time by calling the real
  launcher on the GB10 GPU (`flashinfer/gdn_kernels/delta_rule_sm120_replay.py`), not from a separate description of
  its arguments. Before this, these models failed under `FLASHINFER_DISABLE_JIT=1` with `MissingJITCacheError`.
  Limit: the forms are a recorded list; a configuration that needs another flag combination fails by name under
  strict mode, it does not compile.

## Tests

Scope (from the attached test log): gates; tuned/tests/jit_cache_coverage.py (JIT disabled, empty workspace)
Skips by design: upstream's pytest suite (tests/) is not run (G3, proposed decision pending the owner, docs/ARCHITECTURE.md); no multi-GPU tests; the model-level check is vllm's acceptance test, run in that repo
Result: === Full test suite summary: gates + jit-cache coverage passed ===

Model-level check of the GDN kernels (these wheels, as built before stamping; the stamped package's seven GDN
files are byte-identical): installed `--no-deps` into a copy of the zbrad/vllm
0.35.0rc1.dev990+gb10.cu134.20261211.0 venv, `FLASHINFER_DISABLE_JIT=1`, empty `FLASHINFER_WORKSPACE_BASE`,
`gdn_prefill_backend=auto`, `max_model_len=4096`, 5 prompts in 4 batches plus one more (short, long, shared
prefix). Qwen/Qwen3.8-27B and ornith-ai/Ornith-1.5-35B-A3B-NVFP4, each with prefix caching on and off: all four
runs log `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)`, 0 `MissingJITCacheError`, 0
objects compiled into the workspace, and answer "The capital of France is" with "Paris". vllm dev990's own
Triton-cache and CuTe-DSL gates were opened in that process for this run: dev990 ships no Triton recipes or
pre-built CuTe-DSL units for these two models (its RMSNorm units among them), which is for a vllm release to
add. Before this release the same models fail under `FLASHINFER_DISABLE_JIT=1` in the GDN prefill.

`tests/gdn/test_gdn_sm120_replay.py` (on sm_121): 4 passed. It exports the kernels, loads them strict in fresh
processes with nothing compiled, compares against a fresh JIT compile (bit-identical), and checks that a
missing kernel fails that form by name. The provider loader was also checked at a second shape (3 sequences of
17/300/45 tokens, 8/24 heads): bit-identical to JIT, so the replay's shapes are not baked into the kernels.
CPU tests `tests/cpu/jit/test_cute_dsl_provider.py`, `test_cute_dsl_cache.py`,
`tests/cpu/infra/test_jit_cache_providers.py`: 185 passed.

## Install

```
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.202612190824/flashinfer_python-0.7.6.post1%2Bgb10.cu134.202612190824-py3-none-any.whl"
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.202612190824/flashinfer_jit_cache-0.7.6.post1%2Bgb10.cu134.202612190824-py3-none-any.whl"
pip install --no-deps "https://github.com/zbrad/flashinfer/releases/download/v0.7.6.post1%2Bgb10.cu134.202612190824/flashinfer_jit_cache_sm121a-0.7.6.post1%2Bgb10.cu134.202612190824-cp39-abi3-linux_aarch64.whl"
```
