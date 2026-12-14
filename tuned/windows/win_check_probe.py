"""tuned/windows/win_check_probe.py: release checks of installed Windows flashinfer wheels.

Started by tuned/windows/win_check.py inside a fresh venv holding torch and the three
packaged wheels, with JIT disabled, no MSVC or CUDA toolkit on PATH and an empty
workspace; run win_check.py, not this file:

    python -I win_check_probe.py <flashinfer-version> <torch-version> <tvm-ffi-pin> \\
        <provider-tag> <variant> <cubin-arch> <head-dim>...

Prints one ok/FAIL line per check and exits 1 if any failed. Windows counterpart of
tuned/tests/jit_cache_coverage.py (which looks for *.so and needs trtllm_utils, which the
Windows sets do not build). Port of the unversioned fi_rel_check.py of the 0.7.4
rtx40-win release (2026-11-17), with its checks and tolerances; the versions, provider,
variant, arch and head dims are arguments instead of being written in.
"""

from ctypes import WinDLL, byref, c_void_p, create_string_buffer, wstring_at
from ctypes.wintypes import UINT
from importlib import import_module
from importlib.metadata import version
from itertools import product
from json import loads
from math import ceil, sqrt
from os import environ
from pathlib import Path
from sys import argv
from sys import exit as sys_exit
from typing import Any, Callable


class WinCheckProbe:
    """Checks of the installed flashinfer-python + jit-cache shim + provider wheels."""

    def __init__(self, args: list[str]) -> None:
        """Read the arguments (see the module docstring)."""
        self._fi, self._torch, self._tvm, self._tag, self._variant, self._arch = args[:6]
        self._head_dims = [int(d) for d in args[6:]]
        self._failed = 0

    @staticmethod
    def _require(cond: bool, detail: str) -> None:
        if not cond:
            raise AssertionError(detail)

    def _check(self, name: str, fn: Callable[[], str]) -> None:
        try:
            print(f"ok:   {name}: {fn()}", flush=True)
        except Exception as exc:  # noqa: BLE001 - every failure kind is reported
            self._failed += 1
            print(f"FAIL: {name}: {type(exc).__name__}: {exc}", flush=True)

    @staticmethod
    def _version_comments(path: str) -> str:
        """The Comments string of a PE file's version resource (the tuned build-info JSON)."""
        ver = WinDLL("version")
        size = ver.GetFileVersionInfoSizeW(path, None)
        if not size:
            raise OSError(f"no version resource in {path}")
        buf = create_string_buffer(size)
        if not ver.GetFileVersionInfoW(path, 0, size, buf):
            raise OSError("GetFileVersionInfoW failed")
        ptr = c_void_p()
        length = UINT()
        if not ver.VerQueryValueW(buf, "\\StringFileInfo\\040904b0\\Comments", byref(ptr), byref(length)):
            raise OSError("no Comments string")
        return wstring_at(ptr.value, length.value).rstrip("\x00")

    def versions(self) -> str:
        """Every flashinfer wheel carries the release version; torch and tvm-ffi are the pinned ones."""
        names = ("flashinfer-python", "flashinfer-jit-cache", f"flashinfer-jit-cache-{self._tag}")
        got = {name: version(name) for name in names}
        bad = {k: v for k, v in got.items() if v != self._fi}
        self._require(not bad, f"not {self._fi}: {bad}")
        self._require(version("torch") == self._torch, f"torch {version('torch')}")
        self._require(version("apache-tvm-ffi") == self._tvm, f"apache-tvm-ffi {version('apache-tvm-ffi')}")
        return f"flashinfer x3 {self._fi}; torch {self._torch}; apache-tvm-ffi {self._tvm}"

    @staticmethod
    def _ref_attention(q: Any, k: Any, v: Any, causal: bool) -> Any:
        """float32 reference: q [Lq, H, D], k/v [Lk, H, D] -> [Lq, H, D]."""
        from torch import bool as torch_bool
        from torch import einsum, ones

        s = einsum("qhd,khd->hqk", q.float(), k.float()) / sqrt(q.shape[-1])
        if causal:
            lq, lk = q.shape[0], k.shape[0]
            mask = ones(lq, lk, dtype=torch_bool, device=q.device).tril(lk - lq)
            s = s.masked_fill(~mask, float("-inf"))
        return einsum("hqk,khd->qhd", s.softmax(-1), v.float())

    def decode(self) -> str:
        """FA2 paged batch decode for each built head dim and dtype, against a float32 reference."""
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper
        from torch import arange, bfloat16, device, float16, int32, randn, tensor, uint8, zeros

        cuda = device("cuda")
        out = []
        for dt, hd in product((bfloat16, float16), self._head_dims):
            heads, page, kv_len = 8, 16, 21
            pages = ceil(kv_len / page)
            w = BatchDecodeWithPagedKVCacheWrapper(zeros(128 << 20, dtype=uint8, device=cuda), "NHD")
            w.plan(tensor([0, pages], dtype=int32, device=cuda),
                   arange(pages, dtype=int32, device=cuda),
                   tensor([kv_len - (pages - 1) * page], dtype=int32, device=cuda),
                   heads, heads, hd, page, data_type=dt, q_data_type=dt)  # fmt: skip
            q = randn(1, heads, hd, dtype=dt, device=cuda)
            k = randn(pages, page, heads, hd, dtype=dt, device=cuda)
            v = randn(pages, page, heads, hd, dtype=dt, device=cuda)
            got = w.run(q, (k, v))
            ref = self._ref_attention(q, k.reshape(-1, heads, hd)[:kv_len], v.reshape(-1, heads, hd)[:kv_len], False)
            err = (got.float() - ref).abs().max().item()
            self._require(err < 0.02, f"{dt} hd{hd}: max err {err}")
            out.append(f"{str(dt)[6:]}/{hd} {err:.1e}")
        return "max |out-ref|: " + ", ".join(out)

    def prefill(self) -> str:
        """FA2 paged batch prefill, causal, bf16 and fp16 at head dim 128, against a float32 reference."""
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper
        from torch import arange, bfloat16, device, float16, int32, randn, tensor, uint8, zeros

        cuda = device("cuda")
        out = []
        for dt in (bfloat16, float16):
            heads, hd, page, n = 8, 128, 16, 40
            pages = ceil(n / page)
            w = BatchPrefillWithPagedKVCacheWrapper(zeros(128 << 20, dtype=uint8, device=cuda), "NHD")
            w.plan(tensor([0, n], dtype=int32, device=cuda),
                   tensor([0, pages], dtype=int32, device=cuda),
                   arange(pages, dtype=int32, device=cuda),
                   tensor([n - (pages - 1) * page], dtype=int32, device=cuda),
                   heads, heads, hd, page, causal=True, q_data_type=dt, kv_data_type=dt)  # fmt: skip
            q = randn(n, heads, hd, dtype=dt, device=cuda)
            k = randn(pages, page, heads, hd, dtype=dt, device=cuda)
            v = randn(pages, page, heads, hd, dtype=dt, device=cuda)
            got = w.run(q, (k, v))
            ref = self._ref_attention(q, k.reshape(-1, heads, hd)[:n], v.reshape(-1, heads, hd)[:n], True)
            err = (got.float() - ref).abs().max().item()
            self._require(err < 0.02, f"{dt}: max err {err}")
            out.append(f"{str(dt)[6:]} {err:.1e}")
        return "causal 40 tokens, max |out-ref|: " + ", ".join(out)

    def sampling(self) -> str:
        """Top-k/top-p sampling: every sample is inside the top-k set."""
        from flashinfer.sampling import top_k_top_p_sampling_from_probs
        from torch import randn

        probs = randn(4, 1000, device="cuda").softmax(-1)
        ids = top_k_top_p_sampling_from_probs(probs, 10, 0.9)
        topk = probs.topk(10, dim=-1).indices
        self._require(bool((topk == ids.unsqueeze(-1)).any(-1).all()), f"ids {ids.tolist()} outside top-10")
        return f"ids {ids.tolist()} all in top-10"

    @staticmethod
    def workspace_empty() -> str:
        """Nothing was compiled at run time, in the workspace or the JIT cache."""
        built = []
        for name in ("FLASHINFER_WORKSPACE_BASE", "FLASHINFER_CACHE_DIR"):
            built += sorted(str(p) for p in Path(environ[name]).rglob("*.dll"))
        if built:
            raise AssertionError(f"{len(built)} DLLs compiled at run time, e.g. {built[0]}")
        return "no DLL in the workspace or the JIT cache"

    def stamps(self) -> str:
        """Every provider DLL with a version resource carries this release's stamp."""
        provider = import_module(f"flashinfer_jit_cache.providers.{self._tag}")
        dlls = sorted(Path(provider.__file__).parent.rglob("*.dll"))
        stamped = 0
        for dll in dlls:
            try:
                info = loads(self._version_comments(str(dll)))
            except OSError:
                continue
            self._require(info.get("release") == self._fi and info.get("variant") == self._variant
                          and info.get("arch") == self._arch
                          and info.get("component") == dll.parent.name, f"{dll.parent.name}: {info}")  # fmt: skip
            stamped += 1
        self._require(stamped > 0, "no stamped DLL")
        return f"{stamped} of {len(dlls)} DLLs stamped with release {self._fi}"

    def run(self) -> int:
        """Run every check; return the process exit code."""
        if environ.get("FLASHINFER_DISABLE_JIT") != "1":
            print("FAIL: FLASHINFER_DISABLE_JIT=1 must be set")
            return 1
        for name, fn in (("versions", self.versions), ("decode", self.decode), ("prefill", self.prefill),
                         ("sampling", self.sampling), ("workspace empty", self.workspace_empty),
                         ("build-info stamps", self.stamps)):  # fmt: skip
            self._check(name, fn)
        print(f"=== release check: {'FAILED (' + str(self._failed) + ')' if self._failed else 'passed'} ===")
        return 1 if self._failed else 0


if __name__ == "__main__":
    sys_exit(WinCheckProbe(argv[1:]).run())
