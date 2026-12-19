"""Build-time export of the SM12x GDN prefill kernels into a jit-cache provider.

zbrad tuned-builds (not upstream). ``delta_rule_prefill_dsl`` compiles one CuTe-DSL
kernel per flag combination (``_FullyFusedDeltaRuleSm120``), keyed on flags and
dtypes only: head counts, sequence counts and lengths are runtime arguments. The
GPU-free exporter (``flashinfer/jit/cute_dsl_aot.py``) would need a second
description of the launcher's compile arguments, which could drift from it. This
module instead calls the real launcher once per form on small GPU tensors, with
the JIT directory pointed at a fresh staging directory, and packages the objects
it writes, with provider meta, into ``<out-dir>/<module>_<arch>_cute_dsl/``. The
shipped kernels are therefore compiled by exactly the code that runs at serve
time. It needs a GPU of the target architecture. It lives outside
``delta_rule_dsl/`` on purpose: every ``*.py`` there is part of the kernels'
source hash, so an edit here would otherwise invalidate the shipped kernels.

``FORMS`` are the flag combinations vLLM requests for the Qwen3.5-family GDN
layers (head_k_dim 128, BF16 activations, FP32 state). The first six were
recorded 2026-12-19 from Qwen3.8-27B and Ornith-1.5-35B-A3B-NVFP4 serving under
vLLM 0.35.0rc1.dev990 with prefix caching on (both request the same six); an
earlier version of this note said 0.35.0, which was wrong. The last two come from
vLLM 0.35.0's ``_warmup_flashinfer_prefill_variants``: checkpoints without state
indices, with and without checkpoint slots. Serving passes state indices, so only
that warmup asks for them; without them it fails on MissingJITCacheError, which
vLLM logs as a warning and skips the rest of the warmup.

    python -m flashinfer.gdn_kernels.delta_rule_sm120_replay \\
        --arch sm121a --out-dir <jit_cache_dir>
"""

from argparse import ArgumentParser
from json import dumps, loads
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import Optional

MODULE_NAME = "gdn_delta_rule_dsl"
ARCHS = frozenset({"sm120a", "sm121a"})


class delta_rule_sm120_replay:
    """Replays ``delta_rule_prefill_dsl`` per form and packages the kernels."""

    # Which optional launcher inputs each form passes. Every form passes alpha,
    # beta and init_state; prefix_lens is never passed.
    FORMS: tuple[dict[str, bool], ...] = (
        {
            "state_indices": False,
            "checkpoints": False,
            "output_indices": False,
            "checkpoint_indices": False,
        },
        {
            "state_indices": True,
            "checkpoints": False,
            "output_indices": False,
            "checkpoint_indices": False,
        },
        {
            "state_indices": True,
            "checkpoints": True,
            "output_indices": False,
            "checkpoint_indices": False,
        },
        {
            "state_indices": True,
            "checkpoints": False,
            "output_indices": True,
            "checkpoint_indices": False,
        },
        {
            "state_indices": True,
            "checkpoints": True,
            "output_indices": True,
            "checkpoint_indices": False,
        },
        {
            "state_indices": True,
            "checkpoints": True,
            "output_indices": True,
            "checkpoint_indices": True,
        },
        {
            "state_indices": False,
            "checkpoints": True,
            "output_indices": False,
            "checkpoint_indices": False,
        },
        {
            "state_indices": False,
            "checkpoints": True,
            "output_indices": False,
            "checkpoint_indices": True,
        },
    )
    # Qwen3.5 GDN layout: 16 query/key heads, 32 value heads, head dim 128.
    Q_HEADS = 16
    V_HEADS = 32
    HEAD_DIM = 128
    SEQ_LENS = (32, 32)
    CHECKPOINT_EVERY = 16

    @staticmethod
    def run_form(form: dict[str, bool]) -> None:
        """Call the launcher once with the inputs ``form`` names."""
        from torch import bfloat16, float32, int32, int64, randn, tensor, zeros
        from torch.nn.functional import normalize

        from .delta_rule_dsl.delta_rule_sm120 import delta_rule_prefill_dsl

        cls = delta_rule_sm120_replay
        total = sum(cls.SEQ_LENS)
        num_seqs = len(cls.SEQ_LENS)
        d, hq, hv = cls.HEAD_DIM, cls.Q_HEADS, cls.V_HEADS
        starts = [0]
        for n in cls.SEQ_LENS:
            starts.append(starts[-1] + n)
        cu_seqlens = tensor(starts, dtype=int32, device="cuda")
        # Unit-norm q and k, as the models feed them: random unnormalized ones make
        # the recurrence overflow, which does not matter to the compile but does to
        # any comparison of outputs.
        q = normalize(randn(total, hq, d, device="cuda"), dim=-1).to(bfloat16)
        k = normalize(randn(total, hq, d, device="cuda"), dim=-1).to(bfloat16)
        v = randn(total, hv, d, dtype=bfloat16, device="cuda")
        o = zeros(total, hv, d, dtype=bfloat16, device="cuda")
        alpha = randn(total, hv, dtype=float32, device="cuda").sigmoid()
        beta = randn(total, hv, dtype=float32, device="cuda").sigmoid()
        # A pool twice the sequence count, so state and output rows can differ.
        rows = 2 * num_seqs if form["state_indices"] else num_seqs
        state = zeros(rows, hv, d, d, dtype=float32, device="cuda")
        init_state = zeros(rows, hv, d, d, dtype=float32, device="cuda")
        kwargs: dict[str, object] = {}
        if form["state_indices"]:
            kwargs["state_indices"] = tensor(
                list(range(num_seqs)), dtype=int32, device="cuda"
            )
        if form["output_indices"]:
            kwargs["output_state_indices"] = tensor(
                list(range(num_seqs, 2 * num_seqs)), dtype=int32, device="cuda"
            )
        if form["checkpoints"]:
            per_seq = [n // cls.CHECKPOINT_EVERY for n in cls.SEQ_LENS]
            ckpt_starts = [0]
            for n in per_seq:
                ckpt_starts.append(ckpt_starts[-1] + n)
            entries = ckpt_starts[-1]
            kwargs["checkpoint_every_n_tokens"] = cls.CHECKPOINT_EVERY
            kwargs["checkpoint_cu_starts"] = tensor(
                ckpt_starts, dtype=int64, device="cuda"
            )
            kwargs["state_checkpoints"] = zeros(
                entries, hv, d, d, dtype=float32, device="cuda"
            )
            if form["checkpoint_indices"]:
                kwargs["checkpoint_state_indices"] = tensor(
                    list(range(entries)), dtype=int64, device="cuda"
                )
        delta_rule_prefill_dsl(
            o,
            state,
            q,
            k,
            v,
            init_state,
            alpha,
            beta,
            cu_seqlens,
            d**-0.5,
            **kwargs,
        )

    @staticmethod
    def export(arch: str, out_dir: Path, staging: Optional[Path] = None) -> list[str]:
        """Compile every form into a fresh staging JIT directory, then copy the
        objects and the provider meta to ``out_dir``. Returns the kernel names."""
        if arch not in ARCHS:
            raise ValueError(
                f"GDN SM12x replay: arch must be one of {sorted(ARCHS)}, got {arch}"
            )
        with TemporaryDirectory(prefix="gdn-replay-") as tmp:
            return delta_rule_sm120_replay._export_into(
                arch, out_dir, staging or Path(tmp)
            )

    @staticmethod
    def _export_into(arch: str, out_dir: Path, staging: Path) -> list[str]:
        from os import environ

        from torch.cuda import synchronize

        from ..jit import env as jit_env
        from ..jit.cute_dsl_core import JitSpecCuteDsl, _get_compile_arch

        if environ.get("FLASHINFER_DISABLE_JIT"):
            raise RuntimeError(
                "GDN SM12x replay compiles kernels: unset FLASHINFER_DISABLE_JIT"
            )
        jit_env.FLASHINFER_JIT_DIR = staging
        # An installed provider must not satisfy the build's own outputs.
        jit_env.FLASHINFER_AOT_PROVIDERS = ()
        if _get_compile_arch() != arch:
            raise RuntimeError(
                f"GDN SM12x replay: this GPU compiles for {_get_compile_arch()}, not {arch}"
            )
        module_dir = staging / f"{MODULE_NAME}_{arch}_cute_dsl"
        names: list[str] = []
        for form in delta_rule_sm120_replay.FORMS:
            before = set(module_dir.glob("*.o")) if module_dir.is_dir() else set()
            delta_rule_sm120_replay.run_form(form)
            synchronize()
            new = sorted(set(module_dir.glob("*.o")) - before)
            if len(new) != 1:
                raise RuntimeError(
                    f"GDN SM12x replay: form {form} wrote {len(new)} objects, expected 1"
                )
            names.append(new[0].stem)
        meta = loads((module_dir / "meta.json").read_text())
        # The provider key, computed by the loader's own code from this build's meta.
        spec = JitSpecCuteDsl(
            MODULE_NAME, names[0], lambda: None, meta["source_sha256"]
        )
        if spec.expected_meta != meta:
            raise RuntimeError(
                "GDN SM12x replay: staged meta.json does not match the spec's expected meta"
            )
        target = out_dir / module_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            copy2(module_dir / f"{name}.o", target / f"{name}.o")
        (target / "meta.json").write_text(
            dumps(spec.provider_meta, indent=2, sort_keys=True) + "\n"
        )
        return names

    @staticmethod
    def main() -> None:
        parser = ArgumentParser(description=__doc__.split("\n\n")[0])
        parser.add_argument("--arch", required=True)
        parser.add_argument("--out-dir", type=Path, required=True)
        args = parser.parse_args()
        names = delta_rule_sm120_replay.export(args.arch, args.out_dir)
        print(
            f"GDN SM12x replay: {len(names)} kernels into {args.out_dir}/{MODULE_NAME}_{args.arch}_cute_dsl"
        )
        for name in names:
            print(f"  {name}")


if __name__ == "__main__":
    delta_rule_sm120_replay.main()
