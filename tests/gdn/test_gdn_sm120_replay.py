"""zbrad tuned-builds: the build-time replay of the SM12x GDN prefill kernels.

CPU tests check the replay's refusals and form list. The GPU test (sm_121 only)
exports the kernels, then in fresh processes (so no in-memory cache can stand in
for a load) runs every form under FLASHINFER_DISABLE_JIT=1 with the export as the
only provider, and with JIT into an empty workspace: the first must compile
nothing, and both must give bit-identical outputs. A provider missing one kernel
must fail that form by name.
"""

from os import environ
from pathlib import Path
from shutil import copytree
from subprocess import run
from sys import executable

from pytest import mark, raises, skip

from flashinfer.gdn_kernels.delta_rule_sm120_replay import delta_rule_sm120_replay

ROOT = Path(__file__).resolve().parents[2]
# The kernels vLLM 0.35.0 requested for Qwen3.8-27B and Ornith-1.5-35B-A3B-NVFP4
# (2026-12-19). A change here means the launcher's compile key changed: re-record.
EXPECTED = [
    "_FullyFusedDeltaRuleSm120_1cd981f3c4e494f3f2eb0383",
    "_FullyFusedDeltaRuleSm120_303eec935c8d6f9349c0c21e",
    "_FullyFusedDeltaRuleSm120_0d034d0ad62c7ddb233e425f",
    "_FullyFusedDeltaRuleSm120_b89392df549be619a7abf8bb",
    "_FullyFusedDeltaRuleSm120_504637660c8f8dc2fd485b51",
    "_FullyFusedDeltaRuleSm120_fc932243824230b2b00e2402",
    "_FullyFusedDeltaRuleSm120_2d25968585737a0a4e4c9019",
    "_FullyFusedDeltaRuleSm120_200d4352aa9f36dce08b603e",
]
MODULE_DIR = "gdn_delta_rule_dsl_sm121a_cute_dsl"
RUN_FORMS = """
from os import environ
from pathlib import Path
from sys import argv
from tempfile import mkdtemp
mode, provider_dir, out = argv[1], Path(argv[2]), argv[3]
environ["FLASHINFER_WORKSPACE_BASE"] = mkdtemp(prefix="gdn-replay-test-ws-")
environ["FLASHINFER_DISABLE_JIT"] = "" if mode == "jit" else "1"
environ["FLASHINFER_NO_DOWNLOAD"] = "1"
from torch import manual_seed, save
from flashinfer.jit import env as jit_env
from flashinfer.gdn_kernels.delta_rule_dsl import delta_rule_sm120 as m
from flashinfer.gdn_kernels.delta_rule_sm120_replay import delta_rule_sm120_replay as r
modules = frozenset(p.name for p in provider_dir.iterdir() if p.is_dir())
jit_env.FLASHINFER_AOT_PROVIDERS = () if mode == "jit" else (
    jit_env.AOTProvider("sm121a", "test", "test", provider_dir, frozenset({"sm121a"}), modules),)
outs, results = [], []
launch = m.delta_rule_prefill_dsl
def capture(o, state, *a, **kw):
    launch(o, state, *a, **kw)
    outs.append((o.clone().cpu(), state.clone().cpu()))
m.delta_rule_prefill_dsl = capture
for i, form in enumerate(r.FORMS):
    manual_seed(1234 + i)
    try:
        r.run_form(form)
        results.append("ok")
    except Exception as e:
        results.append(f"{type(e).__name__}: {e}")
compiled = len(list(Path(environ["FLASHINFER_WORKSPACE_BASE"]).rglob("*_cute_dsl/*.o")))
save({"outs": outs, "results": results, "compiled": compiled}, out)
"""


@mark.cpu_only
class TestReplayRefusals:
    """What the replay refuses before touching a GPU."""

    def test_forms_are_distinct(self) -> None:
        forms = delta_rule_sm120_replay.FORMS
        assert (
            len({tuple(sorted(f.items())) for f in forms})
            == len(forms)
            == len(EXPECTED)
        )

    def test_export_rejects_other_arch(self, tmp_path: Path) -> None:
        with raises(ValueError, match="arch must be one of"):
            delta_rule_sm120_replay.export("sm100a", tmp_path)

    def test_export_refuses_when_jit_disabled(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
        with raises(RuntimeError, match="unset FLASHINFER_DISABLE_JIT"):
            delta_rule_sm120_replay.export(
                "sm121a", tmp_path, staging=tmp_path / "staging"
            )


class TestReplayOnGpu:
    """Export, then strict load against fresh JIT, on sm_121."""

    @staticmethod
    def _require_sm121() -> None:
        from torch import cuda

        if not cuda.is_available() or cuda.get_device_capability() != (12, 1):
            skip("needs an sm_121 GPU")

    @staticmethod
    def _run_forms(mode: str, provider: Path, out: Path) -> dict:
        from torch import load

        env = {**environ, "PYTHONPATH": str(ROOT)}
        proc = run(
            [executable, "-c", RUN_FORMS, mode, str(provider), str(out)],
            env=env,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=1800,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        return load(out)

    def test_export_load_and_match(self, tmp_path: Path, monkeypatch) -> None:
        from torch import equal

        self._require_sm121()
        monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
        provider = tmp_path / "provider"
        env = {**environ, "PYTHONPATH": str(ROOT), "FLASHINFER_DISABLE_JIT": ""}
        proc = run(
            [
                executable,
                "-m",
                "flashinfer.gdn_kernels.delta_rule_sm120_replay",
                "--arch",
                "sm121a",
                "--out-dir",
                str(provider),
            ],
            env=env,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=1800,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
        names = sorted(p.stem for p in (provider / MODULE_DIR).glob("*.o"))
        assert names == sorted(EXPECTED)

        strict = self._run_forms("provider", provider, tmp_path / "strict.pt")
        assert strict["results"] == ["ok"] * len(EXPECTED)
        assert strict["compiled"] == 0
        fresh = self._run_forms("jit", provider, tmp_path / "jit.pt")
        assert fresh["results"] == ["ok"] * len(EXPECTED)
        for (o1, s1), (o2, s2) in zip(strict["outs"], fresh["outs"], strict=True):
            assert equal(o1, o2) and equal(s1, s2)

        partial = tmp_path / "partial"
        copytree(provider, partial)
        (partial / MODULE_DIR / f"{EXPECTED[0]}.o").unlink()
        missing = self._run_forms("provider", partial, tmp_path / "missing.pt")
        assert missing["results"][0].startswith("MissingJITCacheError")
        assert missing["results"][1:] == ["ok"] * (len(EXPECTED) - 1)
        assert missing["compiled"] == 0
