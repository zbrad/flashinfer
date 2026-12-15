"""Tests for tuned/package.py (FlashinferPackage), on a throwaway checkout.

Run from an empty directory, so upstream's pytest configuration is not picked up:

    cd "$(mktemp -d)" && uv run -q --no-project --python python3.14 \\
        --with 'pytest>=9.2.0' --with wheel python -I -m pytest -q -p no:cacheprovider \\
        <repo>/tuned/tests/test_package_py.py

The wheels are real (`python -m wheel pack`); cuobjdump is a fake on PATH that
answers by module name (host_, dev_, ptx_, sm120_, and ptxfail_, whose --list-ptx
fails; anything else is unreadable).
git always runs; the full-run test also needs gcc (to make a real ELF module) and
objcopy (the stamp). Every check that refuses must leave no package-info.txt behind
(H2). The PyPI dependency audit is replaced by a stub: tuned-common's tests cover
DependencyAudit.
"""

from hashlib import sha256
from io import StringIO
from os import environ, utime
from pathlib import Path
from shutil import which
from subprocess import run
from sys import executable
from sys import path as sys_path
from typing import Optional, TextIO
from zipfile import ZipFile

from pytest import MonkeyPatch, fixture, mark, raises

sys_path.insert(0, str(Path(__file__).resolve().parent.parent))

from package import FlashinferPackage, _PackageSettings, _Stop  # noqa: E402

VERSION = "0.7.6.post1+gb10.cu134.20261210.0"
PROVIDER = "flashinfer_jit_cache_sm121a"
OLD = 1_000_000_000

_CUOBJDUMP = """#!/bin/sh
case "$1/$(basename "$2")" in
  */host_*) echo "cuobjdump info    : File '$2' does not contain device code"
            exit 255 ;;
  --list-elf/dev_*|--list-elf/ptx_*|--list-elf/ptxfail_*)
            echo "ELF file    1: k.1.sm_121a.cubin" ;;
  --list-elf/sm120_*) echo "ELF file    1: k.1.sm_120.cubin" ;;
  --list-ptx/ptx_*) echo "PTX file    1: k.1.sm_121a.ptx" ;;
  --list-ptx/dev_*|--list-ptx/sm120_*)
            echo "cuobjdump info    : No PTX file found to extract from '$2'." ;;
  *) echo "cuobjdump fatal   : Invalid fatbin header in '$2'" >&2; exit 1 ;;
esac
"""


class _Checkout:
    """A git checkout with a finished build: wheels, label, commit, passing log."""

    def __init__(self, root: Path, modules: Optional[dict[str, bytes]] = None) -> None:
        """Build under <root>; <modules> (name -> bytes) adds shim and provider."""
        self.repo = root / "repo"
        (self.repo / "src").mkdir(parents=True)
        (self.repo / "src" / "a.py").write_text("x = 1\n")
        (self.repo / "tuned" / "releases").mkdir(parents=True)
        (self.repo / "tuned" / "releases" / ".keep").write_text("")
        self.git("init", "-q", "-b", "main")
        self.commit_all("c")
        self.commit = self.git("rev-parse", "HEAD")
        self.cuda_home = root / "cuda"
        self.build = self.repo / "tuned" / "build" / "cu134"
        self.wheels = self.build / "wheel"
        self.wheels.mkdir(parents=True)
        (self.build / "releases").mkdir()
        (self.build / "release-label").write_text("20261210.0\n")
        (self.build / "build-commit").write_text(f"{self.commit}\n")
        self.modules = modules
        self.pkgs = ["flashinfer_python"]
        if modules is not None:
            self.pkgs += ["flashinfer_jit_cache", PROVIDER]
        self.built = [self._wheel(pkg, root / "wheel-src") for pkg in self.pkgs]
        self.write_log()

    def git(self, *args: str) -> str:
        """git <args> in the checkout; its stdout, stripped."""
        done = run(
            ["git", *args], cwd=self.repo, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    def commit_all(self, message: str) -> None:
        """Commit everything in the checkout."""
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", message)

    def _wheel(self, pkg: str, sources: Path) -> Path:
        """A real wheel for <pkg>; the shim's METADATA names the provider."""
        provider = pkg == PROVIDER
        tag = "cp39-abi3-linux_aarch64" if provider else "py3-none-any"
        source = sources / f"{pkg}-{VERSION}"
        info = source / f"{pkg}-{VERSION}.dist-info"
        info.mkdir(parents=True)
        meta = f"Metadata-Version: 2.1\nName: {pkg}\nVersion: {VERSION}\n"
        if pkg == "flashinfer_jit_cache":
            meta += f"Requires-Dist: flashinfer-jit-cache-sm121a=={VERSION}\n"
        (info / "METADATA").write_text(meta)
        (info / "WHEEL").write_text(
            "Wheel-Version: 1.0\nGenerator: test\n"
            f"Root-Is-Purelib: {'false' if provider else 'true'}\nTag: {tag}\n"
        )
        for name, body in (self.modules or {}).items() if provider else ():
            module = source / pkg / name
            module.parent.mkdir(parents=True, exist_ok=True)
            module.write_bytes(body)
        pack = [executable, "-m", "wheel", "pack", str(source)]
        run([*pack, "--dest-dir", str(self.wheels)], check=True, capture_output=True)
        return self.wheels / f"{pkg}-{VERSION}-{tag}.whl"

    def write_log(self, passed: bool = True) -> None:
        """TEST_RESULTS_gb10.log naming each wheel's sha256, newer than the wheels."""
        lines = [f"commit:  {self.commit}"]
        for wheel in self.built:
            digest = sha256(wheel.read_bytes()).hexdigest()
            lines.append(f"wheel:   {wheel.name} sha256 {digest}")
        lines += ["scope:   gates", "skips by design: none"]
        if passed:
            lines.append(
                "=== Full test suite summary: gates + jit-cache coverage passed ==="
            )
        self.log = self.build / "releases" / "TEST_RESULTS_gb10.log"
        self.log.write_text("".join(f"{line}\n" for line in lines))
        for wheel in self.built:
            utime(wheel, (OLD, OLD))

    def settings(self) -> _PackageSettings:
        """What env.sh would export for this checkout."""
        env = {
            "GPU_TUNED_VARIANT": "gb10",
            "GPU_TUNED_HW_LABEL": "GB10",
            "GPU_TUNED_CUDA_ARCH": "121a",
            "GPU_TUNED_FLASHINFER_ARCH": "12.1a",
            "FLASHINFER_CUDA_ARCH_LIST": "12.1a",
            "GPU_TUNED_NEEDS_AOT_JIT_CACHE": (
                "false" if self.modules is None else "true"
            ),
            "CUDA_TAG": "cu134",
            "CUDA_VER": "13.4",
            "CUDA_VERSION_COMPACT": "134",
            "CUDA_HOME": str(self.cuda_home),
            "GPU_TUNED_BUILD_ROOT": str(self.build),
            "GPU_TUNED_WHEEL_DIR": str(self.wheels),
            "GPU_TUNED_DIST_DIR": str(self.build / "dist"),
            "GPU_TUNED_RELEASES_DIR": str(self.build / "releases"),
            "GPU_TUNED_UPSTREAM_REF": "",
            "GPU_TUNED_PIP_AUDIT_VERSION": "2.10.1",
        }
        return _PackageSettings.from_env(env, self.repo)

    def packager(self) -> tuple[FlashinferPackage, StringIO, StringIO]:
        """A FlashinferPackage on this checkout, with its two streams."""
        out, err = StringIO(), StringIO()
        return FlashinferPackage(self.settings(), self.repo, out, err), out, err

    def package(self) -> tuple[int, str, str]:
        """Run every step: (rc, stdout, stderr)."""
        packager, out, err = self.packager()
        rc = packager.run()
        return rc, out.getvalue(), err.getvalue()

    def info_written(self) -> bool:
        """Whether dist/package-info.txt exists."""
        return (self.build / "dist" / "package-info.txt").exists()


class _PassingAudit:
    """Stands in for DependencyAudit: writes a passing log and returns 0."""

    def __init__(self, version: str, allow: str) -> None:
        """Same arguments as DependencyAudit; unused."""

    def run(
        self, wheel: str, log: str, args: list[str], out: TextIO, err: TextIO
    ) -> int:
        """Pass, as a clean audit does."""
        Path(log).write_text("RESULT: no vulnerable package has a fix available\n")
        return 0


@fixture
def tools(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    """The fake cuobjdump under <tmp>/cuda/bin, first on PATH; the tmp root."""
    cuda_bin = tmp_path / "cuda" / "bin"
    cuda_bin.mkdir(parents=True)
    (cuda_bin / "cuobjdump").write_text(_CUOBJDUMP)
    (cuda_bin / "cuobjdump").chmod(0o755)
    monkeypatch.setenv("PATH", f"{cuda_bin}:{environ['PATH']}")
    return tmp_path


@fixture
def checkout(tools: Path) -> _Checkout:
    """A python-wheel-only checkout (rtx40's shape)."""
    return _Checkout(tools)


def _refused(made: _Checkout, message: str) -> None:
    """rc 1, <message> on stderr, and no package-info.txt."""
    rc, _, err = made.package()
    assert rc == 1, err
    assert message in err
    assert not made.info_written()


def _stamp_refused(made: _Checkout, message: str) -> None:
    """The provider's stamp loop stops with <message> on stderr."""
    packager, _, err = made.packager()
    (made.build / "dist").mkdir()
    with raises(_Stop):
        packager._stamp_provider(
            made.built[2], PROVIDER, VERSION, "0.7.6.post1", "b", made.repo.parent
        )
    assert message in err.getvalue()
    assert not made.info_written()


def test_package_refuses_a_missing_wheel(checkout: _Checkout) -> None:
    """No flashinfer_python wheel: build first."""
    checkout.built[0].unlink()
    _refused(checkout, "ERROR: no flashinfer_python wheel in ")


def test_package_refuses_a_dirty_or_missing_build_commit(checkout: _Checkout) -> None:
    """A -dirty build commit, then none at all."""
    (checkout.build / "build-commit").write_text(f"{checkout.commit}-dirty\n")
    _refused(checkout, "the build was made from a dirty tree")
    (checkout.build / "build-commit").unlink()
    _refused(checkout, "release-label or build-commit missing")


def test_package_refuses_another_label(checkout: _Checkout) -> None:
    """The wheel must carry the label release-label names."""
    (checkout.build / "release-label").write_text("20261211.0\n")
    _refused(checkout, f"is version {VERSION}; every wheel must be")


def test_package_refuses_stale_source(checkout: _Checkout) -> None:
    """H6: source outside tuned/ changed since the build commit."""
    (checkout.repo / "src" / "a.py").write_text("x = 2\n")
    checkout.commit_all("d")
    _refused(checkout, "but source outside tuned/ changed since:")


def test_package_refuses_each_bad_test_log(checkout: _Checkout) -> None:
    """No log, no pass line, a wheel newer than the log, an untested wheel."""
    checkout.log.unlink()
    _refused(checkout, "TEST_RESULTS_gb10.log not found")
    checkout.write_log(passed=False)
    _refused(checkout, "does not show a full, passing run")
    checkout.write_log()
    later = checkout.log.stat().st_mtime + 10
    utime(checkout.built[0], (later, later))
    _refused(checkout, "is newer than the test log")
    checkout.write_log()
    with ZipFile(checkout.built[0], "a") as archive:
        archive.writestr("extra.txt", "x")
    utime(checkout.built[0], (OLD, OLD))
    _refused(checkout, "the test log tested a different")


def test_audit_refuses_a_shim_with_other_requirements(tools: Path) -> None:
    """The shim may require only the provider at the same version."""
    made = _Checkout(tools, modules={})
    packager, _, err = made.packager()
    with raises(_Stop):
        packager._audit(made.built[1], "flashinfer_jit_cache", "9.9")
    assert (
        f"requires 'flashinfer-jit-cache-sm121a=={VERSION}', not only "
        "flashinfer-jit-cache-sm121a==9.9." in err.getvalue()
    )
    packager._audit(made.built[1], "flashinfer_jit_cache", VERSION)
    log = made.build / "dependency-audit-flashinfer_jit_cache.log"
    assert "requires only flashinfer-jit-cache-sm121a==" in log.read_text()


@mark.parametrize(
    "name,message",
    [
        ("ptx_k.so", "ptx_k.so embeds PTX (sm_121a ): the driver would JIT-compile"),
        ("sm120_k.so", "sm120_k.so is not exactly 12.1a."),
        ("ptxfail_k.so", "cuobjdump --list-ptx failed on "),
        ("junk_k.so", "cannot tell whether "),
    ],
)
def test_stamp_refuses_ptx_another_arch_and_unreadable_modules(
    tools: Path, name: str, message: str
) -> None:
    """PTX, another arch, a failing PTX listing or an unreadable module stops it."""
    _stamp_refused(_Checkout(tools, modules={f"a/{name}": b"\0" * 16}), message)


def test_draft_notes_from_the_test_log(checkout: _Checkout) -> None:
    """The DRAFT banner, a sha256 line, the test scope and an install line."""
    packager, _, _ = checkout.packager()
    packager.info_lines = ["wheel_python=w.whl", "sha256_python=abc"]
    notes = packager._draft_notes(
        f"v{VERSION}",
        "0.7.6.post1",
        "20261210.0",
        "b1",
        "t1",
        checkout.built,
        checkout.log,
    )
    text = (checkout.repo / notes).read_text()
    assert text.startswith("<!-- DRAFT")
    assert "- sha256_python: abc\n" in text
    assert "Scope (from the attached test log): gates\n" in text
    assert "Result: === Full test suite summary: gates + jit-cache" in text
    assert "/download/v0.7.6.post1%2Bgb10.cu134.20261210.0/flashinfer_python-" in text


@mark.skipif(
    not all(which(tool) for tool in ("gcc", "objcopy", "readelf")),
    reason="needs gcc, objcopy and readelf",
)
def test_package_stamps_repacks_and_writes_package_info(
    tools: Path, monkeypatch: MonkeyPatch
) -> None:
    """A full run: one module stamped, one host-only, sidecars and package-info."""
    source = tools / "k.c"
    source.write_text("int k(void) { return 1; }\n")
    elf = tools / "k.so"
    run(["gcc", "-shared", "-fPIC", "-o", str(elf), str(source)], check=True)
    made = _Checkout(
        tools, modules={"a/dev_k.so": elf.read_bytes(), "a/host_k.so": b"\0"}
    )
    monkeypatch.setattr("package.DependencyAudit", _PassingAudit)
    rc, out, err = made.package()
    assert rc == 0, err
    assert "OK: 1 shared objects stamped and read back; 1 host-only" in out
    dist = made.build / "dist"
    info = (dist / "package-info.txt").read_text().split("\n")
    assert f"release_tag=v{VERSION}" in info
    assert "stamped_objects=1" in info and "host_only_objects=1" in info
    sidecars = sorted(path.name for path in dist.glob("*.sha256"))
    assert len(sidecars) == 3
    assert run(["sha256sum", "-c", "--quiet", *sidecars], cwd=dist).returncode == 0
    assert (made.repo / f"tuned/releases/RELEASE_NOTES_{VERSION}.md").is_file()
