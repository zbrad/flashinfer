"""Tests for tuned/smoke_test.sh's stamp read-back (smoke_check_stamps), sourced.

Run from an empty directory, so upstream's pytest configuration is not picked up:

    cd "$(mktemp -d)" && uv run -q --no-project --python python3.14 \\
        --with 'pytest>=9.2.0' python -I -m pytest -q -p no:cacheprovider \\
        <repo>/tuned/tests/test_smoke_test.py

smoke_test.sh returns after its functions when sourced, so these tests run the real
smoke_check_stamps with the vendored tuned/common.sh. cuobjdump is a fake in
CUDA_HOME/bin that answers by module name (host_ has no device code, dev_ has a
sm_121a cubin, anything else is unreadable). The stamped case also needs gcc (a real
ELF module) and objcopy (the stamp); it is skipped without them.
"""

from pathlib import Path
from shutil import which
from subprocess import CompletedProcess, run
from sys import path as sys_path

from pytest import fixture, mark

TUNED = Path(__file__).resolve().parent.parent
sys_path.insert(0, str(TUNED / "common-py"))

from tuned_common.build_info import BuildInfo  # noqa: E402

FIELDS = ["release=0.7.6.post1+gb10.cu134.20261210.0", "variant=gb10", "fork.commit=abc"]
WHAT = "release 0.7.6.post1+gb10.cu134.20261210.0, gb10 and the build commit"

_CUOBJDUMP = """#!/bin/sh
case "$(basename "$2")" in
  host_*) echo "cuobjdump info    : File '$2' does not contain device code"
          exit 255 ;;
  dev_*) [ "$1" = --list-elf ] && echo "ELF file    1: k.1.sm_121a.cubin"
         [ "$1" = --list-ptx ] && echo "cuobjdump info    : No PTX file found to extract from '$2'."
         exit 0 ;;
  *) echo "cuobjdump fatal   : Invalid fatbin header in '$2'" >&2; exit 1 ;;
esac
"""

_RUN = """
source "$1/common.sh" || exit 9
source "$1/smoke_test.sh" || exit 9
site="$2"; expected="$3"; shift 3
smoke_check_stamps "${site}" "${expected}" "$@"; rc=$?
echo "FAILS=${FAILS}"
exit "${rc}"
"""


class _Site:
    """A fake CUDA_HOME with the cuobjdump above, and an installed jit-cache tree."""

    def __init__(self, root: Path) -> None:
        """Make <root>/cuda/bin/cuobjdump and an empty <root>/site/flashinfer_jit_cache."""
        self.cuda_home = root / "cuda"
        (self.cuda_home / "bin").mkdir(parents=True)
        tool = self.cuda_home / "bin" / "cuobjdump"
        tool.write_text(_CUOBJDUMP)
        tool.chmod(0o755)
        self.site = root / "site"
        self.cache = self.site / "flashinfer_jit_cache"
        self.cache.mkdir(parents=True)

    def add(self, name: str, data: bytes = b"not an ELF\n") -> Path:
        """A module <name> in the jit-cache tree."""
        path = self.cache / name
        path.write_bytes(data)
        return path

    def check(self, expected: int) -> CompletedProcess[str]:
        """Run smoke_check_stamps over the tree, expecting <expected> stamps."""
        return run(
            ["bash", "-c", _RUN, "_", str(TUNED), str(self.site), str(expected), WHAT]
            + FIELDS,
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin", "CUDA_HOME": str(self.cuda_home)},
            check=False,
        )


@fixture
def tree(tmp_path: Path) -> _Site:
    """A fresh fake site."""
    return _Site(tmp_path)


def test_stamps_fail_on_a_module_cuobjdump_cannot_classify(tree: _Site) -> None:
    """rc 2 from the classifier is a FAIL, not a host-only module (H4)."""
    tree.add("host_a.so")
    tree.add("junk.so")
    result = tree.check(0)
    lines = result.stdout.splitlines()
    assert result.returncode == 1
    assert "  FAIL: cannot tell whether flashinfer_jit_cache/junk.so has device code" in lines
    assert "  FAIL: stamps: 0 read back (packaged: 0), 1 wrong or missing" in lines
    assert "FAILS=2" in lines
    assert "cuobjdump could not classify" in result.stderr


def test_stamps_fail_on_a_device_module_without_a_stamp(tree: _Site) -> None:
    """A module with device code and no build-info section is a bad stamp."""
    tree.add("dev_a.so")
    result = tree.check(1)
    assert result.returncode == 1
    assert "  FAIL: stamps: 0 read back (packaged: 1), 1 wrong or missing" in (
        result.stdout.splitlines()
    )


def test_stamps_pass_with_only_host_only_modules(tree: _Site) -> None:
    """Host-only modules are skipped; zero stamps expected is a pass."""
    tree.add("host_a.so")
    result = tree.check(0)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [
        f"  ok:   0 shared objects: build-info stamp reads back as {WHAT}",
        "FAILS=0",
    ]


@mark.skipif(
    which("gcc") is None or which("objcopy") is None, reason="needs gcc and objcopy"
)
def test_stamps_pass_on_a_stamped_device_module(tree: _Site, tmp_path: Path) -> None:
    """A real ELF module carrying every field reads back; a wrong count fails."""
    source = tmp_path / "k.c"
    source.write_text("int k(void) { return 1; }\n")
    module = tree.cache / "dev_k.so"
    run(["gcc", "-shared", "-fPIC", "-o", str(module), str(source)], check=True)
    assert BuildInfo.embed(module, BuildInfo.json_text(FIELDS))
    tree.add("host_a.so")
    passed = tree.check(1)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert f"  ok:   1 shared objects: build-info stamp reads back as {WHAT}" in (
        passed.stdout.splitlines()
    )
    assert tree.check(2).returncode == 1
