"""Tests for tuned/windows/private_path_gate.py (PrivatePathGate), on throwaway wheels.

Run from an empty directory, so upstream's pytest configuration is not picked up:

    cd "$(mktemp -d)" && uv run -q --no-project --python python3.14 \\
        --with 'pytest>=9.2.0' python -I -m pytest -q -p no:cacheprovider \\
        <repo>/tuned/tests/test_private_path_gate.py

The private patterns here are made-up stand-ins (the real list lives outside the repo).
The gate must fail closed: no pattern file, or one with no pattern, is exit 2, never a
pass on the generic patterns.
"""

from pathlib import Path
from subprocess import run
from sys import executable
from zipfile import ZipFile

GATE = Path(__file__).resolve().parent.parent / "windows" / "private_path_gate.py"


class _Wheel:
    """Writes a throwaway wheel holding the given files."""

    @staticmethod
    def make(path: Path, files: dict[str, bytes]) -> Path:
        """Write <files> into the zip at <path> and return <path>."""
        with ZipFile(path, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        return path


def _gate(tmp_path: Path, patterns: str | None, *args: str) -> tuple[int, str]:
    """Run the gate CLI with a pattern file holding <patterns> (None: no file)."""
    pattern_file = tmp_path / "patterns.txt"
    if patterns is not None:
        pattern_file.write_text(patterns, encoding="utf-8")
    env = {"GPU_TUNED_PRIVATE_PATTERNS_FILE": str(pattern_file), "PATH": ""}
    done = run(
        [executable, "-I", str(GATE), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    return done.returncode, done.stdout


PRIVATE = "# stand-ins\nexamplehost-7\nallow: Jane Examplehost-7\n"


def test_gate_missing_pattern_file_fails_closed(tmp_path: Path) -> None:
    wheel = _Wheel.make(tmp_path / "a.whl", {"x.py": b"clean"})
    rc, out = _gate(tmp_path, None, str(wheel))
    assert rc == 2 and "cannot run" in out


def test_gate_pattern_file_without_patterns_fails_closed(tmp_path: Path) -> None:
    wheel = _Wheel.make(tmp_path / "a.whl", {"x.py": b"clean"})
    rc, out = _gate(tmp_path, "# only comments\nallow: something\n", str(wheel))
    assert rc == 2 and "cannot run" in out


def test_gate_clean_wheel_passes(tmp_path: Path) -> None:
    wheel = _Wheel.make(tmp_path / "a.whl", {"x.py": b"C:\\Users\\<user>\\x"})
    rc, out = _gate(tmp_path, PRIVATE, str(wheel))
    assert rc == 0, out


def test_gate_private_pattern_hit_fails(tmp_path: Path) -> None:
    wheel = _Wheel.make(tmp_path / "a.whl", {"x.dll": b"built on EXAMPLEHOST-7 today"})
    rc, out = _gate(tmp_path, PRIVATE, str(wheel))
    assert rc == 1 and "x.dll" in out


def test_gate_utf16_hit_fails(tmp_path: Path) -> None:
    wheel = _Wheel.make(tmp_path / "a.whl", {"x.dll": "examplehost-7".encode("utf-16-le")})
    rc, out = _gate(tmp_path, PRIVATE, str(wheel))
    assert rc == 1 and "x.dll" in out


def test_gate_allowed_text_passes(tmp_path: Path) -> None:
    wheel = _Wheel.make(tmp_path / "a.whl", {"x.h": b"Copyright Jane Examplehost-7"})
    rc, out = _gate(tmp_path, PRIVATE, str(wheel))
    assert rc == 0, out


def test_gate_profile_path_fails(tmp_path: Path) -> None:
    wheel = _Wheel.make(tmp_path / "a.whl", {"x.dll": b"c:\\users\\someone\\venv"})
    rc, out = _gate(tmp_path, PRIVATE, str(wheel))
    assert rc == 1


def test_gate_build_path_hit_fails_both_slashes(tmp_path: Path) -> None:
    wheel = _Wheel.make(tmp_path / "a.whl", {"x.dll": b"E:/work/fi-build/csrc/a.cu"})
    rc, out = _gate(tmp_path, PRIVATE, "--path", "E:\\work\\fi-build", str(wheel))
    assert rc == 1 and "x.dll" in out


def test_gate_one_bad_wheel_of_two_fails(tmp_path: Path) -> None:
    good = _Wheel.make(tmp_path / "a.whl", {"x.py": b"clean"})
    bad = _Wheel.make(tmp_path / "b.whl", {"y.py": b"examplehost-7"})
    rc, out = _gate(tmp_path, PRIVATE, str(good), str(bad))
    assert rc == 1 and "a.whl: 0 file(s)" in out and "b.whl: 1 file(s)" in out
