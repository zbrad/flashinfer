"""tuned/windows/private_path_gate.py: fail a wheel that holds a private path or name.

    python -I tuned/windows/private_path_gate.py [--path <dir>]... <wheel>...

Exit 0: every wheel is clean. Exit 1: hits, one line each. Exit 2: the gate could not
run (the private pattern file is missing or holds no pattern), so a wheel never passes
on the generic patterns alone.

Each file in each wheel is matched as stored and with its NUL bytes removed (which
catches UTF-16LE strings in PE resources and MSVC debug records) against:

- a Windows user-profile path (X:\\Users\\<name>; the X:\\Users\\<...> placeholders in
  upstream docstrings are allowed);
- every --path given (the checkout, the build venv, the Python installation, the
  build root), in both slash directions, case-insensitively;
- the private patterns: one regular expression per line of the file named by
  GPU_TUNED_PRIVATE_PATTERNS_FILE, default ~/.secrets/private_path_patterns.txt.
  Lines starting with "allow:" name text that is removed before matching (for a
  public name that would otherwise match a private pattern). "#" starts a comment.

The private list stays outside the repo because it names what it guards against. The
Windows build ran an unversioned copy of this check with that list inline; this is it,
with the list moved out (user, 2026-12-14: "secrets file for patterns").
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from logging import getLogger
from os import environ
from pathlib import Path
from re import IGNORECASE, Pattern, escape
from re import compile as re_compile
from re import error as re_error
from sys import exit as sys_exit
from typing import Optional
from zipfile import ZipFile

logger = getLogger(__name__)

PATTERNS_ENV = "GPU_TUNED_PRIVATE_PATTERNS_FILE"
DEFAULT_PATTERNS = Path("~/.secrets/private_path_patterns.txt")
PROFILE_PATTERN = rb"(?i)[A-Z]:[\\/]Users[\\/](?!<)"


@dataclass(frozen=True)
class PrivatePathGate:
    """The patterns a wheel must not match, and the text removed before matching."""

    patterns: tuple[Pattern[bytes], ...]
    allowed: tuple[Pattern[bytes], ...]

    @classmethod
    def load(cls, pattern_file: Path, paths: list[Path]) -> Optional["PrivatePathGate"]:
        """Build the gate from <pattern_file> and the build's own <paths>.

        Returns:
            The gate, or None when the file is missing or holds no pattern (the
            reason is logged): the caller must treat that as a failure.
        """
        if not pattern_file.is_file():
            logger.error("private pattern file %s not found", pattern_file)
            return None
        private: list[Pattern[bytes]] = []
        allowed: list[Pattern[bytes]] = []
        for number, raw in enumerate(
            pattern_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("allow:"):
                allowed.append(re_compile(escape(line[6:].strip()).encode()))
                continue
            try:
                private.append(re_compile(line.encode(), IGNORECASE))
            except re_error as exc:
                raise ValueError(f"{pattern_file}:{number}: {exc}") from exc
        if not private:
            logger.error("private pattern file %s holds no pattern", pattern_file)
            return None
        generic = [re_compile(PROFILE_PATTERN)]
        for path in paths:
            for spelling in {str(path).replace("/", "\\"), str(path).replace("\\", "/")}:
                generic.append(re_compile(escape(spelling).encode(), IGNORECASE))
        return cls(tuple(generic + private), tuple(allowed))

    def scan(self, wheel: Path) -> list[str]:
        """Return one line per file of <wheel> that matches a pattern (first match only)."""
        hits = []
        with ZipFile(wheel) as archive:
            for info in archive.infolist():
                data = archive.read(info)
                for allow in self.allowed:
                    data = allow.sub(b"", data)
                narrow = data.replace(b"\x00", b"")
                for rx in self.patterns:
                    found = rx.search(data) or rx.search(narrow)
                    if found:
                        text = found.string
                        context = text[max(0, found.start() - 20) : found.end() + 40]
                        shown = context.replace(b"\x00", b"").decode(
                            "ascii", "backslashreplace"
                        )
                        hits.append(f"{wheel.name}:{info.filename}: {shown!r}")
                        break
        return hits

    @staticmethod
    def main(argv: Optional[list[str]] = None) -> int:
        """Command line: scan each wheel; print the hits; return the exit code."""
        parser = ArgumentParser(description=__doc__.splitlines()[0])
        parser.add_argument("--path", action="append", default=[], type=Path)
        parser.add_argument("wheels", nargs="+", type=Path)
        args = parser.parse_args(argv)
        pattern_file = Path(environ.get(PATTERNS_ENV, "") or DEFAULT_PATTERNS).expanduser()
        gate = PrivatePathGate.load(pattern_file, args.path)
        if gate is None:
            print(f"private-path gate: cannot run: no usable pattern file ({PATTERNS_ENV})")
            return 2
        failed = 0
        for wheel in args.wheels:
            hits = gate.scan(wheel)
            for hit in hits:
                print("private-path hit:", hit)
            print(f"private-path gate: {wheel.name}: {len(hits)} file(s) with hits")
            failed += bool(hits)
        return 1 if failed else 0


if __name__ == "__main__":
    sys_exit(PrivatePathGate.main())
