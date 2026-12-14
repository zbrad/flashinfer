"""tuned/windows/win_sidecar.py: the <file>.sha256 sidecar, written and checked in Python.

sha256sum's format (digest, two spaces, the file's base name, LF), as the Linux release
writes it. tuned_common's Sha256Sidecar does not work on Windows as vendored (113d2ce):
write() opens the sidecar in text mode (CRLF there) and verify() runs the sha256sum
program, which Windows does not have (found 2026-12-14). This class is the Windows
stages' copy until tuned-common's own works there.
"""

from hashlib import sha256
from pathlib import Path
from typing import Optional

_CHUNK = 1 << 20


class WinSidecar:
    """Writes and checks <file>.sha256."""

    @staticmethod
    def digest(path: Path) -> str:
        """The file's sha256, hex."""
        hasher = sha256()
        with path.open("rb") as data:
            while chunk := data.read(_CHUNK):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def write(path: Path) -> str:
        """Write <path>.sha256 and return the digest."""
        digest = WinSidecar.digest(path)
        Path(f"{path}.sha256").write_bytes(f"{digest}  {path.name}\n".encode("ascii"))
        return digest

    @staticmethod
    def verify(path: Path) -> Optional[str]:
        """None if <path>.sha256 names <path> with its digest, else the problem."""
        side = Path(f"{path}.sha256")
        if not side.is_file():
            return f"{side} not found"
        fields = side.read_bytes().decode("ascii", "replace").split()
        if len(fields) != 2 or fields[1].lstrip("*") != path.name:
            return f"{side} is not one '<sha256>  {path.name}' line"
        if fields[0].lower() != WinSidecar.digest(path):
            return f"{side} does not match {path.name}"
        return None
