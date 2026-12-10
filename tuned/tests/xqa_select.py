"""Print the test_xqa_batch_decode ids whose shapes this release ships (tuned/repo.env).

Used by tuned/tests/extra_tests.sh (flashinfer slice). Upstream builds the cases with
parametrize_product, whose ids are opaque (case-<n>), so the cases are chosen by their
parameter values, read from each collected item: q bf16, kv bf16 or fp8, o bf16,
pages 16/32/64, head group 8/16, head_dim 128.

    python -I tuned/tests/xqa_select.py <repo>   # run from an empty directory
"""

import logging
import sys
from typing import Any

import pytest

logger = logging.getLogger(__name__)

TEST = "tests/attention/test_xqa_batch_decode.py::test_xqa_batch_decode"
WANTED: dict[str, set[Any]] = {
    "q_dtype": {"bf16"},
    "kv_dtype": {"bf16", "fp8"},
    "o_dtype": {"bf16"},
    "page_size": {16, 32, 64},
    "head_grp_size": {8, 16},
    "head_dim": {128},
}


class XqaSelect:
    """A pytest plugin that keeps the node ids of the shipped shapes."""

    def __init__(self) -> None:
        """Start with nothing selected."""
        self.selected: list[str] = []

    @staticmethod
    def matches(params: dict[str, Any]) -> bool:
        """Every wanted parameter is present and has one of its wanted values."""
        return all(params.get(name) in values for name, values in WANTED.items())

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """Keep the ids of the collected items whose parameters match."""
        for item in session.items:
            callspec = getattr(item, "callspec", None)
            if callspec is not None and self.matches(callspec.params):
                self.selected.append(item.nodeid)

    @classmethod
    def main(cls, argv: list[str]) -> int:
        """Collect <repo>'s test, print <repo>/<id> per selected case; 1 if none."""
        if len(argv) != 1:
            raise SystemExit("usage: xqa_select.py <repo>")
        repo = argv[0]
        sys.path.append(repo)
        plugin = cls()
        rc = pytest.main(
            [
                "--collect-only",
                "-q",
                "-p",
                "no:cacheprovider",
                "--import-mode=importlib",
                f"--rootdir={repo}",
                f"{repo}/{TEST}",
            ],
            plugins=[plugin],
        )
        if rc != 0:
            return int(rc)
        for nodeid in plugin.selected:
            sys.stdout.write(f"SELECT {repo}/{nodeid}\n")
        return 0 if plugin.selected else 1


if __name__ == "__main__":
    raise SystemExit(XqaSelect.main(sys.argv[1:]))
