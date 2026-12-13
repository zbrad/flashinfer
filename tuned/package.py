"""tuned/package.py <variant>: package the wheels build.sh made and full_test.sh tested.

Started by tuned/package.sh, which loads tuned/env.sh, checks the build venv (its
location and its setuptools, H10), activates it and runs this file; run package.sh,
not this file:

    CUDA_TAG=cu134 bash tuned/package.sh gb10

Python port of the packaging steps package.sh ran in bash until 2026-12-13, with
their messages and order. It stamps a STAGED copy of the jit-cache provider wheel
with the JSON build info on every shared object that has device code
(docs/ARCHITECTURE.md H7), repacks it, copies the python wheel and the jit-cache shim
beside it (they hold no compiled code, so there is nothing to stamp), writes a sha256
sidecar for each, package-info.txt and, if no notes are tracked yet, a DRAFT
release-notes file. It never builds, tests, tags or publishes (B3). Stage order:

    build.sh -> full_test.sh -> package.sh -> smoke_test.sh
    -> (review and commit the notes) -> release.sh -> publish.sh

Input:  tuned/build/<cuda-tag>/wheel/flashinfer_{python,jit_cache}-*.whl (unstamped;
        never modified here, H3), release-label and build-commit from build.sh, and
        the passing test log from full_test.sh.
Output: tuned/build/<cuda-tag>/dist/{*.whl, *.whl.sha256, package-info.txt} and
        tuned/releases/RELEASE_NOTES_<version>.md (DRAFT) when no notes exist.
        package-info.txt is removed first and written last (H2): its presence means
        every check passed.

The checks run on the vendored tuned_common package (tuned/common-py), the classes
the shell library's functions run on: WheelLabel, NativeTag, DependencyAudit,
SonameGate, CudaCheck, LibStamp and Sha256Sidecar. The programs are the ones bash
ran: git, the build venv's python3 for `-m wheel` and the audit's venv, cuobjdump,
objcopy (through LibStamp), find and sort (so files come in the locale's order), and
du for the size shown.

Differences from the bash version, on purpose: a shared object cuobjdump cannot
classify stops the packaging (bash counted it as host-only and left it unstamped); a
failing check prints its own ERROR line without the ERR trap's "[tuned] ERROR:
command failed" lines after it; a wheel's tested sha256 is looked up by its exact
file name (bash's sed read the name as a regular expression).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from os import environ
from pathlib import Path
from re import escape, findall, match, search
from shutil import copyfile, which
from subprocess import DEVNULL, PIPE, STDOUT
from subprocess import run as run_process
from sys import argv
from sys import exit as sys_exit
from sys import path as sys_path
from tempfile import TemporaryDirectory
from sys import stderr, stdout
from typing import NoReturn, TextIO
from zipfile import ZipFile

REPO = Path(__file__).resolve().parent.parent
# The vendored tuned_common package (tuned/common-py), ahead of any installed copy.
sys_path.insert(0, str(REPO / "tuned" / "common-py"))

from tuned_common.cuda_check import CudaCheck  # noqa: E402
from tuned_common.dependency_audit import DependencyAudit  # noqa: E402
from tuned_common.lib_stamp import LibStamp  # noqa: E402
from tuned_common.native_tag import NativeTag  # noqa: E402
from tuned_common.sha256_sidecar import Sha256Sidecar  # noqa: E402
from tuned_common.soname_gate import SonameGate  # noqa: E402
from tuned_common.wheel_label import WheelLabel  # noqa: E402

PASSED_LINE = "=== Full test suite summary: gates + jit-cache coverage passed ==="
FORK_URL = "https://github.com/zbrad/flashinfer"


class _Stop(Exception):
    """A failed check: its ERROR line is already on stderr; exit 1."""


@dataclass(frozen=True)
class _PackageSettings:
    """What tuned/env.sh (and package.sh) exported, read once."""

    variant: str
    hw_label: str
    flashinfer_arch: str
    arch_list: str
    needs_jit_cache: bool
    cuda_tag: str
    cuda_ver: str
    cuda_compact: str
    cuda_home: str
    build_root: Path
    wheel_dir: Path
    dist_dir: Path
    releases_dir: Path
    upstream_ref: str
    pip_audit_version: str
    audit_allow: str
    env: Mapping[str, str]

    @staticmethod
    def from_env(env: Mapping[str, str], repo: Path) -> "_PackageSettings":
        """Read the settings; a missing one is a KeyError naming it."""
        return _PackageSettings(
            variant=env["GPU_TUNED_VARIANT"],
            hw_label=env["GPU_TUNED_HW_LABEL"],
            flashinfer_arch=env["GPU_TUNED_FLASHINFER_ARCH"],
            arch_list=env.get("FLASHINFER_CUDA_ARCH_LIST", ""),
            needs_jit_cache=env["GPU_TUNED_NEEDS_AOT_JIT_CACHE"] == "true",
            cuda_tag=env["CUDA_TAG"],
            cuda_ver=env["CUDA_VER"],
            cuda_compact=env["CUDA_VERSION_COMPACT"],
            cuda_home=env["CUDA_HOME"],
            build_root=Path(env["GPU_TUNED_BUILD_ROOT"]),
            wheel_dir=Path(env["GPU_TUNED_WHEEL_DIR"]),
            dist_dir=Path(env["GPU_TUNED_DIST_DIR"]),
            releases_dir=Path(env["GPU_TUNED_RELEASES_DIR"]),
            upstream_ref=env.get("GPU_TUNED_UPSTREAM_REF", ""),
            pip_audit_version=env["GPU_TUNED_PIP_AUDIT_VERSION"],
            audit_allow=env.get("GPU_TUNED_AUDIT_ALLOW_FILE")
            or str(repo / "tuned" / "audit_allow.txt"),
            env=env,
        )


class FlashinferPackage:
    """The packaging stage: gates, audit, stamp, sidecars, notes, package-info."""

    def __init__(
        self, settings: _PackageSettings, repo: Path, out: TextIO, err: TextIO
    ) -> None:
        """Package the build <settings> names in <repo>, printing to <out>/<err>."""
        self.s = settings
        self.repo = repo
        self.out = out
        self.err = err
        self.provider_tag = "sm" + settings.flashinfer_arch.replace(".", "")
        self.pkgs = ["flashinfer_python"]
        if settings.needs_jit_cache:
            self.pkgs += [
                "flashinfer_jit_cache",
                f"flashinfer_jit_cache_{self.provider_tag}",
            ]
        self.info_lines: list[str] = []

    @staticmethod
    def main(args: list[str], out: TextIO, err: TextIO) -> int:
        """package.sh's entry point: tuned/package.py <variant>, after env.sh."""
        if len(args) != 1:
            err.write("usage: tuned/package.py <variant> (run tuned/package.sh)\n")
            return 64
        try:
            settings = _PackageSettings.from_env(environ, REPO)
        except KeyError as missing:
            err.write(
                f"ERROR: {missing.args[0]} is not set; run tuned/package.sh "
                f"{args[0]}, which loads tuned/env.sh first.\n"
            )
            return 1
        if settings.variant != args[0]:
            err.write(
                f"ERROR: tuned/env.sh was loaded for {settings.variant}, "
                f"not {args[0]}.\n"
            )
            return 1
        return FlashinferPackage(settings, REPO, out, err).run()

    def run(self) -> int:
        """Every step; 0 when package-info.txt was written."""
        try:
            self._package()
        except _Stop:
            return 1
        return 0

    # ---- the steps, in package.sh's order ----

    def _package(self) -> None:
        """Gates, banner, dist reset, audit, stamp and copy, notes, package-info."""
        s = self.s
        built = [self._built_wheel(pkg) for pkg in self.pkgs]
        label = self._read_trimmed(s.build_root / "release-label")
        build_commit = self._read_trimmed(s.build_root / "build-commit")
        if not label or not build_commit:
            self._fail(
                f"release-label or build-commit missing in {s.build_root}: the last "
                "build did not finish."
            )
        if build_commit.endswith("-dirty"):
            self._fail(
                f"the build was made from a dirty tree ({build_commit}); commit and "
                "rebuild."
            )
        version = self._versions(built, label)
        base_version = version.split("+", 1)[0]
        release_tag = f"v{version}"
        ok, message = NativeTag.release_tag_problem(release_tag)
        if message:
            self._error_line(message)
        if not ok:
            raise _Stop()
        self._source_gate(build_commit)
        test_log = s.releases_dir / f"TEST_RESULTS_{s.variant}.log"
        tested_commit = self._test_log_gate(test_log, built)

        head = self._git("rev-parse", "HEAD")
        self._say("==========================================")
        self._say(f"Packaging flashinfer wheels ({s.hw_label})")
        self._say("==========================================")
        self._say(f"Version:      {version}")
        self._say(f"Release tag: {release_tag}")
        self._say(
            f"Built at:     {build_commit}; tested at {tested_commit}; "
            f"packaging at {head}"
        )
        self._say("")

        s.dist_dir.mkdir(parents=True, exist_ok=True)
        # package-info.txt is removed first and written last: its presence means
        # every check below passed.
        for old in [
            s.dist_dir / "package-info.txt",
            *sorted(s.dist_dir.glob("flashinfer_*.whl")),
        ]:
            old.unlink(missing_ok=True)
        for old in sorted(s.dist_dir.glob("flashinfer_*.whl.sha256")):
            old.unlink(missing_ok=True)
        if not all(which(tool) for tool in ("readelf", "objcopy", "cuobjdump")):
            self._fail(
                "readelf, objcopy and cuobjdump are needed for the packaging checks "
                "(H4)."
            )

        for wheel, pkg in zip(built, self.pkgs):
            self._audit(wheel, pkg, version)

        primary_sha = ""
        with TemporaryDirectory() as unpack_dir:
            for wheel, pkg in zip(built, self.pkgs):
                if pkg == f"flashinfer_jit_cache_{self.provider_tag}":
                    self._stamp_provider(
                        wheel,
                        pkg,
                        version,
                        base_version,
                        build_commit,
                        Path(unpack_dir),
                    )
                else:
                    # Pure Python (py3-none-any): no compiled code, nothing to stamp
                    # or to check for PTX. Copied byte for byte, but with a fresh
                    # mtime (copyfile, as cp without -p): release.sh compares it
                    # with the test log.
                    copyfile(wheel, s.dist_dir / wheel.name)
                primary_sha = self._finish_wheel(s.dist_dir / wheel.name, pkg)

        notes = self._draft_notes(
            release_tag,
            base_version,
            label,
            build_commit,
            tested_commit,
            built,
            test_log,
        )
        self._write_package_info(
            [
                f"release_tag={release_tag}",
                f"version={version}",
                f"upstream_version={base_version}",
                f"label={label}",
                f"commit={self._git('rev-parse', 'HEAD')}",
                f"built_commit={build_commit}",
                f"tested_commit={tested_commit}",
                f"cuda_tag={s.cuda_tag}",
                f"variant={s.variant}",
                f"sha256={primary_sha}",
                *self.info_lines,
            ]
        )
        self._say("")
        self._say(f"Packaged (not published): {release_tag}")
        self._say(
            f"Next: CUDA_TAG={s.cuda_tag} bash tuned/smoke_test.sh {s.variant}, "
            f"review and commit {notes}, then CUDA_TAG={s.cuda_tag} bash "
            f"tuned/release.sh {s.variant}"
        )

    def _built_wheel(self, pkg: str) -> Path:
        """The first <pkg>-*.whl in the wheel directory (ls order)."""
        found = sorted(self.s.wheel_dir.glob(f"{pkg}-*.whl"))
        if not found:
            self._fail(
                f"no {pkg} wheel in {self.s.wheel_dir}. Run "
                f"CUDA_TAG={self.s.cuda_tag} bash tuned/build.sh "
                f"{self.s.variant} first."
            )
        return found[0]

    def _versions(self, built: list[Path], label: str) -> str:
        """The one version every wheel carries, with build.sh's label (E4)."""
        s = self.s
        version = self._wheel_version(built[0], "flashinfer_python")
        suffix = f"+{s.variant}.cu{s.cuda_compact}.{label}"
        for wheel, pkg in zip(built, self.pkgs):
            found = self._wheel_version(wheel, pkg)
            if found != version or not found.endswith(suffix):
                self._fail(
                    f"{wheel.name} is version {found}; every wheel must be "
                    f"{version}, carrying {suffix} from release-label."
                )
            self._wheel_label(wheel)
        return version

    def _source_gate(self, build_commit: str) -> None:
        """H6: the build is from HEAD's source; HEAD may differ only in tuned/."""
        if self._git_rc("cat-file", "-e", f"{build_commit}^{{commit}}") != 0:
            self._fail(f"build commit {build_commit} is not in this checkout.")
        changed = self._git(
            "diff", "--name-only", build_commit, "HEAD", "--", ".", ":!tuned"
        ).split("\n")
        stale = [line for line in changed if line][:5]
        if stale:
            self._error_line(
                f"ERROR: the wheels are from {build_commit}, but source outside "
                "tuned/ changed since:"
            )
            for line in stale:
                self._error_line(f"    {line}")
            self._error_line("  Rebuild and re-test before packaging.")
            raise _Stop()

    def _test_log_gate(self, test_log: Path, built: list[Path]) -> str:
        """The log passed, is newer than every wheel, tested these bytes; its commit."""
        s = self.s
        if not test_log.is_file():
            self._fail(
                f"{test_log} not found; run CUDA_TAG={s.cuda_tag} bash "
                f"tuned/full_test.sh {s.variant} before packaging."
            )
        text = test_log.read_text(encoding="utf-8", errors="surrogateescape")
        lines = text.split("\n")
        if PASSED_LINE not in lines:
            self._fail(f"{test_log} does not show a full, passing run.")
        log_mtime = test_log.stat().st_mtime_ns
        for wheel in built:
            if wheel.stat().st_mtime_ns > log_mtime:
                self._fail(
                    f"{wheel.name} is newer than the test log; re-run "
                    f"tuned/full_test.sh {s.variant}."
                )
            wanted = rf"wheel: *{escape(wheel.name)} sha256 "
            tested = self._first_field(lines, wanted)
            if tested != self._sha256(wheel):
                self._fail(
                    f"the test log tested a different {wheel.name} "
                    f"(sha256 {tested or 'none'})."
                )
        return self._first_field(lines, r"commit: *")

    def _audit(self, wheel: Path, pkg: str, version: str) -> None:
        """H9: audit the wheel's resolved runtime dependencies (the shim's metadata)."""
        s = self.s
        log = s.build_root / f"dependency-audit-{pkg}.log"
        if pkg == "flashinfer_jit_cache":
            # The shim's only requirement is our own provider wheel, which is not
            # on PyPI, so the audit would have nothing to check and fail. Require
            # that this is all it asks for; the provider (the next wheel) is
            # audited itself.
            wanted = f"flashinfer-jit-cache-{self.provider_tag}=={version}"
            reqs = self._requires_dist(wheel)
            if reqs != wanted:
                self._fail(
                    f"the shim {wheel.name} requires '{reqs}', not only {wanted}."
                )
            line = (
                f"dependency audit: {wheel.name} requires only {reqs} (our provider "
                "wheel, not on PyPI); nothing else to audit"
            )
            self._say(line)
            log.write_text(f"{line}\n", encoding="utf-8")
            return
        audit = DependencyAudit(s.pip_audit_version, s.audit_allow)
        args = ["--find-links", str(s.wheel_dir)]
        if audit.run(str(wheel), str(log), args, self.out, self.err):
            self._fail(
                f"dependency audit failed for {wheel.name} (see above and {log})."
            )

    def _stamp_provider(
        self,
        wheel: Path,
        pkg: str,
        version: str,
        base_version: str,
        build_commit: str,
        unpack_dir: Path,
    ) -> None:
        """Stamp each device-code shared object of a staged copy; repack into dist."""
        s = self.s
        self._say(f"Stamping build info into a staged copy of {wheel.name}")
        stage = unpack_dir / pkg
        stage.mkdir(parents=True)
        self._python_wheel("unpack", str(wheel), "--dest", str(stage))
        unpacked = [path for path in stage.iterdir() if path.is_dir()]
        if len(unpacked) != 1:
            self._fail(f"{wheel.name} did not unpack to one directory.")
        stamper = LibStamp(s.upstream_ref, self.repo)
        nvcc = LibStamp.nvcc_version(s.cuda_home)
        gate = SonameGate(s.cuda_home)
        stamped, host_only = 0, 0
        for so in self._sorted_find(unpacked[0], "*.so"):
            shown = so.removeprefix(f"{stage}/")
            code, message = gate.has_device_code(so)
            if message is not None:
                self._error_line(message)
            if code == 1:
                # A host-only module has no device code to describe; it is listed,
                # not stamped.
                host_only += 1
                continue
            if code:
                self._fail(
                    f"cannot tell whether {shown} has device code; nothing is packaged."
                )
            arch_rc, said = CudaCheck.arch(so, s.flashinfer_arch)
            for on_stdout, text in said:
                if not on_stdout:
                    self._error_line(text)
            if arch_rc:
                self._fail(f"{shown} is not exactly {s.flashinfer_arch}.")
            # Pre-compiled only: PTX would be JIT-compiled by the driver at first
            # use. A cuobjdump that cannot run or read the file is a failure, not
            # "no PTX" (H4).
            ptx_rc, ptx = self._list_ptx(so)
            if ptx_rc:
                self._fail(
                    f"cuobjdump --list-ptx failed on {shown}; the PTX check cannot "
                    f"run: {ptx}"
                )
            # Only "PTX file <n>: <name>" entries are PTX; "No PTX file found" quotes
            # the file name, which may contain sm_<arch>.
            entries = [
                line for line in ptx.split("\n") if match(r"PTX file +[0-9]+:", line)
            ]
            archs = sorted(
                {
                    found
                    for line in entries
                    for found in findall(r"sm_[0-9]+[a-z]?", line)
                }
            )
            if archs:
                found = "".join(f"{arch} " for arch in archs)
                self._fail(
                    f"{shown} embeds PTX ({found}): the driver would JIT-compile it "
                    "at runtime."
                )
            # fork.commit is the commit the wheel was built from, not HEAD at packaging
            # (package-info.txt has both).
            fields = LibStamp.lib_fields(so, pkg, version, s.env, nvcc)
            fields += [
                f"upstream.declared_version={base_version}",
                f"fork.commit={build_commit}",
                "fork.dirty:bool=false",
            ]
            self._flush()
            ok, problems = stamper.stamp(Path(so), fields)
            for problem in problems:
                self._error_line(problem)
            if not ok:
                self._fail(f"could not stamp {shown}.")
            stamped += 1
        if not stamped:
            self._fail(
                f"no shared object with device code in {wheel.name}; nothing to stamp."
            )
        self._say(
            f"OK: {stamped} shared objects stamped and read back; {host_only} "
            "host-only left unstamped"
        )
        self._python_wheel("pack", str(unpacked[0]), "--dest-dir", str(s.dist_dir))
        self.info_lines += [
            f"stamped_objects={stamped}",
            f"host_only_objects={host_only}",
        ]

    def _finish_wheel(self, packaged: Path, pkg: str) -> str:
        """The packaged wheel's label check, sidecar and info lines; its sha256."""
        if not packaged.is_file():
            self._fail(f"packaged wheel is not {packaged.name}.")
        self._wheel_label(packaged)
        problem = Sha256Sidecar.write(str(packaged))
        if problem is not None:
            self._error_line(problem)
            raise _Stop()
        self._say(f"Checksum: {packaged.name}.sha256")
        sha = Path(f"{packaged}.sha256").read_text(encoding="utf-8").split()[0]
        size = run_process(["du", "-sh", str(packaged)], stdout=PIPE, check=False)
        shown = size.stdout.decode().split()[0] if size.stdout else "?"
        self._say(f"Wheel:  {packaged.name} ({shown})  sha256 {sha}")
        short = pkg.removeprefix("flashinfer_")
        self.info_lines += [f"wheel_{short}={packaged.name}", f"sha256_{short}={sha}"]
        return sha

    def _draft_notes(
        self,
        release_tag: str,
        base_version: str,
        label: str,
        build_commit: str,
        tested_commit: str,
        built: list[Path],
        test_log: Path,
    ) -> str:
        """H5: DRAFT notes if none are tracked (G4: from the test log); their path."""
        s = self.s
        notes = f"tuned/releases/RELEASE_NOTES_{release_tag.removeprefix('v')}.md"
        path = self.repo / notes
        if path.is_file():
            return notes
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = test_log.read_text(encoding="utf-8", errors="surrogateescape").split(
            "\n"
        )
        base = self._git_or("unknown", "merge-base", "HEAD", s.upstream_ref)
        summary = [
            line for line in lines if line.startswith("=== Full test suite summary")
        ]
        tag_url = release_tag.replace("+", "%2B")
        text = [
            "<!-- DRAFT — not yet published: review every line, then delete this "
            "banner and commit. -->",
            f"# flashinfer {base_version} — {s.variant} {s.cuda_tag} "
            f"({release_tag.removeprefix('v')})",
            "",
            f"Single-arch flashinfer wheels for {s.hw_label} "
            f"(FLASHINFER_CUDA_ARCH_LIST={s.arch_list}), CUDA {s.cuda_ver}.",
            "",
            f"- Release label: {label} (UTC date of the tuned commit)",
            f"- Built from commit {build_commit}; tested at {tested_commit}",
            f"- Upstream base: {s.upstream_ref} merge-base {base}",
            *[
                f"- {line.split('=', 1)[0]}: {line.split('=', 1)[1]}"
                for line in self.info_lines
                if line.startswith("sha256_")
            ],
            "",
            "## Tests",
            "",
            "Scope (from the attached test log): "
            + self._first_field(lines, r"scope: *"),
            "Skips by design: " + self._first_field(lines, r"skips by design: *"),
            f"Result: {summary[-1] if summary else ''}",
            "",
            "## Install",
            "",
            "```",
            *[
                f'pip install --no-deps "{FORK_URL}/releases/download/{tag_url}/'
                f'{wheel.name.replace("+", "%2B")}"'
                for wheel in built
            ],
            "```",
        ]
        path.write_text("".join(f"{line}\n" for line in text), encoding="utf-8")
        self._say(f"Wrote DRAFT release notes: {notes}")
        return notes

    def _write_package_info(self, lines: list[str]) -> None:
        """Written last (H2)."""
        info = self.s.dist_dir / "package-info.txt"
        info.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

    # ---- helpers ----

    def _wheel_version(self, wheel: Path, pkg: str) -> str:
        """WheelLabel.version, or stop with its message."""
        version, message = WheelLabel.version(str(wheel), pkg)
        if version is None:
            self._error_line(message)
            raise _Stop()
        return version

    def _wheel_label(self, wheel: Path) -> None:
        """WheelLabel.problem: a date-form local version, or stop with its message."""
        ok, message = WheelLabel.problem(str(wheel))
        if message:
            self._error_line(message)
        if not ok:
            raise _Stop()

    @staticmethod
    def _requires_dist(wheel: Path) -> str:
        """The wheel's Requires-Dist values, one per line, from its first METADATA."""
        with ZipFile(wheel) as archive:
            name = [
                entry for entry in archive.namelist() if entry.endswith("METADATA")
            ][0]
            text = archive.read(name).decode()
        return "\n".join(
            line[15:]
            for line in text.splitlines()
            if line.startswith("Requires-Dist: ")
        )

    @staticmethod
    def _sorted_find(root: Path, pattern: str) -> list[str]:
        """find <root> -name <pattern> | sort: the locale's order, as bash read it."""
        found = run_process(
            ["find", str(root), "-name", pattern], stdout=PIPE, check=False
        ).stdout
        ordered = run_process(["sort"], input=found, stdout=PIPE, check=False).stdout
        text = ordered.decode("utf-8", "surrogateescape")
        return text.removesuffix("\n").split("\n") if text else []

    @staticmethod
    def _list_ptx(path: str) -> tuple[int, str]:
        """rc and merged output of cuobjdump --list-ptx, trailing newlines dropped."""
        done = run_process(
            ["cuobjdump", "--list-ptx", path],
            stdin=DEVNULL,
            stdout=PIPE,
            stderr=STDOUT,
            check=False,
        )
        return done.returncode, done.stdout.decode("utf-8", "surrogateescape").rstrip(
            "\n"
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        """The file's sha256, hex."""
        digest = sha256()
        with open(path, "rb") as source:
            while chunk := source.read(1 << 20):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _first_field(lines: list[str], prefix_re: str) -> str:
        """sed -n 's/^<prefix_re>//p' | head -1."""
        for line in lines:
            found = search(rf"^{prefix_re}", line)
            if found is not None:
                return line[found.end() :]
        return ""

    @staticmethod
    def _read_trimmed(path: Path) -> str:
        """$(cat <path> 2>/dev/null || true): the text without trailing newlines."""
        try:
            return path.read_text(encoding="utf-8", errors="surrogateescape").rstrip(
                "\n"
            )
        except OSError:
            return ""

    def _python_wheel(self, *args: str) -> None:
        """python3 -m wheel <args>, the build venv's python3, its output on ours."""
        self._flush()
        python = which("python3") or "python3"
        if run_process([python, "-m", "wheel", *args], check=False).returncode:
            self._fail(f"python3 -m wheel {args[0]} failed.")

    def _git(self, *args: str) -> str:
        """git <args> in the checkout; its stdout without the trailing newline."""
        done = run_process(["git", *args], cwd=self.repo, stdout=PIPE, check=False)
        return done.stdout.decode("utf-8", "surrogateescape").rstrip("\n")

    def _git_rc(self, *args: str) -> int:
        """git <args> in the checkout, quietly; its exit status."""
        return run_process(
            ["git", *args], cwd=self.repo, stdout=DEVNULL, stderr=DEVNULL, check=False
        ).returncode

    def _git_or(self, default: str, *args: str) -> str:
        """git <args>'s output, or <default> when it fails."""
        done = run_process(
            ["git", *args], cwd=self.repo, stdout=PIPE, stderr=DEVNULL, check=False
        )
        if done.returncode:
            return default
        return done.stdout.decode("utf-8", "surrogateescape").rstrip("\n")

    def _say(self, text: str) -> None:
        """One line on stdout."""
        self.out.write(f"{text}\n")
        self.out.flush()

    def _error_line(self, text: str) -> None:
        """One line on stderr, as it is."""
        self.err.write(f"{text}\n")
        self.err.flush()

    def _fail(self, text: str) -> NoReturn:
        """ERROR: <text> on stderr, and stop."""
        self._error_line(f"ERROR: {text}")
        raise _Stop()

    def _flush(self) -> None:
        """Flush both streams before a child writes to them."""
        self.out.flush()
        self.err.flush()


if __name__ == "__main__":
    sys_exit(FlashinferPackage.main(argv[1:], stdout, stderr))
