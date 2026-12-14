"""tuned/windows/win_package.py <variant>: package the wheels win_build.py made.

    pwsh -File tuned\\<variant>\\run.ps1 package      (or: python -I tuned\\windows\\win_package.py <variant>)

Input: tuned/build/<variant>/<cuda-tag>/wheel/ (three wheels, never modified, H3) and
the release-label, build-commit, build-dirty and build-tools files beside it. HEAD must
still be the build commit. Output: dist/ with the three wheels, a sha256 sidecar for
each and package-info.txt, written last (H2): its presence means every check passed.

- flashinfer_python and the jit-cache shim hold no compiled code: copied unchanged.
- The provider is rewritten entry by entry from its zip (no unpack: its module paths
  pass MAX_PATH under any staging directory). Every DLL goes through cuobjdump at a
  short temporary path: one with device code must hold <cubin arch> cubins only and no
  PTX, and is stamped with the tuned-build-info JSON as a PE version resource; one
  cuobjdump says has no device code is counted, not stamped; one cuobjdump cannot read
  stops the packaging. RECORD is regenerated for the stamped files.
- The stamp is written and read back by tuned/windows/pe_stamp.ps1 with tuned-common's
  windows/tuned-common.ps1: GPU_TUNED_COMMON_PS1, default
  ~/gh/tuned-common/windows/tuned-common.ps1. Its fields are computed here (tuned_common
  CheckoutProvenance, as on Linux); component= is the module's directory name, since
  every module library on Windows is module.dll.
- Each wheel must pass tuned/windows/private_path_gate.py.

Port of the unversioned rtx40-win packaging script of the 0.7.4 release (2026-11-17);
its release facts (version pattern, upstream tag and base, MSVC version) now come from
the build files and git instead of being written into the script.
"""

from base64 import urlsafe_b64encode
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from os import environ
from pathlib import Path
from re import fullmatch, match
from shutil import copyfile, which
from subprocess import PIPE, STDOUT, run
from sys import argv
from sys import exit as sys_exit
from sys import path as sys_path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys_path.insert(0, str(Path(__file__).resolve().parent))

from win_settings import FORK_URL, WinSettings  # noqa: E402

from tuned_common.checkout_provenance import CheckoutProvenance  # noqa: E402
from tuned_common.sha256_sidecar import Sha256Sidecar  # noqa: E402

LIBRARY_ENV = "GPU_TUNED_COMMON_PS1"
DEFAULT_LIBRARY = Path("~/gh/tuned-common/windows/tuned-common.ps1")
UPSTREAM_REF = environ.get("GPU_TUNED_UPSTREAM_REF", "upstream/main")


class WinPackageError(Exception):
    """A failed check; the message says which. Nothing is left in dist/ as passed."""


@dataclass(frozen=True)
class _BuildFiles:
    """What win_build.py wrote beside wheel/."""

    label: str
    commit: str
    dirty: str
    tools: dict[str, str]

    @staticmethod
    def read(root: Path) -> "_BuildFiles":
        """Read them; a missing file is a WinPackageError."""
        try:
            text = {n: (root / n).read_text(encoding="utf-8").strip() for n in
                    ("release-label", "build-commit", "build-dirty", "build-tools")}  # fmt: skip
        except FileNotFoundError as missing:
            raise WinPackageError(f"{missing.filename} not found: run the build first") from None
        tools = dict(line.split("=", 1) for line in text["build-tools"].splitlines())
        return _BuildFiles(text["release-label"], text["build-commit"], text["build-dirty"], tools)


class WinPackage:
    """The packaging stage of one Windows variant."""

    def __init__(self, settings: WinSettings) -> None:
        """Package <settings>' build."""
        self.s = settings
        self.repo = settings.repo

    def _say(self, text: str) -> None:
        print(text, flush=True)

    def _git(self, *args: str) -> str:
        done = run(["git", *args], cwd=self.repo, stdout=PIPE, text=True, check=False)
        if done.returncode:
            raise WinPackageError(f"git {' '.join(args)} exited {done.returncode}")
        return done.stdout.strip()

    def _library(self) -> Path:
        library = Path(environ.get(LIBRARY_ENV, "") or DEFAULT_LIBRARY).expanduser()
        if not library.is_file():
            raise WinPackageError(f"tuned-common library {library} not found ({LIBRARY_ENV})")
        return library

    def _wheels(self, build: _BuildFiles) -> tuple[str, list[Path]]:
        wheels = sorted(self.s.wheel_dir.glob("*.whl"))
        names = sorted(w.name.split("-")[0] for w in wheels)
        want = sorted(["flashinfer_python", "flashinfer_jit_cache", f"flashinfer_jit_cache_{self.s.provider_tag}"])
        if names != want:
            raise WinPackageError(f"{self.s.wheel_dir} must hold {want}, found {names}")
        versions = {w.name.split("-")[1] for w in wheels}
        if len(versions) != 1:
            raise WinPackageError(f"the three wheels do not share one version: {sorted(versions)}")
        version = versions.pop()
        day, _, seq = build.label.partition(".")
        if not version.endswith("+" + self.s.wheel_label(day, int(seq or 0))):
            raise WinPackageError(f"{version} does not carry the build's label {build.label}")
        return version, wheels

    def _cuobjdump(self, tool: str, flag: str, path: Path) -> tuple[int, list[str]]:
        done = run([tool, flag, str(path)], stdout=PIPE, stderr=STDOUT, text=True, check=False)
        return done.returncode, done.stdout.splitlines()

    def _classify(self, tool: str, dll: Path, shown: str) -> bool:
        """True: device code, sm-only and PTX-free. False: host-only. Else WinPackageError."""
        rc, elf = self._cuobjdump(tool, "--list-elf", dll)
        if rc:
            if any("does not contain device code" in line for line in elf):
                return False
            raise WinPackageError(f"cuobjdump --list-elf cannot read {shown}: {' '.join(elf)}")
        cubins = [line for line in elf if line.startswith("ELF file")]
        if not cubins:
            return False
        bad = [line for line in cubins if not line.rstrip().endswith(f".{self.s.cubin_arch}.cubin")]
        if bad:
            raise WinPackageError(f"{shown} is not {self.s.cubin_arch} only: {bad}")
        rc, ptx = self._cuobjdump(tool, "--list-ptx", dll)
        if rc and not any("does not contain" in line for line in ptx):
            raise WinPackageError(f"cuobjdump --list-ptx cannot read {shown}: {' '.join(ptx)}")
        if [line for line in ptx if match(r"PTX file +[0-9]+:", line)]:
            raise WinPackageError(f"{shown} embeds PTX: the driver would JIT-compile it")
        return True

    @staticmethod
    def _record_line(name: str, data: bytes) -> str:
        digest = urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode("ascii")
        return f"{name},sha256={digest},{len(data)}"

    def _rewrite_provider(self, wheel: Path, out: Path, version: str, build: _BuildFiles) -> None:
        s = self.s
        cuda = Path(environ.get("CUDA_PATH", ""))
        tool = str(cuda / "bin" / "cuobjdump.exe") if environ.get("CUDA_PATH") else (which("cuobjdump") or "")
        if not tool or not Path(tool).exists():
            raise WinPackageError("cuobjdump not found (CUDA_PATH)")
        pkg = wheel.name.split("-")[0]
        provenance = [
            line for line in CheckoutProvenance(self.repo).fields(FORK_URL, UPSTREAM_REF)
            if not line.startswith(("fork.commit=", "fork.dirty"))
        ]  # fmt: skip
        common = [
            f"package={pkg}", f"release={version}", f"variant={s.device.variant}",
            f"hardware={s.device.hw_label}", f"arch={s.cubin_arch}",
            f"cuda.tag={s.cuda_tag}", f"cuda.version={s.cuda_ver}", f"cuda.nvcc={build.tools['nvcc']}",
            f"upstream.declared_version={version.split('+')[0]}",
            f"fork.commit={build.commit}", f"fork.dirty:bool={build.dirty}",
            f"deps.apache_tvm_ffi.version={build.tools['apache_tvm_ffi']}",
            f"toolchain.msvc={build.tools['msvc']}", *provenance,
        ]  # fmt: skip
        check = [f"release={version}", f"variant={s.device.variant}",
                 f"cuda.tag={s.cuda_tag}", f"fork.commit={build.commit}"]  # fmt: skip
        with ZipFile(wheel) as src, TemporaryDirectory(prefix="fip") as tmp:
            infos = src.infolist()
            data = {info.filename: src.read(info) for info in infos}
            jobs, staged, host_only = [], {}, 0
            for name in sorted(n for n in data if n.endswith(".dll")):
                short = Path(tmp) / str(len(staged) + host_only) / Path(name).name
                short.parent.mkdir()
                short.write_bytes(data[name])
                shown = name.split("/jit_cache/")[-1]
                if not self._classify(tool, short, shown):
                    host_only += 1
                    self._say(f"host-only: {shown}")
                    continue
                component = Path(name).parent.name
                jobs.append({"file": str(short), "fields": [*common, f"component={component}"], "check": check})
                staged[name] = short
            if not jobs:
                raise WinPackageError(f"no DLL with device code in {wheel.name}")
            job = Path(tmp) / "job.json"
            job.write_text(dumps(jobs), encoding="utf-8")
            empty = Path(tmp) / "empty"
            empty.mkdir()
            stamp = run(
                ["pwsh", "-NoProfile", "-NonInteractive", "-File",
                 str(Path(__file__).resolve().parent / "pe_stamp.ps1"),
                 "-Library", str(self._library()), "-Job", str(job)],
                cwd=empty, check=False,
            )  # fmt: skip
            if stamp.returncode:
                raise WinPackageError(f"pe_stamp.ps1 exited {stamp.returncode}")
            for name, short in staged.items():
                data[name] = short.read_bytes()
            record = next(n for n in data if fullmatch(r"[^/]+\.dist-info/RECORD", n))
            lines = [self._record_line(n, data[n]) for n in (i.filename for i in infos) if n != record]
            data[record] = ("\n".join([*lines, f"{record},,"]) + "\n").encode("utf-8")
            with ZipFile(out, "w") as dst:
                for info in infos:
                    dst.writestr(info, data[info.filename])
        self._say(f"{pkg}: {len(staged)} DLLs checked ({s.cubin_arch} only, no PTX) and stamped; "
                  f"{host_only} host-only left unstamped")  # fmt: skip

    def package(self) -> int:
        """Every step; returns the exit code."""
        s = self.s
        build = _BuildFiles.read(s.build_root)
        head = self._git("rev-parse", "HEAD")
        if head != build.commit:
            raise WinPackageError(f"HEAD {head[:11]} is not the build commit {build.commit[:11]}")
        version, wheels = self._wheels(build)
        library = self._library()
        lib_commit = run(["git", "-C", str(library.parent), "rev-parse", "--short", "HEAD"],
                         stdout=PIPE, text=True, check=False).stdout.strip() or "unknown"  # fmt: skip
        if s.dist_dir.exists():
            raise WinPackageError(f"{s.dist_dir} exists; move it aside first")
        s.dist_dir.mkdir(parents=True)
        self._say(f"=== packaging {version} (commit {build.commit[:11]}, dirty {build.dirty}); "
                  f"tuned-common.ps1 at {lib_commit}")  # fmt: skip
        sums = []
        for wheel in wheels:
            out = s.dist_dir / wheel.name
            if wheel.name.startswith(f"flashinfer_jit_cache_{s.provider_tag}-"):
                self._rewrite_provider(wheel, out, version, build)
            else:
                copyfile(wheel, out)
                self._say(f"{wheel.name.split('-')[0]}: copied unchanged")
            # sha256sum's format with LF, written as bytes: tuned_common's Sha256Sidecar.write
            # opens the file in text mode, which is CRLF on Windows.
            digest = sha256(out.read_bytes()).hexdigest()
            (s.dist_dir / f"{out.name}.sha256").write_bytes(f"{digest}  {out.name}\n".encode("ascii"))
            problem = Sha256Sidecar.verify(str(out))
            if problem:
                raise WinPackageError(problem)
            sums.append(f"{out.name} {digest}")
            self._say(f"wheel: {out.name} {out.stat().st_size / 2**20:.1f} MB sha256 {digest}")
        base = run([str(s.venv_python), "-I", "-c", "import sys; print(sys.base_prefix)"],
                   stdout=PIPE, text=True, check=False).stdout.strip()  # fmt: skip
        gate = [str(s.venv_python), "-I", str(Path(__file__).resolve().parent / "private_path_gate.py")]
        for path in (self.repo, s.venv, Path(base), s.build_root):
            gate += ["--path", str(path)]
        if run(gate + [str(s.dist_dir / w.name) for w in wheels], check=False).returncode:
            raise WinPackageError("private-path gate failed")
        info = [f"version={version}", f"variant={s.device.variant}", f"build_commit={build.commit}",
                f"build_dirty={build.dirty}", f"label={build.label}", f"tuned_common_ps1={lib_commit}",
                *(f"{k}={v}" for k, v in sorted(build.tools.items())), *(f"sha256 {line}" for line in sums)]  # fmt: skip
        (s.dist_dir / "package-info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
        self._say(f"tag v{version}")
        self._say("=== package done")
        return 0

    @staticmethod
    def main(args: list[str]) -> int:
        """Command line: win_package.py <variant>."""
        if len(args) != 1:
            print("usage: win_package.py <variant>")
            return 2
        try:
            return WinPackage(WinSettings.load(args[0])).package()
        except (WinPackageError, ValueError) as error:
            print(f"ERROR: {error}", flush=True)
            return 1


if __name__ == "__main__":
    sys_exit(WinPackage.main(argv[1:]))
