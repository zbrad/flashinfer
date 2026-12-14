"""tuned/windows/win_build.py <variant>: build the three wheels of a native Windows variant.

    pwsh -File tuned\\<variant>\\run.ps1 build      (or: python -I tuned\\windows\\win_build.py <variant>)

Run in a shell where the variant's MSVC toolset (cl.exe) and CUDA
toolkit (nvcc.exe, CUDA_PATH) are active and uv is on PATH; this checks them and sets
nothing machine-specific. It makes the build venv tuned/build/<variant>/<cuda-tag>/venv
(the published zbrad/pytorch wheel of tuned/<variant>/variant.env, sha256 checked;
flashinfer's requirements; apache-tvm-ffi held to the vendored constraints pin),
allocates the release label (tuned_common ReleaseLabel: HEAD's UTC date, lowest
sequence unused among origin's tags) and builds, with that label, into wheel/:

    flashinfer_python, flashinfer_jit_cache_<sm> (the AOT provider) and flashinfer_jit_cache (the shim).

Paths in the binaries are trimmed through the CL environment variable
(/experimental:deterministic and /pathmap for the checkout, the venv and the Python
installation), and every wheel must pass tuned/windows/private_path_gate.py. Then it
writes release-label, build-commit, build-dirty and build-tools beside wheel/.

Port of the unversioned rtx40-win build script of the 0.7.4 release (2026-11-17), with
its steps and order; differences on purpose: settings and paths come from the repo, not
the build machine; torch comes from its release URL; upstream's Windows CUTLASS patch
(build_backend.apply_cutlass_patches, SM103 only) is undone after the build and does not
count as a dirty tree, while any other change does.
"""

from hashlib import sha256
from os import environ
from pathlib import Path
from re import search
from shutil import rmtree, which
from subprocess import PIPE, run
from sys import argv
from sys import exit as sys_exit
from sys import path as sys_path
from urllib.request import urlopen

sys_path.insert(0, str(Path(__file__).resolve().parent))

from win_settings import WinSettings  # noqa: E402

from tuned_common.git_repo import GitRepo  # noqa: E402
from tuned_common.host_platform import HostPlatform  # noqa: E402
from tuned_common.release_label import ReleaseLabel  # noqa: E402

# Upstream's Windows build patches this one CUTLASS header in the submodule (an SM103
# kernel; not built for any Windows variant here).
CUTLASS_PATCHED = "include/cutlass/gemm/kernel/sm103_blockscaled_gemm_tma_warpspecialized.hpp"


class WinBuildError(Exception):
    """A failed step; the message says which."""


class WinBuild:
    """The build stage of one Windows variant."""

    def __init__(self, settings: WinSettings) -> None:
        """Build <settings>' variant from its checkout."""
        self.s = settings
        self.repo = settings.repo
        self.env = dict(environ)

    def _say(self, text: str) -> None:
        print(text, flush=True)

    def _run(self, *cmd: str | Path, cwd: Path | None = None) -> None:
        """Run a command with the build environment, streaming its output."""
        args = [str(c) for c in cmd]
        done = run(args, cwd=cwd or self.repo, env=self.env, check=False)
        if done.returncode:
            raise WinBuildError(f"{' '.join(args[:3])} ... exited {done.returncode}")

    def _git(self, *args: str, cwd: Path | None = None) -> str:
        done = run(["git", *args], cwd=cwd or self.repo, stdout=PIPE, text=True, check=False)
        if done.returncode:
            raise WinBuildError(f"git {' '.join(args)} exited {done.returncode}")
        return done.stdout

    def check_tools(self) -> dict[str, str]:
        """The toolchain the variant needs, or WinBuildError; returns what was found."""
        HostPlatform.assert_matches(self.s.device)
        found: dict[str, str] = {}
        for tool in ("cl", "nvcc", "uv", "git"):
            if which(tool) is None:
                raise WinBuildError(f"{tool} is not on PATH")
        # The toolset is the MSVC\<version>\ directory cl.exe runs from: vcvars sets
        # VCToolsVersion, but not every developer-shell setup does.
        cl_dir = search(r"[\\/]MSVC[\\/]([0-9.]+)[\\/]bin[\\/]", which("cl") or "")
        toolset = cl_dir.group(1) if cl_dir else ""
        if not toolset.startswith(self.s.msvc_toolset + "."):
            raise WinBuildError(
                f"cl.exe on PATH is MSVC {toolset or '(unknown)'!s}; {self.s.device.variant} "
                f"builds with MSVC {self.s.msvc_toolset} (start its developer shell first)"
            )
        found["msvc"] = toolset
        nvcc = run(["nvcc", "--version"], stdout=PIPE, text=True, check=False).stdout
        release = search(r"release ([0-9.]+), V([0-9.]+)", nvcc)
        if release is None or release.group(1) != self.s.cuda_ver:
            raise WinBuildError(f"nvcc on PATH is not CUDA {self.s.cuda_ver}: {nvcc!r}")
        found["nvcc"] = release.group(2)
        cuda_path = self.env.get("CUDA_PATH", "")
        if not cuda_path or not Path(which("nvcc") or "").is_relative_to(cuda_path):
            raise WinBuildError(f"CUDA_PATH {cuda_path!r} is not the nvcc on PATH")
        self.env["CUDA_HOME"] = cuda_path
        return found

    def torch_wheel(self) -> Path:
        """The pinned torch wheel, downloaded once and checked against its .sha256 asset."""
        downloads = self.s.build_root / "downloads"
        downloads.mkdir(parents=True, exist_ok=True)
        name = self.s.torch_wheel_url.rsplit("/", 1)[1].replace("%2B", "+")
        wheel = downloads / name
        with urlopen(self.s.torch_wheel_url + ".sha256") as answer:
            want = answer.read().decode("ascii").split()[0].lower()
        if not wheel.exists():
            self._say(f"downloading {name}")
            partial = wheel.with_name(wheel.name + ".part")
            with urlopen(self.s.torch_wheel_url) as answer, partial.open("wb") as out:
                while chunk := answer.read(1 << 20):
                    out.write(chunk)
            partial.replace(wheel)
        digest = sha256()
        with wheel.open("rb") as data:
            while chunk := data.read(1 << 20):
                digest.update(chunk)
        if digest.hexdigest() != want:
            raise WinBuildError(f"{name}: sha256 {digest.hexdigest()} != release {want}")
        return wheel

    def make_venv(self, torch_wheel: Path) -> str:
        """Create or reuse the build venv; returns its apache-tvm-ffi version."""
        py = self.s.venv_python
        if not py.exists():
            self._run("uv", "venv", "--seed", "--python", self.s.python, self.s.venv)
        requirements = self.s.build_root / "build-requirements.txt"
        lines = (self.repo / "requirements.txt").read_text(encoding="utf-8").splitlines()
        requirements.write_text(
            "\n".join(line for line in lines if line.strip() != "torch") + "\n",
            encoding="utf-8",
        )
        constraints = self.repo / "tuned" / "common-data" / "constraints"
        self._run(
            "uv", "pip", "install", "--python", py,
            "-c", constraints / f"{self.s.device.variant}.txt",
            torch_wheel, "build", "wheel", "packaging>=24.2", "setuptools>=84.2",
            "ninja", "apache-tvm-ffi", "-r", requirements,
        )  # fmt: skip
        got = run(
            [str(py), "-I", "-c",
             "import torch, importlib.metadata as m; "
             "print(torch.__version__, m.version('apache-tvm-ffi'))"],
            stdout=PIPE, text=True, check=False,
        ).stdout.split()  # fmt: skip
        if got[:1] != [self.s.torch_version]:
            raise WinBuildError(f"venv torch is {got[:1]}, not {self.s.torch_version}")
        if got[1:2] != [self.s.tvm_ffi_pin]:
            raise WinBuildError(f"venv apache-tvm-ffi is {got[1:2]}, pin {self.s.tvm_ffi_pin}")
        return got[1]

    def check_tree(self) -> None:
        """As tuned/wheel.sh: no untracked file in the packaged trees; empty staging dirs."""
        untracked = [
            line
            for line in self._git(
                "status", "--porcelain", "--untracked-files=all", "--",
                "csrc", "include", "flashinfer",
            ).splitlines()
            if line.startswith("?? ")
        ]  # fmt: skip
        if untracked:
            for line in untracked[:10]:
                self._say(line)
            raise WinBuildError(f"{len(untracked)} untracked files in the packaged trees")
        for staging in ("lib", "bdist.win-amd64"):
            if (self.repo / "build" / staging).exists():
                rmtree(self.repo / "build" / staging)
        if self.s.wheel_dir.exists():
            raise WinBuildError(f"{self.s.wheel_dir} exists; move it aside first")
        self.s.wheel_dir.mkdir(parents=True)

    def build_wheels(self) -> None:
        """flashinfer-python, then the provider (AOT modules), then the shim."""
        py, out = self.s.venv_python, self.s.wheel_dir
        build = (str(py), "-m", "build", "--wheel", "--no-isolation", "--skip-dependency-check", "--outdir", str(out))  # fmt: skip
        self._run(*build)
        self._git("clean", "-f", "-q", "--", "LICENSE.*.txt")
        self._git("checkout", "--", "LICENSE.*.txt")
        python_wheel = next(out.glob("flashinfer_python-*.whl"))
        self._run("uv", "pip", "install", "--python", py, "--reinstall", "--no-deps", python_wheel)
        self.env.update(self.s.aot_env)
        for name, value in sorted(self.s.aot_env.items()):
            self._say(f"  {name}={value}")
        jit_cache = self.repo / "flashinfer-jit-cache-provider" / "flashinfer_jit_cache_provider" / "jit_cache"
        if jit_cache.exists():
            rmtree(jit_cache)
        self.env["FLASHINFER_JIT_CACHE_PROVIDER_ARCH"] = self.s.flashinfer_arch
        self._run(*build, self.repo / "flashinfer-jit-cache-provider")
        del self.env["FLASHINFER_JIT_CACHE_PROVIDER_ARCH"]
        self.env["FLASHINFER_JIT_CACHE_WHEEL_KIND"] = "shim"
        self.env["FLASHINFER_JIT_CACHE_PROVIDER_ARCHS"] = self.s.flashinfer_arch
        self._run(*build, self.repo / "flashinfer-jit-cache")

    def undo_cutlass_patch(self) -> None:
        """Restore upstream's one CUTLASS edit; any other change in the submodule stays."""
        cutlass = self.repo / "3rdparty" / "cutlass"
        changed = [line[3:] for line in self._git("status", "--porcelain", cwd=cutlass).splitlines()]
        if changed == [CUTLASS_PATCHED]:
            self._git("checkout", "--", CUTLASS_PATCHED, cwd=cutlass)
            self._say(f"restored upstream's CUTLASS patch ({CUTLASS_PATCHED})")
        elif changed:
            self._say(f"3rdparty/cutlass has other changes, left as they are: {changed}")

    def build(self) -> int:
        """Every step; returns the exit code."""
        s = self.s
        tools = self.check_tools()
        tvm = self.make_venv(self.torch_wheel())
        label = ReleaseLabel.allocate(GitRepo(self.repo))
        local = s.wheel_label(label.day, label.seq)
        venv_scripts = s.venv / "Scripts"
        base = run([str(s.venv_python), "-I", "-c", "import sys; print(sys.base_prefix)"],
                   stdout=PIPE, text=True, check=False).stdout.strip()  # fmt: skip
        self.env.update(
            FLASHINFER_LOCAL_VERSION=local,
            BUILD_NCCL_EP="0",
            BUILD_NIXL_EP="0",
            FLASHINFER_CUDA_ARCH_LIST=s.flashinfer_arch,
            MAX_JOBS=self.env.get("MAX_JOBS", "12"),
            PATH=f"{venv_scripts};{self.env['PATH']}",
            CL=(f"/experimental:deterministic /pathmap:{self.repo}=flashinfer "
                f"/pathmap:{s.venv}=venv /pathmap:{base}=python"),
        )  # fmt: skip
        commit = self._git("rev-parse", "HEAD").strip()
        self._say(f"=== {s.device.variant} build {local} from {commit[:11]}; MSVC {tools['msvc']}, "
                  f"nvcc {tools['nvcc']}, torch {s.torch_version}, apache-tvm-ffi {tvm}")  # fmt: skip
        self.check_tree()
        try:
            self.build_wheels()
        finally:
            self.undo_cutlass_patch()
        dirty = [line for line in self._git("status", "--porcelain", "--untracked-files=no").splitlines()]
        for line in dirty:
            self._say(f"tree: {line}")
        root = s.build_root
        (root / "release-label").write_text(f"{label.day}.{label.seq}\n", encoding="utf-8")
        (root / "build-commit").write_text(commit + "\n", encoding="utf-8")
        (root / "build-dirty").write_text(("true" if dirty else "false") + "\n", encoding="utf-8")
        (root / "build-tools").write_text(
            f"msvc={tools['msvc']}\nnvcc={tools['nvcc']}\napache_tvm_ffi={tvm}\n", encoding="utf-8"
        )
        wheels = sorted(s.wheel_dir.glob("*.whl"))
        for wheel in wheels:
            self._say(f"wheel: {wheel.name} {wheel.stat().st_size / 2**20:.1f} MB")
        gate = Path(__file__).resolve().parent / "private_path_gate.py"
        paths = [self.repo, s.venv, Path(base), root]
        gate_cmd = [str(s.venv_python), "-I", str(gate)]
        for path in paths:
            gate_cmd += ["--path", str(path)]
        done = run(gate_cmd + [str(w) for w in wheels], env=self.env, check=False)
        if done.returncode:
            raise WinBuildError(f"private-path gate exited {done.returncode}")
        self._say(f"=== {s.device.variant} build done: {len(wheels)} wheels in {s.wheel_dir}")
        return 0

    @staticmethod
    def main(args: list[str]) -> int:
        """Command line: win_build.py <variant>."""
        if len(args) != 1:
            print("usage: win_build.py <variant>")
            return 2
        try:
            return WinBuild(WinSettings.load(args[0])).build()
        except (WinBuildError, ValueError) as error:
            print(f"ERROR: {error}", flush=True)
            return 1


if __name__ == "__main__":
    sys_exit(WinBuild.main(argv[1:]))
