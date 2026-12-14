"""tuned/windows/win_check.py <variant>: release check of the packaged Windows wheels.

    pwsh -File tuned\\<variant>\\run.ps1 check      (or: python -I tuned\\windows\\win_check.py <variant>)

Needs dist/package-info.txt (win_package.py passed). Makes a fresh venv,
tuned/build/<variant>/<cuda-tag>/check-venv, with the pinned torch wheel (the one the
build checked, from downloads/) and the three packaged wheels (each sha256 sidecar
checked first), apache-tvm-ffi held to the constraints pin. Then, with CUDA_PATH and
CUDA_HOME unset, no MSVC or CUDA toolkit directory on PATH (nvcc and cl must not be
found), FLASHINFER_DISABLE_JIT=1 and an empty workspace and JIT cache, it runs
tuned/windows/win_check_probe.py from an empty directory and writes its output to
tuned/build/<variant>/<cuda-tag>/RELEASE_CHECK_<variant>.log.

Port of the unversioned rtx40-win release-smoke script of the 0.7.4 release (part A, the
flashinfer checks; there was no vLLM part for rtx40-win).
"""

from os import environ
from pathlib import Path
from shutil import rmtree, which
from subprocess import PIPE, STDOUT, run
from sys import argv
from sys import exit as sys_exit
from sys import path as sys_path

sys_path.insert(0, str(Path(__file__).resolve().parent))

from win_settings import WinSettings  # noqa: E402

from tuned_common.sha256_sidecar import Sha256Sidecar  # noqa: E402

DROP_FROM_PATH = ("nvidia gpu computing toolkit", "microsoft visual studio")


class WinCheckError(Exception):
    """A setup step failed; the message says which."""


class WinCheck:
    """The release-check stage of one Windows variant."""

    def __init__(self, settings: WinSettings) -> None:
        """Check <settings>' packaged wheels."""
        self.s = settings

    def _say(self, text: str) -> None:
        print(text, flush=True)

    def _run(self, *cmd: str | Path) -> None:
        done = run([str(c) for c in cmd], check=False)
        if done.returncode:
            raise WinCheckError(f"{cmd[0]} {cmd[1]} ... exited {done.returncode}")

    def check(self) -> int:
        """Every step; returns the probe's exit code."""
        s = self.s
        if not (s.dist_dir / "package-info.txt").is_file():
            raise WinCheckError(f"{s.dist_dir}/package-info.txt not found: package first")
        wheels = sorted(s.dist_dir.glob("*.whl"))
        torch = sorted((s.build_root / "downloads").glob(f"torch-{s.torch_version}-*.whl"))
        if len(wheels) != 3 or len(torch) != 1:
            raise WinCheckError(f"need 3 packaged wheels and 1 torch wheel, found {len(wheels)} and {len(torch)}")
        for wheel in wheels:
            problem = Sha256Sidecar.verify(str(wheel))
            if problem:
                raise WinCheckError(problem)
        version = wheels[0].name.split("-")[1]
        venv, work = s.build_root / "check-venv", s.build_root / "check-work"
        for path in (venv, work):
            if path.exists():
                rmtree(path)
        workspace, cache, empty = work / "workspace", work / "jit-cache", work / "empty"
        for path in (workspace, cache, empty):
            path.mkdir(parents=True)
        python = venv / "Scripts" / "python.exe"
        self._run("uv", "venv", "--python", s.python, venv)
        constraints = s.repo / "tuned" / "common-data" / "constraints" / f"{s.device.variant}.txt"
        self._run("uv", "pip", "install", "--python", python, "-c", constraints, torch[0], *wheels)
        env = {k: v for k, v in environ.items() if k not in ("CUDA_PATH", "CUDA_HOME")}
        env["PATH"] = ";".join(
            part for part in env.get("PATH", "").split(";")
            if part and not any(drop in part.lower() for drop in DROP_FROM_PATH)
        )  # fmt: skip
        if which("nvcc", path=env["PATH"]) or which("cl", path=env["PATH"]):
            raise WinCheckError("nvcc or cl is still on PATH")
        env.update(
            FLASHINFER_DISABLE_JIT="1",
            FLASHINFER_CUDA_ARCH_LIST=s.flashinfer_arch,
            FLASHINFER_WORKSPACE_BASE=str(workspace),
            FLASHINFER_CACHE_DIR=str(cache),
        )
        head_dims = sorted({int(pair.split(",")[0]) for pair in s.aot_env["FLASHINFER_AOT_FA2_HEAD_DIM"].split()})
        probe = Path(__file__).resolve().parent / "win_check_probe.py"
        done = run(
            [str(python), "-I", str(probe), version, s.torch_version, s.tvm_ffi_pin,
             s.provider_tag, s.device.variant, s.cubin_arch, *map(str, head_dims)],
            cwd=empty, env=env, stdout=PIPE, stderr=STDOUT, text=True, check=False,
        )  # fmt: skip
        header = (f"=== win_check_probe.py: {version}; new venv, no MSVC or CUDA toolkit on PATH, "
                  "CUDA_PATH unset, FLASHINFER_DISABLE_JIT=1, empty workspace and JIT cache ===")  # fmt: skip
        log = s.build_root / f"RELEASE_CHECK_{s.device.variant}.log"
        log.write_bytes(f"{header}\n{done.stdout}".encode("utf-8"))
        self._say(header)
        self._say(done.stdout.rstrip())
        self._say(f"log: {log}")
        return done.returncode

    @staticmethod
    def main(args: list[str]) -> int:
        """Command line: win_check.py <variant>."""
        if len(args) != 1:
            print("usage: win_check.py <variant>")
            return 2
        try:
            return WinCheck(WinSettings.load(args[0])).check()
        except (WinCheckError, ValueError) as error:
            print(f"ERROR: {error}", flush=True)
            return 1


if __name__ == "__main__":
    sys_exit(WinCheck.main(argv[1:]))
