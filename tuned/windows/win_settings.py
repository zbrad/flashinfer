"""tuned/windows/win_settings.py: the settings of one native Windows variant, read once.

The variant's own file is tuned/<variant>/variant.env (flashinfer settings); its
hardware facts are tuned/common-data/devices/<variant>.conf and its apache-tvm-ffi pin
tuned/common-data/constraints/<variant>.txt, both vendored from tuned-common. All are
read with tuned_common's strict readers, never through a shell. Every stage of the
Windows build (win_build.py, win_package.py, win_check.py) starts here, so the paths
under tuned/build/<variant>/<cuda-tag>/ are named in one place.
"""

from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from re import escape, match
from sys import path as sys_path

REPO = Path(__file__).resolve().parent.parent.parent
sys_path.insert(0, str(REPO / "tuned" / "common-py"))

from tuned_common.device_spec import DeviceSpec  # noqa: E402
from tuned_common.env_file import EnvFile  # noqa: E402

logger = getLogger(__name__)

FORK_URL = "https://github.com/zbrad/flashinfer"
UPSTREAM_URL = "https://github.com/flashinfer-ai/flashinfer"


@dataclass(frozen=True)
class WinSettings:
    """One Windows variant's settings and the build tree's paths."""

    repo: Path
    device: DeviceSpec
    msvc_toolset: str
    cuda_ver: str
    cuda_tag: str
    torch_version: str
    torch_wheel_url: str
    python: str
    flashinfer_arch: str
    cubin_arch: str
    tvm_ffi_pin: str
    aot_env: dict[str, str]

    @property
    def provider_tag(self) -> str:
        """The provider package suffix: sm89 for arch 8.9."""
        return "sm" + self.flashinfer_arch.replace(".", "")

    @property
    def build_root(self) -> Path:
        """tuned/build/<variant>/<cuda-tag>: this variant's own tree (C1)."""
        return self.repo / "tuned" / "build" / self.device.variant / self.cuda_tag

    @property
    def venv(self) -> Path:
        """The build venv."""
        return self.build_root / "venv"

    @property
    def venv_python(self) -> Path:
        """The build venv's python.exe."""
        return self.venv / "Scripts" / "python.exe"

    @property
    def wheel_dir(self) -> Path:
        """The three unstamped wheels win_build.py makes."""
        return self.build_root / "wheel"

    @property
    def dist_dir(self) -> Path:
        """The packaged wheels, sidecars and package-info.txt."""
        return self.build_root / "dist"

    def wheel_label(self, day: str, seq: int) -> str:
        """The local version: rtx40-win, cu134, 20261214, 0 -> rtx40.win.cu134.20261214.0."""
        return f"{self.device.variant.replace('-', '.')}.{self.cuda_tag}.{day}.{seq}"

    @classmethod
    def load(cls, variant: str, repo: Path = REPO) -> "WinSettings":
        """Read <variant>'s files.

        Raises:
            ValueError: a missing or malformed setting, or a device that is not Windows.
            FileNotFoundError: a missing file.
        """
        data = repo / "tuned" / "common-data"
        device = DeviceSpec.load(data, variant)
        if device.host_os != "windows":
            raise ValueError(f"{variant} is not a Windows variant ({device.host_os})")
        values = EnvFile.read(repo / "tuned" / variant / "variant.env")
        pins = [
            found.group(1)
            for line in (data / "constraints" / f"{variant}.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if (found := match(r"^apache-tvm-ffi==(\S+)$", line.strip()))
        ]
        if len(pins) != 1:
            raise ValueError(f"constraints/{variant}.txt must pin apache-tvm-ffi once")
        aot_env = {k: v for k, v in values.items() if k.startswith("FLASHINFER_AOT_")}
        include = [f"^{escape(p)}" for p in values["WIN_AOT_MODULE_PREFIXES"].split()]
        include += [f"^{escape(n)}$" for n in values["WIN_AOT_MODULE_NAMES"].split()]
        aot_env["FLASHINFER_AOT_MODULE_INCLUDE"] = " ".join(include)
        try:
            settings = cls(
                repo=repo,
                device=device,
                msvc_toolset=values["WIN_MSVC_TOOLSET"],
                cuda_ver=values["WIN_CUDA_VER"],
                cuda_tag=values["WIN_CUDA_TAG"],
                torch_version=values["WIN_TORCH_VERSION"],
                torch_wheel_url=values["WIN_TORCH_WHEEL_URL"],
                python=values["WIN_PYTHON"],
                flashinfer_arch=values["WIN_FLASHINFER_ARCH"],
                cubin_arch=values["WIN_CUBIN_ARCH"],
                tvm_ffi_pin=pins[0],
                aot_env=aot_env,
            )
        except KeyError as missing:
            raise ValueError(f"tuned/{variant}/variant.env has no {missing}") from None
        if settings.cuda_tag != "cu" + settings.cuda_ver.replace(".", ""):
            raise ValueError(f"WIN_CUDA_TAG {settings.cuda_tag} != WIN_CUDA_VER {settings.cuda_ver}")
        if settings.flashinfer_arch.replace(".", "") != device.cuda_arch:
            raise ValueError(
                f"WIN_FLASHINFER_ARCH {settings.flashinfer_arch} is not the device's SM "
                f"{device.cuda_arch}"
            )
        logger.info("loaded %s settings", variant)
        return settings
