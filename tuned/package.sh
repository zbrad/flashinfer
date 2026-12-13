#!/bin/bash
# tuned/package.sh <variant> — package the wheels tuned/build.sh made and tuned/full_test.sh tested. The packaging
# itself is tuned/package.py (since 2026-12-13; its docstring says what it checks and writes): this script loads
# tuned/env.sh, checks the build venv (its location, and its setuptools against the common minimum, H10), activates it
# and runs package.py with the venv's python3, so `python3 -m wheel` and the dependency audit's venv come from it as
# before. It never builds, tests, tags or publishes (B3). Stage order:
#   build.sh -> full_test.sh -> package.sh -> smoke_test.sh -> (review and commit the notes) -> release.sh -> publish.sh
#
#   CUDA_TAG=cu134 bash tuned/package.sh gb10
#
# Input:  tuned/build/<cuda-tag>/wheel/flashinfer_{python,jit_cache}-*.whl (unstamped; never modified here, H3),
#         release-label and build-commit from build.sh, and the passing test log from full_test.sh.
# Output: tuned/build/<cuda-tag>/dist/{*.whl, *.whl.sha256, package-info.txt} and tuned/releases/RELEASE_NOTES_<version>.md
#         (DRAFT) when no notes exist. package-info.txt is written last (H2): its presence means every check passed.
set -euo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/package.sh <variant>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck source=env.sh
source "${REPO_ROOT}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}"

[[ -d "${GPU_TUNED_VENV_DIR}" ]] || { echo "ERROR: ${GPU_TUNED_VENV_DIR} not found. Run tuned/build.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
gpu_tuned_verify_venv "${GPU_TUNED_VENV_DIR}" "${REPO_ROOT}"
# The wheel was built in this venv: its setuptools must meet the common minimum (H10, tuned-common).
gpu_tuned_check_venv_setuptools "${GPU_TUNED_VENV_DIR}" || exit 1
# shellcheck source=/dev/null
source "${GPU_TUNED_VENV_DIR}/bin/activate"

# What package.py reads besides env.sh's exports: repo.env's upstream ref and common.sh's pip-audit pin.
export GPU_TUNED_UPSTREAM_REF GPU_TUNED_PIP_AUDIT_VERSION
# The venv's python3, if it is new enough for tuned_common (the library's own choice of interpreter).
PY="$(_gpu_tuned_py_bin tuned/package.sh)"
exec "${PY}" -I "${REPO_ROOT}/tuned/package.py" "${GPU_TUNED_VARIANT}"
