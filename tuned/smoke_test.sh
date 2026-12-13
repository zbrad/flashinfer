#!/bin/bash
# tuned/smoke_test.sh <variant> — prove the PACKAGED wheels work, before they are released. It installs the stamped wheels
# tuned/package.sh made (named in package-info.txt) into the toolkit's build venv with --no-deps, and checks:
#   1. each wheel's sha256 matches package-info.txt and its .sha256 sidecar;
#   2. every shared object installed from the jit-cache is byte-identical to the packaged wheel's copy, so the bits in
#      the package are the bits that run;
#   3. the installed distributions are exactly the packaged version, flashinfer loads from the venv, and the build-info
#      JSON of every shared object with device code reads back as this release, variant and toolkit (H7);
#   4. the toolkit libraries resolve (G2);
#   5. tuned/tests/jit_cache_coverage.py passes against the package: trtllm_utils, every configured XQA shape and a
#      decode kernel come from the cache with FLASHINFER_DISABLE_JIT=1 and an empty workspace, and nothing compiles.
# A smoke test, not the suite: tuned/full_test.sh ran the gate against the unstamped wheels. Writes SMOKE_RESULTS_<variant>.log
# beside TEST_RESULTS; release.sh requires a passing log newer than the packaged wheels. A pass needs the end marker, so
# an abort cannot pass.
set -uo pipefail

FAILS=0
fail() { echo "  FAIL: $*"; FAILS=$((FAILS + 1)); }
ok() { echo "  ok:   $*"; }

# smoke_check_stamps <site-dir> <expected> <description> <field=value>... -- check 3's stamp read-back (H7): every
# shared object under <site-dir>/flashinfer_jit_cache with device code carries a build-info stamp with every
# <field=value> (gpu_tuned_verify_build_info_json), and their number is <expected> (package-info's stamped_objects).
# A host-only module (gpu_tuned_so_has_device_code rc 1) is skipped; one cuobjdump cannot classify (rc 2) is a FAIL
# line and counts as a bad stamp (H4; package.py refuses to package such a module). Prints the ok or FAIL summary
# through ok/fail; rc 1 on any failure. tuned/tests/test_smoke_test.py sources this file to test it.
smoke_check_stamps() {
    local site="$1" expected="$2" what="$3" so dc stamped=0 badstamp=0
    shift 3
    while IFS= read -r so; do
        gpu_tuned_so_has_device_code "${so}"; dc=$?
        [[ ${dc} -eq 1 ]] && continue
        if [[ ${dc} -ne 0 ]]; then
            fail "cannot tell whether ${so#"${site}/"} has device code"
            badstamp=$((badstamp + 1))
            continue
        fi
        if gpu_tuned_verify_build_info_json "${so}" "$@" >/dev/null 2>&1; then
            stamped=$((stamped + 1))
        else
            badstamp=$((badstamp + 1))
        fi
    done < <(find "${site}/flashinfer_jit_cache" -name '*.so' | sort)
    if [[ ${stamped} -eq ${expected} && ${badstamp} -eq 0 ]]; then
        ok "${stamped} shared objects: build-info stamp reads back as ${what}"
    else
        fail "stamps: ${stamped} read back (packaged: ${expected}), ${badstamp} wrong or missing"
        return 1
    fi
}

# Sourced (by the test): the functions only.
[[ "${BASH_SOURCE[0]}" == "${0}" ]] || return 0

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/smoke_test.sh <variant>}"
REPODIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPODIR}" || exit 1
# shellcheck source=env.sh
source "${REPODIR}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}" || exit 1

INFO="${GPU_TUNED_DIST_DIR}/package-info.txt"
[[ -f "${INFO}" ]] || { echo "ERROR: ${INFO} not found. Run CUDA_TAG=${CUDA_TAG} bash tuned/package.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
info() { sed -n "s/^$1=//p" "${INFO}"; }
VERSION="$(info version)"
# The jit-cache is the shim plus the provider wheel that holds the compiled .so files (tuned/wheel.sh); the provider is last.
PROVIDER_TAG="sm$(printf '%s' "${GPU_TUNED_FLASHINFER_ARCH}" | tr -d '.')"
KINDS=(python); [[ "${GPU_TUNED_NEEDS_AOT_JIT_CACHE}" == "true" ]] && KINDS+=(jit_cache "jit_cache_${PROVIDER_TAG}")
WHEELS=()
for k in "${KINDS[@]}"; do
    w="${GPU_TUNED_DIST_DIR}/$(info "wheel_${k}")"
    [[ -f "${w}" ]] || { echo "ERROR: ${w} not found." >&2; exit 1; }
    WHEELS+=("${w}")
done
mkdir -p "${GPU_TUNED_RELEASES_DIR}"
LOG="${GPU_TUNED_RELEASES_DIR}/SMOKE_RESULTS_${GPU_TUNED_VARIANT}.log"
rm -f "${LOG}"

PY="${GPU_TUNED_VENV_DIR}/bin/python"
[[ -x "${PY}" ]] || { echo "ERROR: ${PY} not found. Run tuned/build.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
{
    echo "flashinfer tuned smoke test -- variant=${GPU_TUNED_VARIANT} cuda=${CUDA_VER} (${CUDA_TAG})"
    echo "started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    for w in "${WHEELS[@]}"; do echo "wheel:   $(basename "${w}")"; done
    echo "packaged commit: $(info commit)"
    echo ""

    for i in "${!KINDS[@]}"; do
        w="${WHEELS[$i]}"; k="${KINDS[$i]}"
        got="$(sha256sum "${w}" | awk '{print $1}')"
        [[ "${got}" == "$(info "sha256_${k}")" ]] && ok "$(basename "${w}") sha256 matches package-info.txt" || fail "$(basename "${w}") sha256 ${got} does not match package-info.txt"
        gpu_tuned_verify_sha256_sidecar "${w}" && ok "$(basename "${w}") sidecar .sha256 verifies" || fail "$(basename "${w}") sidecar .sha256 does not verify"
    done

    # Install the packaged wheels over the unstamped ones the test run used. --no-deps: the venv holds the requirements.
    if "${PY}" -m pip install --quiet --no-deps --force-reinstall "${WHEELS[@]}"; then
        ok "packaged wheels installed into ${GPU_TUNED_VENV_DIR} (--no-deps)"
    else
        fail "pip could not install the packaged wheels"
    fi
    SITE_DIR="$(cd "${WORK}" && "${PY}" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

    # file= first, and a missing jit-cache package reads as <none>: a variant without an AOT jit-cache (rtx40) ships
    # only flashinfer-python, and a raise there used to hide file= and fail the venv check below.
    meta="$(cd "${WORK}" && "${PY}" -I -c '
import sys, importlib.metadata as md, flashinfer
def ver(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "<none>"
print("file=" + flashinfer.__file__)
print("python=" + ver("flashinfer-python"))
print("cache=" + ver("flashinfer-jit-cache"))
print("provider=" + ver("flashinfer-jit-cache-" + sys.argv[1]))
' "${PROVIDER_TAG}" 2>&1)"
    echo "${meta}" | sed 's/^/  | /'
    [[ "$(sed -n 's/^python=//p' <<< "${meta}")" == "${VERSION}" ]] && ok "installed flashinfer-python is exactly ${VERSION}" || fail "installed flashinfer-python is not ${VERSION}"
    if [[ "${GPU_TUNED_NEEDS_AOT_JIT_CACHE}" == "true" ]]; then
        [[ "$(sed -n 's/^cache=//p' <<< "${meta}")" == "${VERSION}" ]] && ok "installed flashinfer-jit-cache is exactly ${VERSION}" || fail "installed flashinfer-jit-cache is not ${VERSION}"
        [[ "$(sed -n 's/^provider=//p' <<< "${meta}")" == "${VERSION}" ]] && ok "installed flashinfer-jit-cache-${PROVIDER_TAG} is exactly ${VERSION}" || fail "installed flashinfer-jit-cache-${PROVIDER_TAG} is not ${VERSION}"
    fi
    [[ "$(sed -n 's/^file=//p' <<< "${meta}")" == "${SITE_DIR}/"* ]] && ok "flashinfer loads from the venv" || fail "flashinfer loads outside ${SITE_DIR}"

    if [[ "${GPU_TUNED_NEEDS_AOT_JIT_CACHE}" == "true" ]]; then
        CACHE_WHEEL="${WHEELS[2]}"   # the provider: the wheel that holds the shared objects
        # Byte identity of every installed shared object with the packaged wheel's copy.
        diffs="$("${PY}" -I - "${CACHE_WHEEL}" "${SITE_DIR}" <<'PY'
import hashlib, os, sys, zipfile
wheel, site = sys.argv[1:3]
bad, n = [], 0
with zipfile.ZipFile(wheel) as z:
    for name in z.namelist():
        if not name.endswith(".so"):
            continue
        n += 1
        # Files under <dist>.data/purelib/ install into site-packages itself.
        path = os.path.join(site, name.split(".data/purelib/", 1)[1] if ".data/purelib/" in name else name)
        if not os.path.isfile(path) or hashlib.sha256(open(path, "rb").read()).hexdigest() != hashlib.sha256(z.read(name)).hexdigest():
            bad.append(name)
print(f"{n} {len(bad)} " + " ".join(bad[:5]))
PY
)"
        read -r n_so n_bad rest <<< "${diffs}"
        [[ "${n_so}" -gt 0 && "${n_bad}" -eq 0 ]] && ok "all ${n_so} installed jit-cache shared objects are byte-identical to the packaged wheel's copies" \
            || fail "${n_bad} of ${n_so} installed shared objects differ from the packaged wheel: ${rest}"

        smoke_check_stamps "${SITE_DIR}" "$(info stamped_objects)" \
            "release ${VERSION}, ${GPU_TUNED_VARIANT}, ${CUDA_TAG} and the build commit" \
            "release=${VERSION}" "variant=${GPU_TUNED_VARIANT}" "cuda.tag=${CUDA_TAG}" "fork.commit=$(info built_commit)"

        first_so="$(find "${SITE_DIR}/flashinfer_jit_cache" -name '*.so' | sort | while IFS= read -r f; do gpu_tuned_so_has_device_code "${f}" && { echo "${f}"; break; }; done)"
        gpu_tuned_verify_toolkit_libs "${first_so}" && ok "toolkit libraries resolve under ${CUDA_HOME}" || fail "toolkit libraries do not resolve under ${CUDA_HOME}"

        # The packaged pair against the configured coverage, JIT disabled, empty workspace.
        out="$(cd "${WORK}" && env FLASHINFER_DISABLE_JIT=1 FLASHINFER_WORKSPACE_BASE="${WORK}/ws" \
            FLASHINFER_AOT_XQA_INPUT_TYPE="${GPU_TUNED_AOT_XQA_INPUT_TYPE:-}" FLASHINFER_AOT_XQA_FP8_KV_CACHE="${GPU_TUNED_AOT_XQA_FP8_KV_CACHE:-}" \
            FLASHINFER_AOT_XQA_TOKEN_PER_PAGE="${GPU_TUNED_AOT_XQA_TOKEN_PER_PAGE:-}" FLASHINFER_AOT_XQA_HEAD_SIZE="${GPU_TUNED_AOT_XQA_HEAD_SIZE:-}" \
            FLASHINFER_AOT_XQA_HEAD_GRP_SIZE="${GPU_TUNED_AOT_XQA_HEAD_GRP_SIZE:-}" \
            "${PY}" -I "${REPODIR}/tuned/tests/jit_cache_coverage.py" 2>&1)"; rc=$?
        printf '%s\n' "${out}" | tail -9 | sed 's/^/  | /'
        [[ ${rc} -eq 0 ]] && ok "jit_cache_coverage passes against the package (JIT disabled, empty workspace)" || fail "jit_cache_coverage (exit ${rc})"
    fi

    echo ""
    if [[ ${FAILS} -eq 0 ]]; then
        echo "=== Smoke test summary: passed ==="
    else
        echo "=== Smoke test summary: FAILED (${FAILS}) ==="
    fi
    echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "${LOG}"
grep -q '^=== Smoke test summary: passed ===$' "${LOG}"
