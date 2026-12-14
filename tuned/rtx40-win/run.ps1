# tuned/<variant>/run.ps1 build|package|check -- the native Windows build of this folder's variant (rtx40-win here).
#
#   pwsh -File tuned\rtx40-win\run.ps1 build      # venv + three wheels   -> tuned\build\rtx40-win\cu134\wheel\
#   pwsh -File tuned\rtx40-win\run.ps1 package    # checks, PE stamps, sidecars, gate -> ...\dist\ (package-info.txt last)
#   pwsh -File tuned\rtx40-win\run.ps1 check      # fresh venv, no toolchain, JIT off -> ...\RELEASE_CHECK_rtx40-win.log
#
# The logic is shared by every Windows variant, in tuned\windows\ (Python); this folder holds the variant's settings
# (variant.env) and this launcher, which takes the variant from its own folder name. Start build in the variant's
# MSVC + CUDA developer shell (checked, not set up here), with uv and Python 3.14 on PATH. The private-path gate reads
# GPU_TUNED_PRIVATE_PATTERNS_FILE (default ~\.secrets\private_path_patterns.txt); the stamp needs tuned-common's
# windows\tuned-common.ps1 (GPU_TUNED_COMMON_PS1, default ~\gh\tuned-common\windows\tuned-common.ps1).
param([Parameter(Mandatory)][ValidateSet('build', 'package', 'check')][string]$Stage)
$ErrorActionPreference = 'Stop'
$variant = Split-Path -Leaf $PSScriptRoot
$python = if ($env:GPU_TUNED_PYTHON) { $env:GPU_TUNED_PYTHON } else { 'python3' }
& $python -I (Join-Path $PSScriptRoot "..\windows\win_$Stage.py") $variant
exit $LASTEXITCODE
