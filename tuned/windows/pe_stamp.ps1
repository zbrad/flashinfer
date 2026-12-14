# tuned/windows/pe_stamp.ps1 -Library <tuned-common.ps1> -Job <job.json>
#
# Stamps the tuned build-info JSON into PE files as a version resource and reads it back: the one step of the Windows
# packaging that runs in PowerShell (user, 2026-12-14: "pwsh for the stamp"), because only tuned-common's
# windows/tuned-common.ps1 (Set-TunedExeBuildInfo, Test-TunedBuildInfo) writes PE resources. tuned/windows/win_package.py
# writes the job and starts this from an empty directory that is not a git checkout, so the library adds no git field of
# its own: the job carries every field, computed by tuned_common's CheckoutProvenance as on Linux.
#
# Job: a JSON array of {"file": <path>, "fields": [<name[:type]=value>...], "check": [<name[:type]=value>...]}.
# Prints one line per file; exits 1 at the first failure.
param(
    [Parameter(Mandatory)][string]$Library,
    [Parameter(Mandatory)][string]$Job
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Library -PathType Leaf)) { Write-Host "ERROR: tuned-common library $Library not found"; exit 1 }
. $Library
$items = Get-Content -LiteralPath $Job -Raw | ConvertFrom-Json
$n = 0
foreach ($item in $items) {
    try {
        Set-TunedExeBuildInfo -File $item.file -Field @($item.fields)
        Test-TunedBuildInfo -File $item.file -Field @($item.check)
    } catch {
        Write-Host "ERROR: stamp $($item.file): $($_.Exception.Message)"
        exit 1
    }
    $n++
}
Write-Host "pe_stamp: $n file(s) stamped and read back"
exit 0
