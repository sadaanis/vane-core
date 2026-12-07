$ErrorActionPreference = "Stop"
param(
    [Parameter(Mandatory = $true)][string]$ArtifactPath
)

# Trigger 19A Policy: Unsigned PR builds stay green; tagged releases require Authenticode secrets.
if (-not $env:VANE_CODESIGN_PFX_BASE64 -or -not $env:VANE_CODESIGN_PASSWORD) {
    if ($env:GITHUB_REF -like "refs/tags/v*") {
        throw "Tagged release requires VANE_CODESIGN_PFX_BASE64 and VANE_CODESIGN_PASSWORD"
    }
    Write-Host "Skipping Authenticode signing on unsigned PR / dev build ($ArtifactPath)"
    exit 0
}

$pfxPath = Join-Path $env:TEMP "vane-codesign.pfx"
[IO.File]::WriteAllBytes($pfxPath, [Convert]::FromBase64String($env:VANE_CODESIGN_PFX_BASE64))
try {
    signtool.exe sign /f $pfxPath /p $env:VANE_CODESIGN_PASSWORD /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 $ArtifactPath
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $pfxPath
}
