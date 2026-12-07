$ErrorActionPreference = "Stop"
param(
    [Parameter(Mandatory = $true)][string]$ArtifactPath
)

& "$PSScriptRoot\..\..\Client\packaging\sign-ci.ps1" -ArtifactPath $ArtifactPath
