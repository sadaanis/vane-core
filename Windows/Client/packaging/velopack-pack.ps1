$ErrorActionPreference = "Stop"
param(
    [string]$Version = "0.4.0-alpha-rc.1",
    [string]$PublishDir = "dist\win-client",
    [string]$OutputDir = "dist\velopack-client"
)

cargo build --release -p vane-client-windows
New-Item -ItemType Directory -Force -Path $PublishDir | Out-Null
Copy-Item "target\release\vane-client-windows.exe" "$PublishDir\vane-client-windows.exe" -Force

vpk pack `
  --packId "VaneClient" `
  --packVersion $Version `
  --packDir $PublishDir `
  --mainExe "vane-client-windows.exe" `
  --packTitle "Project Vane Client" `
  --outputDir $OutputDir
