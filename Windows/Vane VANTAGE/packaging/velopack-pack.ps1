$ErrorActionPreference = "Stop"
param(
    [string]$Version = "0.4.0-alpha-rc.1",
    [string]$PublishDir = "dist\win-studio",
    [string]$OutputDir = "dist\velopack-studio"
)

cargo build --release -p vane-vantage-windows
New-Item -ItemType Directory -Force -Path $PublishDir | Out-Null
Copy-Item "target\release\vane-vantage-windows.exe" "$PublishDir\vane-vantage-windows.exe" -Force

vpk pack `
  --packId "VaneVantageStudio" `
  --packVersion $Version `
  --packDir $PublishDir `
  --mainExe "vane-vantage-windows.exe" `
  --packTitle "Vane VANTAGE" `
  --outputDir $OutputDir
