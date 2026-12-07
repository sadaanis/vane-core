$ErrorActionPreference = "Stop"
param(
    [string]$BinaryPath = "C:\Program Files\Project Vane\Server\vane-server-windows.exe",
    [string]$WorldManifest = "C:\ProgramData\Project Vane\Server\world.vane"
)

sc.exe create VaneDedicatedServer binPath= "`"$BinaryPath`" --port 7777 --world `"$WorldManifest`"" start= auto obj= "NT AUTHORITY\NetworkService" DisplayName= "Project Vane Dedicated Server"
sc.exe description VaneDedicatedServer "Authoritative 60 Hz WebAssembly game world server (vane.sadaani.com)"
sc.exe failure VaneDedicatedServer reset= 86400 actions= restart/5000/restart/5000/restart/5000
