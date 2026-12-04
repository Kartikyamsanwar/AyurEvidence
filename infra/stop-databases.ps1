# Stops the local databases started by start-databases.ps1
$local = Join-Path $PSScriptRoot "local"
& "$local\pgsql\bin\pg_ctl.exe" -D "$local\pgdata" stop -m fast 2>$null | Out-Null
Get-Process qdrant -ErrorAction SilentlyContinue | Stop-Process -Force
Get-CimInstance Win32_Process -Filter "Name = 'java.exe'" |
    Where-Object { $_.CommandLine -like "*$local\neo4j*" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Write-Host "Databases stopped."
