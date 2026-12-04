# Starts the three local (portable) databases installed under infra\local.
# Usage:  powershell -ExecutionPolicy Bypass -File infra\start-databases.ps1
$ErrorActionPreference = "Stop"
$local = Join-Path $PSScriptRoot "local"

function Test-Port($port) {
    try { $c = New-Object Net.Sockets.TcpClient; $c.Connect("127.0.0.1", $port); $c.Close(); return $true } catch { return $false }
}

# PostgreSQL 17 (port 5432)
if (Test-Port 5432) { Write-Host "PostgreSQL already running on 5432" }
else {
    # Own hidden console: piping pg_ctl's output kept this script waiting on the server, and server processes tied to
    # the caller's console fail to spawn (0xC0000142) once that console closes. The port check below waits for it.
    Start-Process -FilePath "$local\pgsql\bin\pg_ctl.exe" -ArgumentList "-D", "`"$local\pgdata`"", "-l", "`"$local\postgres.log`"", "start" `
        -WindowStyle Hidden
    Write-Host "PostgreSQL starting on 5432"
}

# Qdrant (port 6333)
if (Test-Port 6333) { Write-Host "Qdrant already running on 6333" }
else {
    Start-Process -FilePath "$local\qdrant\qdrant.exe" -ArgumentList "--config-path", "config/config.yaml" `
        -WorkingDirectory "$local\qdrant" -WindowStyle Hidden -RedirectStandardOutput "$local\qdrant.log" -RedirectStandardError "$local\qdrant.err.log"
    Write-Host "Qdrant started on 6333"
}

# Neo4j 5 (bolt 7687, browser http://localhost:7474)
if (Test-Port 7687) { Write-Host "Neo4j already running on 7687" }
else {
    New-Item -ItemType Directory -Force "D:\Projects\ayur-tmp" | Out-Null  # JDK unix-socket dir (path must have no spaces)
    Start-Process -FilePath "$local\neo4j\bin\neo4j.bat" -ArgumentList "console" -WorkingDirectory "$local\neo4j" `
        -WindowStyle Hidden -RedirectStandardOutput "$local\neo4j-console.log" -RedirectStandardError "$local\neo4j.err.log"
    Write-Host "Neo4j starting on 7687 (takes ~30 s)"
}

foreach ($p in 5432, 6333, 7687) {
    $deadline = (Get-Date).AddSeconds(90)
    while (-not (Test-Port $p) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500 }
    Write-Host ("  port {0}: {1}" -f $p, $(if (Test-Port $p) { "ready" } else { "NOT ready - check infra\local\*.log" }))
}
