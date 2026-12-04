# One command to run the whole stack: databases, API (http://localhost:8000/docs), web UI (http://localhost:5173)
# Usage:  powershell -ExecutionPolicy Bypass -File start-all.ps1
$root = $PSScriptRoot
& "$root\infra\start-databases.ps1"
Start-Process -FilePath "$root\backend\.venv\Scripts\python.exe" -ArgumentList "-m", "uvicorn", "app.main:app", "--port", "8000" `
    -WorkingDirectory "$root\backend" -WindowStyle Minimized
Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "npm run dev" -WorkingDirectory "$root\frontend" -WindowStyle Minimized
Write-Host "API  -> http://localhost:8000/docs"
Write-Host "UI   -> http://localhost:5173"
