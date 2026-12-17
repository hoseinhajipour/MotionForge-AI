$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runDir = Join-Path $root "storage\run"

foreach ($service in @("frontend", "backend")) {
    $pidPath = Join-Path $runDir "$service.pid"
    if (-not (Test-Path $pidPath)) { continue }
    $processId = [int](Get-Content $pidPath -Raw).Trim()
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $processId" -ErrorAction SilentlyContinue
    if ($process) {
        $command = $process.CommandLine
        $matchesApp = if ($service -eq "backend") {
            $command -match "uvicorn backend\.main:app"
        } else {
            $command -match "vite" -and $command -match [regex]::Escape((Join-Path $root "frontend"))
        }
        if ($matchesApp) { Stop-Process -Id $processId -Force }
    }
    Remove-Item -LiteralPath $pidPath -Force
}

Write-Host "Stopped MotionForge services started by start_local.ps1."
