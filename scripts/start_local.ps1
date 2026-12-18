$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runDir = Join-Path $root "storage\run"
$logsDir = Join-Path $runDir "logs"
New-Item -ItemType Directory -Force -Path $logsDir | Out-Null

function Test-LocalUrl([string]$Url) {
    try {
        $null = Invoke-WebRequest -Uri $Url -TimeoutSec 2 -UseBasicParsing
        return $true
    } catch {
        return $false
    }
}

function Wait-LocalUrl([string]$Url, $Process, [string]$LogPath) {
    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        if (Test-LocalUrl $Url) { return }
        $Process.Refresh()
        if ($Process.HasExited) { break }
        Start-Sleep -Milliseconds 500
    }
    $detail = if (Test-Path $LogPath) { Get-Content $LogPath -Tail 30 | Out-String } else { "No startup log was written." }
    throw "Service did not become ready at $Url.`n$detail"
}

$python = Join-Path $root ".venv\Scripts\python.exe"
$gen3Python = Join-Path $HOME ".venvs/motionforge3/Scripts/python.exe"
if (Test-Path $gen3Python) { $python = $gen3Python }
if (-not (Test-Path $python)) { $python = (Get-Command python).Source }
$backendUrl = "http://127.0.0.1:8010/api/system/health"
$statusUrl = "http://127.0.0.1:8010/api/training/status"
if (Test-LocalUrl $backendUrl) {
    $current = Invoke-RestMethod $statusUrl -TimeoutSec 30
    $hasGen5Library = $current.gen5 -and ($current.gen5.PSObject.Properties.Name -contains "library")
    if ($null -eq $current.gen5 -or -not $hasGen5Library -or ($current.gen5.ready -and $current.provider -ne "gen5")) {
        $listener = Get-NetTCPConnection -State Listen -LocalPort 8010 -LocalAddress 127.0.0.1
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener.OwningProcess)"
        $savedId = Get-Content (Join-Path $runDir "backend.pid") -ErrorAction SilentlyContinue
        if (!$savedId -or ($savedId -ne $owner.ProcessId -and $savedId -ne $owner.ParentProcessId) -or
            $owner.CommandLine -notmatch 'uvicorn backend\.main:app .*--port 8010$') {
            throw "An unmanaged older API is on port 8010. Stop it and launch this script again."
        }
        if ($current.status -eq "training" -or (Get-NetTCPConnection -LocalPort 8010 -State Established -ErrorAction SilentlyContinue)) {
            throw "MotionForge is busy. Relaunch after active work finishes to update the API."
        }
        Write-Host "Restarting the outdated MotionForge API for current model routes."
        Stop-Process -Id $owner.ProcessId -ErrorAction Stop
        Wait-Process -Id $owner.ProcessId -Timeout 10 -ErrorAction SilentlyContinue
    }
}
if (-not (Test-LocalUrl $backendUrl)) {
    $backendPort = Get-NetTCPConnection -State Listen -LocalPort 8010 -ErrorAction SilentlyContinue
    if ($backendPort) { throw "Port 8010 is occupied, but the MotionForge API is not responding." }
    $backendOut = Join-Path $logsDir "backend.out.log"
    $backendErr = Join-Path $logsDir "backend.err.log"
    $backend = Start-Process -FilePath $python `
        -ArgumentList @("-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8010") `
        -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $backendOut -RedirectStandardError $backendErr
    Set-Content -Path (Join-Path $runDir "backend.pid") -Value $backend.Id
    Wait-LocalUrl $backendUrl $backend $backendErr
}

$modelStatus = Invoke-RestMethod $statusUrl -TimeoutSec 30
if (!$modelStatus.gen5.ready) {
    Write-Warning "Gen 5 is not ready. Check gen5.npz. $($modelStatus.gen5.error)"
} else {
    Write-Host "Gen 5 ready (default)"
}
$editorUrl = "http://127.0.0.1:5173"
if (-not (Test-LocalUrl $editorUrl)) {
    $frontendDir = Join-Path $root "frontend"
    $editorPort = @(Get-NetTCPConnection -State Listen -LocalPort 5173 -ErrorAction SilentlyContinue)
    if ($editorPort.Count) {
        $stoppedOwnedServer = $false
        foreach ($ownerId in ($editorPort | Select-Object -ExpandProperty OwningProcess -Unique)) {
            $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerId" -ErrorAction SilentlyContinue
            $isProjectVite = $owner -and $owner.Name -eq "node.exe" -and
                $owner.CommandLine -match "vite" -and
                $owner.CommandLine -match [regex]::Escape($frontendDir)
            if (-not $isProjectVite) {
                throw "Port 5173 is occupied by a service that is not this MotionForge editor."
            }
            Stop-Process -Id $ownerId -Force
            $stoppedOwnedServer = $true
        }
        if ($stoppedOwnedServer) {
            for ($attempt = 0; $attempt -lt 20; $attempt++) {
                if (-not (Get-NetTCPConnection -State Listen -LocalPort 5173 -ErrorAction SilentlyContinue)) { break }
                Start-Sleep -Milliseconds 250
            }
        }
    }
    if (-not (Test-Path (Join-Path $frontendDir "node_modules"))) {
        throw "Frontend packages are missing. Run npm install in the frontend folder, then retry."
    }
    $node = (Get-Command node.exe -ErrorAction Stop).Source
    $viteCli = Join-Path $frontendDir "node_modules\vite\bin\vite.js"
    if (-not (Test-Path $viteCli)) { throw "Vite is missing. Run npm install in the frontend folder, then retry." }
    $frontendOut = Join-Path $logsDir "frontend.out.log"
    $frontendErr = Join-Path $logsDir "frontend.err.log"
    $frontend = Start-Process -FilePath $node `
        -ArgumentList @("`"$viteCli`"", "--host", "127.0.0.1", "--port", "5173") `
        -WorkingDirectory $frontendDir -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $frontendOut -RedirectStandardError $frontendErr
    Set-Content -Path (Join-Path $runDir "frontend.pid") -Value $frontend.Id
    Wait-LocalUrl $editorUrl $frontend $frontendErr
}

Write-Host "MotionForge API: http://127.0.0.1:8010/docs"
Write-Host "MotionForge editor: $editorUrl"
