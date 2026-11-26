<#
  start_ai_game.ps1
  ------------------------------------------------------------------
  Launch an AI game instance with ra2yrcpp in the CORRECT order:
    1) start injector ra2yrcppcli.exe first, it polls for gamemd.exe (-w)
    2) then launch gamemd.exe; the process gets suspended + injected as soon
       as it appears
    3) watch ra2yrcpp.log / TCP port to confirm the service came up

  Why this order is mandatory:
    ra2yrcpp hooks fixed addresses in the game exe very early at startup
    (0x7cd80f loader, 0x7cd84d ExeRun, 0x55de4f per-frame, 0x72dfb0 shutdown).
    Injecting after the game is already running patches code that is being
    executed -> EXCEPTION_ACCESS_VIOLATION within minutes (seen in practice).
    Injector polls every 0.5s; the game needs >1s from process creation to
    reach 0x7cd80f, so "wait-then-launch" wins the race.

  Usage:
    powershell -NoProfile -ExecutionPolicy Bypass -File C:\Projects\hsjj\ai\start_ai_game.ps1
    powershell ... -File start_ai_game.ps1 -GameArgs "-LOG" -WatchSec 60
#>
param(
    [string]$GameDir  = "C:\Projects\hsjj\ai\game_ai1",
    [string]$BinDir   = "C:\Projects\hsjj\ai\vendor\ra2yrcpp",
    [string]$LogDir   = "C:\Projects\hsjj\ai\logs",
    [int]$Port        = 14521,
    [int]$WaitSec     = 120,
    [string]$Launcher = "RA2MD.EXE",
    [string]$GameArgs = "",
    [int]$WatchSec    = 30
)

$ErrorActionPreference = "Stop"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

if (Get-Process gamemd -ErrorAction SilentlyContinue) {
Write-Host "[x] gamemd.exe already running. Close the game first." -ForegroundColor Red
    exit 2
}

$logPath = Join-Path $GameDir "ra2yrcpp.log"
if (Test-Path $logPath) {
    Move-Item -LiteralPath $logPath -Destination (Join-Path $LogDir "ra2yrcpp-$stamp.log") -Force
}

$cliOut = Join-Path $LogDir "ra2yrcppcli-$stamp.out.log"
$cliErr = Join-Path $LogDir "ra2yrcppcli-$stamp.err.log"

Write-Host "[1/3] starting injector (waiting for gamemd.exe, max $WaitSec s) ..."
$cli = Start-Process -FilePath (Join-Path $BinDir "ra2yrcppcli.exe") `
    -ArgumentList @("-N", "gamemd.exe", "-p", $Port, "-w", $WaitSec) `
    -WorkingDirectory $GameDir -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $cliOut -RedirectStandardError $cliErr

Start-Sleep -Milliseconds 700

Write-Host "[2/3] launching game via $Launcher ..."
$ga = @()
if ($GameArgs.Trim().Length -gt 0) { $ga = $GameArgs.Trim() -split "\s+" }
if ($ga.Count -gt 0) {
    $launch = Start-Process -FilePath (Join-Path $GameDir $Launcher) `
        -ArgumentList $ga -WorkingDirectory $GameDir -PassThru
} else {
    $launch = Start-Process -FilePath (Join-Path $GameDir $Launcher) `
        -WorkingDirectory $GameDir -PassThru
}
Write-Host "      $Launcher PID=$($launch.Id) / injector PID=$($cli.Id)"

# launcher (RA2MD.EXE) spawns gamemd.exe after a few seconds; wait for it
$game = $null
$appearDeadline = (Get-Date).AddSeconds(30)
while ((Get-Date) -lt $appearDeadline) {
    Start-Sleep -Milliseconds 200
    $game = Get-Process gamemd -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($game) { break }
}
if ($game) { Write-Host "      gamemd.exe PID=$($game.Id) appeared" }
else { Write-Host "      [!] gamemd.exe did not appear within 30s" -ForegroundColor Yellow }

Write-Host "[3/3] watching for $WatchSec s (checking TCP listen) ..."
$deadline = (Get-Date).AddSeconds($WatchSec)
$listening = $false
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 500
    $game = Get-Process gamemd -ErrorAction SilentlyContinue | Select-Object -First 1
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
        $listening = $true
        break
    }
    if (-not $game) { break }
}

$logSize = if (Test-Path $logPath) { (Get-Item $logPath).Length } else { -1 }

Write-Host ""
Write-Host "==== RESULT ===="
Write-Host ("game process : " + $(if ($game) { "running (PID=$($game.Id))" } else { "NOT running" }))
Write-Host ("ra2yrcpp.log : $logSize bytes")
Write-Host ("tcp port $Port : " + $(if ($listening) { "LISTENING [OK]" } else { "not listening" }))
Write-Host ("injector     : " + $(if ($cli.HasExited) { "exited (code=$($cli.ExitCode))" } else { "still waiting/running" }))

Write-Host ""
Write-Host "--- injector stdout ---"
if (Test-Path $cliOut) { Get-Content $cliOut -Tail 30 }
Write-Host "--- injector stderr ---"
if (Test-Path $cliErr) { Get-Content $cliErr -Tail 30 }
if ($logSize -gt 0) {
    Write-Host "--- ra2yrcpp.log ---"
    Get-Content $logPath -Tail 30
}
