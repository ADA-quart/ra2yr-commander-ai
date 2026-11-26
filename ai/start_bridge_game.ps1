<#
  start_bridge_game.ps1 - one-shot launcher for the original-YR bridge stack:
    spawner game + LuaAPI inject + tactical brain (AI house) + player-side bot
  NOTE: keep this file ASCII-only. Windows PowerShell 5.1 reads BOM-less files
  as ANSI (GBK) and non-ASCII comments can corrupt the parse.
  Usage:
    powershell -NoProfile -ExecutionPolicy Bypass -File start_bridge_game.ps1 [-RegenSpawn] [-PlayerBotMinutes 240]
#>
param(
  [string]$GameDir = "C:\Projects\hsjj\ai\game_ai1",
  [string]$AiDir   = "C:\Projects\hsjj\ai",
  [int]$StateTimeoutSec = 90,
  [int]$PlayerBotMinutes = 240,
  [int]$AiDifficulty = 2,
  [switch]$RegenSpawn
)
$ErrorActionPreference = "Continue"
$PY = "C:\Users\Alpha\.conda\envs\ra2ai\python.exe"
$LOG = Join-Path $AiDir "logs"
New-Item -ItemType Directory -Force -Path $LOG | Out-Null

# 1) kill old game / brain / player bot
foreach ($n in @('gamemd-spawn-ra2yrcpp','gamemd-spawn','gamemd')) {
  Get-Process -Name $n -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
foreach ($pat in @('ai_brain','attach_player_bot','play_bot')) {
  Get-CimInstance Win32_Process -Filter "Name='python.exe' AND CommandLine LIKE '%$pat%'" |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}
Start-Sleep -Seconds 1
$left = @(Get-Process -Name gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue).Count
Write-Host ("old game procs left: " + $left)

# 2) restart tunnel (UDP 50000)
Get-CimInstance Win32_Process -Filter "Name='python.exe' AND CommandLine LIKE '%pycncnettunnel%'" |
  ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 600
Start-Process -FilePath $PY `
  -ArgumentList "-m","pycncnettunnel.main","--ip","0.0.0.0","--port","50000" `
  -WorkingDirectory $AiDir -WindowStyle Hidden `
  -RedirectStandardOutput (Join-Path $LOG "tunnel-50000.out.log") `
  -RedirectStandardError  (Join-Path $LOG "tunnel-50000.err.log")
Start-Sleep -Seconds 2
Write-Host "tunnel: UDP 50000 restarted"

# 3) optional: regenerate spawn.ini + spawnmap.ini with a new random seed
if ($RegenSpawn) {
  Push-Location $AiDir
  $rg = & $PY "make_spawn_ini.py" "--players" "1" "--ai" "1" 2>&1 | Out-String
  $rc = $LASTEXITCODE
  Pop-Location
  if ($rc -ne 0) {
    Write-Host ("regen failed (keep existing): " + $rg)
  } else {
    $sp = Join-Path $GameDir "spawn.ini"
    $enc = [System.Text.Encoding]::GetEncoding(28591)
    $txt = [System.IO.File]::ReadAllText($sp, $enc)
    $seed = Get-Random -Minimum 1 -Maximum 99999
    $txt = $txt -replace 'Seed=\d+', ("Seed=" + $seed)
    [System.IO.File]::WriteAllText($sp, $txt, $enc)
    Write-Host ("spawn.ini regenerated (seed=" + $seed + ")")
  }
}

# 4) clean bridge command/status files
Remove-Item (Join-Path $GameDir "ai_cmd.txt") -ErrorAction SilentlyContinue
Remove-Item (Join-Path $GameDir "ai_status.txt") -ErrorAction SilentlyContinue

# 4a) AI difficulty: the index is REVERSED for computer opponents.
#     Empirically AIDifficulty=0 gave the harsh tier (4 virtual purifiers,
#     TeamDelays 2000 -> 29 units in 85s, ~50k credits), which crushed the
#     player-side bot. 2 selects the gentle tier (0 purifiers, 3500 delays).
$sp2 = Join-Path $GameDir "spawn.ini"
if (Test-Path $sp2) {
  $enc2 = [System.Text.Encoding]::GetEncoding(28591)
  $t2 = [System.IO.File]::ReadAllText($sp2, $enc2)
  $t2 = $t2 -replace 'AIDifficulty=\d+', ("AIDifficulty=" + $AiDifficulty)
  $t2 = [regex]::Replace($t2, '(\[HouseHandicaps\][^\[]*)Multi2=\d+',
                         ('${1}Multi2=' + $AiDifficulty))
  [System.IO.File]::WriteAllText($sp2, $t2, $enc2)
  Write-Host ("spawn.ini: AIDifficulty=" + $AiDifficulty + " (gentle tier)")
}

# 4b) force normal game speed: the in-game Options slider writes RA2MD.INI and
#     OVERRIDES spawn.ini (GameSpeed=0 = ~6x fast-forward broke both bots).
$ra = Join-Path $GameDir "RA2MD.INI"
if (Test-Path $ra) {
  $enc = [System.Text.Encoding]::GetEncoding(28591)
  $txt = [System.IO.File]::ReadAllText($ra, $enc)
  $txt = $txt -replace 'GameSpeed=\d+', 'GameSpeed=1'
  [System.IO.File]::WriteAllText($ra, $txt, $enc)
  Write-Host "RA2MD.INI GameSpeed pinned to 1"
}

# 5) make sure ai_bridge is enabled
$am = Join-Path $GameDir "scripts\active_mods.txt"
$mods = @()
if (Test-Path $am) { $mods = Get-Content $am | Where-Object { $_ -and $_ -notmatch '^\s*#' } }
if ($mods -notcontains 'ai_bridge') { Add-Content $am "ai_bridge" }
Write-Host ("active_mods: " + ($mods -join ','))

# 6) start the patched spawner
Start-Process -FilePath (Join-Path $GameDir "gamemd-spawn-ra2yrcpp.exe") `
  -ArgumentList "-SPAWN","-CD","-LOG" -WorkingDirectory $GameDir
Start-Sleep -Milliseconds 700

# 7) inject LuaAPI (retry)
$inj = Join-Path $AiDir "injector\inject.exe"
$lua = Join-Path $GameDir "LuaAPI.dll"
$word = [string][char]0x6210 + [char]0x529F          # "cheng gong"
$ok = $false
$out = ""
for ($i = 1; $i -le 12; $i++) {
  $out = & $inj --name gamemd-spawn-ra2yrcpp.exe $lua 2>&1 | Out-String
  if ($out -match "success" -or $out.Contains($word)) { $ok = $true; break }
  Start-Sleep -Milliseconds 800
}
Write-Host ("LuaAPI inject: " + $(if ($ok) { "OK" } else { "FAILED" }))
if (-not $ok) { Write-Host ("inject last output: " + $out.Trim()) }

# 8) wait until ai_state.txt starts refreshing
$sf = Join-Path $GameDir "ai_state.txt"
$deadline = (Get-Date).AddSeconds($StateTimeoutSec)
$fresh = $false
while ((Get-Date) -lt $deadline) {
  if (Test-Path $sf) {
    $age = (Get-Date) - (Get-Item $sf).LastWriteTime
    if ($age.TotalSeconds -lt 6) { $fresh = $true; break }
  }
  Start-Sleep -Seconds 1
}
Write-Host ("ai_state fresh: " + $fresh)

# 9) start tactical brain if not running
$brain = Get-CimInstance Win32_Process -Filter "Name='python.exe' AND CommandLine LIKE '%ai_brain%'"
if (-not $brain) {
  Start-Process -FilePath $PY -ArgumentList (Join-Path $AiDir "brain\ai_brain.py"),"--gamedir",$GameDir `
    -WorkingDirectory (Join-Path $AiDir "brain") `
    -RedirectStandardOutput (Join-Path $AiDir "brain\brain.out.log") `
    -RedirectStandardError (Join-Path $AiDir "brain\brain.err.log") -WindowStyle Hidden
  Write-Host "brain started"
} else {
  Write-Host "brain already running"
}

# 10) start player-side bot (builds + produces + fights for the local house)
Start-Process -FilePath $PY `
  -ArgumentList "-u",(Join-Path $AiDir "env\play_bot.py"),"$PlayerBotMinutes","14521" `
  -WorkingDirectory $AiDir -WindowStyle Hidden `
  -RedirectStandardOutput (Join-Path $LOG "playerbot.out.log") `
  -RedirectStandardError  (Join-Path $LOG "playerbot.err.log")
Write-Host ("player bot started (" + $PlayerBotMinutes + " min)")

Write-Host "done."
