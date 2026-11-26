@echo off
rem ===================================================================
rem  start_ai_game.bat [normal|spawn]
rem
rem  normal (default) : gamemd-spawn-ra2yrcpp.exe -CD -LOG
rem                     -> main menu + ra2yrcpp service on :14521
rem  spawn            : gamemd-spawn-ra2yrcpp.exe -SPAWN -CD -LOG
rem                     -> CnCNet spawn mode reading spawn.ini
rem
rem  Why this exe: it is CnCNet's gamemd-spawn.exe patched by
rem  ra2yrcpp/scripts/patch_gamemd.py, which rewrites the entry at
rem  0x7cd80f to LoadLibrary("libra2yrcpp.dll") + init_iservice(16,14521,0)
rem  BEFORE the game executes its first instruction - no injection race.
rem  Syringe.exe would do the same (it accepts -i=<dll>) but it stays
rem  resident as a debugger, while this patched exe does not.
rem
rem  -CD is MANDATORY: without it the game silently exits after ~0.6 s.
rem  The spawner pops an informational "only supports CnCNet 5" dialog;
rem  we dismiss it automatically below.
rem ===================================================================
setlocal
set GAMEDIR=C:\Projects\hsjj\ai\game_ai1
cd /d "%GAMEDIR%"

taskkill /F /IM Syringe.exe >nul 2>&1
taskkill /F /IM gamemd-spawn.exe >nul 2>&1
taskkill /F /IM gamemd.exe >nul 2>&1
ping -n 2 127.0.0.1 >nul

if /I "%1"=="spawn" goto spawn_mode

echo [1/2] Syringe + gamemd.exe (normal / main menu mode) ...
start "AI game" /D "%GAMEDIR%" "%GAMEDIR%\gamemd-spawn-ra2yrcpp.exe" -CD -LOG
goto wait_done

:spawn_mode
echo [1/2] Syringe + gamemd-spawn.exe (CnCNet spawn mode) ...
start "AI game" /D "%GAMEDIR%" "%GAMEDIR%\gamemd-spawn-ra2yrcpp.exe" -SPAWN -CD -LOG

:wait_done
echo [2/2] waiting 20 s for the service ...
ping -n 21 127.0.0.1 >nul

echo === processes ===
tasklist /FI "IMAGENAME eq gamemd-spawn.exe" /FO CSV /NH
tasklist /FI "IMAGENAME eq gamemd.exe" /FO CSV /NH
tasklist /FI "IMAGENAME eq Syringe.exe" /FO CSV /NH
echo === tcp 14521 ===
netstat -ano | findstr :14521

echo === dismissing spawner dialog (if any) ===
powershell -NoProfile -ExecutionPolicy Bypass -File C:\Projects\hsjj\ai\dismiss_dialog.ps1 -ProcName gamemd-spawn-ra2yrcpp
endlocal
