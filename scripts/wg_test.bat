@echo off
rem ======================================================================
rem  wg_test.bat <repo> [seeds] [slots]
rem    wg_test.bat WG-RL-01            report run: seeds 10-14, 3 parallel jobs
rem    wg_test.bat WG-RL-01 0-2        tuning run: seeds 0-2
rem    wg_test.bat WG-RL-03 10-14 1    GPU repositories: 1 job at a time
rem  Steps: L0 pseudocode order -> L1 smoke -> queue (seeds) -> collect results
rem         -> README from Excel -> release check (report seeds only)
rem  Logs: RL_WG\WG-RL-13_Engineering_and_Benchmarks\logs\
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set WS=%BASE%\RL_WG
set TOOLS=%WS%\WG-RL-13_Engineering_and_Benchmarks
set REPO=%~1
set SEEDS=%~2
set SLOTS=%~3
if "%REPO%"=="" goto :usage
if "%SEEDS%"=="" set SEEDS=10-14
if "%SLOTS%"=="" set SLOTS=3

set RDIR=
for /d %%D in ("%WS%\%REPO%_*") do set RDIR=%%~fD
if "%RDIR%"=="" goto :norepo
for %%N in ("%RDIR%") do set RNAME=%%~nxN
cd /d "%TOOLS%"
if not exist logs mkdir logs

echo === [%RNAME%] L0 pseudocode order
python tools\check_pc_order.py .. > "logs\%REPO%_L0.txt" 2>&1
findstr /c:"PC_CHECK_END" "logs\%REPO%_L0.txt"
findstr /c:"ok=True" "logs\%REPO%_L0.txt" >nul || goto :fail

echo === [%RNAME%] L1 smoke
python tools\smoke_all.py .. --repo %REPO% > "logs\%REPO%_L1.txt" 2>&1
findstr /c:"SMOKE_END" "logs\%REPO%_L1.txt"
findstr /c:"SMOKE_END ok=True" "logs\%REPO%_L1.txt" >nul || goto :fail

echo === [%RNAME%] queue seeds %SEEDS%, %SLOTS% parallel
python tools\make_queue.py "%RDIR%" --seeds %SEEDS%
if errorlevel 1 goto :fail
set QSTATE=queues\%RNAME%_s%SEEDS%_state
python tools\rl_queue.py run --queue "queues\%RNAME%_s%SEEDS%.txt" --slots %SLOTS%
if exist "%QSTATE%\*.fail" goto :jobfail

echo === [%RNAME%] collect results
python tools\collect_results.py "%RDIR%" --seeds %SEEDS%
if errorlevel 1 goto :fail
if not "%SEEDS%"=="10-14" goto :tuning

echo === [%RNAME%] README from Excel
python tools\make_repo_readme.py .. --repo %REPO%
if errorlevel 1 goto :fail
echo === [%RNAME%] release check
python tools\release_check.py %REPO% --level report
if errorlevel 1 goto :relfail
echo.
echo [DONE] %RNAME% report run finished - results in %RDIR%\results\summary.csv
exit /b 0

:tuning
echo.
echo [DONE] %RNAME% tuning run %SEEDS% finished - table in %RDIR%\runs\_tuning_s%SEEDS%.csv
exit /b 0
:relfail
echo.
echo [FAIL] %RNAME%: results were collected, but the release check failed - see the [FAIL] lines above
exit /b 1
:usage
echo usage: wg_test.bat WG-RL-01 [seeds 10-14] [slots 3]
exit /b 1
:norepo
echo [FAIL] folder %REPO%_* not found under %WS%
exit /b 1
:jobfail
echo [FAIL] some jobs failed - see %TOOLS%\%QSTATE%\*.fail and the matching .log files
dir /b "%QSTATE%\*.fail"
exit /b 1
:fail
echo [FAIL] stopped - see logs in %TOOLS%\logs
exit /b 1
