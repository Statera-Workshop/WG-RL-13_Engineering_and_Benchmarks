@echo off
rem ======================================================================
rem  wg_smoke_all.bat   L0 + L1 for every repository (quick check after an update)
rem ======================================================================
setlocal
set TOOLS=D:\Reinforcement_Learning\RL_WG\WG-RL-13_Engineering_and_Benchmarks
cd /d "%TOOLS%" || exit /b 1
if not exist logs mkdir logs
echo === L0 pseudocode order (all repositories)
python tools\check_pc_order.py ..
if errorlevel 1 goto :fail
echo === L1 smoke (all repositories) - this can take several minutes
python tools\smoke_all.py .. > logs\ALL_L1.txt 2>&1
findstr /c:"[FAIL]" logs\ALL_L1.txt
findstr /c:"SMOKE_END" logs\ALL_L1.txt
findstr /c:"SMOKE_END ok=True" logs\ALL_L1.txt >nul || goto :fail
echo [OK] all repositories pass L0 and L1
exit /b 0
:fail
echo [FAIL] see %TOOLS%\logs\ALL_L1.txt
exit /b 1
