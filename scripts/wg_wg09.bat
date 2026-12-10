@echo off
rem ======================================================================
rem  wg_wg09.bat   WG-RL-09 Offline RL (batch 1) + Decision Transformer (WG-RL-10 L06)
rem    1. publish the code (smoke level): WG-RL-09 v1.0, WG-RL-10 v1.2, WG-RL-13 v1.4
rem    2. wait until the long-budget study (wg_long.bat) has written LONG_END
rem    3. WG-RL-09 tuning (seeds 0-2) then report (seeds 10-14), 3 jobs at a time
rem    4. WG-RL-10 tuning and report: only L06 runs (finished runs are skipped)
rem  Results are not published automatically. Log: wg_wg09_log.txt
rem  Run from the Anaconda Prompt after: conda activate rl
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
cd /d "%BASE%"
>>wg_wg09_log.txt echo %date% %time% START

call wg_publish.bat WG-RL-09 v1.0 smoke
>>wg_wg09_log.txt echo %date% %time% WG-RL-09 publish code rc=%errorlevel%
call wg_publish.bat WG-RL-10 v1.2 smoke
>>wg_wg09_log.txt echo %date% %time% WG-RL-10 publish code rc=%errorlevel%
call wg_publish.bat WG-RL-13 v1.4
>>wg_wg09_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%

if not exist wg_long_log.txt goto :run
findstr /c:"LONG_END" wg_long_log.txt >nul 2>&1 && goto :run
>>wg_wg09_log.txt echo %date% %time% waiting for LONG_END in wg_long_log.txt
:wait
timeout /t 900 /nobreak >nul
findstr /c:"LONG_END" wg_long_log.txt >nul 2>&1 || goto :wait
>>wg_wg09_log.txt echo %date% %time% long-budget study finished

:run
call wg_test.bat WG-RL-09 0-2 3
>>wg_wg09_log.txt echo %date% %time% WG-RL-09 tuning rc=%errorlevel%
call wg_test.bat WG-RL-09 10-14 3
>>wg_wg09_log.txt echo %date% %time% WG-RL-09 report rc=%errorlevel%
call wg_test.bat WG-RL-10 0-2 3
>>wg_wg09_log.txt echo %date% %time% WG-RL-10 tuning (L06) rc=%errorlevel%
call wg_test.bat WG-RL-10 10-14 3
>>wg_wg09_log.txt echo %date% %time% WG-RL-10 report (L06) rc=%errorlevel%
>>wg_wg09_log.txt echo %date% %time% END
