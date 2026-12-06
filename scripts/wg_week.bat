@echo off
rem ======================================================================
rem  wg_week.bat     long unattended run (started on Friday, reviewed on Tuesday)
rem  1. publish WG-RL-01 (report results already complete; README now in English)
rem  2. WG-RL-02: rerun D17 CartPole with the new budget, then publish
rem  3. publish WG-RL-13 (tools)
rem  4. report runs (seeds 10-14) for WG-RL-03 and WG-RL-05 - not published, reviewed first
rem  5. WG-RL-08 and WG-RL-04: finish tuning (0-2), then report (10-14) - not published
rem  Each step continues even if an earlier step fails. Log: wg_week_log.txt
rem ======================================================================
setlocal
set BASE=D:\Reinforcement_Learning
set WS=%BASE%\RL_WG
set TOOLS=%WS%\WG-RL-13_Engineering_and_Benchmarks
set SLOTS=4
cd /d "%BASE%"
>>wg_week_log.txt echo %date% %time% WEEK_START

call wg_test.bat WG-RL-01 10-14 %SLOTS%
>>wg_week_log.txt echo %date% %time% WG-RL-01 test rc=%errorlevel%
call wg_publish.bat WG-RL-01 v1.0
>>wg_week_log.txt echo %date% %time% WG-RL-01 publish rc=%errorlevel%

if exist "%WS%\WG-RL-02_FuncApprox_and_ModelBased_Foundations\runs\Linear_SARSA_Tile_Coding_CartPole" rmdir /s /q "%WS%\WG-RL-02_FuncApprox_and_ModelBased_Foundations\runs\Linear_SARSA_Tile_Coding_CartPole"
if exist "%TOOLS%\queues\WG-RL-02_FuncApprox_and_ModelBased_Foundations_s10-14_state" rmdir /s /q "%TOOLS%\queues\WG-RL-02_FuncApprox_and_ModelBased_Foundations_s10-14_state"
call wg_test.bat WG-RL-02 10-14 %SLOTS%
>>wg_week_log.txt echo %date% %time% WG-RL-02 test rc=%errorlevel%
call wg_publish.bat WG-RL-02 v1.0
>>wg_week_log.txt echo %date% %time% WG-RL-02 publish rc=%errorlevel%

call wg_publish.bat WG-RL-13 v1.0
>>wg_week_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%

call wg_test.bat WG-RL-03 10-14 %SLOTS%
>>wg_week_log.txt echo %date% %time% WG-RL-03 report rc=%errorlevel%
call wg_test.bat WG-RL-05 10-14 %SLOTS%
>>wg_week_log.txt echo %date% %time% WG-RL-05 report rc=%errorlevel%
call wg_test.bat WG-RL-08 0-2 %SLOTS%
>>wg_week_log.txt echo %date% %time% WG-RL-08 tuning rc=%errorlevel%
call wg_test.bat WG-RL-08 10-14 %SLOTS%
>>wg_week_log.txt echo %date% %time% WG-RL-08 report rc=%errorlevel%
call wg_test.bat WG-RL-04 0-2 %SLOTS%
>>wg_week_log.txt echo %date% %time% WG-RL-04 tuning rc=%errorlevel%
call wg_test.bat WG-RL-04 10-14 %SLOTS%
>>wg_week_log.txt echo %date% %time% WG-RL-04 report rc=%errorlevel%
>>wg_week_log.txt echo %date% %time% WEEK_END
