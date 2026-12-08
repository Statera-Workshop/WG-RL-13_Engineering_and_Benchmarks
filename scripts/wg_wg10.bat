@echo off
rem ======================================================================
rem  wg_wg10.bat   WG-RL-10 POMDP: 1) publish the code (v1.0, smoke level)  2) tuning 0-2  3) report 10-14
rem  Results are not published automatically. Log: wg_wg10_log.txt
rem ======================================================================
setlocal
cd /d D:\Reinforcement_Learning
>>wg_wg10_log.txt echo %date% %time% START
call wg_publish.bat WG-RL-10 v1.0 smoke
>>wg_wg10_log.txt echo %date% %time% WG-RL-10 publish code rc=%errorlevel%
call wg_publish.bat WG-RL-13 v1.3
>>wg_wg10_log.txt echo %date% %time% WG-RL-13 publish rc=%errorlevel%
call wg_test.bat WG-RL-10 0-2 4
>>wg_wg10_log.txt echo %date% %time% WG-RL-10 tuning rc=%errorlevel%
call wg_test.bat WG-RL-10 10-14 4
>>wg_wg10_log.txt echo %date% %time% WG-RL-10 report rc=%errorlevel%
>>wg_wg10_log.txt echo %date% %time% END
