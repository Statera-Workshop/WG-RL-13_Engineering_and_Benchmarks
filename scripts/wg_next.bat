@echo off
rem ======================================================================
rem  wg_next.bat   1) publish the new code (v1.1)  2) train the new models
rem  New models: WG-RL-03 QR-DQN, IQN, FQF | WG-RL-04 GAE, TNPG, TRPO, ICM-PPO, PPO-RND
rem              WG-RL-05 SAC 2018 | WG-RL-08 BC, DAgger, BC+TD3, MaxEnt/MCE/RelEnt IRL, SQIL, GAIL, AIRL, VAIL, VAIRL
rem  Training: tuning seeds 0-2, then report seeds 10-14 (finished runs are skipped).
rem  Results are NOT published automatically. Log: wg_next_log.txt
rem ======================================================================
setlocal enabledelayedexpansion
cd /d D:\Reinforcement_Learning
>>wg_next_log.txt echo %date% %time% NEXT_START
for %%R in (WG-RL-03 WG-RL-04 WG-RL-05 WG-RL-08 WG-RL-13) do (
  call wg_publish.bat %%R v1.1
  >>wg_next_log.txt echo %date% %time% %%R publish code rc=!errorlevel!
)
call wg_test.bat WG-RL-08 0-2 4
>>wg_next_log.txt echo %date% %time% WG-RL-08 tuning rc=%errorlevel%
call wg_test.bat WG-RL-08 10-14 4
>>wg_next_log.txt echo %date% %time% WG-RL-08 report rc=%errorlevel%
call wg_test.bat WG-RL-03 0-2 4
>>wg_next_log.txt echo %date% %time% WG-RL-03 tuning rc=%errorlevel%
call wg_test.bat WG-RL-03 10-14 4
>>wg_next_log.txt echo %date% %time% WG-RL-03 report rc=%errorlevel%
call wg_test.bat WG-RL-04 0-2 6
>>wg_next_log.txt echo %date% %time% WG-RL-04 tuning rc=%errorlevel%
call wg_test.bat WG-RL-04 10-14 6
>>wg_next_log.txt echo %date% %time% WG-RL-04 report rc=%errorlevel%
call wg_test.bat WG-RL-05 0-2 4
>>wg_next_log.txt echo %date% %time% WG-RL-05 tuning rc=%errorlevel%
call wg_test.bat WG-RL-05 10-14 4
>>wg_next_log.txt echo %date% %time% WG-RL-05 report rc=%errorlevel%
>>wg_next_log.txt echo %date% %time% NEXT_END
