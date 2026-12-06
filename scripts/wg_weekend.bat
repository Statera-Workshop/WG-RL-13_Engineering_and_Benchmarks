@echo off
rem ======================================================================
rem  wg_weekend.bat   model-free baselines for the world-model comparison
rem    WG-RL-03: DQN NIPS2013 / Nature2015 on CartPole
rem    WG-RL-04: REINFORCE, Actor-Critic, A2C, PPO on CartPole; PPO on InvertedPendulum, HalfCheetah
rem    WG-RL-05: DDPG, TD3, SAC on InvertedPendulum and HalfCheetah (1M steps)
rem  Tuning seeds 0-2, then report seeds 10-14. Runs that already finished are skipped.
rem  Nothing is published. Log: wg_weekend_log.txt
rem ======================================================================
setlocal
cd /d D:\Reinforcement_Learning
>>wg_weekend_log.txt echo %date% %time% WEEKEND_START
call wg_test.bat WG-RL-03 0-2 4
>>wg_weekend_log.txt echo %date% %time% WG-RL-03 tuning rc=%errorlevel%
call wg_test.bat WG-RL-03 10-14 4
>>wg_weekend_log.txt echo %date% %time% WG-RL-03 report rc=%errorlevel%
call wg_test.bat WG-RL-04 0-2 6
>>wg_weekend_log.txt echo %date% %time% WG-RL-04 tuning rc=%errorlevel%
call wg_test.bat WG-RL-04 10-14 6
>>wg_weekend_log.txt echo %date% %time% WG-RL-04 report rc=%errorlevel%
call wg_test.bat WG-RL-05 0-2 4
>>wg_weekend_log.txt echo %date% %time% WG-RL-05 tuning rc=%errorlevel%
call wg_test.bat WG-RL-05 10-14 4
>>wg_weekend_log.txt echo %date% %time% WG-RL-05 report rc=%errorlevel%
>>wg_weekend_log.txt echo %date% %time% WEEKEND_END
