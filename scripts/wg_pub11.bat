@echo off
rem ======================================================================
rem  wg_pub11.bat   rerun the three IRL models of WG-RL-08 (planning-reward fix),
rem                 then publish the results of WG-RL-03, 04, 05, 08 (v1.2)
rem ======================================================================
setlocal enabledelayedexpansion
set BASE=D:\Reinforcement_Learning
set R8=%BASE%\RL_WG\WG-RL-08_Imitation_and_Inverse_RL
set TOOLS=%BASE%\RL_WG\WG-RL-13_Engineering_and_Benchmarks
cd /d "%BASE%"
for %%N in (MaxEnt_IRL_FrozenLake MCE_IRL_FrozenLake RelEnt_IRL_FrozenLake) do if exist "%R8%\runs\%%N" rmdir /s /q "%R8%\runs\%%N"
if exist "%TOOLS%\queues\WG-RL-08_Imitation_and_Inverse_RL_s10-14_state" rmdir /s /q "%TOOLS%\queues\WG-RL-08_Imitation_and_Inverse_RL_s10-14_state"
call wg_test.bat WG-RL-08 10-14 4
>>wg_pub11_log.txt echo %date% %time% WG-RL-08 IRL rerun rc=%errorlevel%
for %%R in (WG-RL-03 WG-RL-04 WG-RL-05 WG-RL-08 WG-RL-13) do (
  call wg_publish.bat %%R v1.2
  >>wg_pub11_log.txt echo !date! !time! %%R publish rc=!errorlevel!
)
