@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Gale Rover - Perception and Capped Thrust
set "project=%~dp0"
pushd "%project%" || goto :folder_error
if not exist "run.py" goto :missing
if not exist ".venv\Scripts\activate.bat" goto :missing
if not exist ".venv\Scripts\python.exe" goto :missing
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :failed
set "check="
if /i "%~1"=="--check" set "check=--check"
echo Starting Gale Rover with LiDAR + IMU and capped thrust and unlimited gas...
".venv\Scripts\python.exe" "run.py" map --gas-perception %check%
if errorlevel 1 goto :failed
popd
exit /b 0

:missing
echo Missing run.py or the project's .venv files.
:failed
echo Simulator failed to start or exited with an error. See details above.
popd
pause
exit /b 1

:folder_error
echo Cannot open the Gale Mine Rover Simulator folder.
pause
exit /b 1
