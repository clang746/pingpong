@echo off
REM Check whether the database has grown enough to retrain
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0backend\retrain.py --check"
pause
