@echo off
REM Start the platform backend (upload + intake + labelling API) on :8620
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0backend\server.py"
pause
