@echo off
REM Watch the queue and run pose on newly accepted videos
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0backend\worker.py --watch"
pause
