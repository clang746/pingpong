@echo off
REM Per-stroke labelling: watch the FULL video, pause where you like,
REM label there. The moment is recorded automatically. Saves straight to CSV.
REM If it is already running it will just open the browser instead of erroring.
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0webapp\label_server.py"
pause
