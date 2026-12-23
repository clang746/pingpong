@echo off
echo Starting backend API at http://localhost:8600/api/health ...
cd /d "%~dp0webapp"
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -m uvicorn api_server:app --host 0.0.0.0 --port 8600
pause
