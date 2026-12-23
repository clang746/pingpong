@echo off
echo Starting 2D diagnosis UI at http://localhost:8502 ...
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -m streamlit run "%~dp0webapp\app_2d.py" --server.port 8502
pause
