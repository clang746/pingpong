@echo off
echo Starting 3D analysis UI at http://localhost:8501 ...
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -m streamlit run "%~dp0webapp\app.py" --server.port 8501
pause
