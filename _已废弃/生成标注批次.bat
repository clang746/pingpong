@echo off
REM Build the next human-labeling batch (with skeleton keyframes).
REM Output: E:\pingpong_data\标注批次\
echo Building label batch + exporting keyframes (this takes a few minutes) ...
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0analysis\build_label_batch.py" --keyframes --device cpu
echo.
echo Done. Open  E:\pingpong_data\标注批次\标注说明.txt  first, then fill 标注表.csv
pause
