@echo off
REM Audit how much of the raw footage is actually being used.
REM Shows: total files -> distinct content -> pose-analysed -> usable for training.
echo Auditing footage coverage ...
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0analysis\audit_coverage.py" --csv "E:\pingpong_data\素材利用率盘点.csv"
echo.
echo Per-video detail written to  E:\pingpong_data\素材利用率盘点.csv
pause
