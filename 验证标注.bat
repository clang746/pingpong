@echo off
REM Check whether the finished labels can actually separate good/bad strokes,
REM and whether our measured deviations match the defects you named.
echo Validating the new label batch ...
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0analysis\validate_quality.py" --batch
echo.
echo ---- (reference) same check on the OLD labels ----
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0analysis\validate_quality.py"
pause
