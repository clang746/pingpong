@echo off
echo Refreshing scoring package: remove finished videos, update sheet ...
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0analysis\make_scoring_package.py" --keyframes --device cpu
echo.
echo Done. Videos fully scored have been removed from the folder.
pause
