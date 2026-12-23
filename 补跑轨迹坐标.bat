@echo off
REM Re-run pose analysis to add wrist/shoulder/hip trajectory columns.
REM Takes roughly 10 hours - leave it running overnight.
REM Safe to interrupt: finished videos are skipped on the next run.
echo Re-running pose analysis to add swing-path columns.
echo This takes about 10 hours. You can close it with Ctrl+C and resume later.
echo.
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0analysis\rerun_all_with_paths.py" --device cpu
echo.
echo Done. Next: run  ·ÖÎö\test_path_features.py  to see how much it helped.
pause
