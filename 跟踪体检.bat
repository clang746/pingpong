@echo off
REM Auto health-check: does the skeleton jump between people (wrong person tracked)?
REM Run this BEFORE mass labelling - labelling a wrong-person clip only makes more garbage.
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0analysis\check_tracking.py" --csv "E:\pingpong_data\¹Ç¼ÜÊÓÆµ\¸ú×ÙÌå¼ì.csv"
pause
