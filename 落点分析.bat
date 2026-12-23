@echo off
REM Landing-point analysis: where on the table each ball bounced.
REM Usage: drag a video file onto this .bat, or run it and type a path.
REM   Adds --draw so you get a top-down picture of the landings.
setlocal
set PY=C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe

set VID=%~1
if "%VID%"=="" set /p VID=Video file path:
if "%VID%"=="" goto :done

echo.
echo Analysing landings in "%VID%" ...
echo (If it says the table was not found, run 标定球台.bat on the same file first.)
echo.
"%PY%" -u "%~dp0analysis\ball_landing.py" "%VID%" --draw "%~dpn1_landings.jpg"
echo.
echo Top-down picture: "%~dpn1_landings.jpg"

:done
pause
