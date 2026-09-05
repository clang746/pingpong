@echo off
REM Mark the four table corners by hand, for one video / one camera setup.
REM Only needed when 落点分析.bat says the table could not be found automatically.
REM
REM A window opens showing the table with the players faded out.
REM Click the FOUR CORNERS of the table top, going around the edge in order
REM (either direction is fine).  u = undo last point,  Enter = save,  Esc = cancel.
REM You do NOT need to think about which side is the long one - the program
REM works that out from the white centre line.
setlocal
set PY=C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe

set VID=%~1
if "%VID%"=="" set /p VID=Video file path:
if "%VID%"=="" goto :done

"%PY%" -u "%~dp0analysis\ball_landing.py" "%VID%" --mark

:done
pause
