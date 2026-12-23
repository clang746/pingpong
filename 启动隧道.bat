@echo off
chcp 65001 >nul
title PingPong Platform - External Access
cd /d "%~dp0"
set PY=C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe
set LOCK=E:\pingpong_data\platform\tunnel.lock

echo ============================================================
echo   PINGPONG PLATFORM - EXTERNAL ACCESS
echo.
echo   Public link:  https://pingpong.pingponglable.xyz
echo.
echo   Double-click this whenever the public link stops working
echo   (new WiFi, VPN/Clash switched on or off, laptop woke up).
echo   It does the whole thing:
echo.
echo     1. stop the tunnel that is running now
echo     2. start a new one -- it re-resolves its route,
echo        so it follows whatever network you are on
echo     3. show the result
echo.
echo   The link never changes: it is a fixed domain.
echo ============================================================
echo.

if exist "%LOCK%" set /p OLD=<"%LOCK%"
if defined OLD (
  echo [1/3] stopping the old tunnel (pid %OLD%) ...
  taskkill /PID %OLD% /F >nul 2>&1
  timeout /t 1 >nul
) else (
  echo [1/3] no tunnel was running.
)

echo.
echo [2/3] starting a new tunnel ...
"%PY%" -u "%~dp0backend\run_detached.py" tunnel

echo.
echo [3/3] waiting 12 seconds, then checking ...
timeout /t 12 >nul
"%PY%" -u "%~dp0backend\tunnel.py" status

echo.
echo ------------------------------------------------------------
echo   Give people this link:  https://pingpong.pingponglable.xyz
echo.
echo   If it still says not connected, run this file once more,
echo   or look at  E:\pingpong_data\logs\tunnel.log
echo ------------------------------------------------------------
echo.
pause >nul
