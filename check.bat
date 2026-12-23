@echo off
REM ============================================================
REM  Double-click to run: system status + SSH diagnosis.
REM  Read-only. Safe to run any number of times.
REM
REM  NOTE: keep this file ASCII-only. cmd.exe garbles Chinese
REM  written inside .bat files; all Chinese output comes from
REM  the Python scripts, which handle their own encoding.
REM ============================================================
chcp 65001 >nul 2>&1
cd /d "%~dp0"

REM --- find a usable python -----------------------------------
set "PY="
for %%P in (
  "C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe"
  "C:\Users\23108\Miniconda3\envs\Pose2SimGPU\python.exe"
  "C:\Users\23108\Miniconda3\python.exe"
) do (
  if not defined PY if exist %%P set "PY=%%~P"
)
if not defined PY (
  where python >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo.
  echo [ERROR] Python not found. Edit this .bat and set PY manually.
  echo.
  pause
  exit /b 1
)

echo.
echo ==========================================================
echo   1/2   SYSTEM STATUS
echo ==========================================================
"%PY%" status.py
if errorlevel 1 echo [WARN] status.py exited with an error.

echo.
echo ==========================================================
echo   2/2   SSH DIAGNOSIS
echo ==========================================================
"%PY%" ssh_check.py %*
if errorlevel 1 echo [WARN] ssh_check.py exited with an error.

echo.
echo ==========================================================
echo   Done. Press any key to close.
echo ==========================================================
pause >nul
