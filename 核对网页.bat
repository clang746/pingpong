@echo off
chcp 936 >nul
setlocal
rem 任务-035 核对网页：一勾选就存进文件。双击这一个文件就行。
set "PYW=C:\Users\23108\Miniconda3\envs\Pose2Sim\pythonw.exe"
set "SRV=%~dp0analysis\review35_server.py"

if not exist "%PYW%" goto NOPY
if not exist "%SRV%" goto NOSRV

rem 小程序已经在跑就不重复启动
curl -s -o nul --noproxy * --max-time 1 "http://127.0.0.1:8765/api/load?page=p025"
if not errorlevel 1 goto OPEN

rem 只用 start 起一次，pythonw 没有窗口
start "" "%PYW%" "%SRV%"
for /L %%i in (1,1,6) do (
  ping -n 2 127.0.0.1 >nul
  curl -s -o nul --noproxy * --max-time 1 "http://127.0.0.1:8765/api/load?page=p025"
  if not errorlevel 1 goto OPEN
)
echo.
echo 【核对网页】小程序没起来。请把这一行发给 Claude：E:\pingpong_data\_wb_035\server.log
pause
exit /b 1

:OPEN
start "" "http://127.0.0.1:8765/核对台.html"
exit /b 0

:NOPY
echo 【核对网页】找不到 Python 环境：%PYW%
echo 请把这一行发给 Claude。
pause
exit /b 1

:NOSRV
echo 【核对网页】找不到小程序：%SRV%
echo 请把这一行发给 Claude。
pause
exit /b 1
