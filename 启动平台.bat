@echo off
title 乒乓动作分析平台
set PY="C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe"

echo ============================================================
echo   乒乓动作分析平台  --  这台电脑就是服务器
echo ============================================================
echo.
echo 正在启动两个服务:
echo   1. 后端      负责上传、质检、标注入库
echo   2. 处理队列  负责把新视频自动跑成骨架数据
echo.
echo 会弹出一个"处理队列"的黑窗口,别关它。
echo.
start "处理队列(别关)" %PY% -u "%~dp0backend\worker.py" --watch
timeout /t 2 >nul
start "" http://127.0.0.1:8620
echo.
echo 浏览器会自动打开。没打开就手动访问:  http://127.0.0.1:8620
echo.
echo 要停止平台:关掉本窗口和"处理队列"窗口即可。
echo ============================================================
echo.
%PY% -u "%~dp0backend\server.py"
pause