@echo off
title 乒乓球动作分析平台
rem 2026-10-31 改成只调用开机自启那一套(backend\autostart.py run):
rem   和开机自启是同一个入口,已经在跑的不会重复起;worker 自动挑能用显卡的环境(--device cuda);
rem   不弹黑窗口,输出写进 E:\pingpong_data\logs\。
rem 以前这里直接起 server + CPU 版 worker、各开一个黑窗口:关窗口平台就停,日志也不写,
rem 而且 worker 落到 CPU 上(慢约 3 倍)。别再改回去。
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" "%~dp0backend\autostart.py" run
echo.
echo 平台已在后台运行(没有黑窗口,关掉这个窗口不影响)。
echo 查看状态:  python backend\autostart.py status
start "" http://127.0.0.1:8620
timeout /t 8 >nul
