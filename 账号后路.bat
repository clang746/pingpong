@echo off
REM 账号命令行后路。只在网页登录不进去时用(例如管理员忘了密码)。
REM 日常的注册/审批/改密码都在网页上做,不需要这个。
echo 账号列表:
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0backend\admin_cli.py" --list
echo.
echo 要重设密码,在这个窗口里运行:
echo    python backend\admin_cli.py --passwd 用户名
pause
