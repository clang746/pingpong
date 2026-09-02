@echo off
REM Draw the skeleton onto the full video (not just keyframes).
REM Uses cached keypoints - no pose re-run, a few seconds per clip.
echo Rendering skeleton overlay videos for all clips that have keypoints ...
"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe" -u "%~dp0analysis\render_skeleton_video.py" --batch
echo.
echo Output: each clip's analysis folder, file named  <name>_skeleton.mp4
pause
