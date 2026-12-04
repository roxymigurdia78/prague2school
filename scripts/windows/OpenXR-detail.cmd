@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "runtime\python\python.exe" (
  echo Put all diagnostic files next to prague.exe.
  pause
  exit /b 1
)
echo Close prague and its Blender window. Keep Quest Link connected.
echo This tests Blender VR only. No generation, microphone or screenshots.
echo.
"runtime\python\python.exe" -X utf8 "openxr_detail.py"
echo.
pause
