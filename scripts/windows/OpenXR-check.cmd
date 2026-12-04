@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "runtime\python\python.exe" (
  echo Put these files in the prague folder next to prague.exe.
  pause
  exit /b 1
)
"runtime\python\python.exe" -X utf8 "openxr_check.py"
echo.
pause
