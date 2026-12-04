@echo off
cd /d "%~dp0"
"runtime\python\python.exe" -X utf8 run.py doctor
pause
