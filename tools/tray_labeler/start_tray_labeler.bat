@echo off
setlocal
cd /d "%~dp0..\.."
if not exist "..\.venv\Scripts\python.exe" (
 echo Python virtual environment not found.
 pause
 exit /b 1
)
echo Real tray labeler: http://127.0.0.1:8769/
echo Keep this terminal open. Stop with Ctrl+C.
"..\.venv\Scripts\python.exe" "tools\tray_labeler\server.py" --port 8769
pause
