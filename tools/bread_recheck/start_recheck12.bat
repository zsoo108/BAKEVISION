@echo off
setlocal
cd /d "%~dp0..\.."
if not exist "..\.venv\Scripts\python.exe" (
 echo Python virtual environment not found.
 pause
 exit /b 1
)
echo Recheck gallery: http://127.0.0.1:8767/
echo Keep this terminal open. Stop with Ctrl+C.
"..\.venv\Scripts\python.exe" "tools\bread_recheck\server.py" --port 8767
pause
