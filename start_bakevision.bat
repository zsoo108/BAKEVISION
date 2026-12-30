@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "BAKEVISION_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%BAKEVISION_PYTHON%" (
  echo [ERROR] Python virtual environment not found: ..\.venv\Scripts\python.exe
  echo Restore the existing environment before starting BAKEVISION.
  pause
  exit /b 1
)
"%BAKEVISION_PYTHON%" "%~dp0tools\launch_bakevision.py" --monitor %*
set "BAKEVISION_EXIT=%ERRORLEVEL%"
if not "%BAKEVISION_EXIT%"=="0" (
  echo.
  echo [ERROR] BAKEVISION startup or monitoring failed. See the error above.
  echo Server logs are saved under .runtime\bakevision when a run starts.
  pause
)
exit /b %BAKEVISION_EXIT%
