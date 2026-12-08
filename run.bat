@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo GeoFinder is not installed yet. Running install.bat first...
    call install.bat || exit /b 1
)
echo Starting GeoFinder... your browser will open at http://127.0.0.1:7860
".venv\Scripts\python.exe" -m geofinder.app %*
pause
