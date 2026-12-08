@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo ============================================
echo   GeoFinder installer (Windows)
echo ============================================

rem --- 1. find Python 3.11 - 3.14 (3.13 / 3.12 are the tested ones) ---
set "PY="
for %%V in (3.13 3.12 3.11 3.14) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo.
    echo [X] Python 3.11, 3.12 or 3.13 was not found.
    echo     Install Python 3.13 from https://www.python.org/downloads/
    echo     and tick "Add python.exe to PATH" on the first screen, then run this again.
    pause
    exit /b 1
)
echo Using: %PY%
%PY% --version

rem --- 2. virtual environment in .venv (keeps your system Python clean) ---
if not exist ".venv\Scripts\python.exe" (
    %PY% -m venv .venv || goto :fail
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip || goto :fail

rem --- 3. PyTorch: NVIDIA GPU build if a GPU is present, else CPU build ---
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo NVIDIA GPU detected - installing CUDA build of PyTorch...
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
    if errorlevel 1 (
        echo CUDA build failed, falling back to CPU build...
        "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :fail
    )
) else (
    echo No NVIDIA GPU found - installing CPU build of PyTorch...
    "%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :fail
)

rem --- 4. everything else ---
"%VPY%" -m pip install -r requirements.txt || goto :fail

rem --- 5. download the AI model now (~1.7 GB) so the first photo is fast ---
"%VPY%" -m geofinder.download || goto :fail

echo.
echo ============================================
echo   Done! Double-click run.bat to start GeoFinder.
echo ============================================
pause
exit /b 0

:fail
echo.
echo [X] Installation failed. Scroll up for the first red error message.
echo     Common fixes: check your internet connection, free ~6 GB of disk space,
echo     or install Python 3.13 from python.org and run install.bat again.
pause
exit /b 1
