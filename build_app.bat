@echo off
REM Build the OrthoStitch stand-alone app for Windows.
REM
REM Usage:
REM   build_app.bat            normal build (dist\ folder)
REM   build_app.bat --onefile  single-file .exe variant (slower start-up)
REM
REM Requirements: Python 3.9+ in PATH (or set PYTHON=... to choose the interpreter).
REM The script builds from its own clean virtual environment holding only
REM requirements.txt + PyInstaller, so other packages in your Python (torch, ...)
REM cannot leak into the app: %LOCALAPPDATA%\orthostitch\build-venv, or set
REM BUILD_VENV=... The first run downloads the dependencies.

setlocal
cd /d "%~dp0"

set ONEFILE=0
for %%A in (%*) do if "%%A"=="--onefile" set ONEFILE=1

REM ── isolated build environment ────────────────────────────────────────────
REM (">" must be escaped as "^>" in echo lines: unescaped, cmd redirects to a file)
if "%PYTHON%"=="" set "PYTHON=python"
if "%BUILD_VENV%"=="" set "BUILD_VENV=%LOCALAPPDATA%\orthostitch\build-venv"
if not exist "%BUILD_VENV%\Scripts\python.exe" (
    echo ==^> Creating build environment in %BUILD_VENV% ...
    "%PYTHON%" -m venv "%BUILD_VENV%"
    if errorlevel 1 goto :err
)
set "PY=%BUILD_VENV%\Scripts\python.exe"
echo ==^> Installing requirements + PyInstaller into the build environment ...
"%PY%" -m pip install --quiet --upgrade pip
"%PY%" -m pip install --quiet -r requirements.txt pyinstaller
if errorlevel 1 goto :err

REM ── clean previous build artefacts ────────────────────────────────────────
echo ==^> Cleaning previous build ...
if exist build\  rmdir /s /q build
if exist dist\   rmdir /s /q dist
if exist __pycache__\ rmdir /s /q __pycache__

REM ── build ─────────────────────────────────────────────────────────────────
if "%ONEFILE%"=="1" (
    echo ==^> Building single-file variant ...
    "%PY%" -m PyInstaller --clean --noconfirm ^
        --onefile ^
        --windowed ^
        --name OrthoStitch ^
        --paths src ^
        --hidden-import stitcher ^
        --hidden-import modality ^
        --hidden-import envi_io ^
        --hidden-import ortho ^
        --collect-all rawpy ^
        --collect-all imagecodecs ^
        --collect-submodules scipy ^
        --exclude-module tkinter ^
        --runtime-hook src/rthook_cv2.py ^
        src/gui.py
    if errorlevel 1 goto :err
    echo.
    echo =^=^> Built: dist\OrthoStitch.exe
) else (
    echo ==^> Building from orthostitch.spec ...
    "%PY%" -m PyInstaller --clean --noconfirm orthostitch.spec
    if errorlevel 1 goto :err
    echo.
    echo =^=^> Built: dist\OrthoStitch\
    echo     To run:  dist\OrthoStitch\OrthoStitch.exe
)
goto :eof

:err
echo.
echo [ERROR] Build failed. Check output above.
exit /b 1
