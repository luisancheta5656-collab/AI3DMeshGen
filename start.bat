@echo off
chcp 65001 >nul
title AI 3D Mesh Generator
color 0B

echo.
echo  ================================================================
echo    AI 3D Mesh Generator  ^|  Python Backend
echo    http://127.0.0.1:8765
echo  ================================================================
echo.

cd /d "%~dp0"

:: Use venv Python if available, fall back to system Python
if exist ".venv\Scripts\python.exe" (
    set PYTHON="%~dp0.venv\Scripts\python.exe"
    echo  [OK] Using virtual environment Python
) else (
    set PYTHON=python
    echo  [WARN] .venv not found -- using system Python
    echo         Run setup.bat first for best results.
)
echo.

cd /d "%~dp0Backend"

:: Install dependencies if missing
%PYTHON% -c "import fastapi" >nul 2>&1
if %errorlevel% neq 0 (
    echo  [INFO] Dependencies missing -- running setup...
    echo.
    call "%~dp0setup.bat"
)

echo  [....] Starting backend server...
echo.
%PYTHON% main.py
echo.
pause
