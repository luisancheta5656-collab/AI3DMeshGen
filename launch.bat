@echo off
chcp 65001 >nul
title AI 3D Mesh Generator
color 0B

echo.
echo  ================================================================
echo    AI 3D Mesh Generator  ^|  Launcher
echo  ================================================================
echo.

cd /d "%~dp0Frontend\AI3DMeshGen"

echo  [....] Starting frontend and backend...
echo.
dotnet run
