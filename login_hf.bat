@echo off
title HuggingFace Login
color 0B
cd /d "%~dp0"
set PY="%~dp0.venv\Scripts\python.exe"

echo.
echo  HuggingFace Login — required for TripoSG (gated model)
echo  =====================================================================
echo.
echo  Before logging in, you MUST accept the TripoSG license:
echo    https://huggingface.co/VAST-AI/TripoSG
echo    (Click "Agree and access repository")
echo.
echo  Then create a READ token at:
echo    https://huggingface.co/settings/tokens
echo    (New token -> Type: Read -> copy the hf_... string)
echo.
echo  =====================================================================
echo.

%PY% -c "from huggingface_hub import login; login()"

echo.
if errorlevel 1 (
    echo  Login FAILED. Check your token and try again.
) else (
    echo  Login saved! You can now run start.bat.
)
echo.
pause
