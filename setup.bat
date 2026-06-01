@echo off
chcp 65001 >nul
title AI 3D Mesh Generator -- Setup
color 0B
cd /d "%~dp0"

echo.
echo  ================================================================
echo    AI 3D Mesh Generator  ^|  First-time Setup
echo    Pipeline: SDXL-Turbo  --^>  rembg  --^>  TripoSG
echo  ================================================================
echo.

:: ================================================================
:: INTERNET
:: ================================================================
echo  [....] Checking internet...
ping -n 1 -w 3000 8.8.8.8 >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] No internet connection.
    echo          Connect to the internet and re-run setup.bat.
    echo.
    pause & exit /b 1
)
echo  [OK]   Internet OK

:: ================================================================
:: DISK SPACE  (~25 GB needed for models + packages)
:: Uses PowerShell exit code -- batch "if LSS" overflows on >2 GB numbers
:: ================================================================
powershell -NoProfile -Command "exit [int]((Get-PSDrive ($env:SystemDrive[0])).Free -lt 25GB)" >nul 2>&1
if errorlevel 1 (
    echo  [WARN] Low disk space -- setup needs ~25 GB free.
) else (
    echo  [OK]   Disk space OK
)

:: ================================================================
:: GIT
:: ================================================================
git --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Git not found.
    echo          Install from: https://git-scm.com/download/win
    echo          Choose "Git from the command line and also from 3rd-party software".
    echo.
    pause & exit /b 1
)
echo  [OK]   Git found

:: ================================================================
:: .NET 8 SDK  (frontend only -- backend works without it)
:: ================================================================
dotnet --version >nul 2>&1
if errorlevel 1 (
    echo  [WARN] .NET not installed. Get SDK 8+: https://dotnet.microsoft.com/download/dotnet/8.0
    goto :dotnet_done
)
for /f "tokens=1 delims=." %%v in ('dotnet --version 2^>nul') do (
    if %%v GEQ 8 (
        for /f %%f in ('dotnet --version 2^>nul') do echo  [OK]   .NET SDK %%f found
        goto :dotnet_done
    )
    echo  [WARN] .NET %%v SDK is too old. The frontend needs SDK 8+: https://dotnet.microsoft.com/download/dotnet/8.0
)
:dotnet_done

echo.

:: ================================================================
:: PYTHON 3.10 / 3.11 / 3.12
:: 3.13+ has no pre-built wheels for torch / onnxruntime -- not supported
:: ================================================================
set CREATE_PY=

py -3.11 --version >nul 2>&1 && ( set "CREATE_PY=py -3.11" & goto :found_py )
py -3.12 --version >nul 2>&1 && ( set "CREATE_PY=py -3.12" & goto :found_py )
py -3.10 --version >nul 2>&1 && ( set "CREATE_PY=py -3.10" & goto :found_py )

if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" ( set CREATE_PY="%LOCALAPPDATA%\Programs\Python\Python311\python.exe" & goto :found_py )
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" ( set CREATE_PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe" & goto :found_py )
if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" ( set CREATE_PY="%LOCALAPPDATA%\Programs\Python\Python310\python.exe" & goto :found_py )

if exist "C:\Python311\python.exe" ( set CREATE_PY="C:\Python311\python.exe" & goto :found_py )
if exist "C:\Python312\python.exe" ( set CREATE_PY="C:\Python312\python.exe" & goto :found_py )
if exist "C:\Python310\python.exe" ( set CREATE_PY="C:\Python310\python.exe" & goto :found_py )

if exist "%ProgramFiles%\Python311\python.exe" ( set CREATE_PY="%ProgramFiles%\Python311\python.exe" & goto :found_py )
if exist "%ProgramFiles%\Python312\python.exe" ( set CREATE_PY="%ProgramFiles%\Python312\python.exe" & goto :found_py )
if exist "%ProgramFiles%\Python310\python.exe" ( set CREATE_PY="%ProgramFiles%\Python310\python.exe" & goto :found_py )

for %%d in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do (
    if exist "%%~d\python.exe" (
        "%%~d\python.exe" -c "import sys;exit(0 if sys.version_info[:2] in [(3,10),(3,11),(3,12)] else 1)" >nul 2>&1
        if not errorlevel 1 ( set CREATE_PY="%%~d\python.exe" & goto :found_py )
    )
)

echo  [ERROR] Python 3.10, 3.11, or 3.12 not found.
echo          3.13+ will NOT work -- no pre-built ML wheels exist for it.
echo          Install 3.11: https://www.python.org/downloads/release/python-31110/
echo          Check "Add python.exe to PATH" during install.
echo.
pause & exit /b 1

:found_py
echo  [1/6] Python:    %CREATE_PY%

:: ================================================================
:: CUDA DETECTION
:: ================================================================
set TORCH_URL=https://download.pytorch.org/whl/cpu
set CUDA_LABEL=CPU-only

nvidia-smi >nul 2>&1
if errorlevel 1 goto :gpu_done

%CREATE_PY% -c "import subprocess,re;r=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=10);m=re.search('CUDA Version: (\\d+)\\.(\\d+)',r.stdout);ma,mi=(int(m[1]),int(m[2])) if m else (0,0);w='cu128' if(ma>12 or(ma==12 and mi>=8)) else 'cu124' if(ma==12 and mi>=4) else 'cu121' if ma>=12 else 'cu118' if(ma==11 and mi>=8) else 'cpu';print(w,str(ma)+'.'+str(mi))" >"%~dp0.cv.tmp" 2>nul

set _CV=
set /p _CV=<"%~dp0.cv.tmp"
del "%~dp0.cv.tmp" 2>nul

for /f "tokens=1,2" %%a in ("%_CV%") do ( set _WHEEL=%%a & set _VER=%%b )
if not defined _WHEEL set _WHEEL=cpu

if not "%_WHEEL%"=="cpu" (
    set "TORCH_URL=https://download.pytorch.org/whl/%_WHEEL%"
    set "CUDA_LABEL=CUDA %_VER% (wheel: %_WHEEL%)"
)

:gpu_done
echo  [2/6] GPU:       %CUDA_LABEL%

:: ================================================================
:: VIRTUAL ENVIRONMENT
:: ================================================================
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys;v=sys.version_info;exit(0 if v.major==3 and 10<=v.minor<=12 else 1)" >nul 2>&1
    if errorlevel 1 (
        echo  [3/6] Venv:      Wrong Python version -- rebuilding...
        rmdir /s /q ".venv"
    ) else (
        echo  [3/6] Venv:      Already exists -- OK
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo  [3/6] Venv:      Creating...
    %CREATE_PY% -m venv ".venv"
    if errorlevel 1 (
        echo  [ERROR] Could not create virtual environment.
        echo          Try: %CREATE_PY% -m ensurepip
        echo.
        pause & exit /b 1
    )
)

set PY="%~dp0.venv\Scripts\python.exe"
%PY% -m pip install --upgrade pip setuptools wheel --quiet

:: ================================================================
:: PYTORCH
:: ================================================================
%PY% -c "import torch" >nul 2>&1
if not errorlevel 1 (
    echo  [4/6] PyTorch:   Already installed -- skipping
    goto :torch_done
)
echo  [4/6] PyTorch:   Installing (%CUDA_LABEL%)...
echo         First run downloads ~2.5 GB -- this may take a few minutes.
%PY% -m pip install torch torchvision --index-url %TORCH_URL% --quiet
if errorlevel 1 (
    echo  [ERROR] PyTorch install failed.
    echo          Check your connection. Behind a proxy? Set HTTPS_PROXY=http://host:port first.
    echo.
    pause & exit /b 1
)
:torch_done

:: ================================================================
:: REQUIREMENTS
:: ================================================================
%PY% -c "import fastapi,diffusers,rembg,trimesh,ddgs" >nul 2>&1
if not errorlevel 1 (
    echo  [5/6] Deps:      Already installed -- skipping
    goto :deps_done
)
echo  [5/6] Deps:      Installing requirements.txt...
%PY% -m pip install -r "%~dp0Backend\requirements.txt" --quiet
if errorlevel 1 (
    echo  [ERROR] requirements.txt install failed.
    echo          Network errors are common -- just re-run setup.bat.
    echo.
    pause & exit /b 1
)
:deps_done

:: ================================================================
:: TRIPOSG
:: ================================================================
if not exist "%~dp0Backend\TripoSG\.git" (
    echo  [6/6] TripoSG:   Cloning...
    git clone https://github.com/VAST-AI-Research/TripoSG.git "%~dp0Backend\TripoSG"
    if errorlevel 1 (
        echo  [ERROR] git clone failed. Check your connection and that github.com is reachable.
        echo.
        pause & exit /b 1
    )
) else (
    echo  [6/6] TripoSG:   Already cloned -- pulling latest...
    pushd "%~dp0Backend\TripoSG"
    git pull --quiet
    popd
)

if exist "%~dp0Backend\TripoSG\requirements.txt" (
    echo         Filtering incompatible packages (numpy, diso)...
    %PY% -c "import sys;lines=open(sys.argv[1]).readlines();open(sys.argv[2],'w').writelines(l for l in lines if not any(l.strip().lower().startswith(p) for p in ['numpy','diso']))" "%~dp0Backend\TripoSG\requirements.txt" "%~dp0Backend\TripoSG\req_filtered.txt"
    %PY% -m pip install "numpy>=2.3.0,<3" --quiet
    %PY% -m pip install -r "%~dp0Backend\TripoSG\req_filtered.txt" --quiet --upgrade-strategy only-if-needed --no-build-isolation
    del "%~dp0Backend\TripoSG\req_filtered.txt"
    echo         Applying patches...
    %PY% "%~dp0Backend\patch_triposg.py"
)

:: ================================================================
:: VERIFY
:: ================================================================
echo.
echo  ----------------------------------------------------------------
echo   Verification
echo  ----------------------------------------------------------------
%PY% -c "import torch;g=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A';print('  torch      ',torch.__version__,'| GPU:',g)"
%PY% -c "import diffusers;print('  diffusers  ',diffusers.__version__)"  2>nul || echo   diffusers    MISSING -- re-run setup.bat
%PY% -c "import rembg;print('  rembg       OK')"                         2>nul || echo   rembg        MISSING -- re-run setup.bat
%PY% -c "import trimesh;print('  trimesh     OK')"                       2>nul || echo   trimesh      MISSING -- re-run setup.bat
%PY% -c "import ddgs;print('  ddgs        OK')"                          2>nul || echo   ddgs         MISSING -- re-run setup.bat
%PY% -c "import fastapi;print('  fastapi     OK')"                       2>nul || echo   fastapi      MISSING -- re-run setup.bat
if exist "%~dp0Backend\TripoSG\triposg" ( echo   TripoSG      OK ) else ( echo   TripoSG      MISSING -- check git output above )

:: ================================================================
:: DONE
:: ================================================================
echo.
echo  ================================================================
echo   Setup complete!
echo.
echo   Next steps:
echo.
echo   1. start.bat      -- launch the Python backend
echo.
echo   2. launch.bat     -- launch the UI
echo.
echo   First run downloads ~11 GB of model weights:
echo     SDXL-Turbo  ~6.7 GB  /  TripoSG  ~4.5 GB  /  u2net  ~0.2 GB
echo.
echo  ================================================================
echo.
pause
