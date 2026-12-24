@echo off
rem One-time setup on Windows: Python 3.12 in .venv + all packages. Needs Anaconda or Miniconda.
setlocal
cd /d "%~dp0"
set "CONDA="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
  if not defined CONDA if exist "%%~D\condabin\conda.bat" set "CONDA=%%~D\condabin\conda.bat"
)
if not defined CONDA (
  echo Anaconda or Miniconda was not found.
  exit /b 1
)
if exist ".venv\python.exe" goto packages
echo [1/2] Creating Python 3.12 environment in .venv
call "%CONDA%" create -y -p "%~dp0.venv" -c conda-forge --override-channels python=3.12 pip
if errorlevel 1 exit /b 1
:packages
set "PATH=%~dp0.venv;%~dp0.venv\Library\bin;%~dp0.venv\Scripts;%PATH%"
echo [2/2] Installing packages
".venv\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
".venv\python.exe" -m pip install -e .
if errorlevel 1 exit /b 1
echo.
echo SETUP DONE. Now run run_service.bat
