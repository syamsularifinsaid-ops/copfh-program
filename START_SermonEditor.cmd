@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"

if exist "%~dp0.venv\Scripts\python.exe" (
  set "SAE_PYTHON=%~dp0.venv\Scripts\python.exe"
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python 3.11-3.13 is required.
    pause
    exit /b 2
  )
  set "SAE_PYTHON=python"
)

"%SAE_PYTHON%" -m sermon_editor.cli doctor
if errorlevel 2 (
  echo.
  echo GPU/FFmpeg diagnostics are blocked. Use --allow-cpu only for explicit diagnostics.
  pause
  exit /b 2
)

if "%~1"=="" (
  "%SAE_PYTHON%" -m sermon_editor.cli gui
) else (
  "%SAE_PYTHON%" -m sermon_editor.cli gui "%~1"
)
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
