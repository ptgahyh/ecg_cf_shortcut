@echo off
rem Shared setup: go to the project folder and activate the virtual environment.
cd /d "%~dp0.."
if not exist ".venv\Scripts\activate.bat" (
  echo [!] Chua cai dat moi truong. Hay chay 0_CAI_DAT.bat truoc.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
set PYTHONUNBUFFERED=1
