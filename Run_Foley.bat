@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_foley.py %*
) else (
    py -3.11 run_foley.py %*
)
set "result=%errorlevel%"
if not "%result%"=="0" echo Check Python 3.11 and the setup instructions in README.md.
if "%~1"=="" pause
exit /b %result%
