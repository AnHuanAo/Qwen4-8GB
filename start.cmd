@echo off
setlocal
cd /d "%~dp0"
call "%~dp0run-python.cmd" "pulse\app.py" %*
set "rc=%errorlevel%"
if not "%rc%"=="0" if "%~1"=="" pause
exit /b %rc%
