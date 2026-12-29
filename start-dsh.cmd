@echo off
setlocal
cd /d "%~dp0"
call "%~dp0start.cmd" --port 8080
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
exit /b %rc%
