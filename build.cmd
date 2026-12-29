@echo off
setlocal
cd /d "%~dp0"
call "%~dp0run-python.cmd" "engine\build.py" %*
exit /b %errorlevel%
