@echo off
setlocal
if defined Q4_PYTHON goto configured
if exist "%~dp0.venv\Scripts\python.exe" set "Q4_PYTHON=%~dp0.venv\Scripts\python.exe"
if defined Q4_PYTHON goto configured
if exist "%~dp0..\Strata\app\control\python\python.exe" set "Q4_PYTHON=%~dp0..\Strata\app\control\python\python.exe"
if defined Q4_PYTHON goto configured
python.exe -B -X utf8 %*
exit /b %errorlevel%
:configured
"%Q4_PYTHON%" -B -X utf8 %*
exit /b %errorlevel%
