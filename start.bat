@echo off
cd /d "%~dp0"
where py >nul 2>nul && (py serve.py) || (python serve.py)
if errorlevel 1 echo Python was not found or the app could not start. Install Python from https://www.python.org/downloads/ and try again.
pause
