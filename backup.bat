@echo off
setlocal
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
python scripts\backup.py create
pause
