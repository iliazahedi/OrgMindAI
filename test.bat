@echo off
setlocal
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
python -m pip install -r requirements-api.txt httpx
python -m unittest discover -s tests
pause
