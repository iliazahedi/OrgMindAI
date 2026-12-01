@echo off
setlocal
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
python -m pip install -r requirements-api.txt
echo API docs will be at http://127.0.0.1:8000/docs
python -m uvicorn orgmind.api:app --host 127.0.0.1 --port 8000
pause
