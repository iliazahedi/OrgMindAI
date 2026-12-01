@echo off
setlocal
cd /d "%~dp0"
echo ===== OrgMind AI - setup =====
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10 or newer from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating the virtual environment ...
  python -m venv .venv
  if errorlevel 1 (
    echo Could not create .venv
    pause
    exit /b 1
  )
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo pip install failed. Check your internet connection and run setup.bat again.
  pause
  exit /b 1
)
if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo Created .env from .env.example - edit OLLAMA_MODEL if you use another model.
)
echo.
choice /m "Install the OCR packages too (scanned PDFs; needs Tesseract with Persian data)"
if not errorlevel 2 python -m pip install -r requirements-ocr.txt
echo.
python scripts\health.py
echo.
echo Setup finished. Start the program with run.bat
pause
