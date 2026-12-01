@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
if not exist ".env" copy ".env.example" ".env" >nul
call ".venv\Scripts\activate.bat"
python -c "import streamlit" >nul 2>nul
if errorlevel 1 (
  echo Some packages are missing in .venv - installing them now ...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo pip install failed. Check your internet connection.
    pause
    exit /b 1
  )
)
rem Streamlit asks for an e-mail address on its first run; this answers it once.
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
  > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)
python -m streamlit run orgmind\dashboard.py
pause
