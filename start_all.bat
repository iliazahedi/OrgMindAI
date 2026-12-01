@echo off
setlocal
cd /d "%~dp0"
rem Opens the three programs in their own windows: web interface, admin panel, Telegram bot.
start "OrgMind - web" cmd /k run.bat
start "OrgMind - admin panel" cmd /k admin.bat
start "OrgMind - Telegram bot" cmd /k bot.bat
