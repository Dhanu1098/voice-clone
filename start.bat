@echo off
chcp 65001 >nul 2>&1
title Voice Clone - Chatterbox TTS
echo ================================
echo   Voice Clone Server
echo   Port: 8808
echo ================================
echo.
echo Opening http://localhost:8808 ...
start http://localhost:8808
echo.
cd /d "%~dp0backend"
"C:\Users\Dhanu\AppData\Local\Programs\Python\Python311\python.exe" -X utf8 main.py
echo.
echo Server stopped. Press any key to exit...
pause >nul
