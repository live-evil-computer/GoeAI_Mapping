@echo off
chcp 65001 >nul
title GeoAI Rice Mapping - Server
cd /d "d:\Agent_Trae\GeoAI_rice_mapping\backend"

:: Clean up stale PID file
if exist "..\server.pid" del /f "..\server.pid" >nul 2>&1

echo =============================================
echo  GeoAI Rice Mapping - Starting server...
echo =============================================
echo.
echo  Open: http://127.0.0.1:8000
echo  Stop:  run stop.bat
echo.
echo [Press Ctrl+C to stop]
echo =============================================
echo.

call ..\venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000 --log-level warning

pause
