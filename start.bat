@echo off
chcp 65001 >nul
title GeoAI Rice Mapping - Server
set "ROOT=%~dp0"
cd /d "%ROOT%backend"

if not exist "%ROOT%venv\Scripts\uvicorn.exe" (
    echo [ERROR] 未找到虚拟环境 venv，请先在项目根目录执行：
    echo     python -m venv venv
    echo     venv\Scripts\pip install -r backend\requirements.txt
    pause
    exit /b 1
)

if exist "%ROOT%server.pid" del /f "%ROOT%server.pid" >nul 2>&1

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

call "%ROOT%venv\Scripts\uvicorn.exe" main:app --host 127.0.0.1 --port 8000 --log-level warning

pause
