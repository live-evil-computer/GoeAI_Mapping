@echo off
chcp 65001 >nul
echo ================================
echo  GeoAI Rice Mapping Server
echo ================================
echo.

cd /d "%~dp0backend"

echo Starting FastAPI server...
echo API docs: http://localhost:8000/api/docs
echo Frontend: http://localhost:8000/
echo.

"%~dp0venv\Scripts\python.exe" main.py

pause
