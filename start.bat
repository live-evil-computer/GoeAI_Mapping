@echo off
cd /d "d:\trae\geoai\summer-project\backend"
set HTTPS_PROXY=http://127.0.0.1:1099
set HTTP_PROXY=http://127.0.0.1:1099
set NO_PROXY=localhost,127.0.0.1
..\venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000
pause
