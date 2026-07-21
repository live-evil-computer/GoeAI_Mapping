@echo off
chcp 65001 >nul
title GeoAI Rice Mapping - Stop Server
setlocal enabledelayedexpansion

set "PID_FILE=%~dp0server.pid"
echo =============================================
echo  Stopping server...
echo =============================================

:: Strategy 1: PID file (fastest)
if exist "%PID_FILE%" (
    set /p PID=<"%PID_FILE%"
    echo [PID file] Found PID: %PID%
    taskkill /PID !PID! /F >nul 2>&1
    if !errorlevel! equ 0 (
        echo [OK] Server stopped
        del /f "%PID_FILE%" >nul 2>&1
        echo =============================================
        pause
        exit /b 0
    ) else (
        echo [Info] PID !PID! no longer exists
        del /f "%PID_FILE%" >nul 2>&1
    )
)

:: Strategy 2: Port scan (fallback)
echo [Port scan] Looking for process on port 8000...
set "FOUND_PID="
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr LISTENING') do (
    set "FOUND_PID=%%a"
)

if defined FOUND_PID (
    echo [Port scan] Found PID: !FOUND_PID!
    taskkill /PID !FOUND_PID! /F >nul 2>&1
    if !errorlevel! equ 0 (
        echo [OK] Server stopped
        if exist "%PID_FILE%" del /f "%PID_FILE%" >nul 2>&1
    ) else (
        echo [FAILED] Could not stop process
    )
) else (
    echo [Info] No server running on port 8000
)

echo.
echo =============================================
pause
