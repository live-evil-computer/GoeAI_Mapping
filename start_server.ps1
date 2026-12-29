$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location (Join-Path $Root 'backend')
& (Join-Path $Root 'venv\Scripts\python.exe') main.py
