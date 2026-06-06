@echo off
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
)
if not exist .env (
  copy .env.example .env >nul
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
pause
