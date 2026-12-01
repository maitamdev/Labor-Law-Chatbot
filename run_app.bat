@echo off
setlocal
if not defined PYTHONPYCACHEPREFIX if not defined PYTHONDONTWRITEBYTECODE set "PYTHONDONTWRITEBYTECODE=1"
chcp 65001 > nul
title VietLabor AI - Khoi Chay Ung Dung
cd /d "%~dp0"

echo ========================================================
echo        VIETLABOR AI - TRO LY PHAP LUAT LAO DONG
echo ========================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Khong tim thay moi truong ao .venv!
    echo Vui long tao moi truong ao: python -m venv .venv
    pause
    exit /b 1
)

echo Dang khoi chay Ollama va giao dien Streamlit tren localhost...
echo Dia chi truy cap: http://localhost:8501
echo.
if exist "%LOCALAPPDATA%\VietLaborAI\neo4j-demo\demo-user.xml" (
    powershell.exe -NoProfile -File "%~dp0scripts\start_local_graph_demo.ps1"
) else (
    ".venv\Scripts\python.exe" -m app.main
)

pause
