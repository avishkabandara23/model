@echo off
setlocal EnableDelayedExpansion
title MerlinAI - Self-Healing Local GPU Server
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

set CRASH_COUNT=0
set MERLINAI_SUPERVISED=1
set OWNAI_SUPERVISED=1
if not defined MERLINAI_OLLAMA_MODEL set MERLINAI_OLLAMA_MODEL=qwen3:4b
if not defined MERLINAI_OLLAMA_CODE_MODEL set MERLINAI_OLLAMA_CODE_MODEL=qwen2.5-coder:3b

:server_loop
echo ============================================================
echo   MerlinAI Local Self-Healing ^& Self-Upgrading GPU Server
echo   Open in browser: http://127.0.0.1:8000
echo   100%% Local GPU Brain - No Gemini or ChatGPT APIs
echo ============================================================
echo.

".venv\Scripts\python.exe" server.py
set EXIT_CODE=%ERRORLEVEL%

if "%EXIT_CODE%"=="0" (
    echo.
    echo [INFO] MerlinAI shut down cleanly.
    goto end_script
)

if "%EXIT_CODE%"=="42" (
    echo.
    echo [SELF-UPGRADE] Reloading MerlinAI server with newly upgraded codebase...
    set CRASH_COUNT=0
    timeout /t 1 /nobreak >nul
    goto server_loop
)

set /a CRASH_COUNT+=1
if !CRASH_COUNT! LEQ 2 (
    echo.
    echo [SELF-HEAL] Unexpected exit ^(code %EXIT_CODE%^). Running automatic emergency self-healer...
    ".venv\Scripts\python.exe" -m ai_engine.self_improver --emergency-heal
    echo [SELF-HEAL] Recovery complete. Relaunching server ^(attempt !CRASH_COUNT! of 2^)...
    timeout /t 2 /nobreak >nul
    goto server_loop
)

echo.
echo [ERROR] Server exited repeatedly ^(code %EXIT_CODE%^). Stopping auto-restart supervisor.

:end_script
pause
