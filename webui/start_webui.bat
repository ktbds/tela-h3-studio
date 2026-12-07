@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0\.."

if "%TELA_WEBUI_PORT%"=="" set TELA_WEBUI_PORT=7860
if "%TELA_WEBUI_HOST%"=="" set TELA_WEBUI_HOST=127.0.0.1

echo ========================================================
echo   Tela MiniMax-H3 Studio (er_sde + FP16 VAE + Two-Pass)
echo   URL: http://%TELA_WEBUI_HOST%:%TELA_WEBUI_PORT%
echo   Tip: Set TELA_MODELS to point to your ComfyUI/models dir
echo ========================================================

start "" http://%TELA_WEBUI_HOST%:%TELA_WEBUI_PORT%
python "%~dp0server.py"
pause
