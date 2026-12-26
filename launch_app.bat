@echo off
title MonumentLens AI 2.0 - Production Application Launcher
color 0A
echo ======================================================================
echo    MONUMENTLENS AI 2.0: HIGH-FIDELITY TRIMODAL HERITAGE INTELLIGENCE
echo              Vidyashilp University - MML Final Project
echo ======================================================================
echo.

set WORKSPACE_ROOT=C:\Users\Admin\MML
set V2_DIR=%WORKSPACE_ROOT%\MonumentLens_AI_V2
set PYTHONPATH=%V2_DIR%;%WORKSPACE_ROOT%
set PATH=C:\Users\Admin\nodejs;%PATH%

cd /d "%V2_DIR%"

echo [1/4] Checking Python Environment & Dependencies...
python -c "import torch, transformers, fastapi, uvicorn, PIL, edge_tts, librosa; print('  - Core ML and Web Frameworks: OK (PyTorch', torch.__version__, 'CUDA:', torch.cuda.is_available(), ')')"
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Required Python packages are missing.
    pause
    exit /b 1
)

echo [2/4] Checking Model Checkpoints...
if not exist "%V2_DIR%\outputs\models\monument_classifier\deep_mlp_best.pth" (
    echo   - Warning: deep_mlp_best.pth not found in primary path, using fallback.
) else (
    echo   - Deep MLP Classifier Checkpoint: OK
)
if exist "%V2_DIR%\outputs\models\pixel_acgan\generator_64x64.pth" (
    echo   - Pixel AC-GAN 64x64 Generator Checkpoint: OK
)
if exist "%V2_DIR%\outputs\embeddings\historical_passage_embeddings.npy" (
    echo   - Historical Passage Embeddings & Corpus: OK
)

echo [3/4] Verifying Production Frontend Build...
if not exist "%V2_DIR%\frontend\dist\index.html" (
    echo   - Frontend dist not found. Building React application...
    cd "%V2_DIR%\frontend"
    call npm run build
    cd "%V2_DIR%"
) else (
    echo   - React Production Build: OK (frontend/dist/index.html)
)

echo [4/4] Starting Unified FastAPI Production Server on http://127.0.0.1:8000...
echo.
echo Application will open automatically in your default browser.
echo Press Ctrl+C in this terminal window to stop the server.
echo ======================================================================
echo.

start "" "http://127.0.0.1:8000"

python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
pause
