@echo off
title EyeNav Setup
color 0A

echo ============================================
echo        EyeNav - Automated Setup Script
echo ============================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [OK] Python found:
python --version
echo.

:: Create virtual environment if it doesn't exist
if not exist "venv" (
    echo [1/4] Creating virtual environment...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created.
) else (
    echo [1/4] Virtual environment already exists, skipping.
)
echo.

:: Activate virtual environment
echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat
echo [OK] Virtual environment activated.
echo.

:: Install requirements
echo [3/4] Installing dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)
echo [OK] All dependencies installed.
echo.

:: Download face landmarker model if not present
if not exist "face_landmarker.task" (
    echo [4/4] Downloading Face Landmarker model (~4 MB)...
    curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
    if %errorlevel% neq 0 (
        echo [WARNING] curl failed. Trying with Python...
        python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', 'face_landmarker.task'); print('Downloaded successfully')"
        if %errorlevel% neq 0 (
            echo [ERROR] Failed to download model. Please download manually:
            echo https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
            pause
            exit /b 1
        )
    )
    echo [OK] Model downloaded.
) else (
    echo [4/4] Face Landmarker model already exists, skipping.
)
echo.

echo ============================================
echo          Setup Complete!
echo ============================================
echo.
echo To run EyeNav:
echo   1. Double-click  run.bat
echo   OR
echo   2. Run in terminal:
echo      venv\Scripts\activate
echo      python main.py
echo.
pause
