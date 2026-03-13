@echo off
title EyeNav
color 0A

:: Activate virtual environment and run
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    python main.py
) else (
    echo [ERROR] Virtual environment not found.
    echo Please run setup.bat first.
    pause
)
