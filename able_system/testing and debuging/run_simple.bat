@echo off
title Able System - Simple Launcher
color 0A

echo ========================================
echo    Able - Sign Language Communication
echo ========================================
echo.

REM Activate virtual environment if it exists
if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
    echo.
)

echo Starting Able System...
echo.
echo Open your browser at: http://127.0.0.1:5000
echo.
echo Press CTRL+C to stop the server
echo.
echo ========================================
echo.

REM This will keep the window open no matter what
python app.py

REM Pause will keep the window open after the server stops
echo.
echo ========================================
echo Server has stopped.
echo ========================================
pause