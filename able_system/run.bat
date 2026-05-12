@echo off
title Able System Launcher
color 0A

echo ========================================
echo    👐 Able System
echo ========================================
echo.

REM Check if Python exists
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed!
    echo.
    pause
    exit /b 1
)

echo [OK] Python found!
python --version
echo.

REM Upgrade pip and install setuptools (required for whisper)
echo [INFO] Upgrading pip and installing setuptools...
python -m pip install --upgrade pip setuptools wheel
echo.

REM Install required packages
echo [INFO] Installing required packages...
echo This may take 5-10 minutes (only first time).
echo.

pip install -r requirements.txt

if errorlevel 1 (
    echo [ERROR] Installation failed.
    echo Attempting to install packages one by one...
    pip install opencv-python mediapipe numpy flask flask-sqlalchemy openai-whisper gtts
)

echo.
echo [OK] Setup complete!
echo.

REM Create data directory if missing
if not exist "data\signs" mkdir data\signs 2>nul

echo ========================================
echo    Starting Able System...
echo ========================================
echo.
echo Open your browser at: http://127.0.0.1:5000
echo Press CTRL+C to stop the server
echo ========================================
echo.

python app.py

echo.
echo ========================================
echo Server has stopped.
echo ========================================
pause