@echo off
title Able System - Debug Mode
color 0C

echo ========================================
echo    Able System - Debug Mode
echo ========================================
echo.

REM Activate virtual environment
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

echo Current directory: %CD%
echo.
echo Python path:
where python
echo.
echo Checking files...
if exist "app.py" (echo [OK] app.py found) else (echo [MISSING] app.py)
if exist "speech_to_text.py" (echo [OK] speech_to_text.py found) else (echo [MISSING] speech_to_text.py)
if exist "text_to_speech.py" (echo [OK] text_to_speech.py found) else (echo [MISSING] text_to_speech.py)
if exist "sign_detection.py" (echo [OK] sign_detection.py found) else (echo [MISSING] sign_detection.py)
if exist "text_to_sign.py" (echo [OK] text_to_sign.py found) else (echo [MISSING] text_to_sign.py)
if exist "index.html" (echo [OK] index.html found) else (echo [MISSING] index.html)
if exist "style.css" (echo [OK] style.css found) else (echo [MISSING] style.css)
echo.

echo ========================================
echo Starting Flask server...
echo ========================================
echo.

REM Run with Python unbuffered to see all output
python -u app.py

echo.
echo ========================================
echo Server has stopped with exit code: %ERRORLEVEL%
echo ========================================
echo.
echo Press any key to close this window...
pause >nul