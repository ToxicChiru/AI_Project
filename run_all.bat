@echo off
title Driver Drowsiness and Distraction Detection - All-In-One Launcher
color 0B
cd /d "%~dp0"

echo ==============================================================================
echo        SENTINEL DRIVE™ — IN-CABIN DRIVER MONITORING SYSTEM (DMS)
echo        Autonomous Biometric Vigilance & Off-Road Distraction Telematics
echo ==============================================================================
echo.
echo [*] Launching EVERYTHING at once:
echo     1. Backend Flask Server (http://localhost:5000)
echo     2. Web Cockpit Dashboard (Opening default browser...)
echo     3. Desktop OpenCV HUD Camera Window
echo.
echo [*] Starting pipeline, please wait a moment...
echo.

python run_all.py

echo.
echo ==============================================================================
echo [!] Application terminated. Press any key to exit.
pause >nul
