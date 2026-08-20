@echo off
REM Double-click launcher: prefers the built .exe, falls back to Python.
cd /d "%~dp0"

if exist "dist\EmotionRecognition\EmotionRecognition.exe" (
  start "" "dist\EmotionRecognition\EmotionRecognition.exe"
  exit /b 0
)

where python >nul 2>&1
if %errorlevel%==0 (
  python webcam_app.py
  exit /b %errorlevel%
)

echo Could not find EmotionRecognition.exe or Python.
echo Run:  python build_exe.py
pause
