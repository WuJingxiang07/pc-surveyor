@echo off
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

echo Starting PC-Surveyor interactive terminal...
echo Tip: drag a .las/.laz file onto this chat.bat to load it directly.
echo.

if /I "%~1"=="--plain" (
    python chat.py --plain
) else if /I "%~1"=="--color" (
    python chat.py --color
) else if not "%~1"=="" (
    python chat.py --data "%~1"
) else (
    python chat.py
)
pause
