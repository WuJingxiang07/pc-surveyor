@echo off
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PCS_PLAIN=1"
cd /d "%~dp0"

echo Starting PC-Surveyor (plain mode, no colors)...
echo Tip: drag a .las/.laz file onto this file to load it.
echo.

if not "%~1"=="" (
    python chat.py --plain --data "%~1"
) else (
    python chat.py --plain
)
pause
