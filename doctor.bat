@echo off
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

echo Running PC-Surveyor doctor...
echo Output is also written to doctor_report.txt
echo.
python doctor.py > doctor_report.txt 2>&1
type doctor_report.txt
echo.
echo ------------------------------------------------
echo Report saved to: %CD%\doctor_report.txt
echo Send the last 10 lines to Claude.
pause
