@echo off
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

set "PY=python"
where python >nul 2>&1
if errorlevel 1 (
    for %%p in (
        "%LOCALAPPDATA%\Programs\Python\Python39\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    ) do (
        if exist %%p set "PY=%%p"
    )
)

echo 正在运行 PC-Surveyor 启动诊断...
echo 输出会同时写入 doctor_report.txt
echo.
%PY% doctor.py > doctor_report.txt 2>&1
type doctor_report.txt
echo.
echo ────────────────────────────────────────────────
echo 诊断结束。报告已保存到：
echo   %CD%\doctor_report.txt
echo 把最后 10 行或整个文件发给 Claude 即可。
pause
