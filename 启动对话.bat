@echo off
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

set "PY=python"
python -c "import langchain, yaml, prompt_toolkit" >nul 2>&1
if not errorlevel 1 goto :run

for %%p in (
    "%LOCALAPPDATA%\Programs\Python\Python39\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
) do (
    if exist %%p (
        %%p -c "import langchain, yaml, prompt_toolkit" >nul 2>&1
        if not errorlevel 1 (
            set "PY=%%p"
            goto :run
        )
    )
)

echo [ERROR] 找不到带 langchain / pyyaml / prompt_toolkit 的 Python。
echo 请先运行：
echo   python doctor.py
echo 或安装依赖：
echo   python -m pip install -r requirements.txt
pause
exit /b 1

:run
echo 正在启动 PC-Surveyor 交互终端...
echo 提示：可以把 .las / .laz 文件拖进终端，或直接拖到本 .bat 文件上。
echo.
if not "%~1"=="" (
    %PY% chat.py --data "%~1"
) else (
    %PY% chat.py
)
pause
