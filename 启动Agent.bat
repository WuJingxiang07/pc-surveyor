@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem API key: loaded from _keys.txt or DEEPSEEK_API_KEY by launch_agent.py
set "DEEPSEEK_BASE_URL=https://api.deepseek.com/v1"

set "PY=python"
python -c "import langchain" >nul 2>&1
if not errorlevel 1 goto :run

for %%p in (
    "%LOCALAPPDATA%\Programs\Python\Python39\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
) do (
    if exist %%p (
        %%p -c "import langchain" >nul 2>&1
        if not errorlevel 1 (
            set "PY=%%p"
            goto :run
        )
    )
)

echo [ERROR] Python with langchain not found
echo Please install: pip install -r requirements.txt
pause
exit /b 1

:run
%PY% launch_agent.py
pause
