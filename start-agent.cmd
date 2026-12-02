@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "agent_python=python"
if exist ".venv\Scripts\python.exe" set "agent_python=.venv\Scripts\python.exe"
if not defined COFFEE_NAVIGATION_ENABLED set "COFFEE_NAVIGATION_ENABLED=false"
set "agent_mode=--teleop"
if /i "%~1"=="--check" set "agent_mode=--check"
if not "%~1"=="" if /i not "%~1"=="--check" (
    echo Usage: start-agent.cmd [--check] 1>&2
    exit /b 2
)
"%agent_python%" -m starbucks_agent.app --config config/default.yaml %agent_mode%
set "agent_rc=%errorlevel%"
popd
exit /b %agent_rc%
