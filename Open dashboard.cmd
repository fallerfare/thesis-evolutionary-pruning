@echo off
setlocal
pushd "%~dp0" || exit /b 1
wsl.exe -d Ubuntu --exec python3 dashboard/server.py --open %*
if errorlevel 1 pause
popd
