@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1
if not exist ".venv\Scripts\python.exe" (
    py -3.13 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" run_replication.py run
if errorlevel 1 goto failed
echo.
echo To compare, run: .venv\Scripts\python.exe run_replication.py check "OUTPUT_PATH"
popd
pause
exit /b 0

:failed
echo.
echo Replication failed. Check the messages above and the README file.
popd
pause
exit /b 1

