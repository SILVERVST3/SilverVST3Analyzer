@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r "Python\requirements.txt"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import numpy; print('NumPy', numpy.__version__)"
if errorlevel 1 goto failed
echo Setup complete. Reopen Silver VST3 Analyzer.
pause
exit /b 0
:failed
echo Setup failed. Install Python 3.11 x64 from python.org, including the Python launcher, then retry.
pause
exit /b 1
