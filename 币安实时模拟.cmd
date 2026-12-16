@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
if not exist "scripts\spot_demo_ui.py" goto :error
python -I -B -c "import tkinter; from websockets.sync.client import connect" >nul 2>&1
if errorlevel 1 goto :missing
rem Keep the terminal independent of the window and system tray.
python -I -B -c "import pathlib,subprocess,sys; w=pathlib.Path(sys.executable).with_name('pythonw.exe'); subprocess.Popen([str(w) if w.is_file() else sys.executable,'-X','utf8','-E','-s','-B','-m','scripts.spot_demo_ui'],creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)"
if errorlevel 1 goto :error
exit /b 0
:missing
echo Local CPython with Tk and websockets is required. See requirements-spot-demo.txt.
:error
echo See docs\BINANCE_SPOT_DEMO.md
pause
exit /b 1
