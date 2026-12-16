@echo off
setlocal
cd /d "%~dp0"
set "GPU_HOME=%CD%\artifacts\dec12-weekly-gpu"
set "PY=%GPU_HOME%\env\Scripts\python.exe"
if not exist "%PY%" goto :missing
if not exist "%GPU_HOME%\temp" mkdir "%GPU_HOME%\temp"
set "TEMP=%GPU_HOME%\temp"
set "TMP=%TEMP%"
set "TORCH_HOME=%GPU_HOME%\cache"
set "CUDA_CACHE_PATH=%GPU_HOME%\cache"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
"%PY%" -B -m scripts.weekly_learning_ui
if errorlevel 1 goto :error
exit /b 0
:missing
echo Local GPU environment missing. See docs\WEEKLY_RANK_AND_LEARNING.md
:error
pause
exit /b 1
