@echo off
setlocal
if not "%AI4S_ROOT%"=="" (
    set "XDG_CACHE_HOME=%AI4S_ROOT%\cache\xdg"
    set "TORCH_HOME=%AI4S_ROOT%\cache\torch"
    set "HF_HOME=%AI4S_ROOT%\cache\huggingface"
    set "TEMP=%AI4S_ROOT%\tmp"
    set "TMP=%AI4S_ROOT%\tmp"
)
if exist "%AI4S_ROOT%\.venv\Scripts\python.exe" (
    set "MLIP_PY=%AI4S_ROOT%\.venv\Scripts\python.exe"
) else (
    set "MLIP_PY=python"
)
"%MLIP_PY%" "%~dp0g09_external_mace.py" %*
exit /b %errorlevel%
