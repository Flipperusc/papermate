@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv312\Scripts\python.exe" (
    echo PaperMate requires the Python 3.12 environment from README.md.
    popd
    pause
    exit /b 1
)
title PaperMate - Temporary offline preview
echo Starting PaperMate. Preview files are cleared on normal exit. Use Ctrl+C to stop.
".venv312\Scripts\python.exe" scripts\run_local.py --preview --open
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
