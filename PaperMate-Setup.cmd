@echo off
setlocal
pushd "%~dp0" || exit /b 1
title PaperMate - Reader setup
py -3.12 -I -c "import sys" >nul 2>&1
if not errorlevel 1 goto launcher
python -I -c "import sys;sys.exit(sys.version_info[:2] != (3,12))" >nul 2>&1
if not errorlevel 1 goto standard
echo Python 3.12 is required. Install Python 3.12 ^(64-bit^) and run setup again.
set "result=1"
goto done

:launcher
py -3.12 -I -X utf8 scripts\setup_reader.py
goto result

:standard
python -I -X utf8 scripts\setup_reader.py

:result
set "result=%errorlevel%"

:done
popd
if /i not "%~1"=="--no-pause" pause
exit /b %result%
