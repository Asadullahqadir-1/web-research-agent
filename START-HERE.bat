@echo off
setlocal
title Web Research Agent test
cd /d "%~dp0"

echo.
echo  This asks the agent 12 questions and records every step in Sentry.
echo  Leave this window open. If it stops, double-click the file again: it goes on where it stopped.
echo.

set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo  Python 3.11 or newer is missing. Install it from https://www.python.org/downloads/
  echo  and tick "Add python.exe to PATH". Then open this file again.
  goto end
)

where ollama >nul 2>&1
if errorlevel 1 (
  echo  Ollama is missing. Install it from https://ollama.com/download
  echo  Then open this file again.
  goto end
)
ollama list >nul 2>&1
if errorlevel 1 (
  echo  Ollama is not running. Open Ollama from the Start menu, then open this file again.
  goto end
)

if not exist ".venv\Scripts\python.exe" (
  echo  Preparing Python. This is needed only once.
  %PY% -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed

ollama show local-ai >nul 2>&1
if errorlevel 1 (
  echo  Getting the free AI model. If you do not have it yet, this downloads about 3.3 GB, once.
  ollama create local-ai -f Modelfile
  if errorlevel 1 goto failed
)

".venv\Scripts\python.exe" setup_key.py
if errorlevel 1 goto end

set "NAME=%~1"
if not defined NAME set "NAME=before"
".venv\Scripts\python.exe" measure.py %NAME%
if errorlevel 1 goto end
echo.
echo  Finished. The results are in results\%NAME%.json
goto end

:failed
echo.
echo  That step did not work. The reason is in the lines above.

:end
echo.
pause
