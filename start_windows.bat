@echo off
rem Sets up everything on the first run, then opens the dashboard.
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% -c "import sys; sys.exit(sys.version_info < (3, 10))"
if errorlevel 1 (
  echo Please install Python 3.12 from https://www.python.org/downloads/ and try again.
  pause
  exit /b 1
)
if not exist .venv\ready (
  echo First start: installing libraries. This takes a few minutes.
  %PY% -m venv .venv || goto failed
  .venv\Scripts\python -m pip install -q --upgrade pip || goto failed
  .venv\Scripts\python -m pip install -q -r requirements.txt || goto failed
  .venv\Scripts\python run_all.py --fast || goto failed
  echo ok> .venv\ready
)
.venv\Scripts\python -m streamlit run app\dashboard.py
pause
exit /b 0
:failed
echo Setup failed. Please read the message above.
pause
exit /b 1
