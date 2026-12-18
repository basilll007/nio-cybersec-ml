@echo off
rem One-command live demo (Windows): set up .venv if needed, precompute demo\artifacts once, start Streamlit.
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
  uv venv .venv --python 3.12 || goto :fail
)
"%PY%" -c "import torch, streamlit, plotly" >nul 2>&1
if errorlevel 1 (
  rem project pins and demo extras resolved together, so torch/numpy/pyarrow cannot be upgraded by streamlit/plotly
  uv pip install --python "%PY%" -r requirements.txt -r demo\requirements-demo.txt || goto :fail
)
if not exist "demo\artifacts\bundle.pkl" (
  "%PY%" demo\prepare.py || goto :fail
)
if "%PORT%"=="" set "PORT=8501"
"%PY%" -m streamlit run demo\app.py --server.headless false --browser.gatherUsageStats false --server.fileWatcherType none --server.address localhost --server.port %PORT%
goto :eof

:fail
echo.
echo Demo setup failed. See the message above.
exit /b 1
