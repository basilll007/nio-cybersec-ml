#!/usr/bin/env bash
# One-command live demo (macOS / Linux / Git Bash): set up .venv if needed, precompute demo/artifacts once, start Streamlit.
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root

# Intel macOS has no PyTorch wheels after 2.2.2 -> use the matching pin set; everything else uses the project file.
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "x86_64" ]; then
  REQ=demo/requirements-intel-mac.txt
else
  REQ=requirements.txt
fi
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi

if [ ! -x "$PY" ]; then
  uv venv .venv --python 3.12
  if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
fi
if ! "$PY" -c "import torch, streamlit, plotly" >/dev/null 2>&1; then
  # project pins and demo extras resolved together, so torch/numpy/pyarrow cannot be upgraded by streamlit/plotly
  uv pip install --python "$PY" -r "$REQ" -r demo/requirements-demo.txt
fi
if [ ! -f demo/artifacts/bundle.pkl ]; then
  "$PY" demo/prepare.py      # one time, about 1 min; downloads the dataset on first use, then the app is offline
fi
exec "$PY" -m streamlit run demo/app.py --server.headless "${HEADLESS:-false}" --browser.gatherUsageStats false \
  --server.fileWatcherType none --server.address localhost --server.port "${PORT:-8501}"
