#!/bin/bash
# Sets up everything on the first run, then opens the dashboard.
# Run in Terminal, inside the project folder:  bash start_mac.command
cd "$(dirname "$0")" || exit 1
PY=""
for p in python3.13 python3.12 python3.11 python3.14 python3.10 python3; do
  if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PY="$p"; break; fi
done
if [ -z "$PY" ]; then echo "Please install Python 3.12 from https://www.python.org/downloads/ and try again."; exit 1; fi
if [ ! -f .venv/ready ]; then
  echo "First start with $($PY --version): installing libraries. This takes a few minutes."
  "$PY" -m venv .venv && .venv/bin/python -m pip install -q --upgrade pip \
    && .venv/bin/python -m pip install -q -r requirements.txt \
    && .venv/bin/python run_all.py --fast && touch .venv/ready \
    || { echo "Setup failed. Please read the message above."; exit 1; }
fi
.venv/bin/python -m streamlit run app/dashboard.py
