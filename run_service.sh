#!/usr/bin/env bash
# macOS / Linux: installs everything on the first run, then starts the service and opens its page.
# Stop with Ctrl+C. Another port: PORT=8010 ./run_service.sh
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8000}"

if [ ! -f .venv/.ready ]; then
  if [ ! -x .venv/bin/python ]; then
    PY="$(command -v python3.13 || command -v python3.12 || true)"
    [ -n "$PY" ] || { echo "Python 3.12 or 3.13 is needed (brew install python@3.12)."; exit 1; }
    echo "[1/2] Creating .venv with $("$PY" --version)"
    "$PY" -m venv .venv
  fi
  echo "[2/2] Installing packages (a few minutes, only once)"
  .venv/bin/python -m pip install -q -r requirements.txt
  .venv/bin/python -m pip install -q -e .
  touch .venv/.ready
fi

# LightGBM needs the OpenMP runtime. macOS has none, scikit-learn brings its own copy.
if [ "$(uname)" = Darwin ]; then
  OMP="$(.venv/bin/python -c 'import importlib.util as u, pathlib; print(pathlib.Path(u.find_spec("sklearn").origin).parent / ".dylibs")')"
  export DYLD_LIBRARY_PATH="$OMP${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi

if curl -s -o /dev/null "http://localhost:$PORT"; then
  echo "Port $PORT is busy. Stop the other program or run: PORT=8010 ./run_service.sh"
  exit 1
fi
if [ -z "${NO_BROWSER:-}" ]; then
  ( until curl -s -o /dev/null "http://localhost:$PORT/health"; do sleep 1; done
    open "http://localhost:$PORT" 2>/dev/null || xdg-open "http://localhost:$PORT" 2>/dev/null || true ) &
fi
echo "Page: http://localhost:$PORT   API docs: http://localhost:$PORT/docs"
exec .venv/bin/python -m uvicorn sla.api.main:app --port "$PORT"
