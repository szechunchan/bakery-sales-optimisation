#!/usr/bin/env bash
# We run this file from the top folder of your repository with: uv run bash run.sh
# Replace the lines below with the commands that run your pipeline.
#!/usr/bin/env bash
#!/usr/bin/env bash
set -euo pipefail

# --------------------------------------------------
# Resolve project root (directory containing run.sh)
# --------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

cd "$PROJECT_ROOT"

echo "======================================"
echo " Bakery Demand Forecasting Pipeline"
echo "======================================"
echo "Project directory: $PROJECT_ROOT"

# --------------------------------------------------
# Validate project structure
# --------------------------------------------------
if [[ ! -f "$PROJECT_ROOT/src/main.py" ]]; then
    echo "ERROR: src/main.py not found."
    exit 1
fi

if [[ ! -f "$PROJECT_ROOT/requirements.txt" ]]; then
    echo "ERROR: requirements.txt not found."
    exit 1
fi

if [[ ! -f "$PROJECT_ROOT/data/bakery.db" ]]; then
    echo "ERROR: data/bakery.db not found."
    exit 1
fi

# --------------------------------------------------
# Select Python interpreter
# Prefer project virtual environment if available
# --------------------------------------------------
if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && \
   [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python interpreter not found: $PYTHON_BIN"
    exit 1
fi

echo "Python interpreter: $PYTHON_BIN"

# --------------------------------------------------
# Configure Python module path
# --------------------------------------------------
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# --------------------------------------------------
# Execute pipeline
# --------------------------------------------------
echo "Starting pipeline..."

exec "$PYTHON_BIN" -m src.main \
    --db "$PROJECT_ROOT/data/bakery.db" \
    --output "$PROJECT_ROOT/submission.csv" \
    "$@"
