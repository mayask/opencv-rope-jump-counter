#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD"

# Syntax check
venv/bin/python -c "import py_compile; py_compile.compile('src/detection/pose.py', doraise=True)" 2>&1
venv/bin/python -c "import py_compile; py_compile.compile('src/detection/jump.py', doraise=True)" 2>&1

echo "Syntax OK"
