#!/usr/bin/env bash
# GeoFinder installer for macOS and Linux.
set -euo pipefail
cd "$(dirname "$0")"

PY=""
for v in python3.13 python3.12 python3.11 python3.14 python3; do
  if command -v "$v" >/dev/null 2>&1 && "$v" -c 'import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,14) else 1)'; then
    PY="$v"; break
  fi
done
if [ -z "$PY" ]; then
  echo "[X] Python 3.11-3.13 not found. macOS: brew install python@3.13 | Ubuntu: sudo apt install python3.12-venv" >&2
  exit 1
fi
echo "Using $($PY --version)"

[ -x .venv/bin/python ] || "$PY" -m venv .venv
VPY=.venv/bin/python
"$VPY" -m pip install --upgrade pip

if [ "$(uname)" = "Darwin" ]; then
  "$VPY" -m pip install torch torchvision            # Apple-silicon builds include GPU (MPS) support
elif command -v nvidia-smi >/dev/null 2>&1; then
  "$VPY" -m pip install torch torchvision            # PyPI Linux builds include CUDA
else
  "$VPY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    || "$VPY" -m pip install torch torchvision
fi

"$VPY" -m pip install -r requirements.txt
"$VPY" -m geofinder.download
echo
echo "Done! Start it with:  ./run.sh"
