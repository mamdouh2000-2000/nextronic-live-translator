#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

# Keep PipeWire / Bluetooth default audio session alive on Raspberry Pi!
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

python3 pi_translator_server.py "$@"
