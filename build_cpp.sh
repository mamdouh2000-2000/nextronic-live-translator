#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if command -v g++ >/dev/null 2>&1; then
    echo "[C++ DSP] Compiling dsp_accel.cpp -> libnextronic_dsp.so ..."
    g++ -O3 -shared -fPIC dsp_accel.cpp -o libnextronic_dsp.so -lm
    echo "[OK] C++17 Audio DSP Accelerator ready!"
else
    echo "[INFO] g++ not installed — pure NumPy DSP fallback will be used automatically."
fi
