#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "  NEXTRONIC LIVE TRANSLATOR v3 — Raspberry Pi Installer"
echo "============================================================"

# Ensure PortAudio & build tools are available
if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo apt-get install -y python3-venv python3-pip libportaudio2 portaudio19-dev g++ || true
fi

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Compile optional C++17 16-Band Audio DSP Accelerator
bash build_cpp.sh || true

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    cp .env.example .env
fi

echo ""
echo "[OK] Installation completed!"
echo "Next: check .env (GITHUB_REPO / TELEGRAM_BOT_TOKEN) and run: bash run_pi.sh"
