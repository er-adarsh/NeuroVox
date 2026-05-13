#!/usr/bin/env bash
# NeuroVox v2 — macOS / Linux install script
# Usage: bash scripts/install.sh
#
# This script installs all dependencies in the correct order to avoid
# numpy version conflicts with TTS 0.22.0.

set -e

echo "============================================================"
echo "  NeuroVox v2 — Dependency Installer"
echo "============================================================"

# ── Check Python version ──────────────────────────────────────────
PYTHON=$(python3 --version 2>&1)
echo "  Python: $PYTHON"
if ! python3 -c "import sys; assert sys.version_info >= (3,10), 'Python 3.10+ required'" 2>/dev/null; then
    echo "❌ Python 3.10 or higher is required."
    exit 1
fi

# ── Check ffmpeg ──────────────────────────────────────────────────
if ! command -v ffmpeg &>/dev/null; then
    echo ""
    echo "❌ ffmpeg is not installed."
    echo "   macOS:  brew install ffmpeg"
    echo "   Ubuntu: sudo apt-get install ffmpeg"
    exit 1
fi
echo "  ffmpeg: $(ffmpeg -version 2>&1 | head -1)"

echo ""
echo "Step 1/5: Upgrading pip..."
pip install --upgrade pip

echo ""
echo "Step 2/5: Installing numpy (pinned to 1.26.4 to avoid TTS breakage)..."
pip install "numpy==1.26.4"

echo ""
echo "Step 3/5: Installing scipy..."
pip install "scipy>=1.11.4"

echo ""
echo "Step 4/5: Installing TTS==0.22.0 without deps (avoids numpy==1.22.0 conflict)..."
pip install "TTS==0.22.0" --no-deps

echo ""
echo "Step 5/5: Installing remaining dependencies..."
pip install -r requirements.txt

echo ""
echo "============================================================"
echo "  Optional: install noisereduce for better voice cloning"
echo "    pip install noisereduce>=3.0.0"
echo ""
echo "  Optional: install anthropic for LLM grammar correction"
echo "    pip install anthropic>=0.18.0"
echo "    Then set ANTHROPIC_API_KEY in your .env file"
echo "============================================================"

echo ""
echo "✅ Installation complete!"
echo ""
echo "To run the app:"
echo "  python app.py"
echo ""
echo "Then open: http://localhost:5000"
