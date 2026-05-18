# HOW_TO_RUN.md — NeuroVox v2

## Recommended Entrypoint

```bash
python app.py
```

Then open **http://localhost:5000** in your browser.

---

## Prerequisites

### 1. Python 3.11.x
```bash
# Check your version
python3 --version   # should be 3.11.x

# Install via pyenv (recommended)
pyenv install 3.11.9
pyenv local 3.11.9
```

### 2. ffmpeg (required — used for all audio conversion)
```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt-get install ffmpeg

# Verify
ffmpeg -version
ffprobe -version
```

---

## Setup (First Time)

### Option A — Automated (recommended)
```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate   # macOS/Linux

# Run the install script (handles numpy/TTS install order)
bash scripts/install.sh
```

### Option B — Manual
```bash
# 1. Create and activate venv
python3 -m venv venv
source venv/bin/activate

# 2. Upgrade pip
pip install --upgrade pip

# 3. Pin numpy FIRST (prevents TTS from pulling numpy 2.x)
pip install "numpy==1.26.4"

# 4. Install scipy
pip install "scipy>=1.11.4"

# 5. Install TTS without its deps (avoids numpy==1.22.0 conflict)
pip install "TTS==0.22.0" --no-deps

# 6. Install everything else
pip install -r requirements.txt
```

---

## Environment Variables (Optional)

```bash
# Copy the example file
cp .env.example .env

# Edit .env with your values
# Key variables:
#   ANTHROPIC_API_KEY  — enables LLM grammar correction (optional)
#   SEAMLESS_MODEL     — override SeamlessM4T model size (optional)
#   NEUROVOX_DEVICE    — force cuda/mps/cpu (optional, auto-detected)
#   COQUI_TOS_AGREED=1 — auto-accept Coqui TTS terms
```

To load `.env` automatically:
```bash
# Install python-dotenv
pip install python-dotenv

# Or export manually
export $(cat .env | grep -v '^#' | xargs)
```

---

## Running the App

### Development (Flask built-in server)
```bash
source venv/bin/activate
python app.py
```
Open: http://localhost:5000

### Production (Gunicorn + gevent — required for SSE streaming)
```bash
source venv/bin/activate
gunicorn \
  --bind 0.0.0.0:5000 \
  --workers 1 \
  --worker-class gevent \
  --worker-connections 10 \
  --timeout 0 \
  --keep-alive 65 \
  app:app
```

> **Why gevent?** The pipeline uses Server-Sent Events (SSE). Flask's built-in server handles SSE fine for development. In production, Gunicorn's default sync workers block on `queue.get()` and get killed by the worker timeout. Gevent workers are non-blocking and handle SSE correctly.

---

## Running as CLI (no web server)

```bash
source venv/bin/activate

# Basic usage
python neurovox_v2.py -i input.ogg -o output.wav

# Text-only (no TTS synthesis)
python neurovox_v2.py -i input.mp3 --text-only

# Skip LLM correction
python neurovox_v2.py -i input.wav --no-llm

# Custom parameters
python neurovox_v2.py -i input.ogg -o out.wav \
  --temperature 0.3 \
  --pitch-shift -2 \
  --repetition-penalty 5.0 \
  --pad-mode equal_ends
```

---

## Model Downloads (First Run)

On first run, two large models are downloaded automatically:

| Model | Size | Location |
|---|---|---|
| `facebook/hf-seamless-m4t-medium` | ~4.8 GB | `~/.cache/huggingface/` |
| `tts_models/multilingual/multi-dataset/xtts_v2` | ~1.8 GB | `~/.local/share/tts/` |

**First run will take 10–20 minutes** depending on your internet connection. Subsequent runs are fast (models are cached).

To use a smaller SeamlessM4T model (~1.3 GB):
```bash
export SEAMLESS_MODEL=facebook/hf-seamless-m4t-small
```

---

## Docker (Alternative)

If you prefer Docker:
```bash
# Build and run
docker compose up --build

# Run in background
docker compose up --build -d

# View logs
docker compose logs -f

# Stop
docker compose down
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: neurovox_v2` | Make sure you're running from the project root: `python app.py` |
| `ffmpeg: command not found` | Install ffmpeg: `brew install ffmpeg` |
| `TTS import error` | Reinstall: `pip install TTS==0.22.0 --no-deps` |
| `numpy version conflict` | Run: `pip install numpy==1.26.4 --force-reinstall` |
| Port 5000 in use | macOS AirPlay uses 5000. Run on a different port: `python app.py --port 5001` or set `FLASK_RUN_PORT=5001` |
| Model download fails | Check internet, retry. Models cache in `~/.cache/huggingface/` |
| Out of memory | Use the smaller model: `export SEAMLESS_MODEL=facebook/hf-seamless-m4t-small` |
| MPS errors on Apple Silicon | Force CPU: `export NEUROVOX_DEVICE=cpu` |

---

## Apple Silicon (M1/M2/M3/M4) Notes

- MPS (Metal GPU) is auto-detected and used when available
- If you encounter MPS-related errors, force CPU: `export NEUROVOX_DEVICE=cpu`
- CPU inference is slower but fully stable
- Expected processing time on M2 (CPU): ~2–4 min for a 1-minute audio clip

---

## Which File to Run

| File | Purpose | Run it? |
|---|---|---|
| `app.py` | **Flask web server — MAIN ENTRYPOINT** | ✅ Yes |
| `neurovox_v2.py` | AI pipeline engine + CLI tool | ✅ Yes (CLI only) |
| `templates/index.html` | Frontend — served by Flask | ❌ Don't run directly |
| `Dockerfile` | Docker build config | ❌ Only for Docker |
| `docker-compose.yml` | Docker orchestration | ❌ Only for Docker |
| `scripts/install.sh` | Dependency installer | ✅ Run once for setup |
