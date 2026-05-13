# PROJECT_ANALYSIS.md — NeuroVox v2

## Overview

**NeuroVox** is a Hindi → English voice dubbing web application. It takes Hindi audio or video input, transcribes and translates it using Meta's SeamlessM4T model, then re-synthesises the English speech using XTTS v2 (Coqui TTS) with zero-shot voice cloning — preserving the original speaker's voice and matching the original audio duration.

---

## Project Type

**Web Application (Flask API + Browser UI)**
- Backend: Python / Flask
- Frontend: Single-page HTML/CSS/JS (no framework)
- Communication: REST API + Server-Sent Events (SSE) for real-time pipeline progress
- Deployment target: Docker (Linux), but also runnable natively on macOS

---

## File-by-File Breakdown

### `app.py` — THE REAL ENTRYPOINT (Flask web server)
- Starts the Flask web server on port 5000
- Manages in-memory job store (`jobs` dict, `job_queues` dict)
- Spawns background threads per job via `run_pipeline_job()`
- Routes:
  - `GET /` → serves `templates/index.html`
  - `POST /upload` → accepts audio/video file, starts pipeline job
  - `POST /download_yt` → accepts YouTube URL, downloads via yt-dlp, starts pipeline
  - `GET /stream/<job_id>` → SSE stream of pipeline progress events
  - `GET /download/<job_id>` → returns dubbed WAV file
  - `GET /video/<job_id>` → streams original video with HTTP range support
  - `GET /status/<job_id>` → JSON job status
- **Contains one hardcoded Linux path**: `sys.path.insert(0, "/app")` inside `run_pipeline_job()` — this is the primary macOS breakage point

### `neurovox_v2.py` — CORE PROCESSING ENGINE (also a CLI tool)
- All AI/audio processing logic lives here
- Has its own `if __name__ == "__main__"` block → can also be run as a CLI tool
- Key functions:
  - `convert_to_wav()` — FFmpeg: any format → mono 16kHz WAV
  - `chunk_audio()` — splits long audio into ~10s chunks for translation
  - `transcribe_and_translate()` — runs SeamlessM4T (or UnitY on-device model) on each chunk
  - `fix_translation_with_llm()` — optional Claude Haiku grammar correction
  - `extract_speaker_reference()` — extracts 15s of median-energy speech for voice cloning
  - `synthesize_xtts()` — XTTS v2 synthesis with 3-pass duration enforcement + pitch shift
  - `download_youtube()` — yt-dlp YouTube download
  - `run_pipeline()` — CLI pipeline orchestrator
- Device detection: `"cuda" if torch.cuda.is_available() else "cpu"` — no MPS support yet
- Contains one hardcoded Docker path: `Path("/app/models/unity_on_device.ptl")` in `UNITY_MODEL_PATHS`

### `templates/index.html` — FRONTEND (1451 lines)
- Single-page app with 3 tabs: Upload Audio, Record, Video Dub
- Pure HTML/CSS/JS — no external JS framework
- Communicates with Flask backend via fetch() and EventSource (SSE)
- Real-time pipeline step visualisation
- Handles YouTube URL detection, video player with dubbed audio sync
- All paths are relative (`/upload`, `/stream/`, `/download/`, `/video/`) — no hardcoded hosts

### `requirements.txt` — DEPENDENCY MANIFEST
- Partially correct but has issues:
  - `TTS==0.22.0` is commented out (must be installed separately)
  - `scipy==1.11.4` is pinned but system has `1.17.1` (incompatible pin)
  - `torch>=2.1.0` is too loose — system has `2.11.0` which has torchaudio API changes
  - `pandas>=1.4,<2.0` conflicts with newer environments
  - Many TTS runtime deps are listed but install order is not enforced
  - Duplicate `flask>=2.0.1` entry
  - Duplicate `tiktoken` and `sentencepiece` entries

### `Dockerfile` — LINUX CONTAINER BUILD
- Python 3.10-slim base (project uses 3.11.9 locally — mismatch)
- Installs ffmpeg, libsndfile, build tools
- Applies two source-level patches to `transformers` tokenizer files
- Applies a `torch.load` patch to TTS for PyTorch 2.6 compatibility
- Downloads NLTK data at build time
- Uses Gunicorn + gevent workers for SSE streaming
- **Not needed for local macOS development**

### `docker-compose.yml` — CONTAINER ORCHESTRATION
- Single service `neurovox`
- Mounts `./uploads`, `./outputs`, `./models` as volumes
- Passes `ANTHROPIC_API_KEY`, `SEAMLESS_MODEL`, `HF_HOME` env vars
- Memory limit: 10GB, shared memory: 2GB
- **Not needed for local macOS development**

### `README.md` — DOCKER-ONLY SETUP GUIDE
- Only covers Docker workflow
- No native macOS setup instructions
- No venv setup, no pip install instructions for local dev

### Loose audio/video files in root
- `HIN_M_AbhishekS.mp3.mpeg`, `adarsh2.mpeg`, `fem.mpeg`, `sujata.mpeg` — test input files
- `input.ogg`, `parthinp.ogg` — more test inputs
- These are **not part of the application** — they are developer test files left in root

### `uploads/` directory
- Contains 9 `.ogg` files with UUID-style names — leftover job uploads from previous runs
- Safe to delete if disk space is needed

### `outputs/` directory
- Presumably contains processed output WAV files from previous runs

### `venv/` directory
- Local Python virtual environment — should NOT be committed to version control
- Contains Python 3.11.9

---

## Application Flow

```
User Browser
    │
    ├─ Upload file / Record / YouTube URL
    │
    ▼
Flask app.py (port 5000)
    │
    ├─ POST /upload or /download_yt
    │   └─ Creates job_id, saves file, spawns background thread
    │
    ├─ GET /stream/<job_id>  ← SSE connection (real-time progress)
    │
    └─ Background Thread: run_pipeline_job()
           │
           ├─ Step 1: neurovox_v2.convert_to_wav()     [FFmpeg]
           ├─ Step 2: neurovox_v2.transcribe_and_translate()  [SeamlessM4T]
           ├─ Step 3: (speaker ref extraction — part of step 4)
           ├─ Step 4: neurovox_v2.synthesize_xtts()    [XTTS v2 + FFmpeg]
           └─ Step 5: pitch shift + finalise            [FFmpeg]
```

---

## Model Dependencies

| Model | Size | Source | Purpose |
|---|---|---|---|
| `facebook/hf-seamless-m4t-medium` | ~4.8 GB | HuggingFace | Hindi→English STT+translation |
| `tts_models/multilingual/multi-dataset/xtts_v2` | ~1.8 GB | Coqui TTS | English TTS with voice cloning |
| `unity_on_device.ptl` | optional | manual | Faster on-device translation (TorchScript) |

Models are downloaded automatically on first use and cached in `~/.cache/huggingface/` and `~/.local/share/tts/`.

---

## Dead / Experimental / Obsolete Files

| File | Status | Reason |
|---|---|---|
| `HIN_M_AbhishekS.mp3.mpeg` | Test file | Developer test input, not part of app |
| `adarsh2.mpeg` | Test file | Developer test input |
| `fem.mpeg` | Test file | Developer test input |
| `sujata.mpeg` | Test file | Developer test input |
| `input.ogg` | Test file | Developer test input |
| `parthinp.ogg` | Test file | Developer test input |
| `uploads/*.ogg` | Stale data | Leftover job uploads |
| `venv/` | Local env | Should not be in repo |

---

## Architecture Summary

```
neurovox/
├── app.py              ← Flask web server (ENTRYPOINT)
├── neurovox_v2.py      ← AI pipeline engine (also CLI-capable)
├── templates/
│   └── index.html      ← Single-page frontend
├── uploads/            ← Temp storage for uploaded files
├── outputs/            ← Processed dubbed audio output
├── requirements.txt    ← Dependency list (needs fixes)
├── Dockerfile          ← Linux/Docker build (not needed locally)
├── docker-compose.yml  ← Docker orchestration (not needed locally)
└── README.md           ← Docker-only docs (needs macOS section)
```
