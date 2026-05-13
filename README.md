# NeuroVox — Docker Setup Guide

## What you need
- Docker Desktop (Windows/Mac/Linux) — https://www.docker.com/products/docker-desktop
- 8GB+ RAM recommended
- 10GB+ free disk space (models download on first run)

---

## Quick Start

### 1. Folder structure
Make sure your folder looks like this:
```
neurovox/
├── Dockerfile
├── docker-compose.yml
├── app.py
├── neurovox_v2.py
├── requirements.txt
└── templates/
    └── index.html
```

### 2. (Optional) Set your Anthropic API key
Create a `.env` file next to docker-compose.yml:
```
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxx
```
Without this, the LLM grammar correction step is skipped automatically.

### 3. Build and run
```bash
# Build the image (first time takes 10-15 minutes — downloads models)
docker compose up --build

# Or run in background
docker compose up --build -d
```

### 4. Open the app
Open your browser and go to:
```
http://localhost:5000
```

---

## Usage
1. Drag and drop (or click to select) any Hindi audio/video file
2. Toggle options:
   - **LLM Grammar Fix** — auto-corrects translation (needs API key)
   - **Silence Padding Mode** — how to fill duration gaps
3. Click **Process Audio**
4. Watch the pipeline steps animate in real time
5. See the extracted English translation text
6. Click **Save Audio File** to download the dubbed output

---

## Stopping
```bash
docker compose down
```

## Rebuilding after code changes
```bash
docker compose up --build
```

## Viewing logs
```bash
docker compose logs -f
```

---

## Notes
- **First run is slow** — SeamlessM4T (~3GB) and YourTTS (~200MB) download automatically
- **Subsequent runs are fast** — models are cached in Docker layer
- **CPU only** — GPU support requires NVIDIA Docker runtime (see below)
- Output files are saved in `./outputs/` folder on your machine

## GPU Support (optional, NVIDIA only)
Install NVIDIA Container Toolkit, then add to docker-compose.yml:
```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```
And change torch install in Dockerfile to CUDA variant.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Port 5000 already in use | Change `"5000:5000"` to `"5001:5000"` in docker-compose.yml |
| Out of memory | Increase Docker Desktop memory limit in Settings → Resources |
| Model download fails | Check internet connection, retry `docker compose up` |
| Processing stuck | Check logs: `docker compose logs -f` |
