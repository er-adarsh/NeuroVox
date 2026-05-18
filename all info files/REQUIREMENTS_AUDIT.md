# REQUIREMENTS_AUDIT.md — NeuroVox v2

## Current System State (macOS, Python 3.11.9)

| Package | Required | Installed | Status |
|---|---|---|---|
| numpy | ==1.26.4 | 1.26.4 | ✅ OK |
| scipy | >=1.11.4 | 1.17.1 | ✅ OK (was over-pinned to 1.11.4) |
| torch | >=2.1.0 | 2.11.0 | ✅ OK |
| torchaudio | >=2.1.0 | 2.11.0 | ✅ OK |
| transformers | ==4.45.2 | 4.45.2 | ✅ OK (must not upgrade) |
| tokenizers | ==0.20.3 | — | ⚠️ Check |
| sentencepiece | >=0.2.0 | 0.2.0 | ✅ OK |
| tiktoken | >=0.5.0 | 0.7.0 | ✅ OK |
| huggingface-hub | >=0.23.0,<1.0 | — | ⚠️ Check |
| safetensors | >=0.4.1 | — | ⚠️ Check |
| soundfile | >=0.12.0 | 0.13.1 | ✅ OK |
| librosa | >=0.10.0 | 0.10.0 | ✅ OK |
| TTS | ==0.22.0 | 0.22.0 | ✅ OK |
| flask | >=2.0.1 | 3.1.3 | ✅ OK |
| yt-dlp | >=2024.1.0 | 2026.3.17 | ✅ OK |
| noisereduce | >=3.0.0 | NOT INSTALLED | ⚠️ Optional, missing |
| anthropic | >=0.18.0 | NOT INSTALLED | ⚠️ Optional, missing |
| gunicorn | >=21.0.0 | — | ⚠️ Needed for production |
| gevent | >=23.0.0 | — | ⚠️ Needed for production SSE |

---

## Critical Version Constraints

### numpy==1.26.4 — DO NOT UPGRADE
- TTS 0.22.0 and gruut 2.2.3 break with numpy 2.x
- This pin must be installed BEFORE TTS

### transformers==4.45.2 — DO NOT UPGRADE
- transformers 4.46+ breaks SeamlessM4T tokenizer loading
- The Dockerfile applies source patches to fix this in Docker
- Locally, keeping 4.45.2 avoids the issue entirely

### TTS==0.22.0 — install with --no-deps
- TTS metadata declares `numpy==1.22.0` as a dependency
- Installing with `--no-deps` bypasses this and uses the already-installed numpy 1.26.4
- All actual TTS runtime deps are listed separately in requirements.txt

### scipy — relaxed from 1.11.4
- Original pin was a Docker-era constraint for Python 3.10
- Python 3.11.9 with numpy 1.26.4 works fine with scipy 1.17.1
- New pin: `>=1.11.4` (no upper bound)

---

## Install Commands for Missing Optional Packages

```bash
# Noise reduction (improves voice cloning quality)
pip install noisereduce>=3.0.0

# LLM grammar correction (requires ANTHROPIC_API_KEY)
pip install anthropic>=0.18.0

# Production server (required for SSE streaming in production)
pip install gunicorn>=21.0.0 gevent>=23.0.0
```

---

## PyTorch Installation Notes

The correct PyTorch install command depends on your hardware:

```bash
# macOS Apple Silicon (M1/M2/M3/M4) — MPS support built-in
pip install torch torchaudio

# macOS Intel
pip install torch torchaudio

# Linux CPU only
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Linux CUDA 12.1
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

See https://pytorch.org/get-started/locally/ for the full matrix.

---

## Why TTS Needs Special Treatment

Coqui TTS 0.22.0 was published with a `numpy==1.22.0` dependency in its metadata. This is a mistake in the package — TTS 0.22.0 actually works fine with numpy 1.26.4. The workaround is:

```bash
pip install TTS==0.22.0 --no-deps
```

This installs TTS without resolving its declared dependencies. The actual runtime dependencies (trainer, coqpit, gruut, etc.) are then installed separately via requirements.txt.
