# KNOWN_ISSUES.md — NeuroVox v2

## Active Issues (Not Yet Fixed)

### KI-001: MPS stability with SeamlessM4T and XTTS v2
**Severity:** Medium  
**Status:** Known upstream limitation

Apple MPS (Metal Performance Shaders) is now auto-detected and used on Apple Silicon. However, MPS support in `transformers` and Coqui TTS is not fully stable as of 2025. You may encounter:
- `RuntimeError: MPS backend out of memory`
- Silent incorrect outputs from MPS kernels
- Occasional crashes during model inference

**Workaround:** Force CPU mode:
```bash
export NEUROVOX_DEVICE=cpu
```
CPU is slower but fully stable.

---

### KI-002: `noisereduce` not installed
**Severity:** Low (optional feature)  
**Status:** Not installed on this system

Voice cloning quality is slightly lower without noise reduction on the speaker reference audio.

**Fix:**
```bash
pip install noisereduce>=3.0.0
```

---

### KI-003: `anthropic` not installed / LLM correction disabled
**Severity:** Low (optional feature)  
**Status:** Not installed on this system

The LLM grammar correction step (Step 3 in CLI mode) is skipped. Raw SeamlessM4T translations may have minor grammar issues.

**Fix:**
```bash
pip install anthropic>=0.18.0
export ANTHROPIC_API_KEY=sk-ant-...
```

---

### KI-004: Port 5000 conflict on macOS
**Severity:** Low  
**Status:** macOS system issue

macOS Monterey and later use port 5000 for AirPlay Receiver. Running `python app.py` may fail with "Address already in use".

**Fix:**
```bash
# Option 1: Disable AirPlay Receiver in System Settings → General → AirDrop & Handoff

# Option 2: Run on a different port
python -c "
import app
app.app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)
"

# Option 3: Set environment variable
FLASK_RUN_PORT=5001 python app.py
```

---

### KI-005: In-memory job store — no persistence across restarts
**Severity:** Low  
**Status:** By design, but worth noting

Jobs are stored in a Python dict (`jobs = {}`). If the Flask server restarts, all job history is lost. Output files remain on disk but cannot be re-downloaded via the UI.

**Workaround:** Download output files before restarting the server.

**Future fix:** Use SQLite or Redis for job persistence.

---

### KI-006: No cleanup of old upload/output files
**Severity:** Low  
**Status:** By design

`uploads/` and `outputs/` grow indefinitely. There is no automatic cleanup of old job files.

**Workaround:** Periodically run:
```bash
rm uploads/* outputs/*
```

---

### KI-007: `transformers==4.45.2` must not be upgraded
**Severity:** Medium  
**Status:** Upstream bug in transformers 4.46+

SeamlessM4T tokenizer loading breaks in transformers 4.46+. The Dockerfile applies source-level patches to fix this in Docker. Locally, keeping 4.45.2 avoids the issue.

**Do not run:** `pip install --upgrade transformers`

---

### KI-008: Single-language support (Hindi → English only)
**Severity:** Informational  
**Status:** By design

The pipeline is hardcoded for Hindi → English:
- `TGT_LANG = "eng"` in neurovox_v2.py
- SeamlessM4T supports 100+ languages — extending this would require UI changes

---

### KI-009: No authentication or rate limiting
**Severity:** Medium (if deployed publicly)  
**Status:** By design for local use

The Flask app has no authentication, rate limiting, or file size validation beyond the 500MB MAX_CONTENT_LENGTH. Do not expose this to the public internet without adding auth.

---

## Resolved Issues

| ID | Issue | Fixed In |
|---|---|---|
| ERR-001 | `sys.path.insert(0, "/app")` in run_pipeline_job | app.py |
| ERR-002 | `sys.path.insert(0, "/app")` in download_yt | app.py |
| ERR-003 | Hardcoded `/app/models/` path | neurovox_v2.py |
| ERR-010 | No Apple MPS support | neurovox_v2.py |
| ERR-013 | Duplicate requirements.txt entries | requirements.txt |
| ERR-020 | Invalid Claude model ID | neurovox_v2.py |
| — | PyTorch 2.6 `weights_only=True` breaks TTS checkpoint loading | neurovox_v2.py (torch.load patch) |
| — | torchaudio 2.9+ removed audio backends, requires torchcodec | neurovox_v2.py (torchaudio.load patch) |
