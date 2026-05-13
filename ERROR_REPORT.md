# ERROR_REPORT.md — NeuroVox v2

## Severity Legend
- 🔴 CRITICAL — will cause immediate crash or failure to run
- 🟠 HIGH — will cause failure in specific code paths
- 🟡 MEDIUM — degrades functionality or causes warnings
- 🟢 LOW — cosmetic, minor, or informational

---

## 🔴 CRITICAL ERRORS

### ERR-001: Hardcoded Linux path in `app.py` — `sys.path.insert(0, "/app")`

**File:** `app.py`, line ~55 (inside `run_pipeline_job()`)
```python
sys.path.insert(0, "/app")
import neurovox_v2 as nv
```
**Problem:** `/app` is the Docker container working directory. On macOS this path does not exist. The `sys.path.insert` is also completely unnecessary — `neurovox_v2.py` is in the same directory as `app.py` and Python already has the current directory on `sys.path`.

**Impact:** `ModuleNotFoundError: No module named 'neurovox_v2'` when running outside Docker.

**Fix:** Remove the `sys.path.insert(0, "/app")` line. Import `neurovox_v2` at the top of the file instead of inside the function.

---

### ERR-002: Hardcoded Linux path in `app.py` — `sys.path.insert(0, "/app")` in `download_yt()`

**File:** `app.py`, line ~105 (inside `download_yt()`)
```python
sys.path.insert(0, "/app")
import neurovox_v2 as nv
```
**Problem:** Same as ERR-001. The import is repeated inside a second route handler.

**Fix:** Same as ERR-001 — move import to module top level.

---

### ERR-003: Hardcoded Docker path in `neurovox_v2.py` — `UNITY_MODEL_PATHS`

**File:** `neurovox_v2.py`, line 66
```python
Path("/app/models/unity_on_device.ptl"),
```
**Problem:** `/app/models/` only exists inside the Docker container. On macOS this path will never resolve. The UnitY model is optional, so this won't crash the app — but it will silently fail to find the model even if the user has placed it elsewhere.

**Impact:** UnitY on-device model is never found on macOS even if present. Falls back to SeamlessM4T (which is fine, but the path is wrong).

**Fix:** Replace with a `BASE_DIR`-relative path or an environment variable.

---

## 🟠 HIGH ERRORS

### ERR-004: `scipy` version pin conflict

**File:** `requirements.txt`, line 10
```
scipy==1.11.4
```
**Problem:** The system has `scipy==1.17.1` installed. The pin `1.11.4` is a Docker-era pin meant to match `numpy==1.26.4` on Python 3.10. On Python 3.11.9 with numpy 1.26.4, scipy 1.17.1 works correctly. Attempting to install `requirements.txt` as-is will either downgrade scipy (breaking other packages) or fail with a conflict.

**Fix:** Relax to `scipy>=1.11.4,<2.0` or remove the pin entirely.

---

### ERR-005: `torch` version mismatch — `torchaudio` API changes

**File:** `requirements.txt`, line 17
```
torch>=2.1.0
torchaudio>=2.1.0
```
**Problem:** System has `torch==2.11.0` and `torchaudio==2.11.0`. The `torchaudio.transforms` API used in `neurovox_v2.py` (`T.Resample`) is stable across these versions, so this is not a crash — but the loose `>=2.1.0` pin means a fresh install could pull any version. The Dockerfile pins to `torch==2.1.0` (CPU) which contradicts the requirements.txt.

**Fix:** Document the tested version range. For macOS with Apple Silicon, torch 2.x with MPS is preferred.

---

### ERR-006: `noisereduce` not installed

**File:** `requirements.txt` lists it; system does not have it.
```
noisereduce>=3.0.0
```
**Problem:** `noisereduce` is listed as "optional but recommended" in comments. It is not installed on this system. The code handles this gracefully with `NOISEREDUCE_AVAILABLE = False`, but voice cloning quality will be lower without it.

**Impact:** Speaker reference denoising is skipped. Voice cloning may have more background noise artifacts.

**Fix:** `pip install noisereduce>=3.0.0`

---

### ERR-007: `anthropic` not installed

**File:** `requirements.txt` lists it; system does not have it.
```
anthropic>=0.18.0
```
**Problem:** The LLM grammar correction step is skipped when `anthropic` is not installed. The code handles this gracefully. However, the model name in the code (`claude-haiku-4-5-20251001`) is a non-standard model ID that may not exist in the Anthropic API.

**Impact:** LLM correction step is always skipped. Translation quality may be lower.

**Fix:** `pip install anthropic>=0.18.0` and set `ANTHROPIC_API_KEY` env var.

---

### ERR-008: `TTS==0.22.0` install instruction is commented out in `requirements.txt`

**File:** `requirements.txt`, line ~40
```
# TTS==0.22.0  ← install separately: pip install TTS==0.22.0 --no-deps
```
**Problem:** A new developer running `pip install -r requirements.txt` will NOT install TTS. The comment explains why (numpy pin conflict) but a new developer won't know to run the separate command.

**Fix:** Add TTS to a separate `requirements-tts.txt` or add a setup script that handles the install order.

---

### ERR-009: `pandas>=1.4,<2.0` conflicts with modern environments

**File:** `requirements.txt`
```
pandas>=1.4,<2.0
```
**Problem:** This pin was needed for TTS 0.22.0's internal use of pandas. On Python 3.11 with modern pip, this may conflict with other packages that require pandas 2.x. The system may already have pandas 2.x.

**Fix:** Check if TTS 0.22.0 actually uses pandas at runtime. If not, remove the pin.

---

## 🟡 MEDIUM ERRORS

### ERR-010: `DEVICE` does not use Apple MPS

**File:** `neurovox_v2.py`, line 60
```python
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
```
**Problem:** On Apple Silicon Macs, `torch.backends.mps.is_available()` returns `True`. MPS (Metal Performance Shaders) provides GPU acceleration on M1/M2/M3/M4 chips. The current code always falls back to CPU on macOS, which is significantly slower for model inference.

**Impact:** SeamlessM4T and XTTS v2 run on CPU instead of Apple GPU. Processing is 3–5× slower than it could be.

**Note:** MPS support for SeamlessM4T and XTTS v2 is not fully stable as of 2025. CPU is safer but slower. This is a known limitation.

**Fix (optional):** Add MPS detection with a fallback:
```python
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
```

---

### ERR-011: `transformers` deprecation warning on import

**File:** `neurovox_v2.py` (triggered on import)
```
FutureWarning: transformers.deepspeed module is deprecated and will be removed in a future version.
```
**Problem:** `transformers==4.45.2` emits a FutureWarning about the deepspeed module on every import. This is cosmetic but noisy in logs.

**Fix:** Add `import warnings; warnings.filterwarnings("ignore", category=FutureWarning)` or upgrade transformers (but see ERR-012).

---

### ERR-012: `transformers` version is pinned to avoid a known tokenizer bug

**File:** `requirements.txt` and `Dockerfile`
```
transformers==4.45.2
```
**Problem:** The Dockerfile comment explains: "4.46+ breaks SeamlessM4T with tiktoken/SentencePiece conflict". The Dockerfile applies two source-level patches to fix this. These patches are NOT applied in the local macOS environment. However, since the system already has `transformers==4.45.2`, this is not currently a problem — but upgrading transformers will break SeamlessM4T loading.

**Fix:** Keep `transformers==4.45.2` pinned. Document this constraint clearly.

---

### ERR-013: `requirements.txt` has duplicate entries

**File:** `requirements.txt`
- `flask>=2.0.1` appears twice (lines ~50 and ~70)
- `tiktoken>=0.5.0` appears twice
- `sentencepiece>=0.2.0` appears twice

**Fix:** Deduplicate.

---

### ERR-014: `.python-version` says `3.11.9` but Dockerfile uses `python:3.10-slim`

**Files:** `.python-version` (3.11.9) vs `Dockerfile` (python:3.10-slim)
**Problem:** The local environment uses Python 3.11.9 but the Docker image uses Python 3.10. This means the Docker build applies patches to `/usr/local/lib/python3.10/...` paths. If someone builds Docker with Python 3.11, the patches will fail silently.

**Fix:** Align Dockerfile to use `python:3.11-slim` or document the intentional version split.

---

### ERR-015: `venv/` directory should not be in the project root

**Problem:** The `venv/` directory is present in the workspace root. It should be in `.gitignore` and not committed to version control. It also makes the project tree confusing.

**Fix:** Add `venv/` to `.gitignore`.

---

## 🟢 LOW / INFORMATIONAL

### ERR-016: Test audio files in project root

Files: `HIN_M_AbhishekS.mp3.mpeg`, `adarsh2.mpeg`, `fem.mpeg`, `sujata.mpeg`, `input.ogg`, `parthinp.ogg`

These are developer test files left in the project root. They are not part of the application. They should be moved to a `test_inputs/` directory or removed.

---

### ERR-017: Stale upload files

`uploads/` contains 9 `.ogg` files from previous runs. These are safe to delete.

---

### ERR-018: No `.gitignore` file

The project has no `.gitignore`. This means `venv/`, `uploads/`, `outputs/`, `__pycache__/`, and `.env` files could be accidentally committed.

---

### ERR-019: `requirements.txt` install order is not enforced

The comment says "Install order matters — always install numpy first" but `pip install -r requirements.txt` does not guarantee order. This can cause numpy 2.x to be installed before the pin takes effect.

**Fix:** Use a setup script or split into ordered requirements files.

---

### ERR-020: Claude model ID may be incorrect

**File:** `neurovox_v2.py`, line ~340
```python
model="claude-haiku-4-5-20251001",
```
**Problem:** This model ID (`claude-haiku-4-5-20251001`) is non-standard. The correct Anthropic model IDs are typically `claude-haiku-3-5-20241022` or `claude-3-haiku-20240307`. This will cause an API error if the LLM correction step is enabled.

**Fix:** Update to a valid Anthropic model ID.

---

## Summary Table

| ID | Severity | File | Issue |
|---|---|---|---|
| ERR-001 | 🔴 CRITICAL | app.py | `sys.path.insert(0, "/app")` in run_pipeline_job |
| ERR-002 | 🔴 CRITICAL | app.py | `sys.path.insert(0, "/app")` in download_yt |
| ERR-003 | 🔴 CRITICAL | neurovox_v2.py | Hardcoded `/app/models/` path |
| ERR-004 | 🟠 HIGH | requirements.txt | scipy version pin conflict |
| ERR-005 | 🟠 HIGH | requirements.txt | torch version loose pin |
| ERR-006 | 🟠 HIGH | requirements.txt | noisereduce not installed |
| ERR-007 | 🟠 HIGH | requirements.txt | anthropic not installed |
| ERR-008 | 🟠 HIGH | requirements.txt | TTS install instruction commented out |
| ERR-009 | 🟠 HIGH | requirements.txt | pandas<2.0 pin conflict |
| ERR-010 | 🟡 MEDIUM | neurovox_v2.py | No Apple MPS support |
| ERR-011 | 🟡 MEDIUM | neurovox_v2.py | transformers FutureWarning |
| ERR-012 | 🟡 MEDIUM | requirements.txt | transformers pin must not be upgraded |
| ERR-013 | 🟡 MEDIUM | requirements.txt | Duplicate entries |
| ERR-014 | 🟡 MEDIUM | Dockerfile | Python 3.10 vs 3.11 mismatch |
| ERR-015 | 🟡 MEDIUM | venv/ | venv in project root |
| ERR-016 | 🟢 LOW | root | Test files in project root |
| ERR-017 | 🟢 LOW | uploads/ | Stale upload files |
| ERR-018 | 🟢 LOW | root | No .gitignore |
| ERR-019 | 🟢 LOW | requirements.txt | Install order not enforced |
| ERR-020 | 🟢 LOW | neurovox_v2.py | Possibly invalid Claude model ID |
