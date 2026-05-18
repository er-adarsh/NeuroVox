# NeuroVox v2 — Complete Technical Deep Dive

> **Purpose of this document:** A thorough explanation of what NeuroVox is, how every part of it works, and why each design decision was made — written so you can explain it confidently to anyone, from a non-technical audience to a senior engineer.

---

## 1. What Is NeuroVox?

NeuroVox is a **Hindi-to-English voice dubbing system**. You give it a Hindi audio or video file, and it gives you back an English audio file where:

- The **words are translated** from Hindi to English
- The **voice sounds like the original speaker** (same tone, timbre, accent character)
- The **duration matches** the original — the English audio is the same length as the Hindi input
- The **pitch can be adjusted** to make the voice deeper or higher

It is a **web application** — you open it in a browser, drag in a file, and watch a real-time pipeline process it step by step. It can also be run as a **command-line tool** directly.

---

## 2. The Three Ways to Use It

### Tab 1 — Upload Audio
Drag any audio file (MP3, OGG, WAV, M4A, AAC, FLAC, OPUS, MPEG, etc.) into the browser. The file is sent to the server and processed.

### Tab 2 — Record Live
Click the microphone button to record directly from your device's microphone. Noise cancellation runs in two stages: hardware-level suppression during capture, then server-side `noisereduce` after recording stops. The cleaned audio is then processed through the same pipeline.

### Tab 3 — Video Dub
Upload a video file (MP4, MKV, MOV, AVI) or paste a YouTube URL. The system downloads the video, extracts the audio, runs the full pipeline, and gives you both a dubbed audio file and a dubbed video (original video + new English audio track muxed together).

---

## 3. Project File Structure

```
neurovoxgo/
│
├── app.py                 ← Flask web server — the main entrypoint
├── neurovox_v2.py         ← All AI and audio processing logic
│
├── templates/
│   └── index.html         ← The entire frontend (HTML + CSS + JS, ~1500 lines)
│
├── uploads/               ← Incoming files saved here temporarily
├── outputs/               ← Processed dubbed audio/video saved here
├── models/                ← Optional: place unity_on_device.ptl here
│
├── requirements.txt       ← Python dependencies
├── Dockerfile             ← Linux/Docker build config
├── docker-compose.yml     ← Docker orchestration
└── .env.example           ← Environment variable template
```

**The two Python files are the entire backend.** Everything else is configuration or frontend.

---

## 4. Technology Stack

| Layer | Technology | Why |
|---|---|---|
| Web framework | Flask (Python) | Lightweight, easy SSE streaming |
| Speech translation | Meta SeamlessM4T | State-of-the-art multilingual STT+MT in one model |
| Text-to-speech | Coqui XTTS v2 | Zero-shot voice cloning — no training needed |
| Audio processing | FFmpeg, librosa, soundfile | Industry-standard audio manipulation |
| Noise reduction | noisereduce | Spectral gating for clean speaker reference |
| YouTube download | yt-dlp | Reliable YouTube extraction |
| LLM correction | Anthropic Claude Haiku | Optional grammar polish on raw translation |
| Frontend | Vanilla HTML/CSS/JS | No framework — fast, no build step |
| Real-time updates | Server-Sent Events (SSE) | One-way push from server to browser |
| Compute | CUDA / Apple MPS / CPU | Auto-detected, MPS used on Apple Silicon |


---

## 5. The AI Models — What They Are and What They Do

### Model 1: Meta SeamlessM4T (`facebook/hf-seamless-m4t-medium`)

**Size:** ~4.8 GB  
**What it is:** A single neural network that can do speech recognition, speech translation, and text translation across 100+ languages — all in one model.  
**What we use it for:** We feed it raw Hindi audio and ask it to output English text directly. This is called **speech-to-text translation** — it skips the intermediate step of first transcribing Hindi text and then translating it. One model, one step, better accuracy.

**How it works internally:**
- The audio is converted to a mel spectrogram (a visual representation of sound frequencies over time)
- A transformer encoder processes the spectrogram into a sequence of embeddings
- A transformer decoder generates English tokens one by one, guided by the target language (`eng`)
- Beam search (5 beams) is used to find the most likely translation
- The output tokens are decoded back into a text string

**Why chunking?** SeamlessM4T has a context window limit. For audio longer than ~10 seconds, we split it into 10-second chunks, translate each chunk independently, and join the results. Short final chunks (< 3 seconds) are merged into the previous chunk to avoid incomplete sentences.

### Model 2: Coqui XTTS v2 (`tts_models/multilingual/multi-dataset/xtts_v2`)

**Size:** ~1.8 GB  
**What it is:** A zero-shot voice cloning text-to-speech model. "Zero-shot" means it can clone any voice from a short audio sample — no fine-tuning or training required.  
**What we use it for:** We give it the English translated text plus a 15-second clip of the original speaker's voice, and it synthesises English speech that sounds like that speaker.

**How it works internally:**
- A **speaker encoder** processes the reference audio clip and extracts a speaker embedding — a compact numerical representation of the voice's characteristics (timbre, pitch range, speaking style)
- A **GPT-2 based language model** generates discrete audio tokens from the text, conditioned on the speaker embedding
- A **HiFi-GAN vocoder** converts those audio tokens back into a waveform
- The output is a 24kHz mono WAV file

**Key parameters we expose:**
- `temperature` (0.05–1.0): Controls randomness in token generation. Lower = more consistent, calmer delivery. Higher = more expressive but potentially unstable.
- `repetition_penalty` (1.0–10.0): Penalises the model for repeating the same tokens. Higher values reduce stuttering and artifacts.
- `speed` (0.75–1.35): Hints to the model to speak faster or slower. Used in our duration alignment pass.

### Optional Model 3: UnitY On-Device (`.ptl` TorchScript)

If you place a `unity_on_device.ptl` file in the `models/` folder, it is used instead of SeamlessM4T. This is a smaller, faster TorchScript model that runs entirely on-device without downloading from HuggingFace. It is checked first; SeamlessM4T is the fallback.

### Optional: Anthropic Claude Haiku

If `ANTHROPIC_API_KEY` is set, the raw translation text is sent to Claude Haiku with a prompt asking it to fix grammar, fill in missing words, and clean up repetitions — while preserving the original meaning and speaking style. This is purely a text post-processing step; it does not affect the audio.

---

## 6. The Complete Processing Pipeline — Step by Step

This is the heart of the system. Every job — whether from an uploaded file, a recording, or a YouTube URL — goes through these exact steps in a background thread.

```
INPUT (any audio/video file)
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  STEP 1 · Audio Conversion                              │
│  FFmpeg: any format → mono 16kHz WAV                    │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  STEP 2 · Chunked Translation                           │
│  librosa: split into 10s chunks                         │
│  SeamlessM4T: Hindi audio → English text (per chunk)    │
│  Join all chunk translations into one string            │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  STEP 3 · Speaker Reference Extraction                  │
│  librosa: load original file at native sample rate      │
│  Find speech segments, pick median-energy ones          │
│  Assemble up to 15s of clean speech                     │
│  Resample to 24kHz, apply noisereduce                   │
│  Save as temporary WAV                                  │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  STEP 4 · Voice Synthesis + Duration Alignment          │
│                                                         │
│  4a. XTTS Pass 1: synthesise at default speed           │
│  4b. Measure deviation from original duration           │
│  4c. If deviation > 5%: XTTS Pass 2 with speed hint     │
│  4d. If delta > 40ms: FFmpeg atempo time-stretch        │
│  4e. Sample-exact trim or silence pad                   │
└─────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│  STEP 5 · Pitch Shift + Finalise                        │
│  FFmpeg asetrate+aresample+atempo                       │
│  Residual duration correction if needed                 │
│  Write final output WAV                                 │
└─────────────────────────────────────────────────────────┘
        │
        ▼
OUTPUT: dubbed audio WAV (same duration as input)
```


### Step 1 — Audio Conversion (FFmpeg)

**Function:** `convert_to_wav(path, target_sr=16000)`

Every input — regardless of format — is first converted to a **mono, 16kHz WAV file** using FFmpeg. This is the format SeamlessM4T expects.

```
ffmpeg -y -i <input> -vn -ac 1 -ar 16000 <output.wav>
```

- `-vn` strips any video stream (handles video files)
- `-ac 1` forces mono (single channel)
- `-ar 16000` resamples to 16,000 Hz

The result is a temporary file in `/tmp`. The original file is kept untouched because we need it later for speaker reference extraction.

**Why 16kHz?** SeamlessM4T was trained on 16kHz audio. Feeding it higher sample rates wastes computation; lower rates lose speech information.

---

### Step 2 — Chunked Translation (SeamlessM4T)

**Functions:** `chunk_audio()`, `transcribe_and_translate()`

**Chunking logic:**
- Load the WAV with librosa at 16kHz
- If total duration ≤ 10 seconds: single chunk, no split
- Otherwise: split into 10-second windows
- If the last chunk is < 3 seconds: merge it into the previous chunk (avoids incomplete sentence fragments)

**Translation logic (per chunk):**
1. The audio numpy array is passed to the SeamlessM4T processor, which converts it to input tensors
2. `model.generate()` runs beam search with 5 beams, `no_repeat_ngram_size=3`, `max_new_tokens=1024`
3. The output token IDs are decoded back to a string using the processor's tokenizer
4. All chunk translations are joined with spaces

**Why beam search?** Greedy decoding (always picking the highest-probability next token) often produces repetitive or incomplete output. Beam search keeps 5 candidate sequences in parallel and picks the best overall sequence — better quality at modest compute cost.

**Model loading:** SeamlessM4T is loaded lazily on the first translation request and cached in the `_models` dict for the lifetime of the process. Subsequent jobs reuse the loaded model — no re-download, no re-load.

---

### Step 3 — Speaker Reference Extraction

**Function:** `extract_speaker_reference(original_input_path, target_dur=15.0)`

This step answers the question: *what does this person's voice actually sound like?* XTTS v2 needs a clean, representative audio sample to clone the voice.

**The algorithm:**

1. **Load at native sample rate** — not 16kHz. We want the full frequency content of the voice, not the downsampled version used for translation.

2. **Find speech segments** using `librosa.effects.split()` with `top_db=25`. This detects where the person is actually speaking vs. silence or background noise.

3. **Filter segments** — keep only segments ≥ 0.5 seconds. Compute the RMS energy (loudness) of each.

4. **Pick median-energy segments** — this is a deliberate design choice. We do NOT pick the loudest segments (which would be emotional peaks, shouting, or stressed speech). We pick the segments closest to the median energy level — the speaker's natural, resting speaking voice. This gives XTTS a calmer, more neutral reference, which produces less over-expressive synthesis.

5. **Take up to 10 segments**, accumulate until we have 15 seconds of audio.

6. **Normalize amplitude** to 0.9 peak — prevents clipping in XTTS.

7. **Resample to 24kHz** — XTTS v2's native sample rate.

8. **Apply noisereduce** (if installed) — spectral gating removes background noise from the reference clip. This is critical for recordings made in noisy environments. `prop_decrease=0.75` means 75% of detected noise is removed.

9. **Save to a temporary WAV file** and return the path.

---

### Step 4 — Voice Synthesis + Duration Alignment (XTTS v2)

**Function:** `synthesize_xtts()`

This is the most complex step. The challenge: English speech for the same content is typically **30–50% shorter** than Hindi speech (English is more phonetically compact). If we just synthesise and stop, the dubbed audio won't match the original video timing.

**The 3-pass duration enforcement system:**

**Pass 1 — Baseline synthesis**
```python
tts.tts_to_file(text, speaker_wav=ref_path, language="en",
                temperature=T, repetition_penalty=R)
```
Synthesise at default speed. Measure the output duration. Compute deviation:
```
deviation = (synth_dur - orig_dur) / orig_dur
```

**Pass 2 — XTTS speed hint (if deviation > 5%)**
If the synthesised audio is more than 5% off from the target duration, re-synthesise with a `speed` parameter:
```
raw_speed = synth_dur / orig_dur
safe_speed = clamp(raw_speed, 0.75, 1.35)
```
The speed is clamped to 0.75–1.35 because XTTS quality degrades significantly outside this range. This pass gets us close to the target duration while keeping the voice natural.

**Pass 3 — FFmpeg atempo (if delta > 40ms)**
`atempo` is a pitch-preserving time-stretch filter. Unlike simply resampling (which changes pitch), atempo uses a phase vocoder algorithm to stretch or compress time while keeping pitch constant.
```
atempo_rate = synth_dur / orig_dur
ffmpeg -filter:a "atempo=X" input output
```
For extreme ratios (outside 0.5–2.0, which is FFmpeg's per-filter limit), the filter is chained:
```
atempo=2.0,atempo=2.0,atempo=1.3   ← for a 5.2× speedup
```

**Pass 4 — Sample-exact trim/pad**
After atempo, floating-point rounding can leave a few milliseconds of error. We load the audio with librosa, measure the exact sample count, and either:
- Trim the last few samples if too long
- Append silence if too short (using the `pad_mode` setting)

**Pad modes:**
- `equal_ends` (default): split silence 50/50 between start and end
- `end_only`: all silence at the end
- `distribute`: spread silence between detected speech segments

---

### Step 5 — Pitch Shift + Finalise

**Function:** `shift_pitch(input_path, output_path, semitones)`

After duration is locked in, we optionally shift the pitch. The default is -1.0 semitones (slightly deeper voice), which often sounds more natural for dubbed content.

**The technique — asetrate trick:**
```
asetrate=SR*ratio, aresample=SR, atempo=1/ratio
```

1. `asetrate=SR*ratio` — tells FFmpeg the audio was recorded at a different sample rate. This changes the playback speed, which shifts pitch.
2. `aresample=SR` — resamples back to the original sample rate, restoring the original duration (approximately).
3. `atempo=1/ratio` — corrects any residual speed change from the resampling step.

For a -1 semitone shift: `ratio = 2^(-1/12) ≈ 0.9439`. The audio is "slowed down" slightly (pitch drops), then resampled back to normal speed.

After the FFmpeg operation, we measure the actual output duration and apply a sample-exact correction if there's any residual drift > 10ms.

---

## 7. The Web Server — How app.py Works

**File:** `app.py`

Flask runs as a single-process, multi-threaded server. Each job runs in a **daemon background thread** so the HTTP response returns immediately and the browser can start listening for progress events.

### Job Store

```python
jobs       = {}   # job_id → { status, text, output_path, video_path, ... }
job_queues = {}   # job_id → queue.Queue()
```

Both are plain Python dicts in memory. When a job is created, a `queue.Queue()` is created alongside it. The background thread puts JSON event strings into the queue. The SSE endpoint reads from the queue and streams them to the browser.

### Server-Sent Events (SSE)

SSE is a one-way HTTP streaming protocol. The browser opens a persistent connection to `/stream/<job_id>`. The server keeps the connection open and pushes `data: {...}\n\n` lines as the pipeline progresses.

```python
@app.route("/stream/<job_id>")
def stream(job_id):
    def generate():
        q = job_queues[job_id]
        while True:
            msg = q.get(timeout=15)   # blocks until next event
            if msg == "__DONE__": break
            yield f"data: {msg}\n\n"
    return Response(generate(), mimetype="text/event-stream")
```

A keepalive comment (`: keepalive\n\n`) is sent every 15 seconds of silence to prevent proxies and load balancers from closing the connection.

### API Routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Serve the frontend HTML |
| POST | `/upload` | Accept audio/video file, start pipeline job |
| POST | `/download_yt` | Accept YouTube URL, download + start pipeline |
| GET | `/stream/<job_id>` | SSE stream of pipeline progress events |
| GET | `/download/<job_id>` | Download the dubbed audio WAV |
| GET | `/download_video/<job_id>` | Download the dubbed video (muxed MP4) |
| GET | `/video/<job_id>` | Stream the original video for the in-page player |
| GET | `/status/<job_id>` | JSON job status (polling fallback) |
| POST | `/denoise` | Apply noisereduce to a recording blob |

### The `/download_video` Route

When a video job completes, the user can download a dubbed MP4. This route:
1. Checks if a muxed file already exists (cached from a previous download)
2. If not, runs FFmpeg to combine the original video stream with the dubbed audio:
```
ffmpeg -i original_video -i dubbed_audio.wav
       -map 0:v:0 -map 1:a:0
       -c:v copy -c:a aac -b:a 192k
       -shortest output.mp4
```
- `-map 0:v:0` takes the video stream from the original file
- `-map 1:a:0` takes the audio from the dubbed WAV
- `-c:v copy` copies the video without re-encoding (fast, no quality loss)
- `-c:a aac` encodes the dubbed WAV to AAC (required for MP4 container)
- `-shortest` trims to the shorter of the two streams


---

## 8. The Frontend — How index.html Works

**File:** `templates/index.html` (~1500 lines, pure HTML + CSS + JavaScript, no framework)

The entire UI is a single HTML file served by Flask. There is no React, Vue, or any build step. This was a deliberate choice — it keeps deployment simple and eliminates dependency on a Node.js ecosystem.

### Tab Architecture

Three tabs share the same page. Switching tabs is handled by toggling CSS classes:

```javascript
function switchTab(name, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
}
```

Each tab has its own independent set of pipeline steps, translation box, output card, and error box — all with unique IDs prefixed by the tab name (`stepsGrid`, `recordStepsGrid`, `videoStepsGrid`).

### The Pipeline Step UI

The five pipeline steps are built dynamically from a JavaScript array:

```javascript
const STEP_DEFS = [
  ['01', 'Audio Conversion',                    '...', '📁'],
  ['02', 'Chunked Translation',                 '...', '🔤'],
  ['03', 'Speaker Reference Extraction',        '...', '🎤'],
  ['04', 'Voice Synthesis + Duration Alignment','...', '🗣️'],
  ['05', 'Pitch Shift & Finalisation',          '...', '🎵'],
];
```

Each step card has three visual states driven by CSS classes:
- **Default** — grey border, waiting
- `.running` — cyan border + shimmer animation + spinner
- `.done` — green border
- `.error` — red border

### Real-Time Progress via SSE

When a job starts, the browser opens an `EventSource` connection:

```javascript
const es = new EventSource(`/stream/${jobId}`);
es.onmessage = e => {
  const data = JSON.parse(e.data);
  if (data.done) { es.close(); return; }
  if (data.step > 0) setStep(gridId, data.step, data.status, data.message);
  if (data.text) showTranslation(data.text);
  if (data.step === 5 && data.status === 'done') onDone(jobId, params);
};
```

Each SSE event carries `{ step, status, message }`. The JS maps this directly to the visual state of the corresponding step card. When step 5 fires `done`, the `onDone` callback runs — which sets the audio player `src`, calls `.load()`, and shows the output card.

**Why `.load()` matters:** Setting `audio.src` alone does not trigger a new fetch if the element has previously loaded something. Calling `.load()` resets the media pipeline and forces the browser to fetch the new URL. Without this, the audio player would silently serve a stale cached response.

### The Record Tab — Noise Cancellation Flow

The recording flow has two stages of noise cancellation:

**Stage 1 — Hardware (during capture):**
```javascript
const stream = await navigator.mediaDevices.getUserMedia({
  audio: {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl:  true,
    channelCount: 1,
    sampleRate: { ideal: 16000 },
  }
});
```
These constraints activate the browser's built-in audio processing pipeline, which uses the OS/hardware noise suppression (e.g., Apple's CoreAudio noise gate on macOS). This runs in real time during recording.

**Stage 2 — Server-side (after recording stops):**
After `mediaRecorder.stop()` fires, the recorded blob is POSTed to `/denoise`:
```javascript
const fd = new FormData();
fd.append('file', new File([recordedBlob], 'recording.webm'));
const res = await fetch('/denoise', { method: 'POST', body: fd });
const cleanBlob = await res.blob();  // server returns a denoised WAV
```
The preview player is updated to the denoised version. When the user clicks "Process Recording", the denoised WAV is uploaded to `/upload` instead of the raw recording.

**MediaRecorder MIME type detection:**
```javascript
const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
  ? 'audio/webm;codecs=opus'
  : MediaRecorder.isTypeSupported('audio/ogg;codecs=opus')
    ? 'audio/ogg;codecs=opus'
    : '';
```
Chrome produces `audio/webm;codecs=opus`. Safari produces `audio/ogg;codecs=opus`. We detect which one the browser supports and use it explicitly, so the blob always has the correct MIME type for FFmpeg to parse.

### The Video Player (Tab 3)

The dubbed video player is custom-built because the browser's native `<video>` element can only play one audio track. We need to play the original video silently while a separate `<audio>` element plays the dubbed audio in sync.

```html
<video id="dubbedVideo" muted></video>      <!-- original video, no sound -->
<audio id="dubbedAudio" hidden></audio>     <!-- dubbed audio track -->
```

Synchronisation is maintained by:
1. Listening to `video.timeupdate` events
2. If `Math.abs(audio.currentTime - video.currentTime) > 0.3` seconds, snap the audio to match
3. Forwarding play/pause/seek events from the video element to the audio element

HTTP range requests are supported on the `/video/<job_id>` route so the browser can seek without downloading the entire file first.

---

## 9. The YouTube Flow

When a YouTube URL is submitted:

1. **Browser** POSTs to `/download_yt` with the URL and processing parameters
2. **`yt-dlp`** fetches video metadata (title, duration, thumbnail) — no download yet
3. **`yt-dlp`** downloads the best available MP4 (best video + best audio muxed)
4. **FFmpeg** extracts the audio track to a 16kHz mono WAV
5. The pipeline runs on the WAV (not the video) — faster, no video decoding overhead
6. The original MP4 is kept for the video player and dubbed video download
7. The browser receives `{ job_id, title, thumbnail, duration }` immediately and starts the SSE stream

The YouTube preview card (thumbnail + title) is shown in the UI as soon as the URL is typed, using the YouTube thumbnail CDN URL pattern:
```
https://img.youtube.com/vi/{video_id}/mqdefault.jpg
```
This is a client-side trick — no server request needed to show the thumbnail.

---

## 10. The `/denoise` Endpoint

**Route:** `POST /denoise`

This endpoint is used exclusively by the Record tab. It accepts a raw audio blob from the browser and returns a denoised WAV.

**Processing steps:**
1. Save the incoming blob to a temp file
2. Run FFmpeg to convert it to 16kHz mono WAV (handles any MediaRecorder format)
3. Load the WAV with soundfile into a numpy float32 array
4. Run `noisereduce.reduce_noise(y=audio, sr=16000, stationary=False, prop_decrease=0.80)`
5. Write the cleaned array back to a WAV file
6. Stream the WAV back as the HTTP response

**`stationary=False`** means the noise profile is estimated dynamically across the recording rather than assuming a fixed noise floor. This handles environments where background noise changes (e.g., a fan that varies in speed, traffic noise).

**`prop_decrease=0.80`** means 80% of the detected noise energy is removed. 100% would over-process and create metallic artifacts. 80% is a good balance between noise removal and natural sound.

If `noisereduce` is not installed or fails, the endpoint returns the plain converted WAV — the pipeline still works, just without server-side denoising.

---

## 11. Compatibility Patches

Two monkey-patches are applied at the top of `neurovox_v2.py` to fix incompatibilities between library versions. These are applied once at import time and affect all subsequent code in the process.

### Patch 1 — PyTorch 2.6 `torch.load` default change

**Problem:** PyTorch 2.6 changed `torch.load`'s default from `weights_only=False` to `weights_only=True` as a security measure. TTS 0.22.0 checkpoints contain serialised Python class instances (`XttsConfig`, `XttsAudioConfig`, etc.) that are blocked by the new strict default.

**Fix:**
```python
_original_torch_load = torch.load

def _patched_torch_load(f, map_location=None, pickle_module=None, weights_only=None, **kwargs):
    if weights_only is None:
        weights_only = False   # restore old default for callers that don't specify
    return _original_torch_load(f, map_location=map_location,
                                 weights_only=weights_only, **kwargs)

torch.load = _patched_torch_load
```

This only overrides the default when the caller doesn't explicitly set `weights_only`. Intentional `weights_only=True` calls elsewhere are unaffected.

### Patch 2 — torchaudio 2.9+ removed audio backends

**Problem:** `torchaudio 2.9+` removed its own audio I/O backends and now requires `torchcodec` (a separate package) for `torchaudio.load()`. TTS 0.22.0 calls `torchaudio.load()` inside `xtts.get_conditioning_latents()` to load the speaker reference WAV. `torchcodec` is not installed.

**Fix:**
```python
import torchaudio as _torchaudio
import soundfile as _sf_patch

def _torchaudio_load_via_soundfile(path, frame_offset=0, num_frames=-1, ...):
    data, sr = _sf_patch.read(path, dtype="float32", always_2d=True)
    tensor = torch.from_numpy(data.T)   # (samples, channels) → (channels, samples)
    return tensor, sr

_torchaudio.load = _torchaudio_load_via_soundfile
```

`soundfile` is already a hard dependency of the project. The replacement returns the exact same `(Tensor[C, T], sample_rate)` tuple that the old `torchaudio.load` returned, so all TTS code works without modification.

---

## 12. Device Selection — CUDA / MPS / CPU

```python
if os.environ.get("NEUROVOX_DEVICE"):
    DEVICE = os.environ["NEUROVOX_DEVICE"]   # manual override
elif torch.cuda.is_available():
    DEVICE = "cuda"                           # NVIDIA GPU
elif torch.backends.mps.is_available():
    DEVICE = "mps"                            # Apple Silicon GPU
else:
    DEVICE = "cpu"                            # fallback
```

On Apple Silicon Macs (M1/M2/M3/M4), `DEVICE = "mps"` — the Metal Performance Shaders GPU is used for model inference. This is significantly faster than CPU for the SeamlessM4T transformer operations.

XTTS v2 is loaded with `gpu=(DEVICE == "cuda")` — it only uses GPU acceleration on NVIDIA hardware. On MPS, XTTS runs on CPU (MPS support in Coqui TTS is not stable). SeamlessM4T tensors are moved to `DEVICE` via `.to(DEVICE)`.

To force CPU (useful if MPS causes issues):
```bash
export NEUROVOX_DEVICE=cpu
python app.py
```

---

## 13. Model Caching — Why Models Load Once

Both SeamlessM4T and XTTS v2 are large models (~4.8 GB and ~1.8 GB respectively). Loading them takes 30–60 seconds. They are stored in a module-level dict:

```python
_models = {}   # in neurovox_v2.py

def get_seamless():
    if "seamless" not in _models:
        # load model — happens only once
        _models["seamless"] = { "processor": ..., "model": ... }
    return _models["seamless"]

def get_xtts():
    if "xtts" not in _models:
        _models["xtts"] = CoquiTTS(...)
    return _models["xtts"]
```

The first job after server start triggers model loading. Every subsequent job reuses the already-loaded models from memory. This is why the first job takes several minutes and all subsequent jobs are much faster.

HuggingFace models are cached on disk at `~/.cache/huggingface/` so they don't re-download on server restart. Coqui TTS models are cached at `~/.local/share/tts/`.

---

## 14. Supported Input Formats

The backend accepts literally any format that FFmpeg can decode, because the first step is always `ffmpeg -i <input>`. The frontend file picker is configured to accept:

**Audio:** MP3, OGG, WAV, M4A, AAC, FLAC, OPUS, MPEG, MPG, WMA, AIFF, WebM (audio-only)

**Video:** MP4, MKV, MOV, AVI, M4V, 3GP, WebM (with video stream)

`.mpeg` and `.mpg` files are normalised to `.mp3` extension on save (they are the same codec). `.webm` from MediaRecorder is treated as audio-only (not video) because MediaRecorder produces audio-only WebM containers.

---

## 15. End-to-End Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                         BROWSER (index.html)                        │
│                                                                     │
│  User selects file / records / pastes YouTube URL                   │
│         │                                                           │
│         │  POST /upload  (multipart)                                │
│         │  POST /download_yt  (JSON)                                │
│         ▼                                                           │
│  Receives { job_id }                                                │
│         │                                                           │
│         │  GET /stream/<job_id>  (SSE — persistent connection)      │
│         ▼                                                           │
│  Receives events: { step, status, message }                         │
│  Updates pipeline step cards in real time                           │
│         │                                                           │
│  On step 5 done:                                                    │
│    GET /download/<job_id>  → plays audio in browser                 │
│    GET /download_video/<job_id>  → downloads dubbed MP4             │
└─────────────────────────────────────────────────────────────────────┘
                              │  │
                    HTTP      │  │  SSE
                              ▼  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        FLASK SERVER (app.py)                        │
│                                                                     │
│  /upload → save file → create job → spawn thread → return job_id   │
│  /stream → read from queue → yield SSE events                      │
│  /download → send_file(output_path)                                 │
│  /download_video → ffmpeg mux → send_file(muxed_path)              │
│  /denoise → ffmpeg convert → noisereduce → return WAV              │
│                                                                     │
│  Background Thread:                                                 │
│    run_pipeline_job() → puts events into queue.Queue()              │
└─────────────────────────────────────────────────────────────────────┘
                              │
                    function calls
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    AI ENGINE (neurovox_v2.py)                       │
│                                                                     │
│  convert_to_wav()           FFmpeg: any format → 16kHz mono WAV    │
│  transcribe_and_translate() SeamlessM4T: Hindi audio → English text│
│  extract_speaker_reference() librosa + noisereduce: voice profile  │
│  synthesize_xtts()          XTTS v2: text + voice → English audio  │
│  shift_pitch()              FFmpeg: asetrate+aresample+atempo       │
└─────────────────────────────────────────────────────────────────────┘
                              │
                    subprocess calls
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      SYSTEM TOOLS                                   │
│                                                                     │
│  ffmpeg / ffprobe   Audio/video conversion, time-stretch, muxing   │
│  HuggingFace cache  SeamlessM4T model weights (~4.8 GB)            │
│  Coqui TTS cache    XTTS v2 model weights (~1.8 GB)                │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 16. Key Design Decisions Explained

**Why SeamlessM4T instead of Whisper + a translation model?**
Whisper transcribes speech to text in the source language. You would then need a separate translation model (e.g., Helsinki-NLP OPUS-MT or Google Translate API). SeamlessM4T does both in a single forward pass — fewer models, fewer failure points, and better quality because the translation is conditioned directly on the audio features rather than on potentially imperfect transcription text.

**Why XTTS v2 instead of other TTS models?**
XTTS v2 is the only widely available open-source model that does zero-shot voice cloning — it can clone any voice from a short sample without fine-tuning. Other open-source TTS models (Tacotron, FastSpeech, VITS) require training a new model for each speaker. XTTS v2 makes the system work on any input without any per-speaker setup.

**Why median-energy segments for speaker reference?**
If you pick the loudest segments, you get the speaker at their most emotional or stressed — shouting, laughing, crying. XTTS will then clone that emotional state and apply it to the entire dubbed output, making it sound unnatural. Median energy gives you the speaker's neutral, conversational voice — the baseline that sounds natural across all content.

**Why a 3-pass duration enforcement system?**
A single atempo pass would work but produces lower quality audio when the stretch ratio is large (> 20%). The XTTS speed parameter produces better quality for moderate adjustments but is clamped to 0.75–1.35. The combination — XTTS speed for coarse alignment, atempo for fine-tuning — gives the best quality across all deviation ranges.

**Why SSE instead of WebSockets?**
SSE is simpler for this use case. The communication is strictly one-way: server pushes progress events to the browser. WebSockets add bidirectional complexity that isn't needed. SSE also works through HTTP/1.1 proxies and load balancers without special configuration, and reconnects automatically if the connection drops.

**Why in-memory job store instead of a database?**
For a single-user or small-team tool, an in-memory dict is sufficient and eliminates a dependency. The tradeoff is that jobs are lost on server restart. For a production multi-user deployment, this would be replaced with Redis or SQLite.

---

## 17. Running the Project

### Local (macOS / Linux)

```bash
# 1. Install ffmpeg
brew install ffmpeg          # macOS
sudo apt install ffmpeg      # Ubuntu

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies (order matters)
pip install numpy==1.26.4
pip install scipy
pip install TTS==0.22.0 --no-deps
pip install -r requirements.txt

# 4. (Optional) set environment variables
cp .env.example .env
# edit .env to add ANTHROPIC_API_KEY, etc.

# 5. Run
python app.py
# → http://localhost:5000
```

### Docker

```bash
docker compose up --build
# → http://localhost:5000
```

### CLI (no web server)

```bash
python neurovox_v2.py -i input.ogg -o output.wav
python neurovox_v2.py -i input.mp3 --text-only
python neurovox_v2.py -i input.ogg --temperature 0.3 --pitch-shift -2
```

---

## 18. Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `ANTHROPIC_API_KEY` | (empty) | Enables Claude Haiku grammar correction step |
| `SEAMLESS_MODEL` | `facebook/hf-seamless-m4t-medium` | Override SeamlessM4T model size |
| `NEUROVOX_DEVICE` | (auto) | Force `cuda`, `mps`, or `cpu` |
| `UNITY_MODEL_PATH` | (empty) | Path to a local `unity_on_device.ptl` model |
| `HF_HOME` | `~/.cache/huggingface` | HuggingFace model cache directory |
| `COQUI_TOS_AGREED` | `1` | Auto-accept Coqui TTS terms of service |

---

## 19. Known Limitations

| Limitation | Reason | Workaround |
|---|---|---|
| Hindi → English only | SeamlessM4T target language hardcoded to `eng` | Change `TGT_LANG` in neurovox_v2.py |
| Jobs lost on restart | In-memory job store | Download output before restarting |
| No auth / rate limiting | Designed for local use | Add Flask-Login + rate limiting for public deployment |
| MPS instability | Partial MPS support in transformers/TTS | Set `NEUROVOX_DEVICE=cpu` |
| First job slow | Models load on first request (~60s) | Pre-warm by sending a short test file |
| No cleanup of old files | No TTL on uploads/outputs | Periodically run `rm uploads/* outputs/*` |

---

## 20. Glossary

| Term | Meaning |
|---|---|
| **SeamlessM4T** | Meta's Massively Multilingual & Multimodal Machine Translation model |
| **XTTS v2** | Coqui's Extended Text-to-Speech model v2, supports zero-shot voice cloning |
| **Zero-shot voice cloning** | Cloning a voice from a short sample without any model training |
| **atempo** | FFmpeg audio filter for pitch-preserving time stretching |
| **asetrate** | FFmpeg filter that changes the declared sample rate, shifting pitch |
| **SSE** | Server-Sent Events — HTTP streaming protocol for server→browser push |
| **Beam search** | Decoding strategy that keeps N candidate sequences and picks the best |
| **MPS** | Metal Performance Shaders — Apple Silicon GPU compute framework |
| **noisereduce** | Python library for spectral gating noise reduction |
| **Speaker embedding** | A compact numerical vector representing a voice's characteristics |
| **Mel spectrogram** | A visual representation of audio frequency content over time |
| **RMS energy** | Root Mean Square — a measure of audio loudness/power |
| **Daemon thread** | A background thread that is automatically killed when the main process exits |
| **Monkey-patch** | Replacing a function or method at runtime without modifying the source file |
