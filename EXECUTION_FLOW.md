# EXECUTION_FLOW.md — NeuroVox v2

## Entrypoint

```
python app.py
```
or (production):
```
gunicorn --bind 0.0.0.0:5000 --workers 1 --worker-class gevent --timeout 0 app:app
```

---

## Request Lifecycle — Audio Upload

```
1. Browser: POST /upload  (multipart/form-data)
   ├── file: <audio/video file>
   ├── pad_mode: "equal_ends"
   ├── temperature: 0.1
   ├── repetition_penalty: 5.0
   └── pitch_shift: -1.0

2. app.py: upload()
   ├── Saves file to uploads/<job_id>.<ext>
   ├── Creates jobs[job_id] = { status: "queued", ... }
   ├── Creates job_queues[job_id] = queue.Queue()
   ├── Spawns daemon thread → run_pipeline_job()
   └── Returns { "job_id": "abc12345" }

3. Browser: GET /stream/<job_id>  (EventSource / SSE)
   └── Keeps connection open, receives JSON events

4. Background Thread: run_pipeline_job()
   │
   ├── STEP 1 — Audio Conversion
   │   └── neurovox_v2.convert_to_wav(input_path, 16000)
   │       └── ffmpeg -y -i <input> -vn -ac 1 -ar 16000 <tmp.wav>
   │       └── Returns: /tmp/xxxxx.wav
   │
   ├── STEP 2 — Chunked Translation
   │   └── neurovox_v2.transcribe_and_translate(wav_path, chunk_sec=10)
   │       ├── chunk_audio() → splits into N × 10s numpy arrays
   │       ├── For each chunk:
   │       │   ├── [if unity_on_device.ptl found] run_unity_on_chunk()
   │       │   │   └── TorchScript model inference
   │       │   └── [else] run_seamless_on_chunk()
   │       │       └── SeamlessM4T.generate() → decode tokens → English text
   │       └── Returns: joined English text string
   │
   ├── STEP 3 — Speaker Reference (emitted as event, done inside step 4)
   │   └── neurovox_v2.extract_speaker_reference(original_input_path)
   │       ├── librosa.load() at native SR
   │       ├── librosa.effects.split() → find speech intervals
   │       ├── Select median-energy segments (top 10, up to 15s)
   │       ├── Normalize amplitude
   │       ├── Resample to 24000 Hz (XTTS native SR)
   │       ├── [optional] noisereduce.reduce_noise()
   │       └── sf.write() → /tmp/xxxxx_speaker_ref.wav
   │
   ├── STEP 4 — Voice Synthesis + Duration Alignment
   │   └── neurovox_v2.synthesize_xtts(text, original_path, wav_path, output_path, ...)
   │       ├── extract_speaker_reference() [step 3 happens here]
   │       ├── _get_duration_ffprobe(orig_wav_path) → orig_dur
   │       │
   │       ├── PASS 1: tts.tts_to_file(text, speaker_wav=ref, temperature=T)
   │       │   └── XTTS v2 synthesis → /tmp/xxxxx_pass1.wav
   │       │
   │       ├── [if deviation > 5%] PASS 2: tts.tts_to_file(..., speed=clamped_speed)
   │       │   └── Re-synthesise with speed hint → /tmp/xxxxx_pass2.wav
   │       │
   │       ├── [if delta > 40ms] atempo: ffmpeg -filter:a "atempo=X"
   │       │   └── Pitch-preserving time stretch → /tmp/xxxxx_tempo.wav
   │       │
   │       ├── Sample-exact trim/pad via librosa + soundfile
   │       │   └── /tmp/xxxxx_aligned.wav
   │       │
   │       └── [if pitch_shift != 0] shift_pitch()
   │           └── ffmpeg asetrate+aresample+atempo → output_path
   │
   ├── STEP 5 — Finalise
   │   └── Emits "done" event with pitch label
   │
   └── jobs[job_id]["status"] = "done"
       jobs[job_id]["output_path"] = "outputs/<job_id>_output.wav"

5. Browser: GET /download/<job_id>
   └── Returns outputs/<job_id>_output.wav as attachment
```

---

## Request Lifecycle — YouTube URL

```
1. Browser: POST /download_yt  (JSON)
   └── { url, temperature, pitch_shift, repetition_penalty, pad_mode }

2. app.py: download_yt()
   └── neurovox_v2.download_youtube(url, uploads/<job_id>/)
       ├── yt_dlp: extract metadata (title, duration, thumbnail)
       ├── yt_dlp: download best mp4 → uploads/<job_id>/<video_id>_video.mp4
       └── ffmpeg: extract audio → uploads/<job_id>/<video_id>_audio.wav
   └── Spawns pipeline thread with audio_path
   └── Returns { job_id, title, thumbnail, duration }

3. Same SSE + pipeline flow as audio upload above
```

---

## Request Lifecycle — CLI Mode

```
python neurovox_v2.py -i input.ogg -o output.wav [options]

parse_args()
└── run_pipeline(args)
    ├── convert_to_wav()
    ├── transcribe_and_translate()
    ├── [optional] fix_translation_with_llm()   ← requires ANTHROPIC_API_KEY
    ├── [if not --text-only] synthesize_xtts()
    └── _cleanup([wav_path])
```

---

## Model Loading (Lazy, Cached in `_models` dict)

```
First call to get_seamless()  → downloads + loads SeamlessM4T (~4.8 GB)
First call to get_xtts()      → downloads + loads XTTS v2 (~1.8 GB)
Subsequent calls              → returns cached model from _models dict
```

Models are NOT reloaded between jobs — they stay in memory for the lifetime of the process.

---

## SSE Event Schema

```json
{ "step": 1, "status": "running", "message": "Converting audio to WAV..." }
{ "step": 1, "status": "done",    "message": "Audio converted successfully" }
{ "step": 2, "status": "running", "message": "Chunking and translating..." }
{ "step": 2, "status": "done",    "message": "Translation complete", "text": "Hello world..." }
{ "step": 3, "status": "running", "message": "Extracting speaker voice reference..." }
{ "step": 3, "status": "done",    "message": "Speaker reference extracted & denoised" }
{ "step": 4, "status": "running", "message": "Synthesising with XTTS v2 (temp=0.10)..." }
{ "step": 4, "status": "done",    "message": "Voice synthesis & duration alignment complete" }
{ "step": 5, "status": "done",    "message": "Finalised · pitch shift -1.0st · output ready!" }
{ "done": true }
```

Error event:
```json
{ "step": 0, "status": "error", "message": "Pipeline failed: <error message>" }
```
