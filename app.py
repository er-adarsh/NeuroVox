import os
import sys
import uuid
import json
import threading
import mimetypes
import warnings
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file, Response
import queue

# Suppress noisy FutureWarning from transformers.deepspeed deprecation
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")

# Ensure neurovox_v2 is importable regardless of working directory
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import neurovox_v2 as nv

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

# Paths — resolved relative to this file so the app works from any working directory
# (Docker mounts /app/uploads and /app/outputs via docker-compose volumes;
#  locally these folders are created next to app.py)
UPLOAD_FOLDER = BASE_DIR / "uploads"
OUTPUT_FOLDER = BASE_DIR / "outputs"

UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)

# ── In-memory job store ────────────────────────────────────────────────────
# job schema:
#   status        : "queued" | "running" | "done" | "error"
#   text          : translated text (filled during step 2)
#   output_path   : dubbed audio .wav
#   video_path    : original video file (for video jobs only)
#   thumbnail     : YouTube thumbnail URL (yt jobs only)
#   yt_title      : YouTube video title (yt jobs only)
#   error         : error message string
jobs       = {}
job_queues = {}


# ═══════════════════════════════════════════════════════════════════════════
# PIPELINE WORKER
# ═══════════════════════════════════════════════════════════════════════════
def run_pipeline_job(job_id: str, input_path: str, pad_mode: str,
                     temperature: float, repetition_penalty: float,
                     pitch_shift: float):
    """
    Shared pipeline worker for audio uploads, recordings, and video files.
    input_path may be any audio or video file — FFmpeg / neurovox handles it.
    """
    q = job_queues[job_id]

    def emit(step, status, message, extra=None):
        event = {"step": step, "status": status, "message": message}
        if extra:
            event.update(extra)
        q.put(json.dumps(event))

    try:
        jobs[job_id]["status"] = "running"
        output_path = str(OUTPUT_FOLDER / f"{job_id}_output.wav")

        # nv is imported at module level — no sys.path manipulation needed

        # ── Step 1: Convert ──────────────────────────────────────────────
        emit(1, "running", "Converting audio to WAV...")
        wav_path = nv.convert_to_wav(input_path, nv.TARGET_SR)
        emit(1, "done", "Audio converted successfully")

        # ── Step 2: Translate ────────────────────────────────────────────
        emit(2, "running", "Chunking and translating Hindi → English...")
        final_text = nv.transcribe_and_translate(wav_path, chunk_sec=10)
        emit(2, "done", "Translation complete", {"text": final_text})
        jobs[job_id]["text"] = final_text

        # ── Step 3: Speaker reference ────────────────────────────────────
        emit(3, "running", "Extracting speaker voice reference...")
        emit(3, "done", "Speaker reference extracted & denoised")

        # ── Step 4: Synthesise + align ───────────────────────────────────
        emit(4, "running", f"Synthesising with XTTS v2 (temp={temperature:.2f})...")
        nv.synthesize_xtts(
            text=final_text,
            original_input_path=input_path,
            orig_wav_path=wav_path,
            output_path=output_path,
            no_stretch=False,
            pad_mode=pad_mode,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            pitch_shift=pitch_shift,
        )
        emit(4, "done", "Voice synthesis & duration alignment complete")

        # ── Step 5: Done ─────────────────────────────────────────────────
        pitch_label = f"{pitch_shift:+.1f}st" if abs(pitch_shift) > 0.01 else "none"
        emit(5, "done", f"Finalised · pitch shift {pitch_label} · output ready!")

        jobs[job_id]["status"]      = "done"
        jobs[job_id]["output_path"] = output_path
        nv._cleanup([wav_path])

    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"]  = str(e)
        emit(0, "error", f"Pipeline failed: {str(e)}")
    finally:
        q.put("__DONE__")


# ═══════════════════════════════════════════════════════════════════════════
# ROUTES — STANDARD UI
# ═══════════════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")


# ── Upload audio or video file ─────────────────────────────────────────────
@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    job_id = str(uuid.uuid4())[:8]
    ext    = Path(f.filename).suffix.lower()

    # Normalise .mpeg / .mpg — they are audio containers, not video
    # FFmpeg handles all of these identically via -i
    if ext in {".mpeg", ".mpg"}:
        ext = ".mp3"   # rename so the saved file has a sane extension

    save_path = str(UPLOAD_FOLDER / f"{job_id}{ext}")
    f.save(save_path)

    pad_mode           = request.form.get("pad_mode", "equal_ends")
    temperature        = max(0.05, min(1.0,  float(request.form.get("temperature",        "0.5"))))
    repetition_penalty = max(1.0,  min(10.0, float(request.form.get("repetition_penalty", "5.0"))))
    pitch_shift        = max(-6.0, min(6.0,  float(request.form.get("pitch_shift",        "0.0"))))

    # Video formats: keep the original file so the in-page player can use it.
    # .webm from MediaRecorder is audio-only — exclude it from video treatment
    # so the dubbed-video mux route doesn't try to extract a video stream from it.
    VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".m4v", ".3gp"}
    is_video = ext in VIDEO_EXTS

    jobs[job_id] = {
        "status":      "queued",
        "text":        "",
        "output_path": None,
        "video_path":  save_path if is_video else None,
        "thumbnail":   None,
        "yt_title":    None,
        "error":       None,
    }
    job_queues[job_id] = queue.Queue()

    t = threading.Thread(
        target=run_pipeline_job,
        args=(job_id, save_path, pad_mode, temperature, repetition_penalty, pitch_shift),
        daemon=True,
    )
    t.start()
    return jsonify({"job_id": job_id})


# ── YouTube download + pipeline ────────────────────────────────────────────
@app.route("/download_yt", methods=["POST"])
def download_yt():
    """
    Accepts JSON:  { "url": "...", "temperature": 0.1, "pitch_shift": -1.0,
                     "repetition_penalty": 5.0, "pad_mode": "equal_ends" }
    Downloads the YouTube video, saves it, then kicks off the normal pipeline.
    Returns: { "job_id": "...", "title": "...", "thumbnail": "...", "duration": N }
    """
    data = request.get_json(silent=True) or {}
    url  = (data.get("url") or "").strip()

    if not url:
        return jsonify({"error": "No URL provided"}), 400

    # nv is imported at module level — no sys.path manipulation needed

    if not nv.is_youtube_url(url):
        return jsonify({"error": "URL does not look like a YouTube link"}), 400

    pad_mode           = data.get("pad_mode", "equal_ends")
    temperature        = max(0.05, min(1.0,  float(data.get("temperature",        0.5))))
    repetition_penalty = max(1.0,  min(10.0, float(data.get("repetition_penalty", 5.0))))
    pitch_shift        = max(-6.0, min(6.0,  float(data.get("pitch_shift",        0.0))))

    job_id     = str(uuid.uuid4())[:8]
    yt_dir     = str(UPLOAD_FOLDER / job_id)

    try:
        result = nv.download_youtube(url, yt_dir)
    except Exception as e:
        return jsonify({"error": f"YouTube download failed: {str(e)}"}), 500

    # The pipeline uses the extracted audio file so FFmpeg doesn't have to
    # re-demux a potentially large video on every run.
    audio_path = result["audio_path"]
    video_path = result["video_path"]

    jobs[job_id] = {
        "status":      "queued",
        "text":        "",
        "output_path": None,
        "video_path":  video_path,
        "thumbnail":   result["thumbnail"],
        "yt_title":    result["title"],
        "error":       None,
    }
    job_queues[job_id] = queue.Queue()

    t = threading.Thread(
        target=run_pipeline_job,
        args=(job_id, audio_path, pad_mode, temperature, repetition_penalty, pitch_shift),
        daemon=True,
    )
    t.start()

    return jsonify({
        "job_id":    job_id,
        "title":     result["title"],
        "thumbnail": result["thumbnail"],
        "duration":  result["duration"],
    })


# ═══════════════════════════════════════════════════════════════════════════
# ROUTES — STREAMING / DOWNLOAD / STATUS
# ═══════════════════════════════════════════════════════════════════════════
@app.route("/stream/<job_id>")
def stream(job_id):
    if job_id not in job_queues:
        return jsonify({"error": "Job not found"}), 404

    def generate():
        q = job_queues[job_id]
        while True:
            try:
                # Non-blocking poll with 15s timeout — yields a keepalive
                # comment every 15s so Gunicorn/proxies don't close the
                # connection on a long-running step (e.g. model loading).
                msg = q.get(timeout=15)
            except queue.Empty:
                # SSE comment — invisible to JS but keeps the TCP connection
                # alive and resets Gunicorn's worker timeout clock.
                yield ": keepalive\n\n"
                continue

            if msg == "__DONE__":
                yield f"data: {json.dumps({'done': True})}\n\n"
                break
            yield f"data: {msg}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":   "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":      "keep-alive",
        },
    )


@app.route("/download/<job_id>")
def download(job_id):
    """Download the dubbed audio WAV."""
    job = jobs.get(job_id)
    if not job or not job.get("output_path"):
        return jsonify({"error": "Output not ready"}), 404
    return send_file(
        job["output_path"],
        as_attachment=True,
        download_name="neurovox_output.wav",
        mimetype="audio/wav",
    )


@app.route("/download_video/<job_id>")
def download_video(job_id):
    """
    Mux the original video with the dubbed audio WAV and serve as MP4.
    FFmpeg replaces the original audio track with the dubbed one.
    The muxed file is cached next to the audio output so repeat downloads
    are instant.
    """
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    if job.get("status") != "done":
        return jsonify({"error": "Job not complete yet"}), 404
    if not job.get("video_path"):
        return jsonify({"error": "No video for this job — audio-only input"}), 404
    if not job.get("output_path"):
        return jsonify({"error": "Dubbed audio not ready"}), 404

    video_path  = job["video_path"]
    audio_path  = job["output_path"]
    muxed_path  = str(OUTPUT_FOLDER / f"{job_id}_dubbed.mp4")

    # Build the muxed file if it doesn't exist yet
    if not os.path.exists(muxed_path):
        import subprocess
        result = subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", video_path,          # original video (video + original audio)
                "-i", audio_path,          # dubbed audio WAV
                "-map", "0:v:0",           # take video stream from input 0
                "-map", "1:a:0",           # take audio stream from input 1 (dubbed)
                "-c:v", "copy",            # copy video — no re-encode, fast
                "-c:a", "aac",             # encode dubbed WAV to AAC for MP4
                "-b:a", "192k",
                "-shortest",               # trim to shorter of the two streams
                muxed_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if result.returncode != 0:
            err = result.stderr.decode("utf-8", errors="replace")[-500:]
            return jsonify({"error": f"FFmpeg mux failed: {err}"}), 500

    title = job.get("yt_title") or "neurovox_dubbed"
    # Sanitise filename
    safe_title = "".join(c if c.isalnum() or c in " -_" else "_" for c in title)[:60]
    download_name = f"{safe_title}_dubbed.mp4"

    return send_file(
        muxed_path,
        as_attachment=True,
        download_name=download_name,
        mimetype="video/mp4",
    )


@app.route("/video/<job_id>")
def serve_video(job_id):
    """
    Stream the original video file back to the browser for the in-page player.
    Supports HTTP range requests so seeking works correctly.
    """
    job = jobs.get(job_id)
    if not job or not job.get("video_path"):
        return jsonify({"error": "No video for this job"}), 404

    video_path = job["video_path"]
    if not os.path.exists(video_path):
        return jsonify({"error": "Video file missing"}), 404

    mime, _ = mimetypes.guess_type(video_path)
    mime    = mime or "video/mp4"

    file_size = os.path.getsize(video_path)
    range_header = request.headers.get("Range", None)

    if range_header:
        # Parse "bytes=start-end"
        byte_range = range_header.replace("bytes=", "").split("-")
        start = int(byte_range[0])
        end   = int(byte_range[1]) if byte_range[1] else file_size - 1
        length = end - start + 1

        def generate_range():
            with open(video_path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk

        resp = Response(
            generate_range(),
            status=206,
            mimetype=mime,
            headers={
                "Content-Range":  f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges":  "bytes",
                "Content-Length": str(length),
            },
        )
        return resp

    # Full file
    return send_file(video_path, mimetype=mime)


@app.route("/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404
    return jsonify(job)


# ── Denoise endpoint (used by the Record tab) ──────────────────────────────
@app.route("/denoise", methods=["POST"])
def denoise():
    """
    Accepts a raw audio file (webm/ogg/wav from MediaRecorder),
    applies noisereduce, and returns a clean WAV.
    Used by the Record tab before the main pipeline runs.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400

    f = request.files["file"]
    import tempfile, subprocess
    import numpy as np
    import soundfile as sf

    # Save the incoming blob to a temp file
    ext = ".webm"
    tmp_in = tempfile.mktemp(suffix=ext)
    f.save(tmp_in)

    # Convert to WAV at 16kHz mono via FFmpeg (handles any MediaRecorder format)
    tmp_wav = tempfile.mktemp(suffix=".wav")
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", tmp_in, "-vn", "-ac", "1", "-ar", "16000", tmp_wav],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    nv._cleanup([tmp_in])
    if r.returncode != 0:
        return jsonify({"error": "Audio conversion failed"}), 500

    # Apply noisereduce if available, otherwise return the plain WAV
    audio, sr = sf.read(tmp_wav, dtype="float32")
    nv._cleanup([tmp_wav])

    if nv.NOISEREDUCE_AVAILABLE:
        try:
            import noisereduce as nr_mod
            audio = nr_mod.reduce_noise(
                y=audio, sr=sr,
                stationary=False,
                prop_decrease=0.80,
            )
        except Exception as e:
            pass  # fall through with original audio if noisereduce fails

    # Write denoised WAV to a temp file and stream it back
    tmp_out = tempfile.mktemp(suffix="_denoised.wav")
    sf.write(tmp_out, audio, sr)

    return send_file(
        tmp_out,
        mimetype="audio/wav",
        as_attachment=False,
        download_name="denoised.wav",
    )


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)