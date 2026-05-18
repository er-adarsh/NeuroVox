import os
import sys
import argparse
import torch
import numpy as np
import soundfile as sf
import subprocess
import tempfile
import librosa
from pathlib import Path

# ── PyTorch 2.6 compatibility patch ───────────────────────────────────────
# PyTorch 2.6 changed torch.load default from weights_only=False to True.
# TTS 0.22.0 checkpoints contain custom classes (XttsConfig, etc.) that are
# blocked by the new default. We monkey-patch torch.load once at import time
# so every call inside TTS automatically gets weights_only=False.
# This is safe because TTS checkpoints are from a trusted source (Coqui).
_original_torch_load = torch.load

def _patched_torch_load(f, map_location=None, pickle_module=None, weights_only=None, **kwargs):
    # Only force weights_only=False when the caller did not explicitly set it.
    # This preserves intentional weights_only=True calls elsewhere.
    if weights_only is None:
        weights_only = False
    if pickle_module is not None:
        return _original_torch_load(
            f, map_location=map_location, pickle_module=pickle_module,
            weights_only=weights_only, **kwargs
        )
    return _original_torch_load(f, map_location=map_location, weights_only=weights_only, **kwargs)

torch.load = _patched_torch_load
# ─────────────────────────────────────────────────────────────────────────

# ── torchaudio 2.9+ compatibility patch ───────────────────────────────────
# torchaudio 2.9+ removed its own audio backends and now requires torchcodec
# for torchaudio.load(). TTS 0.22.0 calls torchaudio.load() inside
# xtts.get_conditioning_latents() to load the speaker reference WAV.
# We replace torchaudio.load with a soundfile-based implementation that
# returns the same (Tensor[C, T], sample_rate) tuple torchaudio.load did.
# soundfile is already a hard dependency of this project.
import torchaudio as _torchaudio
import soundfile as _sf_patch

def _torchaudio_load_via_soundfile(path, frame_offset=0, num_frames=-1,
                                    normalize=True, channels_first=True,
                                    format=None, buffer_size=4096, backend=None):
    """
    Drop-in replacement for torchaudio.load using soundfile.
    Returns (Tensor[channels, samples], sample_rate) — identical contract
    to the old torchaudio.load so TTS/XTTS code works without modification.
    """
    data, sr = _sf_patch.read(path, dtype="float32", always_2d=True)
    # soundfile returns (samples, channels) — transpose to (channels, samples)
    tensor = torch.from_numpy(data.T)  # shape: [C, T]
    if frame_offset > 0:
        tensor = tensor[:, frame_offset:]
    if num_frames > 0:
        tensor = tensor[:, :num_frames]
    if not channels_first:
        tensor = tensor.T  # back to [T, C] if caller wants it
    return tensor, sr

_torchaudio.load = _torchaudio_load_via_soundfile
# ─────────────────────────────────────────────────────────────────────────

# =========================
# Models
# =========================
from transformers import AutoProcessor, SeamlessM4TModel

# Anthropic (optional)
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

# XTTS v2 (via Coqui TTS)
try:
    from TTS.api import TTS as CoquiTTS
    XTTS_AVAILABLE = True
except ImportError:
    XTTS_AVAILABLE = False
    print("⚠️  Coqui TTS not installed. Run: pip install TTS")

# noisereduce (optional but recommended)
try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False

# Optional torchaudio (for UnitY on-device model)
try:
    import torchaudio
    import torchaudio.transforms as T
    TORCHAUDIO_AVAILABLE = True
except ImportError:
    TORCHAUDIO_AVAILABLE = False

# yt-dlp for YouTube downloading
try:
    import yt_dlp
    YTDLP_AVAILABLE = True
except ImportError:
    YTDLP_AVAILABLE = False
    print("⚠️  yt-dlp not installed. Run: pip install yt-dlp")

# =========================
# CONFIG
# =========================
TARGET_SR         = 16000
TGT_LANG          = "eng"

# Device selection: CUDA > Apple MPS > CPU
# MPS (Metal Performance Shaders) provides GPU acceleration on Apple Silicon.
# Note: SeamlessM4T and XTTS v2 have partial MPS support — CPU is used as
# a safe fallback if MPS causes issues. Set NEUROVOX_DEVICE env var to override.
_env_device = os.environ.get("NEUROVOX_DEVICE", "").lower()
if _env_device in ("cuda", "mps", "cpu"):
    DEVICE = _env_device
elif torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

SEAMLESS_MODEL_ID = os.environ.get("SEAMLESS_MODEL", "facebook/hf-seamless-m4t-medium")

# BASE_DIR: directory containing this script — used for relative model paths
BASE_DIR = Path(__file__).resolve().parent

_unity_env = os.environ.get("UNITY_MODEL_PATH", "")
UNITY_MODEL_PATHS = [
    *([ Path(_unity_env) ] if _unity_env else []),
    BASE_DIR / "models" / "unity_on_device.ptl",   # local models/ folder
    Path("unity_on_device2.ptl"),
    Path.home() / "models" / "unity_on_device.ptl",
]

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# XTTS v2 native sample rate
XTTS_SR = 24000

# =========================
# LAZY MODEL CACHE
# =========================
_models = {}


# =========================
# CLI ARGUMENT PARSING
# =========================
def parse_args():
    parser = argparse.ArgumentParser(
        description="NeuroVox v2: Hindi→English with SeamlessM4T + XTTS v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python neurovox_v2.py -i input.ogg -o output.wav
  python neurovox_v2.py -i input.mp3 --text-only
  python neurovox_v2.py -i input.wav --no-llm --no-stretch
  python neurovox_v2.py -i input.ogg -o out.wav --temperature 0.3 --pitch-shift -2
        """
    )

    parser.add_argument("-i", "--input",  type=str, required=True,
                        help="Input audio/video file (any FFmpeg-supported format: "
                             "mp3, ogg, wav, m4a, aac, flac, opus, mpeg, mpg, wma, aiff, "
                             "mp4, mkv, webm, mov, avi, …) or YouTube URL")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output audio file (default: <input>_translated.wav)")
    parser.add_argument("--text-only",   action="store_true",
                        help="Only print translated text, skip TTS")
    parser.add_argument("--no-llm",      action="store_true",
                        help="Skip LLM grammar correction step")
    parser.add_argument("--no-stretch",  action="store_true",
                        help="Skip duration alignment step")
    parser.add_argument("--chunk-sec",   type=int, default=10,
                        help="Audio chunk size in seconds (default: 10)")
    parser.add_argument(
        "--pad-mode",
        type=str,
        default="equal_ends",
        choices=["equal_ends", "distribute", "end_only"],
        help=(
            "Silence padding mode when translated audio is shorter than original.\n"
            "  equal_ends  — 50/50 at start and end (default)\n"
            "  distribute  — spread silence between speech segments\n"
            "  end_only    — all silence at end"
        )
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.01,
        help="XTTS v2 temperature (default: 0.5). Lower = calmer. Range: 0.1–1.0"
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=5.0,
        help="XTTS v2 repetition penalty (default: 5.0). Higher = fewer artifacts."
    )
    parser.add_argument(
        "--pitch-shift",
        type=float,
        default=-1.0,
        help="Pitch shift semitones after synthesis (default: 0.0). Negative = deeper voice."
    )

    args = parser.parse_args()

    if args.output is None:
        p = Path(args.input)
        args.output = str(p.parent / f"{p.stem}_translated.wav")

    return args


# =========================
# YOUTUBE DOWNLOAD
# =========================
def is_youtube_url(url: str) -> bool:
    """Check if the given string is a YouTube URL."""
    return any(x in url for x in [
        "youtube.com/watch",
        "youtu.be/",
        "youtube.com/shorts/",
        "youtube.com/live/",
        "m.youtube.com/watch",
    ])


def download_youtube(url: str, output_dir: str) -> dict:
    """
    Download a YouTube video using yt-dlp.
    Returns dict with:
        video_path  — path to downloaded video file (mp4)
        audio_path  — path to extracted audio only (wav/webm)
        title       — video title
        duration    — duration in seconds
        thumbnail   — thumbnail URL
    """
    if not YTDLP_AVAILABLE:
        raise RuntimeError(
            "yt-dlp is not installed. Install it with: pip install yt-dlp"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_template = str(output_dir / "%(id)s_video.%(ext)s")
    audio_template = str(output_dir / "%(id)s_audio.%(ext)s")

    # ── Step 1: get metadata ────────────────────────────────────
    meta_opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    with yt_dlp.YoutubeDL(meta_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    title     = info.get("title", "video")
    duration  = info.get("duration", 0)
    thumbnail = info.get("thumbnail", "")
    video_id  = info.get("id", "video")

    # ── Step 2: download best video (with audio muxed) ─────────
    video_opts = {
        "format":          "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl":         video_template,
        "quiet":           True,
        "no_warnings":     True,
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(video_opts) as ydl:
        ydl.download([url])

    video_path = str(output_dir / f"{video_id}_video.mp4")

    # ── Step 3: extract audio only for pipeline ─────────────────
    audio_path = str(output_dir / f"{video_id}_audio.wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-ac", "1", "-ar", str(TARGET_SR),
            audio_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    return {
        "video_path": video_path,
        "audio_path": audio_path,
        "title":      title,
        "duration":   duration,
        "thumbnail":  thumbnail,
    }


# =========================
# STEP 1 — AUDIO CONVERSION
# =========================
def convert_to_wav(path: str, target_sr: int = TARGET_SR) -> str:
    """Convert any audio/video format to mono WAV via FFmpeg."""
    tmp = tempfile.mktemp(suffix=".wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", path, "-vn", "-ac", "1", "-ar", str(target_sr), tmp],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )
    return tmp


# =========================
# STEP 2 — AUDIO CHUNKING
# =========================
def chunk_audio(wav_path: str, chunk_sec: int = 10, overlap_sec: int = 0):
    """
    Split audio into chunks. Short last chunks are merged with previous.
    """
    audio, sr = librosa.load(wav_path, sr=TARGET_SR, mono=True)
    total_dur = len(audio) / sr

    if total_dur <= chunk_sec:
        print(f"   📦 Audio is {total_dur:.1f}s — single chunk (no split)")
        return [audio], sr

    chunk_samples   = chunk_sec * sr
    overlap_samples = overlap_sec * sr
    min_last        = 3 * sr
    chunks = []
    start  = 0

    while start < len(audio):
        end   = min(start + chunk_samples, len(audio))
        chunk = audio[start:end]

        if len(chunk) < sr * 0.5:
            break

        if end == len(audio) and len(chunk) < min_last and len(chunks) > 0:
            chunks[-1] = np.concatenate([chunks[-1], chunk])
            break

        chunks.append(chunk)

        if end == len(audio):
            break

        start += chunk_samples - overlap_samples

    print(f"   📦 Split into {len(chunks)} chunk(s) of ~{chunk_sec}s")
    for i, c in enumerate(chunks):
        print(f"      Chunk {i+1}: {len(c)/sr:.1f}s")
    return chunks, sr


# =========================
# STEP 3 — TRANSLATION
# =========================
def find_unity_model():
    for p in UNITY_MODEL_PATHS:
        if p and p.exists():
            return p
    return None


def get_seamless():
    if "seamless" not in _models:
        print(f"🔧 Loading SeamlessM4T ({SEAMLESS_MODEL_ID})...")
        processor = AutoProcessor.from_pretrained(SEAMLESS_MODEL_ID)

        if "v2" in SEAMLESS_MODEL_ID:
            from transformers import SeamlessM4Tv2Model
            model = SeamlessM4Tv2Model.from_pretrained(SEAMLESS_MODEL_ID)
        else:
            from transformers import SeamlessM4TModel
            model = SeamlessM4TModel.from_pretrained(SEAMLESS_MODEL_ID)

        model.to(DEVICE)
        model.eval()
        _models["seamless"] = {"processor": processor, "model": model}
        print("   ✅ SeamlessM4T loaded.")
    return _models["seamless"]


def run_unity_on_chunk(audio_np: np.ndarray, sr: int) -> str:
    if not TORCHAUDIO_AVAILABLE:
        raise RuntimeError("torchaudio not available")

    unity_path = find_unity_model()
    if not unity_path:
        raise FileNotFoundError("UnitY .ptl model not found")

    if "unity" not in _models:
        print(f"🟢 Loading UnitY TorchScript: {unity_path}")
        _models["unity"] = torch.jit.load(str(unity_path), map_location="cpu")
        _models["unity"].eval()

    model = _models["unity"]
    wav   = torch.from_numpy(audio_np).unsqueeze(0).to(dtype=torch.float32)

    if sr != TARGET_SR:
        wav = T.Resample(sr, TARGET_SR)(wav)

    with torch.no_grad():
        try:
            out = model(wav, tgt_lang=TGT_LANG)
        except TypeError:
            out = model(wav)

    text = out[0] if isinstance(out, (list, tuple)) else out
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if isinstance(text, (list, tuple)):
        text = " ".join(map(str, text))
    return str(text).strip()


def run_seamless_on_chunk(audio_np: np.ndarray, sr: int) -> str:
    seamless  = get_seamless()
    processor = seamless["processor"]
    model     = seamless["model"]

    inputs = processor(
        audios=audio_np,
        sampling_rate=sr,
        return_tensors="pt"
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            tgt_lang=TGT_LANG,
            generate_speech=False,
            num_beams=5,
            no_repeat_ngram_size=3,
            max_new_tokens=1024
        )

    token_ids = generated[0].cpu().tolist()
    try:
        text = processor.decode(token_ids, skip_special_tokens=True)
    except Exception:
        text = processor.decode(token_ids[0], skip_special_tokens=True)
    return text.strip()


def transcribe_and_translate(wav_path: str, chunk_sec: int = 10) -> str:
    print("🎙️  Translating Hindi → English...")
    chunks, sr = chunk_audio(wav_path, chunk_sec=chunk_sec)

    unity_available = (find_unity_model() is not None) and TORCHAUDIO_AVAILABLE
    if unity_available:
        print(f"   🟢 Using UnitY on-device model (primary)")
    else:
        print(f"   🔵 Using SeamlessM4T ({SEAMLESS_MODEL_ID})")

    translations = []
    for idx, chunk in enumerate(chunks):
        print(f"   Chunk {idx+1}/{len(chunks)}...")
        if unity_available:
            try:
                text = run_unity_on_chunk(chunk, sr)
            except Exception as e:
                print(f"   ⚠️ UnitY failed on chunk {idx+1}: {e} — falling back")
                text = run_seamless_on_chunk(chunk, sr)
        else:
            text = run_seamless_on_chunk(chunk, sr)
        translations.append(text)

    full_text = " ".join(translations)
    print(f"   📝 Raw translation:\n   {full_text}\n")
    return full_text


# =========================
# STEP 4 — LLM POST-PROCESSING (OPTIONAL)
# =========================
def fix_translation_with_llm(raw_text: str) -> str:
    if not ANTHROPIC_AVAILABLE or not ANTHROPIC_API_KEY:
        print("⏭️  LLM correction skipped (ANTHROPIC_API_KEY not set).")
        return raw_text

    print("🤖 Fixing translation with LLM (Claude Haiku)...")
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    try:
        message = client.messages.create(
            model="claude-haiku-3-5-20241022",
            max_tokens=1000,
            messages=[{
                "role": "user",
                "content": (
                    "You are correcting a speech-to-text translation from Hindi to English.\n"
                    "Fix grammar issues, missing words, repetitions, and incomplete sentences.\n"
                    "Preserve the original meaning and speaking style.\n"
                    "Return ONLY the corrected English text — no explanations, no quotes.\n\n"
                    f"Raw translation:\n{raw_text}"
                )
            }]
        )
        fixed = message.content[0].text.strip()
        print(f"   ✅ LLM-corrected text:\n   {fixed}\n")
        return fixed
    except Exception as e:
        print(f"⚠️  LLM correction failed ({e}) — using raw translation.")
        return raw_text


# =========================
# STEP 5 — SPEAKER REFERENCE EXTRACTION
# =========================
def extract_speaker_reference(original_input_path: str, target_dur: float = 15.0) -> str:
    """
    Extract clean speaker reference from the ORIGINAL input file.

    Key decisions:
      - Load at native SR (not 16kHz) — preserves voice character
      - MEDIAN energy segments (not loudest) — avoids emotional peaks,
        gives XTTS the speaker's natural resting tone → less over-expressiveness
      - top_n = 10 segments
      - noisereduce after resample
      - Resample to XTTS_SR = 24000Hz
    """
    audio, sr = librosa.load(original_input_path, sr=None, mono=True)
    total_dur = len(audio) / sr
    print(f"   🎤 Extracting speaker reference from original ({total_dur:.1f}s @ {sr}Hz)")

    intervals = librosa.effects.split(audio, top_db=25,
                                       frame_length=2048, hop_length=512)

    if len(intervals) == 0:
        mid  = len(audio) // 2
        half = int(target_dur * sr / 2)
        best_segment = audio[max(0, mid - half):min(len(audio), mid + half)]
        print(f"   🎤 No speech segments — using middle {target_dur:.1f}s")
    else:
        valid = []
        for seg_start, seg_end in intervals:
            seg = audio[seg_start:seg_end]
            dur = len(seg) / sr
            if dur >= 0.5:
                rms = np.sqrt(np.mean(seg ** 2))
                valid.append((seg_start, seg_end, dur, rms))

        if not valid:
            best_segment = np.concatenate([audio[s:e] for s, e in intervals])
        else:
            median_rms = sorted([x[3] for x in valid])[len(valid) // 2]
            valid.sort(key=lambda x: abs(x[3] - median_rms))

            top_n    = min(len(valid), 10)
            selected = valid[:top_n]

            selected.sort(key=lambda x: x[0])

            parts       = []
            accumulated = 0.0
            for seg_start, seg_end, dur, rms in selected:
                parts.append(audio[seg_start:seg_end])
                accumulated += dur
                if accumulated >= target_dur:
                    break

            best_segment = np.concatenate(parts)

    max_samples = int(target_dur * sr)
    if len(best_segment) > max_samples:
        best_segment = best_segment[:max_samples]

    peak = np.max(np.abs(best_segment))
    if peak > 0:
        best_segment = best_segment * (0.9 / peak)

    if sr != XTTS_SR:
        best_segment = librosa.resample(best_segment, orig_sr=sr, target_sr=XTTS_SR)

    if NOISEREDUCE_AVAILABLE:
        try:
            best_segment = nr.reduce_noise(
                y=best_segment,
                sr=XTTS_SR,
                stationary=False,
                prop_decrease=0.75
            )
            print(f"   🧹 Noise reduction applied to speaker reference.")
        except Exception as e:
            print(f"   ⚠️  Noise reduction failed ({e}) — skipping.")
    else:
        print(f"   ℹ️  noisereduce not installed — skipping denoising.")

    ref_path = tempfile.mktemp(suffix="_speaker_ref.wav")
    sf.write(ref_path, best_segment, XTTS_SR)

    ref_dur = len(best_segment) / XTTS_SR
    print(f"   🎤 Speaker reference ready: {ref_dur:.1f}s @ {XTTS_SR}Hz")
    return ref_path


# =========================
# STEP 6 — XTTS v2 SYNTHESIS
# =========================
def get_xtts():
    if "xtts" not in _models:
        print("🔧 Loading XTTS v2...")
        tts = CoquiTTS(
            model_name="tts_models/multilingual/multi-dataset/xtts_v2",
            gpu=(DEVICE == "cuda")
        )
        _models["xtts"] = tts
        print("   ✅ XTTS v2 loaded.")
    return _models["xtts"]


def _apply_atempo(input_path: str, output_path: str, rate: float):
    """
    FFmpeg atempo — pitch-preserving time stretch.
    Chains filters to handle rates outside 0.5–2.0 range.
    """
    filters = []
    r = rate
    while r > 2.0:
        filters.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        filters.append("atempo=0.5")
        r /= 0.5
    filters.append(f"atempo={r:.6f}")

    atempo_chain = ",".join(filters)
    print(f"   🔧 atempo chain: {atempo_chain}")

    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-filter:a", atempo_chain, output_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )


def shift_pitch(input_path: str, output_path: str, semitones: float):
    """
    Pitch shift via FFmpeg asetrate trick. Duration is preserved exactly.

    Strategy:
      1. asetrate=SR*ratio   — changes playback speed → pitch shifts
      2. aresample=SR        — restores original sample rate
         (this step changes duration back to ~original, but floating-point
          rounding can leave a tiny residual drift)
      3. atempo compensation — measured from actual output duration so the
         compensation is exact rather than computed from the ratio formula.

    Negative semitones = deeper voice.
    """
    if abs(semitones) < 0.01:
        import shutil
        shutil.copy(input_path, output_path)
        return

    import shutil

    ratio    = 2 ** (semitones / 12.0)
    orig_sr_int = int(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate",
         "-of", "default=noprint_wrappers=1:nokey=1", input_path],
        capture_output=True, text=True,
    ).stdout.strip() or XTTS_SR)

    new_rate     = int(orig_sr_int * ratio)
    # atempo = 1/ratio corrects the speed change from asetrate, restoring duration.
    # We compute it from ratio (not from measured duration) here for the first
    # pass, then do a tiny clean-up trim/pad if there's residual error.
    atempo_comp  = 1.0 / ratio

    # Build chained atempo if compensation is out of 0.5–2.0 range
    atempo_filters = []
    r = atempo_comp
    while r > 2.0:
        atempo_filters.append("atempo=2.0"); r /= 2.0
    while r < 0.5:
        atempo_filters.append("atempo=0.5"); r /= 0.5
    atempo_filters.append(f"atempo={r:.8f}")

    filter_chain = f"asetrate={new_rate},aresample={orig_sr_int}," + ",".join(atempo_filters)

    print(f"   🎵 Pitch shift: {semitones:+.1f} st | asetrate={new_rate} | atempo_comp={atempo_comp:.6f}")

    tmp_shifted = tempfile.mktemp(suffix="_shifted.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-filter:a", filter_chain, tmp_shifted],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    # Measure residual duration error and trim/pad to exact original length
    orig_dur    = _get_duration_ffprobe(input_path)
    shifted_dur = _get_duration_ffprobe(tmp_shifted)
    delta       = shifted_dur - orig_dur

    if abs(delta) > 0.01:
        print(f"   🔧 Pitch residual correction: {delta:+.3f}s")
        shifted_audio, shifted_sr = librosa.load(tmp_shifted, sr=None, mono=True)
        target_samples = int(orig_dur * shifted_sr)
        if delta > 0:
            shifted_audio = shifted_audio[:target_samples]
        else:
            pad = np.zeros(target_samples - len(shifted_audio))
            shifted_audio = np.concatenate([shifted_audio, pad])
        sf.write(output_path, shifted_audio, shifted_sr)
        _cleanup([tmp_shifted])
    else:
        shutil.move(tmp_shifted, output_path)


def detect_speech_segments(audio: np.ndarray, sr: int, top_db: int = 30) -> list:
    return librosa.effects.split(
        audio,
        top_db=top_db,
        frame_length=512,
        hop_length=128
    )


def pad_silence_smart(audio: np.ndarray, sr: int,
                       target_dur: float,
                       mode: str = "equal_ends") -> np.ndarray:
    current_dur    = len(audio) / sr
    silence_needed = target_dur - current_dur

    if silence_needed <= 0.01:
        return audio

    silence_samples = int(silence_needed * sr)
    print(f"   💬 Adding {silence_needed:.2f}s silence | mode={mode}")

    half      = silence_samples // 2
    start_pad = np.zeros(half)
    end_pad   = np.zeros(silence_samples - half)
    print(f"   💬 Start: {half/sr:.3f}s | End: {(silence_samples-half)/sr:.3f}s")
    return np.concatenate([start_pad, audio, end_pad])


def _get_duration_ffprobe(path: str) -> float:
    """Use ffprobe to get exact duration — more reliable than librosa for this."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        capture_output=True, text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        # Fallback: load with librosa
        audio, sr = librosa.load(path, sr=None, mono=True)
        return len(audio) / sr


def synthesize_xtts(text: str,
                    original_input_path: str,
                    orig_wav_path: str,
                    output_path: str,
                    no_stretch: bool = False,
                    pad_mode: str = "equal_ends",
                    temperature: float = 0.01,
                    repetition_penalty: float = 6.0,
                    pitch_shift: float = -1.0):
    """
    Synthesise English dubbed audio and force it to exactly match orig_dur.

    Duration enforcement pipeline (applied unconditionally unless no_stretch):
      1. XTTS first pass — get baseline synth duration
      2. XTTS speed pass — re-synthesise with speed hint if deviation > 5%
         (capped 0.75–1.35 so XTTS quality stays acceptable)
      3. atempo pass — pitch-preserving FFmpeg time-stretch to hit target
         exactly. No conditions, no range guards — always fires if delta > 40ms.
      4. Sample-exact trim/pad — final safety net for sub-frame rounding errors.

    Pitch shift (step 5) is applied AFTER duration is locked in, using
    asetrate+aresample so the output sample count does not change.
    """
    import shutil

    print("🗣️  Synthesising with XTTS v2...")
    tts     = get_xtts()
    ref_path = extract_speaker_reference(original_input_path)

    # ── Measure original duration ────────────────────────────────
    orig_dur = _get_duration_ffprobe(orig_wav_path)
    print(f"   🕐 Original duration: {orig_dur:.3f}s")

    # ── Step 1: First XTTS synthesis ─────────────────────────────
    tmp_pass1 = tempfile.mktemp(suffix="_pass1.wav")
    tts.tts_to_file(
        text=text,
        speaker_wav=ref_path,
        language="en",
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        file_path=tmp_pass1,
    )

    synth_dur  = _get_duration_ffprobe(tmp_pass1)
    deviation  = (synth_dur - orig_dur) / orig_dur   # positive = too long
    print(f"   📊 Pass-1 synth: {synth_dur:.3f}s | deviation: {deviation*100:+.1f}%")

    working = tmp_pass1

    # ── Step 2: XTTS speed re-synthesis if deviation > 5% ────────
    if not no_stretch and abs(deviation) > 0.05:
        # speed > 1 → faster (shorter output)  |  speed < 1 → slower (longer)
        # We want synth_dur → orig_dur, so speed = synth_dur / orig_dur
        raw_speed = synth_dur / orig_dur
        # Clamp: XTTS quality degrades outside ~0.75–1.35
        safe_speed = max(0.75, min(1.35, raw_speed))
        print(f"   🔧 XTTS speed pass: raw={raw_speed:.3f} clamped={safe_speed:.3f}")

        tmp_pass2 = tempfile.mktemp(suffix="_pass2.wav")
        tts.tts_to_file(
            text=text,
            speaker_wav=ref_path,
            language="en",
            speed=safe_speed,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            file_path=tmp_pass2,
        )
        _cleanup([working])
        working   = tmp_pass2
        synth_dur = _get_duration_ffprobe(working)
        print(f"   📊 Pass-2 synth: {synth_dur:.3f}s")

    # ── Step 3: atempo — always enforce exact duration ────────────
    # atempo = target / current  (> 1 speeds up, < 1 slows down)
    # Applied unconditionally when delta > 40 ms; no range guard needed
    # because _apply_atempo already chains filters for extreme ratios.
    if not no_stretch:
        delta = abs(synth_dur - orig_dur)
        if delta > 0.04:
            atempo_rate = synth_dur / orig_dur   # correct direction
            print(f"   🎚  atempo: {synth_dur:.3f}s → {orig_dur:.3f}s (rate={atempo_rate:.4f})")
            tmp_tempo = tempfile.mktemp(suffix="_tempo.wav")
            _apply_atempo(working, tmp_tempo, atempo_rate)
            _cleanup([working])
            working   = tmp_tempo
            synth_dur = _get_duration_ffprobe(working)
            print(f"   📊 After atempo: {synth_dur:.3f}s (target {orig_dur:.3f}s)")

    # ── Step 4: sample-exact trim / pad (rounding safety net) ────
    final_audio, final_sr = librosa.load(working, sr=None, mono=True)
    final_dur   = len(final_audio) / final_sr
    gap         = orig_dur - final_dur

    if gap > 0.01:
        print(f"   💬 Padding {gap:.3f}s of silence (mode={pad_mode})")
        final_audio = pad_silence_smart(final_audio, final_sr, orig_dur, pad_mode)
    elif gap < -0.01:
        print(f"   ✂️  Trimming {-gap:.3f}s excess")
        final_audio = final_audio[:int(orig_dur * final_sr)]

    tmp_aligned = tempfile.mktemp(suffix="_aligned.wav")
    sf.write(tmp_aligned, final_audio, final_sr)
    _cleanup([working])

    # ── Step 5: pitch shift (after duration is locked) ────────────
    # asetrate changes the playback rate → pitch shifts.
    # aresample restores the original sample rate.
    # Duration is preserved by aresample (the sample count stays the same)
    # so this step does NOT disturb the duration match achieved above.
    if abs(pitch_shift) > 0.01:
        tmp_pitch = tempfile.mktemp(suffix="_pitch.wav")
        shift_pitch(tmp_aligned, tmp_pitch, pitch_shift)
        shutil.copy(tmp_pitch, output_path)
        _cleanup([tmp_pitch])
    else:
        shutil.copy(tmp_aligned, output_path)

    _cleanup([tmp_aligned, ref_path])

    final_out_dur = _get_duration_ffprobe(output_path)
    print(f"   ✅ Final output → {output_path}")
    print(f"   🕐 Output duration: {final_out_dur:.3f}s | Original: {orig_dur:.3f}s | "
          f"Delta: {final_out_dur - orig_dur:+.3f}s")


# =========================
# FULL PIPELINE
# =========================
def run_pipeline(args):
    input_path  = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"❌ Input file not found: {input_path}")
        sys.exit(1)

    unity_found = find_unity_model()
    stt_label   = f"UnitY on-device ({unity_found.name})" \
                  if unity_found else f"SeamlessM4T ({SEAMLESS_MODEL_ID})"

    print(f"\n{'='*60}")
    print(f"  NeuroVox v2 — Hindi → English Voice Dubbing")
    print(f"{'='*60}")
    print(f"  Input       : {input_path}")
    print(f"  Output      : {output_path}")
    print(f"  Device      : {DEVICE}")
    print(f"  STT model   : {stt_label}")
    print(f"  TTS model   : XTTS v2 (zero-shot voice cloning)")
    print(f"  Ref audio   : 15s @ 24kHz | median-energy | noisereduce")
    print(f"  Temperature : {args.temperature}  (lower = calmer delivery)")
    print(f"  Rep penalty : {args.repetition_penalty}")
    print(f"  Pitch shift : {args.pitch_shift:+.1f} semitones")
    print(f"  LLM fix     : {'OFF (--no-llm)' if args.no_llm else ('Claude Haiku' if ANTHROPIC_API_KEY else 'skipped (no API key)')}")
    print(f"  Duration    : {'OFF (--no-stretch)' if args.no_stretch else 'XTTS speed (corrected) → atempo fallback'}")
    print(f"  Pad mode    : {args.pad_mode}")
    print(f"  noisereduce : {'✅ available' if NOISEREDUCE_AVAILABLE else '⚠️  not installed'}")
    print(f"{'='*60}\n")

    print("📂 Step 1: Converting to WAV...")
    wav_path = convert_to_wav(str(input_path), TARGET_SR)

    print("\n🎙️  Step 2: Transcription + Translation...")
    raw_text = transcribe_and_translate(wav_path, chunk_sec=args.chunk_sec)

    if not args.no_llm:
        print("\n🤖 Step 3: LLM grammar correction...")
        final_text = fix_translation_with_llm(raw_text)
    else:
        print("\n⏭️  Step 3: LLM correction skipped.")
        final_text = raw_text

    print(f"\n📝 Final translated text:\n   {final_text}\n")

    if args.text_only:
        print("✅ Text-only mode — done.")
        _cleanup([wav_path])
        return

    print("\n🗣️  Step 4: Synthesising + Duration alignment...")
    synthesize_xtts(
        text=final_text,
        original_input_path=str(input_path),
        orig_wav_path=wav_path,
        output_path=str(output_path),
        no_stretch=args.no_stretch,
        pad_mode=args.pad_mode,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
        pitch_shift=args.pitch_shift,
    )

    _cleanup([wav_path])

    print(f"\n{'='*60}")
    print(f"  ✅ DONE → {output_path.resolve()}")
    print(f"{'='*60}\n")


def _cleanup(paths):
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)