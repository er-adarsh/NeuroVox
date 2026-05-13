# ── NeuroVox Docker Image ──────────────────────────────────────────────────
FROM python:3.10-slim

# ── System dependencies ────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    curl \
    build-essential \
    libsndfile1 \
    libsndfile1-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Step 1: Upgrade pip ────────────────────────────────────────────────────
RUN pip install --no-cache-dir --upgrade pip

# ── Step 2: Pin numpy FIRST before anything else touches it ───────────────
# numpy 2.x breaks scipy, gruut, and TTS on Python 3.10
RUN pip install --no-cache-dir "numpy==1.26.4"

# ── Step 3: Flask + Gunicorn + gevent ─────────────────────────────────────
# gevent workers are required for SSE streaming — sync workers block on
# queue.get() and get killed by Gunicorn's timeout before the job finishes.
RUN pip install --no-cache-dir flask gunicorn gevent

# ── Step 4: PyTorch CPU ───────────────────────────────────────────────────
# Pin to 2.1.0 — torchaudio 2.11+ uses torchcodec which requires CUDA libs
RUN pip install --no-cache-dir \
    torch==2.1.0 \
    torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cpu

# ── Step 5: scipy (must come after numpy pin) ─────────────────────────────
RUN pip install --no-cache-dir "scipy==1.11.4"

# ── Step 6: Transformers stack ────────────────────────────────────────────
# 4.45.2 is the last version that loads SeamlessM4T tokenizer correctly
# Do NOT upgrade — 4.46+ breaks SeamlessM4T with tiktoken/SentencePiece conflict
RUN pip install --no-cache-dir \
    "transformers==4.45.2" \
    "tokenizers==0.20.3" \
    "sentencepiece>=0.2.0" \
    "tiktoken>=0.5.0" \
    "huggingface-hub>=0.23.0,<1.0" \
    "safetensors>=0.4.1" \
    "accelerate" \
    "yt-dlp"

# ── Step 7: Audio processing ──────────────────────────────────────────────
RUN pip install --no-cache-dir \
    "soundfile>=0.12.0" \
    "librosa==0.10.1" \
    "noisereduce>=3.0.0"

# ── Step 8: TTS (XTTS v2) — install WITHOUT deps to bypass numpy==1.22 pin
RUN pip install --no-cache-dir "TTS==0.22.0" --no-deps

# ── Step 9: TTS runtime deps (installed separately, numpy pin already set) -
RUN pip install --no-cache-dir \
    "trainer>=0.0.32" \
    "coqpit>=0.0.16" \
    "gruut==2.2.3" \
    "encodec>=0.1.1" \
    "inflect>=5.6.0" \
    "pysbd>=0.3.4" \
    "anyascii>=0.3.0" \
    "pandas>=1.4,<2.0" \
    "matplotlib>=3.7.0" \
    "einops>=0.6.0" \
    "unidecode>=1.3.2" \
    "num2words" \
    "nltk" \
    "umap-learn>=0.5.1" \
    "numba>=0.57.0" \
    "jieba" \
    "jamo" \
    "bangla" \
    "bnunicodenormalizer" \
    "bnnumerizer" \
    "pypinyin" \
    "spacy>=3" \
    "scikit-learn>=1.3.0" \
    "aiohttp>=3.8.1" \
    "cython>=0.29.30" \
    "g2pkk>=0.1.1" \
    "hangul-romanize"



# ── Step 11: Patch transformers tokenizer ─────────────────────────────────
# Fix: SeamlessM4T uses SentencePiece vocab but transformers 4.45.2 tries
# to parse it as tiktoken format. This one-line patch forces SentencePiece path.
RUN python3 -c "\
import os; \
path = '/usr/local/lib/python3.10/site-packages/transformers/tokenization_utils_fast.py'; \
content = open(path).read(); \
patched = content.replace('fast_tokenizer = convert_slow_tokenizer(self, from_tiktoken=True)', \
                          'fast_tokenizer = convert_slow_tokenizer(self, from_tiktoken=False)'); \
open(path, 'w').write(patched); \
print('Tokenizer patch applied' if patched != content else 'WARNING: patch not applied')"

RUN python3 -c "\
path = '/usr/local/lib/python3.10/site-packages/transformers/convert_slow_tokenizer.py'; \
content = open(path).read(); \
old = '''        try:\n            from tiktoken.load import load_tiktoken_bpe\n            bpe_ranks = load_tiktoken_bpe(tiktoken_url)\n        except Exception:\n            raise ValueError(\n                \"\`tiktoken\` is required to read a \`tiktoken\` file. Install it with \"\n                \"\`pip install tiktoken\`.\"\n            )'''; \
new = '''        try:\n            raise ModuleNotFoundError(\"skip tiktoken — use SentencePiece path\")\n        except Exception:\n            import sentencepiece as spm\n            sp = spm.SentencePieceProcessor()\n            sp.Load(tiktoken_url)\n            vocab = {sp.id_to_piece(i): i for i in range(sp.get_piece_size())}\n            return vocab, []'''; \
patched = content.replace(old, new); \
open(path, 'w').write(patched); \
print('convert_slow_tokenizer patch applied')" || echo "Patch skipped (may already be applied)"

# ── Step 12: Patch TTS torch.load for PyTorch 2.6 compatibility ───────────
# PyTorch 2.6 changed default weights_only=True which breaks TTS checkpoint loading
RUN sed -i \
    's/return torch.load(f, map_location=map_location, \*\*kwargs)/return torch.load(f, map_location=map_location, weights_only=False, **kwargs)/' \
    /usr/local/lib/python3.10/site-packages/TTS/utils/io.py \
    && echo "TTS torch.load patch applied" || echo "TTS patch skipped"

# ── Step 13: NLTK data ────────────────────────────────────────────────────
RUN python3 -c "import nltk; nltk.download('averaged_perceptron_tagger_eng'); nltk.download('cmudict')"

# ── Copy application code ──────────────────────────────────────────────────
COPY neurovox_v2.py .
COPY app.py .
COPY templates/ templates/

# ── Create data directories ────────────────────────────────────────────────
RUN mkdir -p /app/uploads /app/outputs /app/models

# ── Expose port ────────────────────────────────────────────────────────────
EXPOSE 5000

# ── Environment ───────────────────────────────────────────────────────────
ENV FLASK_ENV=production
ENV PYTHONUNBUFFERED=1
# Cache HuggingFace models inside container (or mount externally)
ENV HF_HOME=/app/models/huggingface
ENV TRANSFORMERS_CACHE=/app/models/huggingface

# ── Healthcheck ───────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:5000/ || exit 1

# ── Start server ──────────────────────────────────────────────────────────
# -k gevent         → async workers; SSE generator yields control while
#                     waiting on queue.get() so the worker never hard-blocks.
# --worker-connections 10 → each gevent worker handles up to 10 concurrent
#                     SSE streams (1 per active job) without extra processes.
# --timeout 0       → disable Gunicorn's hard timeout entirely; individual
#                     requests self-terminate when the job queue sends __DONE__.
#                     (Safe because gevent workers are non-blocking.)
CMD ["gunicorn", \
     "--bind", "0.0.0.0:5000", \
     "--workers", "1", \
     "--worker-class", "gevent", \
     "--worker-connections", "10", \
     "--timeout", "0", \
     "--keep-alive", "65", \
     "app:app"]