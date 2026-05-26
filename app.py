#!/usr/bin/env python3
"""
Meeting Transcriber - Live & File Transcription Web UI
=======================================================
Features:
  - Upload audio file for transcription (existing)
  - Live meeting transcription via microphone (NEW)
  - Multi-language: English, Mandarin (中文), Cantonese (粵語)
  - Auto language detection per segment
  - GPU (CUDA) acceleration with fallback to CPU
  - Model size selector (tiny → large-v3)

Run:
  python app.py
  Open: http://localhost:5000

Requirements:
  pip install faster-whisper flask flask-socketio eventlet
"""

import json
import os
import threading
import time
import tempfile
from pathlib import Path

import torch
from flask import Flask, request, jsonify, render_template_string, Response, stream_with_context
from flask_socketio import SocketIO, emit

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)

SUPPORTED_FORMATS = {".mp3", ".mp4", ".wav", ".m4a", ".ogg", ".flac", ".webm"}

# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------
def detect_device():
    """Return ('cuda', 'float16') if GPU available, else ('cpu', 'int8')."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_mib = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        print(f"  GPU: {gpu_name}  |  VRAM: {vram_mib:.0f} MiB")
        # For low-VRAM GPUs (< 4 GiB) use int8 on GPU, otherwise float16
        compute = "float16" if vram_mib >= 4096 else "int8_float16"
        return "cuda", compute
    print("  GPU not found — using CPU (int8)")
    return "cpu", "int8"

DEVICE, COMPUTE_TYPE = detect_device()

# ---------------------------------------------------------------------------
# Model cache (shared across modes, thread-safe)
# ---------------------------------------------------------------------------
_model_cache = {}
_model_lock = threading.Lock()

def get_model(model_size: str, device: str | None = None, compute_type: str | None = None):
    """Load or return a cached WhisperModel."""
    dev = device or DEVICE
    ct = compute_type or COMPUTE_TYPE
    # Sanity: int8_float16 not valid for CPU
    if dev == "cpu":
        ct = "int8"
    key = f"{model_size}:{dev}:{ct}"
    with _model_lock:
        if key not in _model_cache:
            print(f"  Loading model '{model_size}' on {dev} ({ct})…")
            from faster_whisper import WhisperModel
            _model_cache[key] = WhisperModel(model_size, device=dev, compute_type=ct)
            print(f"  ✓ Model '{model_size}' ready")
        return _model_cache[key]

# ---------------------------------------------------------------------------
# Language helpers
# ---------------------------------------------------------------------------
LANGUAGE_MAP = {
    "en":   ("English", "EN"),
    "zh":   ("中文 / Mandarin",  "ZH"),
    "yue":  ("粵語 / Cantonese", "YUE"),
}

def language_tag(lang_code: str) -> str:
    """Return a short display label for a language code."""
    _, tag = LANGUAGE_MAP.get(lang_code, (lang_code.upper(), lang_code.upper()))
    return tag

def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = os.urandom(24).hex()
socketio = SocketIO(app, cors_allowed_origins="*")

# ---- Live transcription session state ----
# Each connected client gets tracked so we know what model they're using
_live_sessions = {}  # sid -> {"model": str, "transcript": list}
_live_session_lock = threading.Lock()

# ===================================================================
# ROUTES
# ===================================================================

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/transcribe", methods=["POST"])
def transcribe():
    """File-upload transcription (kept from original app, enhanced)."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    model_size = request.form.get("model", "small")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        return jsonify({"error": f"Unsupported format: {suffix}"}), 400

    upload_path = UPLOAD_FOLDER / f"upload_{int(time.time())}{suffix}"
    file.save(str(upload_path))

    def generate():
        try:
            model = get_model(model_size)
            start = time.time()

            # language=None → auto-detect per segment
            segments, info = model.transcribe(
                str(upload_path),
                language=None,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500),
            )

            duration_s = info.duration or 0

            segments_out = []
            seg_count = 0

            for seg in segments:
                lang = seg.language if hasattr(seg, "language") and seg.language else "en"
                segments_out.append({
                    "start": format_timestamp(seg.start),
                    "text": seg.text.strip(),
                    "language": lang,
                    "lang_tag": language_tag(lang),
                    "lang_prob": round(getattr(seg, "language_probability", 0) * 100, 1),
                })
                seg_count += 1
                pct = min(99, int((seg.end / duration_s) * 100)) if duration_s > 0 else 0
                yield f"data: {json.dumps({'type': 'progress', 'pct': pct, 'segment': seg_count})}\n\n"

            elapsed = round(time.time() - start, 1)
            duration_str = format_timestamp(duration_s)
            yield f"data: {json.dumps({'type': 'done', 'segments': segments_out, 'duration': duration_str, 'elapsed': elapsed, 'model': model_size})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
        finally:
            if upload_path.exists():
                upload_path.unlink()

    return Response(stream_with_context(generate()), mimetype="text/event-stream")


# ===================================================================
# WEBSOCKET — Live Transcription
# ===================================================================

@socketio.on("connect")
def on_connect():
    print(f"  [WS] Client connected: {request.sid}")
    with _live_session_lock:
        _live_sessions[request.sid] = {"model": "small", "transcript": []}
    emit("connected", {"status": "ok", "device": DEVICE, "compute": COMPUTE_TYPE})


@socketio.on("disconnect")
def on_disconnect():
    print(f"  [WS] Client disconnected: {request.sid}")
    with _live_session_lock:
        _live_sessions.pop(request.sid, None)


@socketio.on("set_model")
def on_set_model(data):
    """Client selects a model for their live session."""
    model_size = data.get("model", "small")
    with _live_session_lock:
        if request.sid in _live_sessions:
            _live_sessions[request.sid]["model"] = model_size
    # Warm the cache in background so first chunk is fast
    threading.Thread(target=lambda: get_model(model_size), daemon=True).start()
    emit("model_set", {"model": model_size})


@socketio.on("audio_chunk")
def on_audio_chunk(data):
    """
    Receive a binary audio chunk (WebM/Opus from browser MediaRecorder),
    transcribe it, and return segments with language tags.
    """
    sid = request.sid
    if not data or len(data) < 100:
        return  # skip tiny/empty chunks

    with _live_session_lock:
        session = _live_sessions.get(sid)
        if not session:
            return
        model_size = session["model"]

    tmp_path = None
    try:
        # Write raw binary to temp file — faster-whisper reads via ffmpeg
        tmp_file = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
        tmp_file.write(data)
        tmp_path = tmp_file.name
        tmp_file.close()

        model = get_model(model_size)
        segments, _ = model.transcribe(
            tmp_path,
            language=None,               # auto-detect per segment
            beam_size=3,                 # faster for live
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=300),
            condition_on_previous_text=False,  # avoid repetition
            no_speech_threshold=0.6,     # filter pure silence
        )

        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue

            lang = seg.language if hasattr(seg, "language") and seg.language else "en"
            lang_prob = round(getattr(seg, "language_probability", 0) * 100, 1)

            segment_data = {
                "text": text,
                "language": lang,
                "lang_tag": language_tag(lang),
                "lang_prob": lang_prob,
                "start": format_timestamp(seg.start),
                "end": format_timestamp(seg.end),
            }

            # Save to session transcript
            with _live_session_lock:
                if sid in _live_sessions:
                    _live_sessions[sid]["transcript"].append(segment_data)

            emit("segment", segment_data)

    except Exception as e:
        print(f"  [WS] Transcribe error: {e}")
        emit("error", {"message": str(e)})
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@socketio.on("get_full_transcript")
def on_get_full():
    """Return the full accumulated transcript for this session."""
    with _live_session_lock:
        segs = list(_live_sessions.get(request.sid, {}).get("transcript", []))
    emit("full_transcript", {"segments": segs, "count": len(segs)})


@socketio.on("clear_transcript")
def on_clear():
    with _live_session_lock:
        if request.sid in _live_sessions:
            _live_sessions[request.sid]["transcript"] = []
    emit("transcript_cleared")


# ===================================================================
# HTML / UI (inline template)
# ===================================================================

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Meeting Transcriber — Live &amp; File</title>
<script src="https://cdn.socket.io/4.7.5/socket.io.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface2: #151520;
    --border: #1e1e2e;
    --accent: #00e5a0;
    --accent2: #7b61ff;
    --text: #e8e8f0;
    --muted: #555570;
    --error: #ff4d6d;

    --tag-en: #00bcd4;
    --tag-zh: #ff9800;
    --tag-yue: #e91e63;
    --tag-other: #9e9e9e;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Mono', monospace;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 40px 20px;
    background-image:
      radial-gradient(ellipse at 20% 10%, rgba(0,229,160,0.04) 0%, transparent 50%),
      radial-gradient(ellipse at 80% 80%, rgba(123,97,255,0.05) 0%, transparent 50%);
  }

  header { text-align: center; margin-bottom: 40px; animation: fadeDown 0.6s ease both; }
  header h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(1.8rem, 4vw, 2.8rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
  }
  header p { margin-top: 8px; color: var(--muted); font-size: 0.8rem; letter-spacing: 0.03em; }
  .device-badge {
    display: inline-block; font-size: 0.65rem; padding: 3px 10px;
    border-radius: 20px; background: rgba(0,229,160,0.12);
    color: var(--accent); letter-spacing: 0.05em; margin-top: 6px;
  }

  /* ---- Tabs ---- */
  .mode-tabs { display: flex; gap: 0; margin-bottom: 28px; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
  .mode-tab {
    flex: 1; padding: 12px 20px; text-align: center; cursor: pointer;
    font-family: 'Syne', sans-serif; font-size: 0.8rem; font-weight: 700;
    letter-spacing: 0.05em; text-transform: uppercase; transition: all 0.2s;
    background: transparent; color: var(--muted); border: none;
  }
  .mode-tab.active { background: var(--accent); color: #0a0a0f; }
  .mode-tab:not(.active):hover { background: rgba(0,229,160,0.06); color: var(--text); }
  .mode-tab:first-child { border-right: 1px solid var(--border); }

  /* ---- Cards ---- */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px 24px;
    width: 100%;
    max-width: 720px;
    margin-bottom: 20px;
    animation: fadeUp 0.6s ease both;
  }
  .card:nth-child(3) { animation-delay: 0.05s; }

  .card-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.65rem; font-weight: 700;
    letter-spacing: 0.15em; text-transform: uppercase;
    color: var(--accent2); margin-bottom: 14px;
  }

  /* ---- Model grid ---- */
  .model-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  .model-option {
    border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 10px; cursor: pointer; transition: all 0.2s; position: relative;
  }
  .model-option input { position: absolute; opacity: 0; pointer-events: none; }
  .model-option:hover { border-color: var(--accent2); }
  .model-option.selected { border-color: var(--accent); background: rgba(0,229,160,0.05); }
  .model-name { font-family: 'Syne', sans-serif; font-weight: 700; font-size: 0.88rem; }
  .model-meta { font-size: 0.65rem; color: var(--muted); line-height: 1.5; margin-top: 4px; }
  .model-badge {
    display: inline-block; font-size: 0.6rem; padding: 1px 7px;
    border-radius: 20px; background: rgba(0,229,160,0.13);
    color: var(--accent); margin-top: 5px; letter-spacing: 0.03em;
  }
  .model-vram {
    display: inline-block; font-size: 0.6rem; padding: 1px 7px;
    border-radius: 20px; background: rgba(123,97,255,0.13);
    color: var(--accent2); margin-top: 5px; letter-spacing: 0.03em;
  }

  /* ---- Dropzone ---- */
  .dropzone {
    border: 2px dashed var(--border); border-radius: 12px; padding: 36px 20px;
    text-align: center; cursor: pointer; transition: all 0.2s; position: relative;
  }
  .dropzone:hover, .dropzone.dragover { border-color: var(--accent); background: rgba(0,229,160,0.03); }
  .dropzone input[type=file] { position: absolute; inset: 0; opacity: 0; cursor: pointer; }
  .dropzone-icon { font-size: 2rem; margin-bottom: 8px; display: block; }
  .dropzone p { color: var(--muted); font-size: 0.78rem; line-height: 1.5; }
  .dropzone .filename { color: var(--accent); font-weight: 500; margin-top: 6px; font-size: 0.85rem; }

  /* ---- Buttons ---- */
  .btn {
    width: 100%; padding: 14px;
    background: linear-gradient(135deg, var(--accent), #00c484);
    color: #0a0a0f; font-family: 'Syne', sans-serif;
    font-weight: 700; font-size: 0.9rem; letter-spacing: 0.05em;
    border: none; border-radius: 12px;
    cursor: pointer; transition: all 0.2s; margin-top: 14px;
  }
  .btn:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 6px 20px rgba(0,229,160,0.2); }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }

  .btn-danger {
    background: linear-gradient(135deg, var(--error), #d32f4f);
    color: white;
  }

  /* ---- Progress (file upload) ---- */
  .progress-wrap { display: none; margin-top: 20px; }
  .progress-wrap.visible { display: block; }
  .progress-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  .progress-label { font-size: 0.72rem; color: var(--muted); }
  .progress-pct { font-family: 'Syne', sans-serif; font-weight: 800; font-size: 1rem; color: var(--accent); transition: all 0.3s ease; }
  .progress-bar-bg { height: 6px; background: var(--border); border-radius: 4px; overflow: hidden; margin-bottom: 6px; }
  .progress-bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); border-radius: 4px; width: 0%; transition: width 0.4s ease; }
  .progress-sub { font-size: 0.68rem; color: var(--muted); }

  /* ---- Live indicator ---- */
  .live-indicator {
    display: none; align-items: center; gap: 8px;
    padding: 10px 16px; background: rgba(0,229,160,0.06);
    border: 1px solid rgba(0,229,160,0.2); border-radius: 10px;
    margin-top: 12px;
  }
  .live-indicator.visible { display: flex; }
  .live-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--error); animation: pulse-dot 1.5s ease-in-out infinite;
  }
  .live-dot.recording { background: #ff1744; }
  @keyframes pulse-dot { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }
  .live-text { font-size: 0.75rem; color: var(--accent); font-weight: 500; }

  .live-controls { display: flex; gap: 8px; margin-top: 12px; }
  .live-controls .btn { flex: 1; margin-top: 0; }

  /* ---- Result ---- */
  .result-wrap { display: none; }
  .result-wrap.visible { display: block; }

  .result-tabs { display: flex; gap: 6px; margin-bottom: 12px; }
  .tab {
    padding: 6px 14px; border-radius: 8px; font-size: 0.72rem;
    font-weight: 500; cursor: pointer; border: 1px solid var(--border);
    background: transparent; color: var(--muted); transition: all 0.2s; font-family: 'DM Mono', monospace;
  }
  .tab.active { background: var(--accent); color: #0a0a0f; border-color: var(--accent); font-weight: 700; }

  .transcript-box {
    background: #0d0d15; border: 1px solid var(--border);
    border-radius: 10px; padding: 16px;
    max-height: 400px; overflow-y: auto;
    font-size: 0.8rem; line-height: 1.8;
  }

  .transcript-box .ts { color: var(--accent2); font-weight: 400; user-select: none; margin-right: 4px; }
  .transcript-box .lang-tag {
    display: inline-block; font-size: 0.6rem; font-weight: 700;
    padding: 1px 6px; border-radius: 4px; margin-right: 4px; vertical-align: middle;
    letter-spacing: 0.03em;
  }
  .lang-EN  { background: rgba(0,188,212,0.2); color: var(--tag-en); }
  .lang-ZH  { background: rgba(255,152,0,0.2);  color: var(--tag-zh); }
  .lang-YUE { background: rgba(233,30,99,0.2);  color: var(--tag-yue); }

  .live-transcript-box {
    background: #0d0d15; border: 1px solid var(--border);
    border-radius: 10px; padding: 16px;
    min-height: 200px; max-height: 500px; overflow-y: auto;
    font-size: 0.85rem; line-height: 1.9;
  }
  .live-transcript-box .segment-row {
    padding: 4px 0;
    border-bottom: 1px solid rgba(255,255,255,0.03);
  }
  .live-transcript-box .segment-row:last-child { border-bottom: none; }

  .stats { display: flex; gap: 16px; margin-bottom: 12px; flex-wrap: wrap; }
  .stat { font-size: 0.7rem; color: var(--muted); }
  .stat strong { color: var(--accent); font-weight: 500; }

  .copy-btn {
    margin-top: 10px; padding: 8px 18px;
    background: transparent; border: 1px solid var(--border);
    color: var(--text); border-radius: 8px; cursor: pointer;
    font-family: 'DM Mono', monospace; font-size: 0.75rem; transition: all 0.2s;
  }
  .copy-btn:hover { border-color: var(--accent); color: var(--accent); }

  .error-msg {
    color: var(--error); font-size: 0.78rem; padding: 10px 14px;
    background: rgba(255,77,109,0.08); border: 1px solid rgba(255,77,109,0.2);
    border-radius: 8px; margin-top: 10px; display: none;
  }
  .error-msg.visible { display: block; }

  /* Hide file-upload-mode vs live-mode sections */
  .mode-section { display: block; }
  .mode-section.hidden { display: none; }

  @keyframes fadeDown {
    from { opacity: 0; transform: translateY(-12px); }
    to { opacity: 1; transform: translateY(0); }
  }
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
  }
  ::-webkit-scrollbar { width: 5px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
</head>
<body>

<header>
  <h1>Meeting Transcriber</h1>
  <p>
    faster-whisper · Live Mic · File Upload · EN / 中文 / 粵語
    &middot; {% if 'cuda' in device %}GPU{% else %}CPU{% endif %}
  </p>
  <span class="device-badge">{{ device }} · {{ compute }}</span>
</header>

<!-- Mode Tabs -->
<div class="mode-tabs">
  <button class="mode-tab active" onclick="switchMode('file')">📁 File Upload</button>
  <button class="mode-tab" onclick="switchMode('live')">🎤 Live Meeting</button>
</div>

<!-- ===================== Model Card (shared) ===================== -->
<div class="card">
  <div class="card-label">Whisper Model</div>
  <div class="model-grid" id="modelGrid">
    <label class="model-option" onclick="selectModel(this, 'tiny')">
      <input type="radio" name="model" value="tiny">
      <div class="model-name">tiny</div>
      <div class="model-meta">~390MB<br>Fast · multilingual</div>
      <span class="model-vram">6-16GB</span>
    </label>
    <label class="model-option" onclick="selectModel(this, 'base')">
      <input type="radio" name="model" value="base">
      <div class="model-name">base</div>
      <div class="model-meta">~500MB<br>Fast · multilingual</div>
      <span class="model-vram">6-16GB</span>
    </label>
    <label class="model-option selected" onclick="selectModel(this, 'small')">
      <input type="radio" name="model" value="small" checked>
      <div class="model-name">small</div>
      <div class="model-meta">~600MB RAM<br>Balanced · multilingual</div>
      <span class="model-badge">RECOMMENDED</span>
    </label>
    <label class="model-option" onclick="selectModel(this, 'medium')">
      <input type="radio" name="model" value="medium">
      <div class="model-name">medium</div>
      <div class="model-meta">~1.5GB RAM<br>Slower · multilingual</div>
      <span class="model-vram">16GB rec</span>
    </label>
    <label class="model-option" onclick="selectModel(this, 'large-v3')">
      <input type="radio" name="model" value="large-v3">
      <div class="model-name">large-v3</div>
      <div class="model-meta">~3GB RAM<br>Highest accuracy</div>
      <span class="model-vram">16GB only</span>
    </label>
    <label class="model-option" onclick="selectModel(this, 'tiny.en')">
      <input type="radio" name="model" value="tiny.en">
      <div class="model-name">tiny.en</div>
      <div class="model-meta">~390MB<br>EN-only · Fastest</div>
      <span class="model-vram">6-16GB</span>
    </label>
    <label class="model-option" onclick="selectModel(this, 'small.en')">
      <input type="radio" name="model" value="small.en">
      <div class="model-name">small.en</div>
      <div class="model-meta">~600MB<br>EN-only · Great</div>
      <span class="model-vram">6-16GB</span>
    </label>
    <label class="model-option" onclick="selectModel(this, 'medium.en')">
      <input type="radio" name="model" value="medium.en">
      <div class="model-name">medium.en</div>
      <div class="model-meta">~1.5GB<br>EN-only · Best</div>
      <span class="model-vram">16GB rec</span>
    </label>
  </div>
  <p style="font-size:0.65rem;color:var(--muted);margin-top:8px;">
    ⋮ Multilingual models (auto-detect EN/中文/粵語) &nbsp;|&nbsp; .en models = English only
  </p>
</div>

<!-- ===================== FILE UPLOAD MODE ===================== -->
<div class="card mode-section" id="fileSection">
  <div class="card-label">Audio File</div>
  <div class="dropzone" id="dropzone">
    <input type="file" id="fileInput" accept=".mp3,.mp4,.wav,.m4a,.ogg,.flac,.webm">
    <span class="dropzone-icon">🎙</span>
    <p>Drop your meeting audio here<br>or click to browse</p>
    <p>MP3, MP4, WAV, M4A, OGG, FLAC, WEBM</p>
    <div class="filename" id="filename"></div>
  </div>

  <button class="btn" id="transcribeBtn" onclick="startTranscribe()" disabled>
    Transcribe Meeting
  </button>

  <div class="progress-wrap" id="progressWrap">
    <div class="progress-header">
      <div class="progress-label" id="progressLabel">Starting...</div>
      <div class="progress-pct" id="progressPct">0%</div>
    </div>
    <div class="progress-bar-bg"><div class="progress-bar-fill" id="progressFill"></div></div>
    <div class="progress-sub" id="progressSub"></div>
  </div>

  <div class="error-msg" id="fileErrorMsg"></div>
</div>

<!-- ===================== LIVE MEETING MODE ===================== -->
<div class="card mode-section hidden" id="liveSection">
  <div class="card-label">Live Meeting — Microphone</div>
  <p style="font-size:0.75rem;color:var(--muted);margin-bottom:12px;">
    Auto-detects English, Mandarin (中文), and Cantonese (粵語) in real time.
    Audio is processed locally — never leaves your machine.
  </p>

  <div class="live-controls">
    <button class="btn" id="startLiveBtn" onclick="startLive()">▶ Start Live</button>
    <button class="btn btn-danger" id="stopLiveBtn" onclick="stopLive()" disabled>■ Stop</button>
  </div>

  <div class="live-indicator" id="liveIndicator">
    <div class="live-dot" id="liveDot"></div>
    <span class="live-text">Recording &amp; transcribing live…</span>
    <span style="margin-left:auto;font-size:0.65rem;color:var(--muted)" id="liveChunks">0 segments</span>
  </div>

  <div class="error-msg" id="liveErrorMsg"></div>

  <div style="margin-top:16px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <span style="font-family:'Syne',sans-serif;font-size:0.65rem;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:var(--accent2);">Live Transcript</span>
      <button class="copy-btn" style="margin:0;" onclick="copyLiveText()">📋 Copy all</button>
    </div>
    <div class="live-transcript-box" id="liveTranscriptBox">
      <p style="color:var(--muted);font-size:0.75rem;" id="livePlaceholder">Start recording to see live transcription…</p>
    </div>
  </div>
</div>

<!-- ===================== RESULT (file upload) ===================== -->
<div class="card result-wrap" id="resultCard">
  <div class="card-label">Transcript</div>
  <div class="stats" id="statsRow"></div>
  <div class="result-tabs">
    <button class="tab active" onclick="switchResultTab('timestamps')">With Timestamps</button>
    <button class="tab" onclick="switchResultTab('clean')">Clean Text</button>
    <button class="tab" onclick="switchResultTab('languages')">By Language</button>
  </div>
  <div class="transcript-box" id="transcriptBox"></div>
  <button class="copy-btn" onclick="copyResultText()">Copy to clipboard</button>
</div>

<script>
  // ---- State ----
  let selectedModel = 'small';
  let selectedFile = null;
  let transcriptData = { timestamps: '', clean: '', languages: '' };
  let currentResultTab = 'timestamps';
  let currentMode = 'file';

  let socket = null;
  let mediaRecorder = null;
  let liveStream = null;
  let isLiveActive = false;
  let liveSegments = [];

  // ---- Model selection ----
  function selectModel(el, model) {
    document.querySelectorAll('.model-option').forEach(e => e.classList.remove('selected'));
    el.classList.add('selected');
    selectedModel = model;
    // Notify live session if connected
    if (socket && socket.connected) {
      socket.emit('set_model', { model: model });
    }
  }

  // ---- Mode switching ----
  function switchMode(mode) {
    currentMode = mode;
    document.querySelectorAll('.mode-tab').forEach((t, i) => {
      t.classList.toggle('active', (i === 0) === (mode === 'file'));
    });
    document.getElementById('fileSection').classList.toggle('hidden', mode !== 'file');
    document.getElementById('liveSection').classList.toggle('hidden', mode !== 'live');
  }

  // ---- File upload ----
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');

  fileInput.addEventListener('change', e => { if (e.target.files[0]) setFile(e.target.files[0]); });
  dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', e => {
    e.preventDefault(); dropzone.classList.remove('dragover');
    if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
  });

  function setFile(file) {
    selectedFile = file;
    document.getElementById('filename').textContent = '📄 ' + file.name;
    document.getElementById('transcribeBtn').disabled = false;
  }

  // ---- File transcription ----
  async function startTranscribe() {
    if (!selectedFile) return;

    document.getElementById('fileErrorMsg').classList.remove('visible');
    document.getElementById('resultCard').classList.remove('visible');
    document.getElementById('progressWrap').classList.add('visible');
    document.getElementById('transcribeBtn').disabled = true;

    setProgress(5, 'Uploading file…', '');

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('model', selectedModel);

    try {
      const res = await fetch('/transcribe', { method: 'POST', body: formData });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: 'Unknown error' }));
        showFileError(err.error || 'Transcription failed.');
        document.getElementById('progressWrap').classList.remove('visible');
        document.getElementById('transcribeBtn').disabled = false;
        return;
      }

      setProgress(10, 'Loading model…', 'First run downloads the model — subsequent runs are instant');

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let finalData = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const parts = buffer.split('\n\n');
        buffer = parts.pop();

        for (const part of parts) {
          const line = part.trim();
          if (!line.startsWith('data: ')) continue;
          let msg;
          try { msg = JSON.parse(line.slice(6)); } catch { continue; }

          if (msg.type === 'progress') {
            const scaled = 10 + (msg.pct * 0.85);
            setProgress(scaled, 'Transcribing…',
              `Audio processed: <span>${msg.pct}%</span> &middot; Segments: <span>${msg.segment}</span>`);
          } else if (msg.type === 'done') {
            finalData = msg;
          } else if (msg.type === 'error') {
            showFileError(msg.error);
            document.getElementById('progressWrap').classList.remove('visible');
            document.getElementById('transcribeBtn').disabled = false;
            return;
          }
        }
      }

      if (!finalData) {
        showFileError('No data received. Check server console.');
        document.getElementById('progressWrap').classList.remove('visible');
        document.getElementById('transcribeBtn').disabled = false;
        return;
      }

      setProgress(100, 'Done! ✓', `Completed in <span>${finalData.elapsed}s</span>`);

      let tsHtml = '';
      let langHtml = '';
      const langGroups = {};
      for (const seg of finalData.segments) {
        const tagHtml = `<span class="lang-tag lang-${seg.lang_tag}">${seg.lang_tag}</span>`;
        tsHtml += `<div><span class="ts">[${seg.start}]</span> ${tagHtml}${escapeHtml(seg.text)}</div>\n`;
        const l = seg.language || 'en';
        if (!langGroups[l]) langGroups[l] = [];
        langGroups[l].push(seg.text);
      }
      for (const [lang, texts] of Object.entries(langGroups)) {
        const tag = seg_lang_tag(lang);
        langHtml += `<div style="margin-bottom:10px;"><span class="lang-tag lang-${tag}">${tag}</span> ${texts.join(' ')}</div>\n`;
      }

      transcriptData.timestamps = tsHtml;
      transcriptData.clean = finalData.segments.map(s => s.text).join(' ');
      transcriptData.languages = langHtml;

      document.getElementById('statsRow').innerHTML = `
        <div class="stat">Duration: <strong>${finalData.duration}</strong></div>
        <div class="stat">Segments: <strong>${finalData.segments.length}</strong></div>
        <div class="stat">Time: <strong>${finalData.elapsed}s</strong></div>
        <div class="stat">Model: <strong>${finalData.model}</strong></div>
      `;

      renderResultTab();
      document.getElementById('resultCard').classList.add('visible');
      setTimeout(() => {
        document.getElementById('progressWrap').classList.remove('visible');
        document.getElementById('transcribeBtn').disabled = false;
      }, 2000);

    } catch (err) {
      showFileError('Network error: ' + err.message);
      document.getElementById('progressWrap').classList.remove('visible');
      document.getElementById('transcribeBtn').disabled = false;
    }
  }

  function seg_lang_tag(lang) {
    const m = { 'en': 'EN', 'zh': 'ZH', 'yue': 'YUE' };
    return m[lang] || lang.toUpperCase();
  }

  // ---- Live transcription ----
  async function startLive() {
    const btn = document.getElementById('startLiveBtn');
    const stopBtn = document.getElementById('stopLiveBtn');
    const errorEl = document.getElementById('liveErrorMsg');
    errorEl.classList.remove('visible');

    try {
      // Request mic
      liveStream = await navigator.mediaDevices.getUserMedia({ audio: true });

      // Connect WebSocket
      socket = io();
      socket.on('connect', () => {
        socket.emit('set_model', { model: selectedModel });
      });
      socket.on('connected', (data) => {
        // console.log('WS ready', data);
      });
      socket.on('segment', (data) => {
        addLiveSegment(data);
      });
      socket.on('error', (data) => {
        showLiveError(data.message || 'Transcription error');
      });
      socket.on('disconnect', () => {
        if (isLiveActive) stopLiveInternal();
      });

      // Wait for socket connection
      await new Promise((resolve, reject) => {
        const timeout = setTimeout(() => reject(new Error('Socket connection timeout')), 8000);
        socket.on('connect', () => { clearTimeout(timeout); resolve(); });
        socket.on('connect_error', (err) => { clearTimeout(timeout); reject(err); });
      });

      // Start MediaRecorder
      const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : 'audio/webm';
      mediaRecorder = new MediaRecorder(liveStream, { mimeType });

      mediaRecorder.ondataavailable = async (event) => {
        if (event.data.size > 0 && socket && socket.connected) {
          const buf = await event.data.arrayBuffer();
          socket.emit('audio_chunk', new Uint8Array(buf));
        }
      };

      mediaRecorder.onerror = (e) => {
        showLiveError('MediaRecorder error: ' + e.message);
      };

      mediaRecorder.start(3000); // chunk every 3 seconds
      isLiveActive = true;

      // UI
      btn.disabled = true;
      stopBtn.disabled = false;
      document.getElementById('liveIndicator').classList.add('visible');
      document.getElementById('liveDot').classList.add('recording');
      document.getElementById('livePlaceholder').textContent = '';

    } catch (err) {
      if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        showLiveError('Microphone access denied. Please allow mic permission and try again.');
      } else {
        showLiveError(err.message || 'Failed to start live transcription.');
      }
      stopLiveInternal();
    }
  }

  function addLiveSegment(data) {
    const tagHtml = `<span class="lang-tag lang-${data.lang_tag}">${data.lang_tag}</span>`;
    const textHtml = `<span class="ts">[${data.start}]</span> ${tagHtml} ${escapeHtml(data.text)}`;

    const row = document.createElement('div');
    row.className = 'segment-row';
    row.innerHTML = textHtml;

    const box = document.getElementById('liveTranscriptBox');
    box.appendChild(row);
    box.scrollTop = box.scrollHeight;

    document.getElementById('liveChunks').textContent = box.children.length + ' segments';

    // Track for copy
    liveSegments.push(data);
  }

  function stopLive() {
    stopLiveInternal();
  }

  function stopLiveInternal() {
    isLiveActive = false;

    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
      mediaRecorder.stop();
    }
    if (liveStream) {
      liveStream.getTracks().forEach(t => t.stop());
    }
    if (socket) {
      socket.disconnect();
      socket = null;
    }

    document.getElementById('startLiveBtn').disabled = false;
    document.getElementById('stopLiveBtn').disabled = true;
    document.getElementById('liveIndicator').classList.remove('visible');
  }

  function copyLiveText() {
    const text = liveSegments.map(s => `[${s.start}] [${s.lang_tag}] ${s.text}`).join('\n');
    navigator.clipboard.writeText(text).then(() => {
      const btn = document.querySelector('.copy-btn');
      // don't override all copy buttons; find the specific one
    });
    // Simple feedback
    const btns = document.querySelectorAll('.copy-btn');
    for (const b of btns) {
      if (b.textContent === '📋 Copy all') {
        const orig = b.textContent;
        b.textContent = '✓ Copied!';
        setTimeout(() => b.textContent = orig, 2000);
      }
    }
  }

  // ---- Result tabs ----
  function switchResultTab(tab) {
    currentResultTab = tab;
    document.querySelectorAll('.result-tabs .tab').forEach((t, i) => {
      const map = ['timestamps', 'clean', 'languages'];
      t.classList.toggle('active', map[i] === tab);
    });
    renderResultTab();
  }

  function renderResultTab() {
    const box = document.getElementById('transcriptBox');
    if (currentResultTab === 'timestamps') box.innerHTML = transcriptData.timestamps;
    else if (currentResultTab === 'clean') box.textContent = transcriptData.clean;
    else box.innerHTML = transcriptData.languages;
  }

  // ---- Helpers ----
  function setProgress(pct, label, sub) {
    document.getElementById('progressFill').style.width = Math.round(pct) + '%';
    document.getElementById('progressPct').textContent = Math.round(pct) + '%';
    if (label !== undefined) document.getElementById('progressLabel').innerHTML = label;
    if (sub !== undefined) document.getElementById('progressSub').innerHTML = sub;
  }

  function showFileError(msg) {
    const el = document.getElementById('fileErrorMsg');
    el.textContent = msg; el.classList.add('visible');
  }
  function showLiveError(msg) {
    const el = document.getElementById('liveErrorMsg');
    el.textContent = msg; el.classList.add('visible');
  }

  function copyResultText() {
    const text = currentResultTab === 'clean'
      ? transcriptData.clean
      : transcriptData.timestamps.replace(/<[^>]+>/g, '');
    navigator.clipboard.writeText(text).then(() => {
      const btn = document.querySelector('.result-wrap .copy-btn');
      btn.textContent = '✓ Copied!';
      setTimeout(() => btn.textContent = 'Copy to clipboard', 2000);
    });
  }

  function escapeHtml(str) {
    return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }

  // ---- Clean up on page unload ----
  window.addEventListener('beforeunload', () => {
    if (isLiveActive) stopLiveInternal();
  });
</script>
</body>
</html>"""


# ===================================================================
# Main
# ===================================================================
if __name__ == "__main__":
    print("╔══════════════════════════════════════════════╗")
    print("║       Meeting Transcriber — Enhanced         ║")
    print("╠══════════════════════════════════════════════╣")
    print(f"║  Device:  {DEVICE:<15}        ║")
    print(f"║  Compute: {COMPUTE_TYPE:<15}        ║")
    print(f"║  Models:  tiny → large-v3 (+ EN variants)  ║")
    print(f"║  Live:    WebSocket (EN/中文/粵語)          ║")
    print("╠══════════════════════════════════════════════╣")
    print("║  Open:  http://localhost:5000                ║")
    print("║  Press  Ctrl+C  to stop                      ║")
    print("╚══════════════════════════════════════════════╝")

    socketio.run(
        app,
        host="127.0.0.1",
        port=5000,
        debug=False,
        allow_unsafe_werkzeug=True,
    )