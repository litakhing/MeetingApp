# Meeting Transcriber — Enhanced

Local, private meeting transcription with **live microphone mode** and **file upload**.
Auto-detects English, Mandarin (中文), and Cantonese (粵語) in the same meeting.
GPU accelerated via CUDA, with CPU fallback. All processing stays on your machine.

## Features

| Feature | Description |
|---------|-------------|
| **File Upload** | Drop an audio file — transcribes with timestamps, language tags, and clean text |
| **Live Meeting** | Microphone capture — real-time transcription via WebSocket |
| **Multi-Language** | Auto-detects EN / 中文 / 粵語 per segment in the same session |
| **GPU / CPU** | Auto-detects CUDA; fallback to CPU. Model sizes for 6GB and 16GB VRAM |
| **Model Flex** | tiny → large-v3, plus English-only (.en) variants for speed |

## Requirements

- Python 3.8+
- ~600MB RAM free (small model)
- GPU optional — CUDA 11.8+ for acceleration
- Microphone (for live mode)

## Install

```bash
cd meeting-transcriber/
pip install -r requirements.txt
```

## Usage

```bash
python app.py
# Open http://localhost:5000
```

### File Upload Mode
1. Drop or select an audio file (MP3, MP4, WAV, M4A, OGG, FLAC, WEBM)
2. Choose a Whisper model
3. Click **Transcribe Meeting**
4. View result with timestamps, clean text, or grouped by language

### Live Meeting Mode
1. Click the **Live Meeting** tab
2. Choose a **multilingual model** (tiny / base / small / medium / large-v3)
3. Click **▶ Start Live** — grant microphone permission
4. Speak in English, Mandarin, or Cantonese — segments appear in real-time with language tags
5. Click **■ Stop** to end

## Model Selection Guide

| Model | VRAM | Multilingual | Best For |
|-------|------|-------------|----------|
| tiny | 6-16GB | ✅ | Fast live, limited accuracy |
| base | 6-16GB | ✅ | Good balance, 6GB GPU |
| **small** | **6-16GB** | **✅** | **Recommended** — best balance |
| medium | 16GB+ | ✅ | Higher quality, slower |
| large-v3 | 16GB only | ✅ | Best accuracy, GPU heavy |
| tiny.en | 6-16GB | ❌ English only | Fastest file transcription |
| small.en | 6-16GB | ❌ English only | Good file transcription |
| medium.en | 16GB+ | ❌ English only | Best English-only quality |

> **6GB VRAM** → use tiny, base, or small (GPU)  
> **16GB VRAM** → use small, medium, or large-v3 (GPU)  
> **CPU only** → use small or smaller (int8)

## Live Audio Pipeline

```
Browser Mic → MediaRecorder (3s chunks, Opus/WebM) → WebSocket → faster-whisper
                                                                      ↓
                                   UI ← WebSocket ← {text, language, timestamps}
```

## Notes

- First run downloads the model automatically.
- Models are cached in `~/.cache/huggingface/` after first download.
- VAD filter skips silent parts for cleaner segments.
- Live mode uses `beam_size=3` for speed; file mode uses `beam_size=5` for accuracy.
- Language auto-detection adds ~10-20ms per segment (negligible).