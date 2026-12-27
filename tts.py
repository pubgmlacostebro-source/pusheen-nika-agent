"""Fast, warm, natural Russian Neural TTS -> studio-filtered WAV 16kHz 16-bit mono.

Optimized for smartwatch micro-speakers (Waveshare ESP32-S3-Touch-AMOLED-1.75C):
  - Direct gemini-3.8-flash-tts (skips blocked cloud edge-tts timeouts & 429 retries!)
  - Soft warm human voices: Sulafat (Warm), Vindemiatrix (Gentle), Leda (Youthful)
  - Exact 3:2 rational Windowed-Sinc low-pass anti-aliasing resampler (24kHz -> 16kHz)
    so there is ZERO metallic/robotic aliasing buzz on a tiny 16kHz speaker!
  - Soft tanh headroom limiter + silence trimming for instant, warm playback.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
import shutil
import subprocess
import time
import wave
from typing import Optional

import edge_tts
import httpx
import numpy as np

logger = logging.getLogger("pusheen-agent.tts")

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit signed PCM

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

_TTS_CACHE: dict[tuple[str, str], bytes] = {}
_EDGE_COOLDOWN_UNTIL: float = 0.0
_TTS_HTTP_CLIENT: Optional[httpx.AsyncClient] = None

# Precomputed 63-tap Blackman windowed-sinc anti-aliasing low-pass filter for 48kHz -> 16kHz (fc = 6.2 kHz)
# Cuts all 8-12 kHz aliasing & harsh micro-speaker sibilance -> silky warm voice!
def _build_sinc_lpf(num_taps: int, cutoff_norm: float) -> np.ndarray:
    n = np.arange(num_taps, dtype=np.float32) - (num_taps - 1) / 2.0
    h = 2.0 * cutoff_norm * np.sinc(2.0 * cutoff_norm * n)
    w = np.blackman(num_taps).astype(np.float32)
    h = h * w
    h /= np.sum(h)
    return h.astype(np.float32)


_LPF_48K_TO_16K = _build_sinc_lpf(63, 6200.0 / 48000.0)


def _get_tts_client() -> httpx.AsyncClient:
    global _TTS_HTTP_CLIENT
    if _TTS_HTTP_CLIENT is None or _TTS_HTTP_CLIENT.is_closed:
        _TTS_HTTP_CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=6, max_connections=12, keepalive_expiry=120.0),
        )
    return _TTS_HTTP_CLIENT


def clean_text_for_speech(text: str) -> str:
    """Normalize text & strip markdown/symbols so TTS speaks cleanly in Russian."""
    if not text:
        return ""
    s = text.replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"(?<!\w)-(\d+)", r"минус \1", s)
    s = re.sub(r"(?<!\w)\+(\d+)", r"плюс \1", s)
    s = s.replace("°C", " градусов").replace("°", " градусов")
    s = re.sub(r"[#*_~•·]", " ", s)
    s = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(TARGET_SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _warm_master_and_trim(samples: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Trim dead leading/trailing silence & apply soft warm limiting for clean micro-speaker audio."""
    if len(samples) < 64:
        return samples

    # Remove tiny DC offset
    samples = samples - float(np.mean(samples))

    # Trim dead silence at edges (keep 50ms cozy margin)
    abs_s = np.abs(samples)
    peak = float(np.max(abs_s)) if len(abs_s) else 0.0
    if peak < 10.0:
        return samples

    thresh = max(180.0, peak * 0.015)
    nz = np.flatnonzero(abs_s > thresh)
    if len(nz) > 0:
        pad = int(sr * 0.05)
        start = max(0, int(nz[0]) - pad)
        end = min(len(samples), int(nz[-1]) + pad)
        samples = samples[start:end]

    # Gentle warm normalization with soft tanh saturation so tiny speaker never clips or rattles
    norm = samples / (peak + 1e-6)
    warm = np.tanh(norm * 1.12) / np.tanh(1.12)
    return warm * (0.82 * 32767.0)


def resample_pcm16_mono_to_wav16k(pcm_bytes: bytes, src_rate: int = 24000) -> bytes:
    """High-quality anti-aliased resampling to 16kHz 16-bit mono WAV (zero robotic aliasing!)."""
    if not pcm_bytes:
        return b""
    n_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = np.frombuffer(pcm_bytes[:n_bytes], dtype="<i2").astype(np.float32)
    if len(samples) < 2:
        return _pcm_to_wav(samples.astype("<i2").tobytes(), TARGET_SAMPLE_RATE)

    if src_rate == 24000:
        # Exact rational 2:3 polyphase resampling (24kHz * 2 = 48kHz -> 6.2kHz Blackman-Sinc LPF -> /3 = 16kHz)
        up2 = np.zeros(len(samples) * 2, dtype=np.float32)
        up2[0::2] = samples * 2.0
        filtered = np.convolve(up2, _LPF_48K_TO_16K, mode="same")
        out = filtered[::3]
    elif src_rate == TARGET_SAMPLE_RATE:
        out = samples
    else:
        if src_rate > TARGET_SAMPLE_RATE:
            cutoff = min(0.45, (6400.0 / float(src_rate)))
            lpf = _build_sinc_lpf(45, cutoff)
            samples = np.convolve(samples, lpf, mode="same")
        out_len = max(1, int(round(len(samples) * TARGET_SAMPLE_RATE / float(src_rate))))
        x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        out = np.interp(x_new, x_old, samples).astype(np.float32)

    mastered = _warm_master_and_trim(out, TARGET_SAMPLE_RATE)
    pcm16 = np.clip(np.round(mastered), -32768, 32767).astype("<i2").tobytes()
    return _pcm_to_wav(pcm16, TARGET_SAMPLE_RATE)


def _mp3_bytes_to_wav_pyav(mp3_bytes: bytes) -> bytes:
    import av

    in_buf = io.BytesIO(mp3_bytes)
    pcm_chunks: list[bytes] = []

    with av.open(in_buf, format="mp3") as container:
        resampler = av.AudioResampler(
            format="s16",
            layout="mono",
            rate=TARGET_SAMPLE_RATE,
        )
        for frame in container.decode(audio=0):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rf in resampled_frames:
                if rf is not None and rf.samples > 0:
                    arr = rf.to_ndarray()
                    pcm_chunks.append(arr.reshape(-1)[: rf.samples].astype("<i2").tobytes())

        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rf in flushed:
                if rf is not None and rf.samples > 0:
                    arr = rf.to_ndarray()
                    pcm_chunks.append(arr.reshape(-1)[: rf.samples].astype("<i2").tobytes())

    return resample_pcm16_mono_to_wav16k(b"".join(pcm_chunks), TARGET_SAMPLE_RATE)


def _mp3_bytes_to_wav_ffmpeg(mp3_bytes: bytes) -> bytes:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Neither PyAV ('av') nor 'ffmpeg' CLI is available to decode MP3 -> WAV")

    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=mp3_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        timeout=15,
    )
    return proc.stdout


def convert_mp3_to_wav_16k_mono(mp3_bytes: bytes) -> bytes:
    try:
        return _mp3_bytes_to_wav_pyav(mp3_bytes)
    except Exception as exc:
        logger.warning("PyAV MP3 decode failed (%s), falling back to ffmpeg CLI", exc)
        return _mp3_bytes_to_wav_ffmpeg(mp3_bytes)


async def _stream_edge_tts(text: str, voice: str, rate: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
    mp3_parts: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            mp3_parts.append(chunk["data"])
    return b"".join(mp3_parts)


def normalize_audio_bytes_to_wav16k(raw: bytes, mime: str = "") -> bytes:
    """Handle either RIFF/WAVE bytes (gemini-3.8-tts) or raw L16 PCM bytes -> warm 16kHz mono WAV."""
    if not raw:
        return b""

    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                src_rate = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                pcm = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                return resample_pcm16_mono_to_wav16k(arr.astype("<i2").tobytes(), src_rate)
        except Exception as exc:
            logger.warning("WAV header parse fallback: %s", exc)

    m = re.search(r"rate=(\d+)", mime or "")
    src_rate = int(m.group(1)) if m else 24000
    return resample_pcm16_mono_to_wav16k(raw, src_rate)


def _pick_gemini_voice(voice_hint: str) -> str:
    """Choose a natural, warm, non-robotic Gemini neural voice."""
    vh = (voice_hint or "").strip()
    valid_gemini = {
        "Sulafat", "Vindemiatrix", "Leda", "Achernar", "Aoede",
        "Kore", "Zephyr", "Orus", "Puck", "Charon", "Fenrir",
    }
    if vh in valid_gemini:
        return vh
    if "dmitry" in vh.lower():
        return "Orus"
    # Default: Sulafat (Google's warmest, softest, most natural female voice!)
    return "Sulafat"


async def _synthesize_gemini_tts(text: str, api_key: str, voice_hint: str) -> bytes:
    """Fast, warm, natural Russian Neural TTS via gemini-3.8-flash-tts (~2.2-2.7s) -> 16kHz mono WAV."""
    if not api_key:
        return b""

    prebuilt = _pick_gemini_voice(voice_hint)
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": text}],
            }
        ],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": prebuilt}
                }
            },
        },
    }

    # Put gemini-3.8-flash-tts FIRST (zero wasted 429 on 3.8-flash-lite-tts, faster than 3.1-tts!)
    tts_models = (
        "gemini-3.8-flash-tts",
        "gemini-3.1-flash-tts-preview",
        "gemini-2.5-flash-preview-tts",
    )

    client = _get_tts_client()
    for model in tts_models:
        try:
            resp = await client.post(
                f"{GEMINI_API_BASE}/{model}:generateContent",
                params={"key": api_key},
                json=body,
            )
            if resp.status_code != 200:
                logger.warning("Gemini TTS %s HTTP %s", model, resp.status_code)
                continue
            data = resp.json()
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            for part in parts:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    raw = base64.b64decode(inline["data"])
                    mime = str(inline.get("mimeType") or inline.get("mime_type") or "")
                    return normalize_audio_bytes_to_wav16k(raw, mime)
        except Exception as exc:
            logger.warning("Gemini TTS %s failed: %s", model, exc)
    return b""


async def synthesize_wav_16k_mono(
    text: str,
    voice: str = "Sulafat",
    rate: str = "+0%",
    api_key: Optional[str] = None,
    provider: str = "gemini",
) -> bytes:
    """Synthesize warm, soft Russian speech -> studio-filtered WAV 16kHz 16-bit mono."""
    global _EDGE_COOLDOWN_UNTIL

    speech_text = clean_text_for_speech(text)
    if not speech_text:
        return b""

    prov = (provider or "gemini").strip().lower()
    cache_key = (f"{prov}:{voice}", speech_text)
    if cache_key in _TTS_CACHE:
        return _TTS_CACHE[cache_key]

    wav_bytes = b""
    now = time.time()

    # Fast direct Gemini Neural TTS (both "gemini" and "auto" when api_key is present: zero edge-tts timeout!)
    if prov in ("gemini", "auto") and api_key:
        wav_bytes = await _synthesize_gemini_tts(speech_text, api_key, voice)

    # Optional edge-tts fallback (only if explicitly "edge" or Gemini TTS unavailable)
    if not wav_bytes and prov in ("auto", "edge") and (prov == "edge" or now >= _EDGE_COOLDOWN_UNTIL):
        try:
            ev = voice if "Neural" in (voice or "") else "ru-RU-SvetlanaNeural"
            mp3_bytes = await asyncio.wait_for(
                _stream_edge_tts(speech_text, ev, rate),
                timeout=2.2 if (prov == "auto" and api_key) else 6.0,
            )
            if mp3_bytes:
                wav_bytes = convert_mp3_to_wav_16k_mono(mp3_bytes)
        except Exception as exc:
            logger.warning("edge-tts failed (%s) -> fallback to fast Gemini TTS", exc)
            if api_key and prov == "auto":
                _EDGE_COOLDOWN_UNTIL = now + 600.0

    # Fallback to Gemini TTS
    if not wav_bytes and api_key and prov != "edge":
        wav_bytes = await _synthesize_gemini_tts(speech_text, api_key, voice)

    if wav_bytes:
        if len(_TTS_CACHE) > 40:
            _TTS_CACHE.clear()
        _TTS_CACHE[cache_key] = wav_bytes
    return wav_bytes
