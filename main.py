"""Autonomous Cloud Voice AI Agent Server for Waveshare ESP32-S3-Touch-AMOLED-1.75C.

Endpoints:
  GET  /health  - Fast cold-start wakeup & status check (Render / Koyeb / ESP32)
  GET  /weather - Direct free Open-Meteo weather query
  POST /ask     - Voice (WAV/PCM 16kHz mono, max 12s) or text -> Gemini native audio + edge-tts WAV 16kHz mono
  POST /reset   - Reset session dialog history
  WS   /ws      - WebSocket voice/text ping-ask channel
"""

from __future__ import annotations

import base64
import io
import logging
import os
import wave
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

from dotenv import dotenv_values, load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from gemini_client import ask_gemini
from tools_logic import (
    SessionStore,
    build_mock_reply,
    format_duration_ru,
    is_weather_request,
    now_msk,
    parse_timer_request,
)
from tts import synthesize_wav_16k_mono
from weather import extract_city_from_text, fetch_weather

# Load .env located next to main.py
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pusheen-agent")


def get_config() -> dict[str, Any]:
    # Cloud env vars take precedence; locally also live-reads server/.env so editing .env works immediately!
    file_env = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}

    def pick(key: str, default: str) -> str:
        val = os.getenv(key)
        if val is not None and val.strip() != "":
            return val.strip()
        fval = file_env.get(key)
        if fval is not None and str(fval).strip() != "":
            return str(fval).strip()
        return default

    api_key = pick("GEMINI_API_KEY", "")
    return {
        "api_key": api_key,
        "has_key": bool(api_key),
        "primary_model": pick("GEMINI_MODEL", "gemini-3-flash-preview"),
        "fallback_model": pick("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"),
        "thinking_level": pick("GEMINI_THINKING_LEVEL", "MINIMAL"),
        "tts_provider": pick("TTS_PROVIDER", "auto"),
        "tts_voice": pick("TTS_VOICE", "ru-RU-SvetlanaNeural"),
        "tts_rate": pick("TTS_RATE", "+4%"),
        "default_city": pick("DEFAULT_CITY", "Москва"),
        "max_audio_seconds": int(pick("MAX_AUDIO_SECONDS", "12")),
        "max_history_turns": int(pick("MAX_HISTORY_TURNS", "8")),
    }


cfg_boot = get_config()
sessions = SessionStore(max_turns=cfg_boot["max_history_turns"])

app = FastAPI(
    title="Pusheen & Nika Voice AI Agent",
    version="1.0.0",
    description="Autonomous Gemini + edge-tts (16kHz 16-bit mono WAV) voice server for ESP32-S3-Touch-AMOLED-1.75C",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Reply-Text",
        "X-Transcript",
        "X-Timer-Seconds",
        "X-Timer-Label",
        "X-Mode",
        "X-Model",
        "X-Weather-Summary",
    ],
)


def inspect_or_wrap_wav(raw_bytes: bytes, max_seconds: int) -> tuple[bytes, float]:
    """Accept standard WAV or raw 16kHz 16-bit mono PCM; validate <= max_seconds."""
    if not raw_bytes:
        return b"", 0.0

    # Safety byte cap (~2 MB)
    if len(raw_bytes) > 2_200_000:
        raise HTTPException(status_code=413, detail="Аудиофайл слишком большой (максимум 12 секунд).")

    # If standard RIFF/WAVE header is present
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 16000
                dur = frames / float(rate)
        except Exception:
            dur = len(raw_bytes) / 32000.0

        if dur > max_seconds + 1.5:
            raise HTTPException(
                status_code=400,
                detail=f"Запись длиннее лимита ({dur:.1f} сек > {max_seconds} сек).",
            )
        return raw_bytes, dur

    # Otherwise treat as raw 16kHz 16-bit mono PCM (ESP32-S3 I2S convenience!) and wrap WAV header
    dur = len(raw_bytes) / 32000.0
    if dur > max_seconds + 1.5:
        raw_bytes = raw_bytes[: int(max_seconds * 32000)]
        dur = float(max_seconds)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(raw_bytes)
    return buf.getvalue(), dur


async def process_agent_turn(
    *,
    session_id: str,
    audio_bytes: Optional[bytes] = None,
    audio_duration: float = 0.0,
    user_text: Optional[str] = None,
    city_override: Optional[str] = None,
    skip_tts: bool = False,
) -> dict[str, Any]:
    cfg = get_config()
    default_city = (city_override or "").strip() or cfg["default_city"]
    history = sessions.get_history(session_id)

    transcript = (user_text or "").strip()
    reply_text = ""
    timer_seconds = 0
    timer_label = ""
    weather_info: Optional[dict[str, Any]] = None
    mode = "gemini" if cfg["has_key"] else "mock"
    model_used = cfg["primary_model"] if cfg["has_key"] else "mock-local"

    # 1. Fast direct check for text-based timer or weather (works in BOTH mock & Gemini modes)
    if transcript:
        timer_hit = parse_timer_request(transcript)
        if timer_hit:
            timer_seconds = timer_hit["seconds"]
            timer_label = timer_hit["label"]

        if is_weather_request(transcript):
            target_city = extract_city_from_text(transcript, default_city)
            try:
                weather_info = await fetch_weather(target_city, default_city)
            except Exception as exc:
                logger.warning("Weather lookup failed: %s", exc)

    # 2. Generate intelligent reply via Gemini API or Mock mode
    if cfg["has_key"]:
        try:
            weather_ctx = weather_info["spoken"] if weather_info else None
            parsed, model_used = await ask_gemini(
                api_key=cfg["api_key"],
                primary_model=cfg["primary_model"],
                fallback_model=cfg["fallback_model"],
                history=history,
                default_city=default_city,
                thinking_level=cfg["thinking_level"],
                audio_bytes=audio_bytes if audio_bytes else None,
                user_text=transcript if transcript else None,
                weather_context=weather_ctx,
            )

            if parsed.get("transcript"):
                transcript = str(parsed["transcript"]).strip()
            reply_text = str(parsed.get("reply") or "").strip()
            action = str(parsed.get("action") or "none").lower().strip()

            # If Gemini detected a weather request inside voice audio, fetch live Open-Meteo!
            if action == "weather" and weather_info is None:
                req_city = str(parsed.get("weather_city") or "").strip() or extract_city_from_text(
                    transcript, default_city
                )
                try:
                    weather_info = await fetch_weather(req_city, default_city)
                    reply_text = weather_info["spoken"]
                except Exception as exc:
                    logger.warning("Live weather follow-up failed: %s", exc)
                    if not reply_text:
                        reply_text = "Не удалось получить погоду прямо сейчас, попробуй ещё раз чуть позже."

            # If Gemini detected a timer request inside voice audio!
            if action == "timer" and not timer_seconds:
                ts = int(parsed.get("timer_seconds") or 0)
                if ts > 0:
                    timer_seconds = max(5, min(ts, 6 * 3600))
                    timer_label = str(parsed.get("timer_label") or "").strip() or (
                        f"Таймер • {format_duration_ru(timer_seconds)}"
                    )
                else:
                    fallback_timer = parse_timer_request(transcript)
                    if fallback_timer:
                        timer_seconds = fallback_timer["seconds"]
                        timer_label = fallback_timer["label"]

            if not reply_text:
                reply_text = "Готово, Ника! Чем ещё помочь?"

        except Exception as exc:
            logger.error("Gemini error -> falling back cleanly: %s", exc)
            mode = "fallback"
            model_used = "error-fallback"
            if weather_info:
                reply_text = weather_info["spoken"]
            elif timer_seconds > 0:
                reply_text = f"Хорошо, Ника! Ставлю таймер на {format_duration_ru(timer_seconds)}."
            else:
                reply_text = (
                    "Не получилось связаться с Gemini. Проверь ключ GEMINI_API_KEY или попробуй ещё раз через минутку!"
                )
    else:
        # Mock mode (no GEMINI_API_KEY yet): real weather + real timer + warm cozy Russian replies!
        if weather_info:
            reply_text = weather_info["spoken"]
            if not transcript:
                transcript = "Какая сейчас погода?"
        elif timer_seconds > 0:
            reply_text = f"Готово, Ника! Запустил таймер на {format_duration_ru(timer_seconds)}."
        else:
            mock = build_mock_reply(transcript, bool(audio_bytes), audio_duration)
            transcript = mock["transcript"]
            reply_text = mock["reply"]

    # 3. Save sliding dialog history (last 6-8 turns)
    sessions.add_turn(session_id, transcript or "(голосовое сообщение)", reply_text)

    # 4. Synthesize realistic Russian speech -> WAV 16kHz 16-bit mono (optional when client fetches /tts separately!)
    wav_bytes = b""
    tts_error: Optional[str] = None
    if not skip_tts:
        try:
            wav_bytes = await synthesize_wav_16k_mono(
                reply_text,
                voice=cfg["tts_voice"],
                rate=cfg["tts_rate"],
                api_key=cfg["api_key"],
                provider=cfg["tts_provider"],
            )
        except Exception as exc:
            tts_error = str(exc)
            logger.warning("TTS synthesis failed (reply text still returned): %s", exc)

    return {
        "reply": reply_text,
        "transcript": transcript,
        "audio_wav": wav_bytes,
        "timer_seconds": timer_seconds,
        "timer_label": timer_label,
        "weather": weather_info,
        "mode": mode,
        "model_used": model_used,
        "tts_voice": cfg["tts_voice"],
        "tts_error": tts_error,
    }


@app.get("/")
async def root() -> dict[str, Any]:
    cfg = get_config()
    return {
        "service": "Pusheen & Nika Voice AI Agent",
        "status": "ok",
        "mode": "gemini" if cfg["has_key"] else "mock",
        "model": cfg["primary_model"],
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    cfg = get_config()
    return {
        "status": "ok",
        "mode": "gemini" if cfg["has_key"] else "mock",
        "has_gemini_key": cfg["has_key"],
        "model": cfg["primary_model"],
        "fallback_model": cfg["fallback_model"],
        "tts_voice": cfg["tts_voice"],
        "default_city": cfg["default_city"],
        "time_msk": now_msk().strftime("%H:%M:%S"),
    }


@app.get("/weather")
async def weather_endpoint(city: Optional[str] = Query(default=None)) -> dict[str, Any]:
    cfg = get_config()
    target = (city or "").strip() or cfg["default_city"]
    try:
        data = await fetch_weather(target, cfg["default_city"])
        return {"status": "ok", "weather": data}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка получения погоды: {exc}")


@app.post("/reset")
async def reset_session(session_id: str = Form(default="nika-default")) -> dict[str, str]:
    sessions.reset(session_id)
    return {"status": "ok", "session_id": session_id}


@app.post("/tts")
async def tts_endpoint(
    text: str = Form(...),
    response_format: str = Form(default="wav"),
):
    """Dedicated fast TTS endpoint so clients can show Gemini's reply in ~1.5s while voice loads right behind it."""
    cfg = get_config()
    wav_bytes = b""
    tts_error: Optional[str] = None
    try:
        wav_bytes = await synthesize_wav_16k_mono(
            text,
            voice=cfg["tts_voice"],
            rate=cfg["tts_rate"],
            api_key=cfg["api_key"],
            provider=cfg["tts_provider"],
        )
    except Exception as exc:
        tts_error = str(exc)
        logger.warning("/tts failed: %s", exc)

    if response_format.lower().strip() == "wav":
        return Response(content=wav_bytes, media_type="audio/wav")

    audio_b64 = base64.b64encode(wav_bytes).decode("ascii") if wav_bytes else ""
    return JSONResponse(
        {
            "audio_wav_base64": audio_b64,
            "audio_sample_rate": 16000,
            "audio_channels": 1,
            "audio_bits": 16,
            "audio_bytes": len(wav_bytes),
            "tts_error": tts_error,
        }
    )


@app.post("/ask")
async def ask_endpoint(
    audio: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    session_id: str = Form(default="nika-default"),
    city: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    skip_tts: bool = Form(default=False),
):
    cfg = get_config()
    wav_in: Optional[bytes] = None
    audio_dur = 0.0

    if audio is not None:
        raw = await audio.read()
        if raw:
            wav_in, audio_dur = inspect_or_wrap_wav(raw, cfg["max_audio_seconds"])

    if not wav_in and not (text and text.strip()):
        raise HTTPException(status_code=400, detail="Передай аудио (audio) или текст (text).")

    result = await process_agent_turn(
        session_id=session_id,
        audio_bytes=wav_in,
        audio_duration=audio_dur,
        user_text=text,
        city_override=city,
        skip_tts=skip_tts and response_format.lower().strip() != "wav",
    )

    # Raw binary WAV mode for ESP32-S3 (zero base64 decode overhead in PSRAM!)
    if response_format.lower().strip() == "wav":
        headers = {
            "X-Reply-Text": quote(result["reply"], safe=""),
            "X-Transcript": quote(result["transcript"], safe=""),
            "X-Timer-Seconds": str(result["timer_seconds"]),
            "X-Timer-Label": quote(result["timer_label"], safe=""),
            "X-Mode": result["mode"],
            "X-Model": result["model_used"],
            "X-Weather-Summary": quote(
                result["weather"]["summary"] if result["weather"] else "", safe=""
            ),
        }
        return Response(
            content=result["audio_wav"],
            media_type="audio/wav",
            headers=headers,
        )

    # JSON mode for browser preview & web clients
    audio_b64 = base64.b64encode(result["audio_wav"]).decode("ascii") if result["audio_wav"] else ""
    return JSONResponse(
        {
            "reply": result["reply"],
            "transcript": result["transcript"],
            "audio_wav_base64": audio_b64,
            "audio_sample_rate": 16000,
            "audio_channels": 1,
            "audio_bits": 16,
            "audio_bytes": len(result["audio_wav"]),
            "timer_seconds": result["timer_seconds"],
            "timer_label": result["timer_label"],
            "weather": result["weather"],
            "mode": result["mode"],
            "model_used": result["model_used"],
            "tts_voice": result["tts_voice"],
            "tts_error": result["tts_error"],
        }
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    """WebSocket channel for real-time ping and audio/text requests."""
    await ws.accept()
    cfg = get_config()
    try:
        while True:
            msg = await ws.receive_json()
            msg_type = msg.get("type", "ping")
            if msg_type == "ping":
                await ws.send_json({"type": "pong", "mode": "gemini" if cfg["has_key"] else "mock"})
                continue

            if msg_type == "ask":
                wav_in: Optional[bytes] = None
                audio_dur = 0.0
                if msg.get("audio_wav_base64"):
                    raw = base64.b64decode(msg["audio_wav_base64"])
                    wav_in, audio_dur = inspect_or_wrap_wav(raw, cfg["max_audio_seconds"])
                result = await process_agent_turn(
                    session_id=str(msg.get("session_id") or "nika-ws"),
                    audio_bytes=wav_in,
                    audio_duration=audio_dur,
                    user_text=msg.get("text"),
                    city_override=msg.get("city"),
                )
                audio_b64 = (
                    base64.b64encode(result["audio_wav"]).decode("ascii") if result["audio_wav"] else ""
                )
                await ws.send_json(
                    {
                        "type": "answer",
                        "reply": result["reply"],
                        "transcript": result["transcript"],
                        "audio_wav_base64": audio_b64,
                        "timer_seconds": result["timer_seconds"],
                        "timer_label": result["timer_label"],
                        "weather": result["weather"],
                        "mode": result["mode"],
                        "model_used": result["model_used"],
                    }
                )
    except WebSocketDisconnect:
        return
