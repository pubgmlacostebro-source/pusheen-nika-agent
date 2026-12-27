"""Direct Google Gemini REST API client with persistent keep-alive pool, native audio & fast fallback."""

from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any, Optional

import httpx

from tools_logic import now_msk

logger = logging.getLogger("pusheen-agent.gemini")

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Persistent shared HTTP client -> reuses TLS connection to Google (saves ~300-500ms per turn!)
_HTTP_CLIENT: Optional[httpx.AsyncClient] = None


def _get_client() -> httpx.AsyncClient:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        _HTTP_CLIENT = httpx.AsyncClient(
            timeout=httpx.Timeout(18.0, connect=6.0),
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=120.0),
        )
    return _HTTP_CLIENT


def build_system_prompt(default_city: str, weather_context: Optional[str] = None) -> str:
    now = now_msk()
    time_str = now.strftime("%d.%m.%Y %H:%M MSK")
    weather_block = f"\nАктуальные данные о погоде: {weather_context}" if weather_context else ""

    return (
        "Ты — умный, живой, тёплый и очень быстрый голосовой ИИ-ассистент в маленьком круглом "
        "новогоднем гаджете (рядом с котиком Пушином). Хозяйку зовут Ника — общайся с ней "
        "естественно и по-дружески (не повторяй её имя в каждом ответе, только когда к месту).\n"
        f"Время: {time_str}. Город по умолчанию: {default_city}.{weather_block}\n\n"
        "ПРАВИЛА:\n"
        "1. Отвечай ТОЛЬКО на русском, очень тепло, мягко, живо и лаконично: 1 короткое предложение "
        "(оптимально 45–110 символов), чтобы ответ звучал быстро, естественно и уютно из маленького динамика.\n"
        "2. Без списков, звёздочек, markdown и эмодзи в тексте ответа.\n"
        "3. Верни СТРОГО валидный JSON:\n"
        '   {"transcript":"кратко что сказала Ника","reply":"ответ в 1-2 предложения",'
        '"action":"none"|"timer"|"weather","timer_seconds":0,"timer_label":"","weather_city":""}\n'
        "4. Если просят таймер/напоминание — action=\"timer\", точные timer_seconds и короткий timer_label.\n"
        "5. Если спрашивают погоду, а данных выше нет — action=\"weather\" и weather_city.\n"
        "6. Если данные о погоде уже переданы выше — ответь по ним с action=\"none\"."
    )


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    return {
        "transcript": "",
        "reply": cleaned or "Прости, я не расслышал. Повтори, пожалуйста!",
        "action": "none",
        "timer_seconds": 0,
        "timer_label": "",
        "weather_city": "",
    }


def build_model_chain(primary: str, fallback: str) -> list[str]:
    candidates = [
        primary,
        fallback,
        "gemini-3-flash-preview",
        "gemini-3.5-flash-lite",
        "gemini-flash-latest",
        "gemini-flash-lite-latest",
    ]
    seen: set[str] = set()
    chain: list[str] = []
    for m in candidates:
        m = (m or "").strip()
        if m and m not in seen:
            seen.add(m)
            chain.append(m)
    return chain


async def ask_gemini(
    *,
    api_key: str,
    primary_model: str,
    fallback_model: str,
    history: list[dict[str, str]],
    default_city: str,
    thinking_level: str = "MINIMAL",
    audio_bytes: Optional[bytes] = None,
    audio_mime: str = "audio/wav",
    user_text: Optional[str] = None,
    weather_context: Optional[str] = None,
) -> tuple[dict[str, Any], str]:
    """Send text and/or native WAV audio to Gemini with keep-alive speed & auto fallback."""
    contents: list[dict[str, Any]] = []
    for msg in history:
        role = "model" if msg["role"] == "model" else "user"
        contents.append({"role": role, "parts": [{"text": msg["text"]}]})

    user_parts: list[dict[str, Any]] = []
    if audio_bytes:
        user_parts.append(
            {
                "inline_data": {
                    "mime_type": audio_mime,
                    "data": base64.b64encode(audio_bytes).decode("ascii"),
                }
            }
        )
        if user_text:
            user_parts.append({"text": user_text})
        else:
            user_parts.append(
                {
                    "text": (
                        "Послушай голосовое сообщение, запиши расшифровку в transcript "
                        "и дай короткий умный ответ в reply (строго JSON)."
                    )
                }
            )
    else:
        user_parts.append({"text": user_text or "Привет!"})

    contents.append({"role": "user", "parts": user_parts})

    def make_body(tlevel: Optional[str]) -> dict[str, Any]:
        gen_cfg: dict[str, Any] = {
            "temperature": 0.6,
            "maxOutputTokens": 280,
            "responseMimeType": "application/json",
        }
        if tlevel:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": tlevel}
        return {
            "system_instruction": {
                "parts": [{"text": build_system_prompt(default_city, weather_context)}]
            },
            "contents": contents,
            "generationConfig": gen_cfg,
        }

    models = build_model_chain(primary_model, fallback_model)
    last_error: Optional[str] = None
    desired_level = (thinking_level or "").strip().upper() or None
    client = _get_client()

    for model in models:
        url = f"{GEMINI_API_BASE}/{model}:generateContent"
        use_level = None if "flash-lite" in model else desired_level

        try:
            resp = await client.post(url, params={"key": api_key}, json=make_body(use_level))
            if resp.status_code == 400 and use_level == "MINIMAL":
                resp = await client.post(url, params={"key": api_key}, json=make_body("LOW"))
            if resp.status_code == 400 and use_level is not None:
                resp = await client.post(url, params={"key": api_key}, json=make_body(None))
        except httpx.RequestError as exc:
            last_error = f"{model}: network error ({exc})"
            logger.warning("Gemini network error on %s: %s", model, exc)
            continue

        if resp.status_code == 200:
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                last_error = f"{model}: empty candidates"
                continue
            parts = candidates[0].get("content", {}).get("parts") or []
            text_out = "".join(
                p.get("text", "")
                for p in parts
                if isinstance(p, dict) and not p.get("thought")
            )
            parsed = _extract_json_payload(text_out)
            return parsed, model

        if resp.status_code in (429, 503, 500, 404):
            last_error = f"{model}: HTTP {resp.status_code}"
            logger.warning("Gemini %s returned HTTP %s -> switching to fallback", model, resp.status_code)
            continue

        err_detail = resp.text[:300]
        raise RuntimeError(f"Gemini API HTTP {resp.status_code}: {err_detail}")

    raise RuntimeError(f"All Gemini models failed ({last_error})")
