"""Free Open-Meteo weather client (zero API keys required) with Russian descriptions."""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

import httpx

logger = logging.getLogger("pusheen-agent.weather")

WMO_RU: dict[int, tuple[str, str]] = {
    0: ("ясно", "☀️"),
    1: ("преимущественно ясно", "🌤️"),
    2: ("переменная облачность", "⛅"),
    3: ("пасмурно", "☁️"),
    45: ("туман", "🌫️"),
    48: ("изморозь", "🌫️"),
    51: ("лёгкая морось", "🌦️"),
    53: ("морось", "🌦️"),
    55: ("сильная морось", "🌧️"),
    56: ("ледяная морось", "🌧️"),
    57: ("сильная ледяная морось", "🌧️"),
    61: ("небольшой дождь", "🌦️"),
    63: ("дождь", "🌧️"),
    65: ("сильный дождь", "🌧️"),
    66: ("ледяной дождь", "🌧️"),
    67: ("сильный ледяной дождь", "🌧️"),
    71: ("небольшой снег", "🌨️"),
    73: ("снег", "❄️"),
    75: ("сильный снегопад", "❄️"),
    77: ("снежные зёрна", "❄️"),
    80: ("небольшой ливень", "🌦️"),
    81: ("ливень", "🌧️"),
    82: ("сильный ливень", "⛈️"),
    85: ("снежный заряд", "🌨️"),
    86: ("сильный снегопад", "❄️"),
    95: ("гроза", "⛈️"),
    96: ("гроза с градом", "⛈️"),
    99: ("сильная гроза с градом", "⛈️"),
}

# Common Russian oblique-case aliases -> nominative city names
CITY_ALIASES: dict[str, str] = {
    "москве": "Москва",
    "москву": "Москва",
    "питере": "Санкт-Петербург",
    "питер": "Санкт-Петербург",
    "санкт-петербурге": "Санкт-Петербург",
    "петербурге": "Санкт-Петербург",
    "казани": "Казань",
    "сочи": "Сочи",
    "екатеринбурге": "Екатеринбург",
    "новосибирске": "Новосибирск",
    "краснодаре": "Краснодар",
    "нижнем новгороде": "Нижний Новгород",
    "самаре": "Самара",
    "ростове": "Ростов-на-Дону",
    "калининграде": "Калининград",
    "минске": "Минск",
    "алматы": "Алматы",
    "астане": "Астана",
    "тбилиси": "Тбилиси",
    "ереване": "Ереван",
    "дубае": "Дубай",
    "париже": "Париж",
    "лондоне": "Лондон",
    "токио": "Токио",
}


def normalize_city_name(raw_city: str, default_city: str = "Москва") -> str:
    cleaned = re.sub(r"[^а-яА-ЯёЁa-zA-Z0-9\-\s]", "", (raw_city or "")).strip()
    if not cleaned:
        return default_city
    low = cleaned.lower()
    if low in CITY_ALIASES:
        return CITY_ALIASES[low]
    # Simple prepositional stripping for common Russian city endings if needed
    return cleaned


def extract_city_from_text(text: str, default_city: str = "Москва") -> str:
    """Extract city name from phrases like 'погода в Питере' or 'в Казани'."""
    if not text:
        return default_city
    low = text.lower()
    for alias, canonical in CITY_ALIASES.items():
        if re.search(rf"(?:^|\s){re.escape(alias)}(?:\s|$|[.,!?])", low):
            return canonical

    m = re.search(
        r"\b(?:в|во)\s+([а-яёa-z][а-яёa-z\-]+(?:\s+[а-яёa-z][а-яёa-z\-]+)?)",
        low,
    )
    if m:
        candidate = m.group(1).strip()
        stop = {
            "улице", "доме", "городе", "этом", "моём", "моем", "нашем",
            "ближайшее", "выходные", "субботу", "воскресенье", "понедельник",
        }
        first_word = candidate.split()[0]
        if first_word not in stop:
            return normalize_city_name(candidate, default_city)
    return default_city


async def fetch_weather(city: str = "Москва", default_city: str = "Москва") -> dict[str, Any]:
    """Fetch live current weather from Open-Meteo (no API key needed)."""
    target_city = normalize_city_name(city, default_city)

    async with httpx.AsyncClient(timeout=10.0) as client:
        geo_resp = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": target_city, "count": 1, "language": "ru", "format": "json"},
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()
        results = geo_data.get("results") or []

        # Retry with last char trimmed if Russian prepositional case missed geocode
        if not results and len(target_city) > 4 and target_city.lower().endswith(("е", "и", "у")):
            alt = target_city[:-1]
            geo_resp2 = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": alt, "count": 1, "language": "ru", "format": "json"},
            )
            if geo_resp2.status_code == 200:
                results = geo_resp2.json().get("results") or []

        if not results:
            if target_city != default_city:
                return await fetch_weather(default_city, default_city)
            raise ValueError(f"Город '{target_city}' не найден в Open-Meteo")

        place = results[0]
        lat = place["latitude"]
        lon = place["longitude"]
        resolved_name = place.get("name") or target_city

        fc_resp = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m",
                "timezone": "auto",
            },
        )
        fc_resp.raise_for_status()
        fc_data = fc_resp.json()

    cur = fc_data.get("current") or {}
    temp = round(float(cur.get("temperature_2m", 0.0)))
    feels = round(float(cur.get("apparent_temperature", temp)))
    wcode = int(cur.get("weather_code", 0))
    wind = round(float(cur.get("wind_speed_10m", 0.0)))
    humidity = int(cur.get("relative_humidity_2m", 0))
    desc, icon = WMO_RU.get(wcode, ("комфортная погода", "🌤️"))

    sign = "+" if temp > 0 else ""
    feels_sign = "+" if feels > 0 else ""

    if temp <= -8:
        tip = "Надень тёплую шапку и шарф, чтобы не замёрзнуть!"
    elif temp <= 2:
        tip = "Прохладно, одевайся потеплее!"
    elif wcode in (61, 63, 65, 80, 81, 82, 95, 96, 99):
        tip = "Лучше прихватить с собой зонтик."
    elif wcode in (71, 73, 75, 85, 86):
        tip = "Настоящая зимняя сказка за окном!"
    else:
        tip = "Отличная погода для прогулки."

    spoken = (
        f"В городе {resolved_name} сейчас {sign}{temp} градусов, {desc}. "
        f"Ощущается как {feels_sign}{feels}, ветер {wind} километров в час. {tip}"
    )

    return {
        "city": resolved_name,
        "temp_c": temp,
        "feels_like_c": feels,
        "weather_code": wcode,
        "description": desc,
        "icon": icon,
        "wind_kmh": wind,
        "humidity": humidity,
        "summary": f"{icon} {resolved_name}: {sign}{temp}°C, {desc}",
        "spoken": spoken,
    }
