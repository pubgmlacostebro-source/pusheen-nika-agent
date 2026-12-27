"""Dialog memory, Russian timer/weather intent helpers, and cozy Mock mode."""

from __future__ import annotations

import datetime as dt
import random
import re
import time
from typing import Any, Optional

MSK_TZ = dt.timezone(dt.timedelta(hours=3))


class SessionStore:
    """In-memory sliding dialog window (keeps last 6-8 turns per session)."""

    def __init__(self, max_turns: int = 8, ttl_seconds: int = 3600 * 6):
        self.max_turns = max(4, min(12, max_turns))
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, dict[str, Any]] = {}

    def _prune(self) -> None:
        now = time.time()
        expired = [sid for sid, item in self._sessions.items() if now - item["updated"] > self.ttl_seconds]
        for sid in expired:
            del self._sessions[sid]

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        self._prune()
        rec = self._sessions.get(session_id)
        if not rec:
            return []
        return list(rec["messages"])

    def add_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        self._prune()
        rec = self._sessions.setdefault(session_id, {"updated": time.time(), "messages": []})
        rec["updated"] = time.time()
        rec["messages"].append({"role": "user", "text": user_text})
        rec["messages"].append({"role": "model", "text": assistant_text})
        max_msgs = self.max_turns * 2
        if len(rec["messages"]) > max_msgs:
            rec["messages"] = rec["messages"][-max_msgs:]

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


def now_msk() -> dt.datetime:
    return dt.datetime.now(MSK_TZ)


def format_duration_ru(seconds: int) -> str:
    seconds = max(1, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []

    def decl(n: int, forms: tuple[str, str, str]) -> str:
        n100 = n % 100
        n10 = n % 10
        if 11 <= n100 <= 19:
            return forms[2]
        if n10 == 1:
            return forms[0]
        if 2 <= n10 <= 4:
            return forms[1]
        return forms[2]

    if hours:
        parts.append(f"{hours} {decl(hours, ('час', 'часа', 'часов'))}")
    if minutes:
        parts.append(f"{minutes} {decl(minutes, ('минуту', 'минуты', 'минут'))}")
    if secs and not hours:
        parts.append(f"{secs} {decl(secs, ('секунду', 'секунды', 'секунд'))}")
    return " ".join(parts) or "1 минуту"


WORD_NUMBERS_RU: dict[str, int] = {
    "один": 1, "одну": 1, "одна": 1,
    "два": 2, "две": 2,
    "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8,
    "девять": 9, "десять": 10, "пятнадцать": 15,
    "двадцать": 20, "тридцать": 30, "сорок": 40,
    "сорок пять": 45, "полчаса": 30,
}


def parse_timer_request(text: str) -> Optional[dict[str, Any]]:
    """Detect Russian timer/reminder phrases and return {'seconds': int, 'label': str}."""
    if not text:
        return None
    low = text.lower()
    if not any(kw in low for kw in ("таймер", "напомни", "засеки", "будильник", "отсчёт", "отсчет")):
        return None

    total = 0

    if "полчаса" in low:
        total += 1800
    if "полминуты" in low:
        total += 30

    for num_str, unit in re.findall(r"(\d+)\s*(час\w*|мин\w*|сек\w*)", low):
        n = int(num_str)
        if unit.startswith("час"):
            total += n * 3600
        elif unit.startswith("мин"):
            total += n * 60
        elif unit.startswith("сек"):
            total += n

    if total == 0:
        for word, val in WORD_NUMBERS_RU.items():
            m = re.search(rf"\b{re.escape(word)}\s+(час\w*|мин\w*|сек\w*)", low)
            if m:
                u = m.group(1)
                if u.startswith("час"):
                    total += val * 3600
                elif u.startswith("мин"):
                    total += val * 60
                elif u.startswith("сек"):
                    total += val
                break

    if total == 0 and re.search(r"\bна\s+час\b", low):
        total = 3600
    if total == 0 and re.search(r"\bна\s+минуту\b", low):
        total = 60

    if total <= 0:
        # User asked for a timer without number -> friendly 5-minute default
        total = 300

    total = max(5, min(total, 6 * 3600))
    return {"seconds": total, "label": f"Таймер • {format_duration_ru(total)}"}


def is_weather_request(text: str) -> bool:
    if not text:
        return False
    low = text.lower()
    keywords = (
        "погод", "градус", "температур", "на улице",
        "дождь", "снег сегодня", "холодно", "тепло ли", "одеться",
    )
    return any(k in low for k in keywords)


MOCK_VOICE_REPLIES = [
    "Привет, Ника! Я на связи в тестовом режиме. Как только добавишь ключ Gemini, смогу отвечать на любые голосовые вопросы!",
    "Слышу тебя отлично, Ника! Сейчас включён демо-режим, а погоду и таймеры я уже умею делать по-настоящему.",
    "Ника, ты звучишь чудесно! Подключи бесплатный ключ Gemini в файле .env, и я стану твоим полноценным умным ассистентом.",
    "Голос принят! Я тут рядом с Пушином, всегда готов помочь с погодой, таймером или просто поболтать с тобой.",
]


def build_mock_reply(text: str, has_audio: bool, audio_duration_sec: float) -> dict[str, Any]:
    """Smart, friendly Russian fallback when GEMINI_API_KEY is not configured yet."""
    low = (text or "").lower().strip()

    if any(w in low for w in ("время", "который час", "сколько времени", "дата", "какой сегодня день")):
        now = now_msk()
        days = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
        months = [
            "января", "февраля", "марта", "апреля", "мая", "июня",
            "июля", "августа", "сентября", "октября", "ноября", "декабря",
        ]
        reply = (
            f"Сейчас {now.strftime('%H:%M')} по Москве. "
            f"Сегодня {days[now.weekday()]}, {now.day} {months[now.month - 1]}."
        )
        return {"transcript": text or "Который час?", "reply": reply}

    if any(w in low for w in ("привет", "здравствуй", "доброе утро", "добрый вечер", "хай")):
        return {
            "transcript": text or "Привет!",
            "reply": "Привет, Ника! Я твой карманный голосовой ассистент. Могу рассказать погоду, поставить таймер или просто поднять настроение!",
        }

    if any(w in low for w in ("пушин", "кот", "котик")):
        return {
            "transcript": text,
            "reply": "Пушин прямо за соседним экраном! Он тебя очень любит и всегда ждёт вкусный пончик или клубничное пирожное.",
        }

    if any(w in low for w in ("комплимент", "скучаю", "грустно", "подбодри", "обними")):
        return {
            "transcript": text,
            "reply": "Ника, ты невероятная, тёплая и самая лучшая! Сделай глубокий вдох, улыбнись, а если хочется уюта — загляни погладить Пушина.",
        }

    if text:
        return {
            "transcript": text,
            "reply": (
                f"Я услышал запрос: «{text[:70]}». Сейчас активен демо-режим без ключа Gemini — "
                "добавь бесплатный GEMINI_API_KEY, и я отвечу на это по-настоящему!"
            ),
        }

    dur_label = f"{audio_duration_sec:.1f} сек" if audio_duration_sec > 0.1 else "короткая запись"
    return {
        "transcript": f"Голосовое сообщение ({dur_label}, демо-режим)",
        "reply": random.choice(MOCK_VOICE_REPLIES),
    }
