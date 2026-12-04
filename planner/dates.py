import re
import unicodedata
from datetime import date, timedelta

from planner.schemas import ResolvedTask, Task

WEEKDAYS = {
    "pazartesi": 0,
    "salı": 1,
    "çarşamba": 2,
    "perşembe": 3,
    "cumartesi": 5,
    "cuma": 4,
    "pazar": 6,
}
MONTHS = {
    "ocak": 1,
    "ocağ": 1,
    "şubat": 2,
    "mart": 3,
    "nisan": 4,
    "mayıs": 5,
    "haziran": 6,
    "temmuz": 7,
    "ağustos": 8,
    "eylül": 9,
    "ekim": 10,
    "kasım": 11,
    "aralık": 12,
    "aralığ": 12,
}
UNITS = {"bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6, "yedi": 7, "sekiz": 8, "dokuz": 9}
TENS = {"on": 10, "yirmi": 20, "otuz": 30}
UNSUPPORTED_TENS = ["kırk", "elli", "altmış", "yetmiş", "seksen", "doksan", "yüz"]
PAST = ["geçen", "geçen hafta", "geçen haftaki", "geçtiğimiz", "evvelki"]

POSSESSIVE = r"(?:sı|si|su|sü|nın|nin|nun|nün|ın|in|un|ün)?"
CASE = r"(?:nda|nde|ndan|nden|na|ne|ya|ye|yı|yi|yu|yü|dan|den|tan|ten|da|de|ta|te|ın|in|un|ün|ki|kü|a|e|ı|i|u|ü)?"
SUFFIX = POSSESSIVE + CASE
END = r"(?!\w)"
START = r"(?<!\w)"
NEXT_WEEK = r"(?:haftaya|gelecek hafta|önümüzdeki hafta)"


def alt(words) -> str:
    return "(?:" + "|".join(sorted(words, key=len, reverse=True)) + ")"


def not_after(words) -> str:
    return "".join(f"(?<!{w} )" for w in words)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("İ", "i").replace("I", "ı").lower()
    text = re.sub(r"['’`´]", "", text)
    text = re.sub(r"[^\w\s./]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def number(token: str) -> int:
    if token.isdigit():
        return int(token)
    return sum(TENS.get(w, 0) + UNITS.get(w, 0) for w in token.split())


def year_of(token: str | None) -> int | None:
    if token is None:
        return None
    return int(token) + (2000 if len(token) == 2 else 0)


def next_weekday(today: date, weekday: int) -> date:
    return today + timedelta(days=(weekday - today.weekday()) % 7)


def following_week(today: date, weekday: int) -> date:
    return today + timedelta(days=7 - today.weekday() + weekday)


def build_date(today: date, day: int, month: int, year: int | None) -> date | None:
    if year is not None:
        try:
            return date(year, month, day)
        except ValueError:
            return None
    for y in (today.year - 1, today.year, today.year + 1):
        try:
            candidate = date(y, month, day)
        except ValueError:
            continue
        if candidate >= today - timedelta(days=30):
            return candidate
    return None


WD = "(" + alt(WEEKDAYS) + ")"
MO = "(" + alt(MONTHS) + ")"
NUM = "(" + alt(TENS) + "(?: " + alt(UNITS) + ")?|" + alt(UNITS) + r"|\d{1,4})"
NUMERIC_DATE_START = r"(?<![\w./])(?<!saat )"

RULES = [
    (re.compile(START + r"yarından sonra" + SUFFIX + END), lambda m, t: t + timedelta(days=2)),
    (re.compile(START + r"öbür gün" + SUFFIX + END), lambda m, t: t + timedelta(days=2)),
    (re.compile(START + NEXT_WEEK + r" bugün" + SUFFIX + END), lambda m, t: t + timedelta(days=7)),
    (re.compile(START + r"bugün" + SUFFIX + END), lambda m, t: t),
    (re.compile(START + r"yarın" + SUFFIX + END), lambda m, t: t + timedelta(days=1)),
    (
        re.compile(START + NEXT_WEEK + " " + WD + SUFFIX + END),
        lambda m, t: following_week(t, WEEKDAYS[m.group(1)]),
    ),
    (
        re.compile(not_after(PAST) + START + WD + SUFFIX + END),
        lambda m, t: next_weekday(t, WEEKDAYS[m.group(1)]),
    ),
    (
        re.compile(
            not_after(UNSUPPORTED_TENS) + r"(?<![\d.,])" + START + NUM
            + r" (?:gün sonra" + SUFFIX + r"|gün içinde|güne kadar)" + END
        ),
        lambda m, t: t + timedelta(days=number(m.group(1))),
    ),
    (
        re.compile(NUMERIC_DATE_START + r"(\d{1,2}) " + MO + SUFFIX + r"(?: (\d{4})" + SUFFIX + ")?" + END),
        lambda m, t: build_date(t, int(m.group(1)), MONTHS[m.group(2)], year_of(m.group(3))),
    ),
    (
        re.compile(NUMERIC_DATE_START + r"(\d{1,2})[./](\d{1,2})(?:[./](\d{4}|\d{2}))?(?!\d|\.\d|\s*gün(?!ü))"),
        lambda m, t: build_date(t, int(m.group(1)), int(m.group(2)), year_of(m.group(3))),
    ),
]


def resolve_deadline(text: str | None, today: date) -> date | None:
    if text is None or not text.strip():
        return None
    norm = normalize(text)
    candidates = sorted(
        (m.start(), index, m) for index, (pattern, _) in enumerate(RULES) for m in pattern.finditer(norm)
    )
    for _, index, m in candidates:
        found = RULES[index][1](m, today)
        if found is not None:
            return found
    return None


def resolve_tasks(tasks: list[Task], today: date) -> list[ResolvedTask]:
    resolved = []
    for task in tasks:
        text = task.deadline_text
        found = resolve_deadline(text, today)
        if text is None or not text.strip():
            status = "none"
        elif found is not None:
            status = "resolved"
        else:
            status = "unresolved"
        resolved.append(
            ResolvedTask(**task.model_dump(), deadline=found, deadline_status=status)
        )
    return resolved
