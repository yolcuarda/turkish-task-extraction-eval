import re
import unicodedata
from datetime import date, timedelta

from planner.schemas import ResolvedTask, Task

FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")

WEEKDAYS = {
    "pazartesi": 0,
    "sali": 1,
    "carsamba": 2,
    "persembe": 3,
    "cumartesi": 5,
    "cuma": 4,
    "pazar": 6,
}
MONTHS = {
    "ocak": 1,
    "ocag": 1,
    "subat": 2,
    "mart": 3,
    "nisan": 4,
    "mayis": 5,
    "haziran": 6,
    "temmuz": 7,
    "agustos": 8,
    "eylul": 9,
    "ekim": 10,
    "kasim": 11,
    "aralik": 12,
    "aralig": 12,
}
UNITS = {"bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8, "dokuz": 9}
TENS = {"on": 10, "yirmi": 20, "otuz": 30}
UNSUPPORTED_TENS = ["kirk", "elli", "altmis", "yetmis", "seksen", "doksan", "yuz"]
NOT_UPCOMING = ["gecen", "gectigimiz", "evvelki", "obur"]
NOT_UPCOMING_WEEK = [f"{w}{s}" for w in NOT_UPCOMING for s in ("", " hafta", " haftaki", " haftanin")]

POSSESSIVE = r"(?:si|su|nin|nun|in|un)?"
CASE = r"(?:nda|nde|ndan|nden|na|ne|ya|ye|yi|yu|dan|den|tan|ten|da|de|ta|te|in|un|ki|ku|a|e|i|u)?"
SUFFIX = POSSESSIVE + CASE
END = r"(?!\w)"
START = r"(?<!\w)"
NEXT_WEEK = r"(?:haftaya|(?:gelecek|onumuzdeki) hafta(?:ki|nin)?)"


def alt(words) -> str:
    return "(?:" + "|".join(sorted(words, key=len, reverse=True)) + ")"


def not_after(words) -> str:
    return "".join(f"(?<!{w} )" for w in words)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("İ", "i").lower().translate(FOLD)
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


WD_WORD = alt(WEEKDAYS)
WD = "(" + WD_WORD + ")"
MO = "(" + alt(MONTHS) + ")"
NUM = "(" + alt(TENS) + "(?: " + alt(UNITS) + ")?|" + alt(UNITS) + r"|\d{1,4})"
NUMERIC_DATE_START = r"(?<![\w./])(?<!saat )"
FRACTION = r"(?!\d{1,2}s?[iu](?:n(?:[iu]|e|a|de|den))?(?!\w))"
CLOCK_HOUR = r"\s*(?:\d|" + alt([*UNITS, *TENS]) + CASE + END + ")"
QUANTITY = (
    r"\s*(?:gun(?!u)|saat(?!" + CLOCK_HOUR + r")|hafta(?!s| sonu)|yil(?!basi| sonu)"
    r"|dakika|saniye|aylik|lira|milyon|milyar|puan|litre|metre|(?:dk|sn|ay|kat|kati|kg|km|gb|tl)(?!\w))"
)
DATE_CASE = r"(?:ye|ya(?! da)|e|a|de|da|te|ta|den|dan|ten|tan)(?:ki)?"
DATE_NEIGHBOR = (
    r"(?:" + DATE_CASE + r"|kadar|gunu\w*|tarih\w*|sabah\w*|ogle\w*|aksam\w*|gece\w*|itibar\w*|once\w*|sonra\w*|yilbasi\w*|son (?:gun|teslim|tarih)\w*|" + WD_WORD + SUFFIX
    + r"|saat" + CLOCK_HOUR + r"\S*)"
)
AFTER_MONTH = (
    r"(?:[./](\d{4}|\d{2})(?!\d|\.\d)"
    r"|(?<=[./]\d\d)(?!\d|\.\d|" + QUANTITY + ")"
    r"|(?<=[./]\d)(?:" + DATE_CASE + r")?(?=\.?$|\.? " + DATE_NEIGHBOR + END + "))"
)

COUNT = not_after(UNSUPPORTED_TENS + NOT_UPCOMING) + r"(?<![\d.,])" + START + NUM

RULES = [
    (re.compile(START + r"yarindan sonra" + SUFFIX + END), lambda m, t: t + timedelta(days=2)),
    (re.compile(START + r"obur gun" + SUFFIX + END), lambda m, t: t + timedelta(days=2)),
    (re.compile(START + NEXT_WEEK + r" bugun" + SUFFIX + END), lambda m, t: t + timedelta(days=7)),
    (re.compile(START + r"bugun" + SUFFIX + END), lambda m, t: t),
    (re.compile(START + r"yarin" + SUFFIX + END), lambda m, t: t + timedelta(days=1)),
    (
        re.compile(START + "(?:" + NEXT_WEEK + "|" + not_after(["bu", "her", *NOT_UPCOMING]) + "hafta) " + WD + SUFFIX + END),
        lambda m, t: following_week(t, WEEKDAYS[m.group(1)]),
    ),
    (
        re.compile(not_after(NOT_UPCOMING_WEEK) + START + WD + SUFFIX + END),
        lambda m, t: next_weekday(t, WEEKDAYS[m.group(1)]),
    ),
    (
        re.compile(COUNT + r" (?:gun sonra" + SUFFIX + r"|gun icinde|gune kadar)" + END),
        lambda m, t: t + timedelta(days=number(m.group(1))),
    ),
    (
        re.compile(COUNT + r" hafta sonra(?:ki)? " + WD + SUFFIX + END),
        lambda m, t: following_week(t + timedelta(weeks=number(m.group(1)) - 1), WEEKDAYS[m.group(2)]),
    ),
    (
        re.compile(COUNT + r" (?:hafta sonra" + SUFFIX + r"|hafta icinde|haftaya kadar)" + END),
        lambda m, t: t + timedelta(weeks=number(m.group(1))),
    ),
    (re.compile(START + r"bu (?:aksam|gece|sabah|oglen)" + SUFFIX + END), lambda m, t: t),
    (re.compile(r"^(?:en gec )?(?:aksama|geceye|ogleye)(?: kadar)?$"), lambda m, t: t),
    (re.compile(r"^(?:en gec )?haftaya(?: kadar)?$"), lambda m, t: t + timedelta(days=7)),
    (
        re.compile(NUMERIC_DATE_START + r"(\d{1,2}) " + MO + SUFFIX + r"(?: (\d{4})" + SUFFIX + ")?" + END),
        lambda m, t: build_date(t, int(m.group(1)), MONTHS[m.group(2)], year_of(m.group(3))),
    ),
    (
        re.compile(NUMERIC_DATE_START + r"(?!24/7\.?$)(\d{1,2})(?:\.|/" + FRACTION + r")(\d{1,2})" + AFTER_MONTH),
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


def pin_deadlines(tasks: list[Task], today: date) -> list[Task]:
    pinned = []
    for task in tasks:
        found = resolve_deadline(task.deadline_text, today)
        pinned.append(task.model_copy(update={"deadline_text": f"{found:%d.%m.%Y}"}) if found else task)
    return pinned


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
