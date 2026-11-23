"""Text, date, and VND normalization helpers for the KIE rules."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime


_MONEY_PATTERN = re.compile(r"(?<!\d)(?:\d{1,3}(?:[.,\s]\d{3})+|\d+)(?!\d)")
_DATE_TIME_PATTERN = re.compile(
    r"(?<!\d)(?:(?P<day>\d{1,2})[/-](?P<month>\d{1,2})[/-](?P<year>\d{2,4})"
    r"|(?P<iso_year>\d{4})[/-](?P<iso_month>\d{1,2})[/-](?P<iso_day>\d{1,2}))"
    r"(?:[ T]+(?P<hour>\d{1,2})[:.](?P<minute>\d{2})(?:[:.](?P<second>\d{2}))?)?"
)


def normalize_text(value: str) -> str:
    """Normalize Unicode composition and collapse whitespace."""
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def normalize_search_text(value: str) -> str:
    """Fold Vietnamese accents for matching OCR text against keyword phrases."""
    text = normalize_text(value).casefold().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(character for character in decomposed if not unicodedata.combining(character))


def normalize_timestamp(value: str) -> str | None:
    """Normalize common Vietnamese receipt date formats to ISO 8601."""
    match = _DATE_TIME_PATTERN.search(normalize_text(value))
    if not match:
        return None

    if match.group("iso_year"):
        year = int(match.group("iso_year"))
        month = int(match.group("iso_month"))
        day = int(match.group("iso_day"))
    else:
        day = int(match.group("day"))
        month = int(match.group("month"))
        year_text = match.group("year")
        year = int(year_text)
        if len(year_text) == 2:
            year += 2000

    try:
        date_part = datetime(year, month, day)
        if match.group("hour") is None:
            return date_part.strftime("%Y-%m-%d")
        hour = int(match.group("hour"))
        minute = int(match.group("minute"))
        second = int(match.group("second") or 0)
        timestamp = date_part.replace(hour=hour, minute=minute, second=second)
    except ValueError:
        return None
    return timestamp.strftime("%Y-%m-%dT%H:%M:%S")


def money_candidates(value: str) -> list[tuple[str, int]]:
    """Return numeric VND candidates found in a text string."""
    candidates = []
    for match in _MONEY_PATTERN.finditer(normalize_text(value)):
        digits = re.sub(r"\D", "", match.group(0))
        if digits:
            candidates.append((match.group(0), int(digits)))
    return candidates


def parse_vnd(value: str) -> int | None:
    """Parse the first integer-like monetary token as VND."""
    candidates = money_candidates(value)
    return candidates[0][1] if candidates else None
