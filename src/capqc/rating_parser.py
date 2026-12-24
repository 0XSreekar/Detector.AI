"""Turns lines of text into a rating, a quantity and the other print. Adds and guesses nothing."""
from __future__ import annotations

import re
from decimal import Decimal
from typing import List, Optional, Set

from capqc.contracts import ParsedCapacitor, ParsedSticker, TextLine

# The number written directly before the unit, with any dots or commas in it.
_BEFORE_UNIT = re.compile(r"([0-9.,]*[0-9][.,]?)\s*(MFD|[uµμ]F)", re.IGNORECASE)
_CAPACITOR_RATING = re.compile(r"[0-9]{1,2}\.[0-9]{2}")
_STICKER_RATING = re.compile(r"[0-9]{1,2}\.[0-9]{1,2}")
# "QTY: 5O" must not become 5, so a letter or digit may not follow, except the word that means pieces.
_QUANTITY = re.compile(
    r"QTY\W{0,3}([0-9]{1,4})(?![0-9A-Z]|[.,][0-9])|(?<![0-9A-Z.,])([0-9]{1,4})\s*(?:NO\W?S|PCS)(?![A-Z])",
    re.IGNORECASE,
)


def _first(pattern: str, lines: List[TextLine]) -> Optional[str]:
    for line in lines:
        found = re.search(pattern, line.text, re.IGNORECASE)
        if found:
            return found.group(0)
    return None


def parse_capacitor(lines: List[TextLine]) -> ParsedCapacitor:
    ratings: Set[str] = set()
    unit, confidence, unclear = None, 0.0, False
    for line in lines:
        for number, found_unit in _BEFORE_UNIT.findall(line.text):
            if _CAPACITOR_RATING.fullmatch(number):
                ratings.add(number)
                unit, confidence = found_unit, line.confidence
            else:
                unclear = True
    unclear = unclear or len(ratings) > 1  # two different ratings on one body: do not choose
    return ParsedCapacitor(
        rating=None if unclear or not ratings else ratings.pop(),
        unit=unit,
        decimal_unclear=unclear,
        brand=_first(r"AMCAP", lines),
        voltage=_first(r"\b[0-9]{3}\s*V(AC)?\b", lines),
        tolerance=_first(r"(±|\+/?-)?\s?\b[0-9]{1,2}\s?%", lines),
        date=_first(r"\b(0[1-9]|1[0-2])\.20[0-9]{2}\b", lines),
        confidence=confidence,
    )


def parse_sticker(lines: List[TextLine]) -> ParsedSticker:
    ratings: Set[Decimal] = set()
    quantities: Set[int] = set()
    used = []
    for line in lines:
        numbers = [n for n, _ in _BEFORE_UNIT.findall(line.text) if _STICKER_RATING.fullmatch(n)]
        amounts = [a or b for a, b in _QUANTITY.findall(line.text)]
        ratings.update(Decimal(n) for n in numbers)
        quantities.update(int(a) for a in amounts)
        if numbers or amounts:
            used.append(line.confidence)
    return ParsedSticker(
        rating_value=ratings.pop() if len(ratings) == 1 else None,
        quantity=quantities.pop() if len(quantities) == 1 else None,
        raw_text="\n".join(line.text for line in lines),
        confidence=min(used, default=0.0),
    )
